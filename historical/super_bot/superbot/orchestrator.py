"""Unified 4-Engine Super Bot Coordinator & Local Paper-Trading Cycle."""
import json
import threading
import time
from datetime import datetime, timezone
from typing import Dict, Any
import psutil

from superbot.db import get_raw_connection
from superbot.engine_scanner import IntelligentScanner
from superbot.engine_supervisor import IndependentSupervisor
from superbot.engine_execution import ExecutionManager
from superbot.engine_evolution import StrategyEvolutionEngine
from superbot.telegram_notifier import alert_4th_slot_setup, check_and_send_12x_trend_reminder
from superbot.optimizer import run_progressive_discovery


class UnifiedSuperBot:
    def __init__(self):
        self.scanner = IntelligentScanner()
        self.supervisor = IndependentSupervisor()
        self.execution = ExecutionManager()
        self.evolution = StrategyEvolutionEngine()
        self.running = False
        self.thread = None
        self.last_cycle_summary = {}
        self._last_evo_ts = 0.0
        self._evo_running = False
        self._pos_lock = threading.Lock()

    def _update_health(self, component: str, status: str, details: dict = None):
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO bot_health (component, status, cpu_pct, ram_mb, queue_depth, last_heartbeat, details_json)
                    VALUES (%s, %s, %s, %s, 0, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        status=VALUES(status), cpu_pct=VALUES(cpu_pct), ram_mb=VALUES(ram_mb),
                        last_heartbeat=VALUES(last_heartbeat), details_json=VALUES(details_json)
                    """,
                    (
                        component, status,
                        round(psutil.cpu_percent(interval=None), 1),
                        round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
                        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                        json.dumps(details or {}),
                    ),
                )
            conn.commit()
        finally:
            conn.close()

    def refresh_open_positions_live(self, fallback_prices: dict = None, check_bars: bool = True) -> list:
        """Update open positions with real-time Binance ticker prices and intra-bar 1m wick SL/TP checks."""
        with self._pos_lock:
            open_pos = self.execution.get_open_positions()
            if not open_pos:
                return []
            symbols = [p["coin_symbol"] for p in open_pos]
            fresh_prices = self.scanner.fetch_live_ticker_prices(symbols)
            live_prices = dict(fallback_prices or {})
            live_prices.update(fresh_prices)
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            bar_history = {}
            if check_bars:
                for p in open_pos:
                    opened = p["opened_at"] if isinstance(p["opened_at"], datetime) else datetime.fromisoformat(str(p["opened_at"]))
                    opened_ms = int(opened.replace(tzinfo=timezone.utc).timestamp() * 1000)
                    upd_ms = 0
                    if p.get("updated_at"):
                        upd_dt = p["updated_at"] if isinstance(p["updated_at"], datetime) else datetime.fromisoformat(str(p["updated_at"]))
                        upd_ms = int(upd_dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
                    since_ms = max(opened_ms, upd_ms - 300_000) if upd_ms else opened_ms
                    if p.get("stage3_locked") and p.get("stage3_locked_at"):
                        s3_dt = p["stage3_locked_at"] if isinstance(p["stage3_locked_at"], datetime) else datetime.fromisoformat(str(p["stage3_locked_at"]))
                        since_ms = max(since_ms, int(s3_dt.replace(tzinfo=timezone.utc).timestamp() * 1000))
                    elif p.get("breakeven_locked") and p.get("be_locked_at"):
                        be_dt = p["be_locked_at"] if isinstance(p["be_locked_at"], datetime) else datetime.fromisoformat(str(p["be_locked_at"]))
                        since_ms = max(since_ms, int(be_dt.replace(tzinfo=timezone.utc).timestamp() * 1000))
                    interval = "1m" if (now_ms - since_ms) <= 3 * 86_400_000 else "5m"
                    bars = self.scanner.fetch_bars_since(p["coin_symbol"], since_ms=since_ms, interval=interval)
                    if bars:
                        bar_history[p["coin_symbol"]] = bars
            if self.execution.mode == "LIVE":
                self.execution.sync_coindcx_positions(live_prices)
            return self.execution.update_and_manage_positions(
                live_prices, bar_history=bar_history, fresh_symbols=set(fresh_prices.keys())
            )

    def run_single_cycle(self, prefer_offline: bool = False) -> dict:
        """Execute one full 4-engine cycle: Scan -> Manage Positions -> Supervise -> Execute -> Evolve."""
        proposals = self.scanner.scan_market(prefer_offline=prefer_offline, max_coins=25)
        scan_prices = {p["coin_symbol"]: p["price"] for p in proposals if p.get("price")}

        if prefer_offline:
            # Never feed stale offline historical candle prices into live open-position SL/TP/BE management
            closed_events = []
        else:
            if self.execution.mode == "LIVE":
                self.execution.sync_coindcx_positions(scan_prices)
            closed_events = self.refresh_open_positions_live(fallback_prices=scan_prices, check_bars=True)
        wallet = self.execution.get_wallet_summary()
        open_pos = self.execution.get_open_positions()

        approved_list = []
        vetoed_list = []

        from superbot.settings import RISK_CONFIG, get_live_max_leverage_cap
        if not prefer_offline and self.scanner.last_btc_regime:
            check_and_send_12x_trend_reminder(self.scanner.last_btc_regime, get_live_max_leverage_cap())
        max_new = RISK_CONFIG.max_entries_per_cycle
        ranked_props = sorted(
            [p for p in proposals if p["signal"] in ("LONG", "SHORT")],
            key=lambda x: float(x.get("oos_wr", 50.0)) * float(x.get("oos_pf", 1.0)),
            reverse=True,
        )
        for prop in ranked_props:
            if len(approved_list) >= max_new:
                break
            ok, reason, sizing = self.supervisor.validate_trade(
                proposal=prop,
                open_positions=open_pos,
                available_margin_inr=wallet["available_margin_inr"],
                daily_realized_pnl_inr=wallet["daily_realized_pnl_inr"],
                total_wallet_inr=wallet["total_wallet_inr"],
                mode=self.execution.mode,
            )
            if ok:
                pos_id = self.execution.open_position(prop, sizing)
                if pos_id:
                    approved_list.append({"coin": prop["coin_symbol"], "side": prop["signal"], "reason": reason, "position_id": pos_id})
                    open_pos = self.execution.get_open_positions()
                    wallet = self.execution.get_wallet_summary()
            else:
                vetoed_list.append({"coin": prop["coin_symbol"], "side": prop["signal"], "reason": reason})
                if not prefer_offline and "Max concurrent bot slots" in reason:
                    ok_4th, _, _ = self.supervisor.validate_trade(
                        proposal=prop,
                        open_positions=[],
                        available_margin_inr=wallet["total_wallet_inr"],
                        daily_realized_pnl_inr=wallet["daily_realized_pnl_inr"],
                        total_wallet_inr=wallet["total_wallet_inr"],
                        mode=self.execution.mode,
                    )
                    if ok_4th:
                        alert_4th_slot_setup(prop, max_slots=RISK_CONFIG.live_max_open_positions)

        learn_state = self.evolution.learn_from_mistakes()
        evo_findings = self.evolution.evaluate_strategy_health(min_sample=10)
        regime = self.scanner.last_btc_regime.get("regime", "NEUTRAL")
        regime_switch = self.evolution.auto_select_best_strategies_for_regime(regime, target_pocket_inr=1_000_000.0)
        sched_res = self._maybe_schedule_evolution()
        self._log_live_activity(
            "SCAN_CYCLE",
            f"Scanned {len(proposals)} pairs ({regime}) | Approved={len(approved_list)} Vetoed={len(vetoed_list)} | MistakeGuards={len(learn_state.get('mistake_guards', []))} | Evo={sched_res.get('status')}",
        )
        self._update_health("SUPERBOT_CORE", "ONLINE", {
            "mode": self.execution.mode,
            "btc_regime": self.scanner.last_btc_regime,
            "proposals": len(proposals),
            "approved": len(approved_list),
            "vetoed": len(vetoed_list),
            "active_coins": regime_switch["active_coins"],
            "switched": regime_switch["switched_count"],
            "blocked_pairs": learn_state.get("blocked_pairs", []),
        })
        self.last_cycle_summary = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "mode": self.execution.mode,
            "btc_regime": self.scanner.last_btc_regime,
            "scanned_pairs": len(proposals),
            "approved": approved_list,
            "vetoed": vetoed_list,
            "closed_events": closed_events,
            "evolution_findings": evo_findings,
            "learn_state": learn_state,
            "regime_switch": regime_switch,
            "wallet": wallet,
        }
        return self.last_cycle_summary

    def _maybe_schedule_evolution(self, interval_sec: int = 900, force: bool = False) -> Dict[str, Any]:
        """Run 24/7 <=₹25k CoinDCX-Real Champion-DNA Portfolio Evolution in a throttled daemon thread every 15 min."""
        now = time.time()
        if self._evo_running:
            return {"status": "ALREADY_RUNNING"}
        if not force and (now - self._last_evo_ts) < interval_sec:
            return {"status": "COOLDOWN", "next_in_sec": int(interval_sec - (now - self._last_evo_ts))}
        self._evo_running = True
        self._last_evo_ts = now

        def _worker():
            try:
                p_res = self.evolution.run_portfolio_mistake_evolution(n_candidates=2)
                if p_res.get("status") == "FROZEN":
                    self._log_live_activity("PORTFOLIO_FROZEN", "24/7 champion_dna auto-mutation paused (AUTO_OPTIMIZE_CHAMPION_DNA=False).")
                else:
                    champ = p_res.get("champion") or {}
                    prom = p_res.get("promoted_run_id")
                    self._log_live_activity(
                        "PORTFOLIO_DONE",
                        f"Tested 2 portfolio variants (Total={p_res.get('trials_run_total',0)}) | Champion: {champ.get('run_id')} (+₹{float(champ.get('net_inr',0)):,.0f}) | Promoted: {prom or 'No beat yet'}",
                    )
                # Only run single-coin Bayesian discovery when paper trades actually queue degraded coins (avoid 10K clutter)
                learn_st = self.evolution.learn_from_mistakes()
                if learn_st.get("coins_queued"):
                    res = self.evolution.run_autonomous_learning_cycle(coins_per_cycle=1, n_trials_per_coin=8)
                    ev = res.get("evolution", {})
                    self._log_live_activity(
                        "COIN_REOPT",
                        f"Re-optimized degraded coin(s) {','.join(ev.get('last_evolved_coins', []))} (+{ev.get('promoted_this_cycle', 0)} passed PF>=1.50)",
                    )
            finally:
                self._evo_running = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "STARTED"}

    def _log_live_activity(self, action: str, detail: str):
        """Append one concise live status event into `bot_health` (`SELF_LEARNING_LOG`)."""
        conn = get_raw_connection()
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT details_json FROM bot_health WHERE component='SELF_LEARNING_LOG'")
                row = cur.fetchone()
                events = json.loads(row[0]) if (row and row[0]) else []
                events.insert(0, {"ts": now_str, "action": action, "detail": detail})
                events = events[:25]
                cur.execute(
                    """
                    INSERT INTO bot_health (component, status, cpu_pct, ram_mb, queue_depth, last_heartbeat, details_json)
                    VALUES ('SELF_LEARNING_LOG', 'ONLINE', %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        status='ONLINE', cpu_pct=VALUES(cpu_pct), ram_mb=VALUES(ram_mb),
                        queue_depth=VALUES(queue_depth), last_heartbeat=VALUES(last_heartbeat),
                        details_json=VALUES(details_json)
                    """,
                    (
                        round(psutil.cpu_percent(interval=None), 1),
                        round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
                        len(events),
                        now_str,
                        json.dumps(events),
                    ),
                )
            conn.commit()
        except Exception:
            pass
        finally:
            conn.close()

    def get_learning_status(self) -> Dict[str, Any]:
        """Return persisted 24/7 Self-Learning AI state, mistake guards, activity log, and evolution telemetry."""
        conn = get_raw_connection()
        ai_state: Dict[str, Any] = {}
        evo_state: Dict[str, Any] = {}
        portfolio_state: Dict[str, Any] = {}
        activity_log: list = []
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT component, details_json, last_heartbeat FROM bot_health WHERE component IN ('SELF_LEARNING_AI', 'SELF_LEARNING_EVO', 'SELF_LEARNING_LOG', 'SELF_LEARNING_PORTFOLIO')")
                for comp, djson, hb in cur.fetchall():
                    if comp == "SELF_LEARNING_LOG":
                        activity_log = json.loads(djson) if djson else []
                        continue
                    parsed = json.loads(djson) if djson else {}
                    parsed["heartbeat"] = hb.strftime("%Y-%m-%d %H:%M:%S") if hb else None
                    if comp == "SELF_LEARNING_AI":
                        ai_state = parsed
                    elif comp == "SELF_LEARNING_PORTFOLIO":
                        portfolio_state = parsed
                    else:
                        evo_state = parsed
        finally:
            conn.close()
        if not ai_state:
            ai_state = self.evolution.learn_from_mistakes()
        tried_report = self.evolution.get_tried_strategies_report(limit=25)
        next_sec = max(0, int(900 - (time.time() - self._last_evo_ts))) if self._last_evo_ts > 0 else 0
        return {
            "background_running": self.running,
            "evolution_running_now": self._evo_running,
            "next_evolution_in_sec": next_sec,
            "learn_state": ai_state,
            "evolution": evo_state,
            "portfolio_ai": portfolio_state,
            "activity_log": activity_log,
            "tried_summary": tried_report["summary"],
        }

    def ensure_10k_strategy_discovery_async(self, target_experiments: int = 10000):
        """Launch 10,000+ strategy discovery across all 20 eligible coins if below target."""
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM optimization_experiments")
                cnt = int(cur.fetchone()[0])
                if cnt >= target_experiments:
                    return {"status": "ALREADY_MET", "experiments": cnt}
                cur.execute("SELECT symbol FROM coins WHERE is_eligible=1 ORDER BY avg_daily_vol_usdt DESC")
                coins = [r[0] for r in cur.fetchall()]
        finally:
            conn.close()
        remaining = max(1000, target_experiments - cnt + 400)
        job_id = f"AUTO_10K_{int(time.time())}"
        threading.Thread(
            target=lambda: run_progressive_discovery(
                coins, ["1h", "4h"], total_budget=remaining,
                job_id=job_id, bayesian_refine_per_pair=25,
            ),
            daemon=True,
        ).start()
        return {"status": "STARTED", "job_id": job_id, "planned": remaining, "coins": len(coins)}

    def start_background(self, interval_sec: int = 30):
        if self.running:
            return
        self.running = True

        def _loop():
            while self.running:
                try:
                    self.run_single_cycle(prefer_offline=False)
                except Exception as e:
                    self._update_health("SUPERBOT_CORE", "DEGRADED", {"error": str(e)})
                for _ in range(interval_sec):
                    if not self.running:
                        break
                    time.sleep(1)

        self.thread = threading.Thread(target=_loop, daemon=True)
        self.thread.start()

    def stop_background(self):
        self.running = False


superbot_app = UnifiedSuperBot()
