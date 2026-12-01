"""Unified 4-Engine Super Bot Coordinator & Local Paper-Trading Cycle."""
import json
import threading
import time
from datetime import datetime, timezone
import psutil

from superbot.db import get_raw_connection
from superbot.engine_scanner import IntelligentScanner
from superbot.engine_supervisor import IndependentSupervisor
from superbot.engine_execution import ExecutionManager
from superbot.engine_evolution import StrategyEvolutionEngine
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

    def run_single_cycle(self, prefer_offline: bool = False) -> dict:
        """Execute one full 4-engine cycle: Scan -> Manage Positions -> Supervise -> Execute -> Evolve."""
        proposals = self.scanner.scan_market(prefer_offline=prefer_offline, max_coins=25)
        live_prices = {p["coin_symbol"]: p["price"] for p in proposals if p.get("price")}

        closed_events = self.execution.update_and_manage_positions(live_prices)
        wallet = self.execution.get_paper_wallet_summary()
        open_pos = self.execution.get_open_positions()

        approved_list = []
        vetoed_list = []

        from superbot.settings import RISK_CONFIG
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
                    wallet = self.execution.get_paper_wallet_summary()
            else:
                vetoed_list.append({"coin": prop["coin_symbol"], "side": prop["signal"], "reason": reason})

        evo_findings = self.evolution.evaluate_strategy_health(min_sample=10)
        regime = self.scanner.last_btc_regime.get("regime", "NEUTRAL")
        regime_switch = self.evolution.auto_select_best_strategies_for_regime(regime, target_pocket_inr=1_000_000.0)
        self._update_health("SUPERBOT_CORE", "ONLINE", {
            "mode": self.execution.mode,
            "btc_regime": self.scanner.last_btc_regime,
            "proposals": len(proposals),
            "approved": len(approved_list),
            "vetoed": len(vetoed_list),
            "active_coins": regime_switch["active_coins"],
            "switched": regime_switch["switched_count"],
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
            "regime_switch": regime_switch,
            "wallet": wallet,
        }
        return self.last_cycle_summary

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
