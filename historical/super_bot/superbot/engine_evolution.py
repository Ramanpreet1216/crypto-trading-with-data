"""Engine 4 – Strategy Performance Monitor, Mistake-Learning AI & 24/7 Self-Evolution (<=₹25k CoinDCX-Real)."""
import json
import time
from datetime import datetime, timezone
from typing import Dict, Any, List
import psutil

from superbot.db import get_raw_connection
from superbot.settings import RISK_CONFIG, get_coindcx_safe_leverage
from superbot.optimizer import run_progressive_discovery, run_strategy12_evolution


class StrategyEvolutionEngine:
    """
    Evaluates rolling paper-trading performance against validated historical baselines.
    - Never modifies a strategy after a single loss (requires >= 10 trades sample).
    - Keeps complete `strategy_versions` history & supports rollback.
    """

    def auto_select_best_strategies_for_regime(self, btc_regime: str, target_pocket_inr: float = 1_000_000.0) -> Dict[str, Any]:
        """
        Regime-aware Profit-Maximizing Strategy Switcher:
        For each of the 20 eligible coins, selects the highest OOS True-Net-Profit strategy
        matching the current BTC regime (BULLISH/BEARISH/HIGH_VOLATILITY/SIDEWAYS/NEUTRAL),
        promotes it to `PAPER_ACTIVE`, and logs any strategy switch in `strategy_versions`.
        """
        conn = get_raw_connection()
        switched = []
        active_count = 0
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        regime = (btc_regime or "NEUTRAL").upper()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT symbol FROM coins WHERE is_eligible=1")
                eligible = [r[0] for r in cur.fetchall()]
                for coin in eligible:
                    if coin in ("BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"):
                        continue
                    cur.execute(
                        """
                        SELECT s.strategy_id, s.family, s.timeframe, s.status, s.version,
                               sp.params_json, oe.net_profit_inr, oe.profit_factor, oe.composite_score
                        FROM strategies s
                        JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id
                        JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id
                        WHERE s.coin_symbol=%s AND oe.split_type='OUT_OF_SAMPLE'
                          AND oe.walk_forward_pass=1 AND s.status IN ('VALIDATED','PAPER_ACTIVE')
                          AND s.timeframe='4h' AND oe.win_rate_pct>=52.0 AND oe.profit_factor>=1.50 AND oe.total_trades>=12
                        ORDER BY oe.win_rate_pct DESC, oe.profit_factor DESC
                        LIMIT 15
                        """,
                        (coin,),
                    )
                    cands = cur.fetchall()
                    if not cands:
                        continue

                    def _regime_score(row) -> float:
                        fam, tf, oos_net, pf, score = row[1], row[2], float(row[6]), float(row[7]), float(row[8])
                        p = json.loads(row[5]) if row[5] else {}
                        sm = p.get("side_mode", "BOTH")
                        bonus = 1.0
                        if regime == "BULLISH" and sm in ("LONG_ONLY", "BOTH") and fam in ("EMA_RSI_PULLBACK", "DONCHIAN_BREAKOUT"):
                            bonus = 1.25
                        elif regime == "BEARISH" and sm in ("SHORT_ONLY", "BOTH"):
                            bonus = 1.25
                        elif regime == "SIDEWAYS" and fam == "MEAN_REVERSION_RSI":
                            bonus = 1.30
                        elif regime == "HIGH_VOLATILITY" and p.get("shield3_filter", False):
                            bonus = 1.25
                        return (oos_net * bonus) + (pf * 500.0) + score

                    best = max(cands, key=_regime_score)
                    best_sid, best_fam, best_tf, best_status, best_ver, best_pjson, best_net, _, best_score = best
                    active_count += 1
                    if best_status != "PAPER_ACTIVE":
                        cur.execute(
                            "UPDATE strategies SET status='VALIDATED' WHERE coin_symbol=%s AND status='PAPER_ACTIVE'",
                            (coin,),
                        )
                        cur.execute("UPDATE strategies SET status='PAPER_ACTIVE' WHERE strategy_id=%s", (best_sid,))
                        switched.append({
                            "coin": coin, "strategy_id": best_sid, "timeframe": best_tf,
                            "family": best_fam, "regime": regime, "oos_net_inr": round(float(best_net), 2),
                        })
                if switched:
                    cur.execute(
                        """
                        INSERT INTO risk_events (mode, severity, engine_source, coin_symbol, event_type, message, details_json, created_at)
                        VALUES ('PAPER', 'INFO', 'EVOLUTION', 'PORTFOLIO', 'REGIME_STRATEGY_SWITCH', %s, %s, %s)
                        """,
                        (
                            f"Regime {regime}: switched {len(switched)} coin strategies toward >₹{target_pocket_inr:,.0f} True Net Pocket goal.",
                            json.dumps({"regime": regime, "switched": switched[:10]}),
                            now_str,
                        ),
                    )
            conn.commit()
        finally:
            conn.close()
        for sw in switched:
            self.record_strategy_version(
                sw["strategy_id"], {"regime": sw["regime"], "timeframe": sw["timeframe"], "oos_net": sw["oos_net_inr"]},
                f"Auto-promoted for {sw['regime']} regime (OOS Net ₹{sw['oos_net_inr']})", sw["oos_net_inr"],
            )
        return {"regime": regime, "active_coins": active_count, "switched_count": len(switched), "switched": switched}

    def evaluate_strategy_health(self, min_sample: int = 10) -> List[Dict[str, Any]]:
        conn = get_raw_connection()
        findings = []
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT s.strategy_id, s.coin_symbol, s.timeframe, s.status,
                           COUNT(pt.trade_id) AS n_trades,
                           COALESCE(AVG(pt.net_pnl_inr), 0) AS rolling_exp,
                           COALESCE(SUM(pt.net_pnl_inr), 0) AS rolling_net,
                           COALESCE(SUM(CASE WHEN pt.net_pnl_inr > 0 THEN 1 ELSE 0 END), 0) AS wins
                    FROM strategies s
                    JOIN paper_trades pt ON s.strategy_id = pt.strategy_id
                    WHERE s.status IN ('VALIDATED', 'PAPER_ACTIVE')
                    GROUP BY s.strategy_id, s.coin_symbol, s.timeframe, s.status
                    HAVING COUNT(pt.trade_id) >= %s
                    """,
                    (min_sample,),
                )
                for row in cur.fetchall():
                    sid, coin, tf, status, n_trades, r_exp, r_net, wins = row
                    wr = (wins / max(1, n_trades)) * 100.0
                    degraded = float(r_exp) < 0.0 and float(r_net) < -1000.0
                    action = "NONE"
                    if degraded:
                        cur.execute("UPDATE strategies SET status='SUSPENDED' WHERE strategy_id=%s", (sid,))
                        cur.execute(
                            """
                            INSERT INTO risk_events (mode, severity, engine_source, coin_symbol, event_type, message, details_json, created_at)
                            VALUES ('PAPER', 'WARNING', 'EVOLUTION', %s, 'STRATEGY_SUSPENDED', %s, %s, %s)
                            """,
                            (
                                coin,
                                f"Suspended {sid} after {n_trades} paper trades (Rolling Net: ₹{r_net:.2f}, Exp: ₹{r_exp:.2f}).",
                                json.dumps({"strategy_id": sid, "trades": n_trades, "net": float(r_net)}),
                                now_str,
                            ),
                        )
                        action = "SUSPENDED_AND_QUEUED_REOPTIMIZATION"
                    findings.append({
                        "strategy_id": sid, "coin_symbol": coin, "timeframe": tf,
                        "trades": int(n_trades), "win_rate_pct": round(wr, 2),
                        "rolling_expectancy_inr": round(float(r_exp), 2),
                        "rolling_net_inr": round(float(r_net), 2),
                        "degraded": degraded, "action": action,
                    })
            conn.commit()
        finally:
            conn.close()

        for f in findings:
            if f["degraded"]:
                run_progressive_discovery([f["coin_symbol"]], [f["timeframe"]], total_budget=60, bayesian_refine_per_pair=10)
        return findings

    def record_strategy_version(self, strategy_id: str, params: dict, reason: str, oos_score: float, parent_ver: int = 1) -> int:
        conn = get_raw_connection()
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COALESCE(MAX(version_num), 0) FROM strategy_versions WHERE strategy_id=%s", (strategy_id,))
                next_v = int(cur.fetchone()[0]) + 1
                cur.execute("UPDATE strategy_versions SET is_active=0 WHERE strategy_id=%s", (strategy_id,))
                cur.execute(
                    """
                    INSERT INTO strategy_versions (strategy_id, version_num, params_json, change_reason, parent_version, out_of_sample_score, is_active, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, 1, %s)
                    """,
                    (strategy_id, next_v, json.dumps(params, sort_keys=True), reason, parent_ver, oos_score, now_str),
                )
                cur.execute("UPDATE strategies SET version=%s WHERE strategy_id=%s", (next_v, strategy_id))
            conn.commit()
            return next_v
        finally:
            conn.close()

    def rollback_strategy_version(self, strategy_id: str, target_version: int) -> bool:
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT params_json FROM strategy_versions WHERE strategy_id=%s AND version_num=%s",
                    (strategy_id, target_version),
                )
                row = cur.fetchone()
                if not row:
                    return False
                cur.execute("UPDATE strategy_versions SET is_active=0 WHERE strategy_id=%s", (strategy_id,))
                cur.execute(
                    "UPDATE strategy_versions SET is_active=1 WHERE strategy_id=%s AND version_num=%s",
                    (strategy_id, target_version),
                )
                cur.execute(
                    "UPDATE strategy_parameters SET params_json=%s WHERE strategy_id=%s",
                    (row[0], strategy_id),
                )
                cur.execute("UPDATE strategies SET version=%s, status='VALIDATED' WHERE strategy_id=%s", (target_version, strategy_id))
            conn.commit()
            return True
        finally:
            conn.close()

    def learn_from_mistakes(self) -> Dict[str, Any]:
        """
        Continuous Mistake Forensic Learner:
        1) Analyzes closed `paper_trades` for consecutive losses / negative net expectancy on (coin, side).
        2) Audits recent `SL_HIT` / negative-115BBH leaks in Strategy 12 (`RUN_9BFB521E3359`) so Engine 2
           suppresses high-risk setups and queues targeted <=₹25,000 CoinDCX-Real re-optimization.
        """
        conn = get_raw_connection()
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        now_ms = int(time.time() * 1000)
        mistake_guards: List[Dict[str, Any]] = []
        blocked_pairs: List[str] = []
        coins_to_evolve: List[str] = []
        paper_total = 0

        try:
            with conn.cursor() as cur:
                # 1. Inspect recent live/paper trades for consecutive loss streaks
                cur.execute(
                    """
                    SELECT coin_symbol, side, strategy_id, exit_reason, net_pnl_inr, UNIX_TIMESTAMP(exit_dt) * 1000
                    FROM paper_trades
                    ORDER BY exit_dt DESC
                    LIMIT 200
                    """
                )
                paper_rows = cur.fetchall()
                paper_total = len(paper_rows)
                by_pair: Dict[tuple, List[tuple]] = {}
                for coin, side, sid, reason, net_inr, exit_ts in paper_rows:
                    by_pair.setdefault((coin, side), []).append((sid, reason, float(net_inr or 0.0), int(exit_ts or 0)))

                for (coin, side), tlist in by_pair.items():
                    streak = 0
                    for _, _, net_v, _ in tlist:
                        if net_v <= 0:
                            streak += 1
                        else:
                            break
                    last5_net = sum(x[2] for x in tlist[:5])
                    last_exit_ms = tlist[0][3] if tlist else 0
                    # Trigger temporary 12h cooldown guard if >=2 consecutive losses or severe last-5 bleed
                    hours_since = (now_ms - last_exit_ms) / 3_600_000.0 if last_exit_ms > 0 else 999.0
                    if (streak >= 2 or (len(tlist) >= 4 and last5_net < -15000.0)) and hours_since < 12.0:
                        pair_key = f"{coin}:{side}"
                        blocked_pairs.append(pair_key)
                        coins_to_evolve.append(coin)
                        mistake_guards.append({
                            "source": "PAPER_LIVE",
                            "pair": pair_key,
                            "coin_symbol": coin,
                            "side": side,
                            "loss_streak": streak,
                            "last5_net_inr": round(last5_net, 2),
                            "cooldown_remaining_hrs": round(max(0.0, 12.0 - hours_since), 1),
                            "rule": f"Auto-paused {coin} {side} for 12h after {streak} consecutive losses (last 5 net ₹{last5_net:,.0f}); queued <=₹25k re-evolution.",
                        })

                # 2. Historical SL forensic awareness from Strategy 12 (RUN_9BFB521E3359)
                cur.execute(
                    """
                    SELECT coin_symbol,
                           COUNT(*) AS sl_cnt,
                           ROUND(SUM(net_pnl_inr - tax_estimate_inr), 2) AS sl_pocket
                    FROM backtest_trades
                    WHERE run_id='RUN_9BFB521E3359' AND exit_reason IN ('SL', 'SL_HIT')
                    GROUP BY coin_symbol
                    ORDER BY sl_pocket ASC
                    LIMIT 4
                    """
                )
                for coin, sl_cnt, sl_pkt in cur.fetchall():
                    lev_cap = get_coindcx_safe_leverage(coin, min(12.0, RISK_CONFIG.max_leverage_cap))
                    mistake_guards.append({
                        "source": "STRAT12_FORENSIC",
                        "pair": f"{coin}:SL_WATCH",
                        "coin_symbol": coin,
                        "sl_count": int(sl_cnt),
                        "sl_pocket_inr": float(sl_pkt or 0.0),
                        "rule": f"Keep PF>=1.50 & CoinDCX {lev_cap:.0f}x cap on {coin} ({int(sl_cnt)} historical SL hits = ₹{float(sl_pkt or 0):,.0f}); never exceed ₹25,000 margin.",
                    })

                state = {
                    "active_24x7": True,
                    "hard_constraints": {
                        "max_margin_inr": min(25000.0, float(RISK_CONFIG.max_margin_cap_inr)),
                        "max_leverage": min(12.0, float(RISK_CONFIG.max_leverage_cap)),
                        "coindcx_per_coin_clamped": True,
                        "min_oos_pf": 1.50,
                        "min_oos_wr_pct": 52.0,
                        "tax_model": "VDA_115BBH",
                    },
                    "paper_trades_audited": paper_total,
                    "blocked_pairs": blocked_pairs,
                    "mistake_guards": mistake_guards,
                    "coins_queued": sorted(set(coins_to_evolve)),
                    "updated_at": now_str,
                }
                cur.execute(
                    """
                    INSERT INTO bot_health (component, status, cpu_pct, ram_mb, queue_depth, last_heartbeat, details_json)
                    VALUES ('SELF_LEARNING_AI', 'ONLINE', %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        status='ONLINE', cpu_pct=VALUES(cpu_pct), ram_mb=VALUES(ram_mb),
                        queue_depth=VALUES(queue_depth), last_heartbeat=VALUES(last_heartbeat),
                        details_json=VALUES(details_json)
                    """,
                    (
                        round(psutil.cpu_percent(interval=None), 1),
                        round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
                        len(coins_to_evolve),
                        now_str,
                        json.dumps(state),
                    ),
                )
            conn.commit()
            return state
        finally:
            conn.close()

    def run_autonomous_learning_cycle(self, coins_per_cycle: int = 2, n_trials_per_coin: int = 16) -> Dict[str, Any]:
        """
        24/7 Self-Evolving Cycle:
        1) Runs `learn_from_mistakes()`
        2) Checks CPU/RAM headroom via psutil
        3) Evolves new <=₹25,000 CoinDCX-Real strategies via Optuna + 70/30 Walk-Forward
        4) Refreshes active `PAPER_ACTIVE` regime winners & logs progress in `bot_health`.
        """
        learn_state = self.learn_from_mistakes()
        cpu = psutil.cpu_percent(interval=0.1)
        ram = psutil.virtual_memory().percent
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        if cpu > 82.0 or ram > 85.0:
            return {"status": "THROTTLED", "cpu_pct": cpu, "ram_pct": ram, "learn_state": learn_state}

        conn = get_raw_connection()
        all_clean_coins = ["TAOUSDT", "AAVEUSDT", "SOLUSDT", "DOGEUSDT", "ETHUSDT", "FETUSDT", "ADAUSDT", "LTCUSDT", "BTCUSDT", "UNIUSDT"]
        prev_cursor = 0
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT details_json FROM bot_health WHERE component='SELF_LEARNING_EVO'")
                row = cur.fetchone()
                if row and row[0]:
                    prev = json.loads(row[0])
                    prev_cursor = int(prev.get("coin_cursor", 0))
        finally:
            conn.close()

        queued = [c for c in learn_state.get("coins_queued", []) if c in all_clean_coins]
        selected: List[str] = list(queued[:coins_per_cycle])
        idx = prev_cursor
        while len(selected) < coins_per_cycle and all_clean_coins:
            c = all_clean_coins[idx % len(all_clean_coins)]
            if c not in selected:
                selected.append(c)
            idx += 1
        next_cursor = idx % len(all_clean_coins)

        evo_res = run_strategy12_evolution(selected, timeframe="4h", n_trials_per_coin=n_trials_per_coin)
        regime_res = self.auto_select_best_strategies_for_regime("NEUTRAL", target_pocket_inr=1_000_000.0)

        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM optimization_experiments")
                total_exps = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM strategies WHERE status IN ('VALIDATED', 'PAPER_ACTIVE')")
                total_val = int(cur.fetchone()[0])
                evo_meta = {
                    "coin_cursor": next_cursor,
                    "last_evolved_coins": selected,
                    "batch_id": evo_res.get("batch_id"),
                    "evaluated_this_cycle": evo_res.get("evaluated", 0),
                    "promoted_this_cycle": evo_res.get("promoted_count", 0),
                    "promoted": evo_res.get("promoted", []),
                    "total_experiments": total_exps,
                    "total_validated": total_val,
                    "last_run_at": now_str,
                }
                cur.execute(
                    """
                    INSERT INTO bot_health (component, status, cpu_pct, ram_mb, queue_depth, last_heartbeat, details_json)
                    VALUES ('SELF_LEARNING_EVO', 'ONLINE', %s, %s, 0, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        status='ONLINE', cpu_pct=VALUES(cpu_pct), ram_mb=VALUES(ram_mb),
                        last_heartbeat=VALUES(last_heartbeat), details_json=VALUES(details_json)
                    """,
                    (
                        round(psutil.cpu_percent(interval=None), 1),
                        round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
                        now_str,
                        json.dumps(evo_meta),
                    ),
                )
            conn.commit()
            return {"status": "EVOLVED", "learn_state": learn_state, "evolution": evo_meta, "regime_switch": regime_res}
        finally:
            conn.close()

    def get_tried_strategies_report(self, limit: int = 80) -> Dict[str, Any]:
        """Return live count & per-strategy details of every strategy the 24/7 AI bot has tried."""
        conn = get_raw_connection()
        now_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM optimization_experiments")
                total_all = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM strategies WHERE strategy_id LIKE %s", ("S12\\_%",))
                s12_tried = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM strategies WHERE strategy_id LIKE %s AND status IN ('VALIDATED', 'PAPER_ACTIVE')", ("S12\\_%",))
                s12_passed = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM strategies WHERE status IN ('VALIDATED', 'PAPER_ACTIVE')")
                validated_total = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM optimization_experiments WHERE DATE(created_at)=%s", (now_date,))
                today_tried = int(cur.fetchone()[0])

                cur.execute(
                    """
                    SELECT s.strategy_id, s.coin_symbol, s.timeframe, s.family, s.status, s.created_at, sp.params_json,
                           MAX(CASE WHEN oe.split_type='IN_SAMPLE' THEN oe.total_trades END) AS is_trades,
                           MAX(CASE WHEN oe.split_type='IN_SAMPLE' THEN oe.win_rate_pct END) AS is_wr,
                           MAX(CASE WHEN oe.split_type='IN_SAMPLE' THEN oe.profit_factor END) AS is_pf,
                           MAX(CASE WHEN oe.split_type='IN_SAMPLE' THEN oe.net_profit_inr END) AS is_net,
                           MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.total_trades END) AS oos_trades,
                           MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.win_rate_pct END) AS oos_wr,
                           MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.profit_factor END) AS oos_pf,
                           MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.max_drawdown_pct END) AS oos_dd,
                           MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.net_profit_inr END) AS oos_net,
                           MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.walk_forward_pass END) AS wf_pass
                    FROM strategies s
                    JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id
                    LEFT JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id
                    WHERE s.strategy_id LIKE %s OR oe.batch_id LIKE %s
                    GROUP BY s.strategy_id, s.coin_symbol, s.timeframe, s.family, s.status, s.created_at, sp.params_json
                    ORDER BY s.created_at DESC
                    LIMIT %s
                    """,
                    ("S12\\_%", "S12\\_EVO\\_%", limit),
                )
                rows = cur.fetchall()
                if not rows:
                    cur.execute(
                        """
                        SELECT s.strategy_id, s.coin_symbol, s.timeframe, s.family, s.status, s.created_at, sp.params_json,
                               MAX(CASE WHEN oe.split_type='IN_SAMPLE' THEN oe.total_trades END) AS is_trades,
                               MAX(CASE WHEN oe.split_type='IN_SAMPLE' THEN oe.win_rate_pct END) AS is_wr,
                               MAX(CASE WHEN oe.split_type='IN_SAMPLE' THEN oe.profit_factor END) AS is_pf,
                               MAX(CASE WHEN oe.split_type='IN_SAMPLE' THEN oe.net_profit_inr END) AS is_net,
                               MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.total_trades END) AS oos_trades,
                               MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.win_rate_pct END) AS oos_wr,
                               MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.profit_factor END) AS oos_pf,
                               MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.max_drawdown_pct END) AS oos_dd,
                               MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.net_profit_inr END) AS oos_net,
                               MAX(CASE WHEN oe.split_type='OUT_OF_SAMPLE' THEN oe.walk_forward_pass END) AS wf_pass
                        FROM strategies s
                        JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id
                        LEFT JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id
                        GROUP BY s.strategy_id, s.coin_symbol, s.timeframe, s.family, s.status, s.created_at, sp.params_json
                        ORDER BY s.created_at DESC
                        LIMIT %s
                        """,
                        (limit,),
                    )
                    rows = cur.fetchall()

            strategies = []
            for r in rows:
                sid, coin, tf, fam, status, created_at, pjson, is_t, is_wr, is_pf, is_net, oos_t, oos_wr, oos_pf, oos_dd, oos_net, wf = r
                p = json.loads(pjson) if pjson else {}
                lev = float(p.get("leverage") or get_coindcx_safe_leverage(coin, 12.0))
                is_t_i = int(is_t or 0)
                oos_t_i = int(oos_t or 0)
                oos_pf_f = float(oos_pf or 0.0)
                oos_wr_f = float(oos_wr or 0.0)
                oos_net_f = float(oos_net or 0.0)
                if status in ("VALIDATED", "PAPER_ACTIVE"):
                    verdict = "PROMOTED (PF>=1.50)"
                elif oos_t_i == 0:
                    verdict = f"Rejected in IS (Trades={is_t_i}, PF={float(is_pf or 0):.2f})"
                elif oos_pf_f < 1.50:
                    verdict = f"OOS PF {oos_pf_f:.2f} < 1.50"
                elif oos_wr_f < 52.0:
                    verdict = f"OOS WR {oos_wr_f:.1f}% < 52%"
                elif oos_net_f <= 0:
                    verdict = f"Post-115BBH Net <= 0"
                else:
                    verdict = "Failed DD/Trades check"
                strategies.append({
                    "strategy_id": sid,
                    "coin_symbol": coin,
                    "timeframe": tf,
                    "family": fam,
                    "status": status,
                    "created_at": created_at.strftime("%Y-%m-%d %H:%M:%S") if created_at else "-",
                    "leverage": round(lev, 1),
                    "max_margin_inr": 25000.0,
                    "rules_summary": f"{p.get('side_mode','BOTH')} | RSI L:{p.get('rsi_long_min','?')}-{p.get('rsi_long_max','?')} | ADX>={p.get('min_adx','?')} | SL:{p.get('atr_sl_mult','?')}x ATR | RR:{p.get('rr_ratio','?')}",
                    "is_trades": is_t_i,
                    "is_wr": round(float(is_wr or 0.0), 1),
                    "is_pf": round(float(is_pf or 0.0), 2),
                    "is_net": round(float(is_net or 0.0), 2),
                    "oos_trades": oos_t_i,
                    "oos_wr": round(oos_wr_f, 1),
                    "oos_pf": round(oos_pf_f, 2),
                    "oos_dd": round(float(oos_dd or 0.0), 1),
                    "oos_net": round(oos_net_f, 2),
                    "passed_wf": bool(wf),
                    "verdict_reason": verdict,
                    "inspect_url": f"/strategy/{sid}",
                })
            return {
                "summary": {
                    "total_all_experiments": total_all,
                    "s12_tried_total": s12_tried,
                    "s12_passed_total": s12_passed,
                    "s12_rejected_total": max(0, s12_tried - s12_passed),
                    "validated_total": validated_total,
                    "today_tried_total": today_tried,
                },
                "strategies": strategies,
            }
        finally:
            conn.close()

    def run_portfolio_mistake_evolution(self, n_candidates: int = 3) -> Dict[str, Any]:
        """
        24/7 Portfolio-Level Mistake-Fixer & Auto-Champion Engine (Strict <=₹25,000 Margin & CoinDCX <=12x):
        1) Audits the current <=₹25k Portfolio Champion's losing trades in `backtest_trades` (ADX, Family, Vol, Coin/Side).
        2) Tests portfolio-level fixes strictly capped at <=₹25k margin & CoinDCX <=12x leverage.
        3) Only promotes & persists a new Tab-4 Champion Run if it strictly beats current Champion on Net Pocket,
           with IS > ₹2L, OOS > ₹1.5L, PF >= 2.50, WR >= 62%, and >= 8/9 green years.
        """
        from superbot.portfolio_backtest import run_super_30k_115bbh_portfolio
        from superbot.settings import RISK_CONFIG

        if not RISK_CONFIG.auto_optimize_champion_dna:
            return {
                "status": "FROZEN",
                "reason": "AUTO_OPTIMIZE_CHAMPION_DNA=False — 24/7 live champion_dna mutation paused to prevent in-sample curve-fitting.",
                "promoted_run_id": None,
            }

        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        conn = get_raw_connection()
        champ = None
        mistakes_diagnosed = []
        prev_cursor = 0
        trials_total = 0
        recent_trials = []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT run_id, strategy_id, run_label, total_trades, win_rate_pct, profit_factor, max_drawdown_pct, final_net_profit_inr
                    FROM backtest_runs
                    WHERE initial_capital_inr = 30000.0
                      AND tax_model = 'VDA_115BBH'
                      AND (strategy_id LIKE 'PORTFOLIO_STRAT12%' OR strategy_id LIKE 'PORTFOLIO_STRAT13%' OR strategy_id LIKE 'PORTFOLIO_AUTO_CHAMPION%')
                    ORDER BY final_net_profit_inr DESC
                    LIMIT 1
                    """
                )
                champ_row = cur.fetchone()
                if champ_row:
                    champ = {
                        "run_id": champ_row[0], "strategy_id": champ_row[1], "run_label": champ_row[2],
                        "trades": int(champ_row[3]), "wr": float(champ_row[4]), "pf": float(champ_row[5]),
                        "dd": float(champ_row[6]), "net_inr": float(champ_row[7]),
                    }
                    # Diagnose exact losing buckets from Champion's trades
                    cur.execute(
                        """
                        SELECT coin_symbol, side, indicators_json,
                               ROUND(SUM(net_pnl_inr - tax_estimate_inr), 2) AS pkt,
                               COUNT(*) AS cnt
                        FROM backtest_trades
                        WHERE run_id = %s AND (net_pnl_inr - tax_estimate_inr) < 0
                        GROUP BY coin_symbol, side, indicators_json
                        """,
                        (champ["run_id"],),
                    )
                    by_cs = {}
                    adx_hi_pkt = 0.0
                    adx_hi_n = 0
                    for coin, side, ind_j, pkt, cnt in cur.fetchall():
                        cs = f"{coin} {side}"
                        by_cs[cs] = by_cs.get(cs, 0.0) + float(pkt or 0.0)
                        try:
                            ind = json.loads(ind_j or "{}")
                            if float(ind.get("adx", 0.0)) > 32.0:
                                adx_hi_pkt += float(pkt or 0.0)
                                adx_hi_n += int(cnt or 0)
                        except Exception:
                            pass
                    if adx_hi_n > 0:
                        mistakes_diagnosed.append(f"Exhaustion Entries ADX>32 ({adx_hi_n} losses = ₹{adx_hi_pkt:,.0f})")
                    for cs, lpkt in sorted(by_cs.items(), key=lambda x: x[1])[:3]:
                        mistakes_diagnosed.append(f"Loss cluster in {cs} (₹{lpkt:,.0f} net after 115BBH)")

                cur.execute("SELECT details_json FROM bot_health WHERE component='SELF_LEARNING_PORTFOLIO'")
                p_row = cur.fetchone()
                tested_hashes = []
                champion_dna = {
                    "adx_max": 32.0, "min_vol": 0.0, "rr_boost": 1.40,
                    "min_pf": 1.50, "sl_cap": 0.06, "full_tp": False,
                    "sort_cand": False, "rsi_s": 35.0, "rsi_l": 62.0, "sol_sl_min": 0.045,
                }
                if p_row and p_row[0]:
                    prev_meta = json.loads(p_row[0])
                    prev_cursor = int(prev_meta.get("cursor", 0))
                    trials_total = int(prev_meta.get("trials_run_total", 0))
                    recent_trials = list(prev_meta.get("recent_trials", []))[:15]
                    tested_hashes = list(prev_meta.get("tested_hashes", []))[-500:]
                    if prev_meta.get("champion_dna"):
                        champion_dna = dict(prev_meta["champion_dna"])
        finally:
            conn.close()

        import hashlib
        import random

        champ_net = float(champ["net_inr"]) if champ else 429638.42
        seen_set = set(tested_hashes)

        def _dna_hash(d: Dict[str, Any]) -> str:
            canon = json.dumps({k: v for k, v in d.items() if k != "name"}, sort_keys=True)
            return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]

        def _dna_name(d: Dict[str, Any]) -> str:
            parts = [f"ADX<={d['adx_max']}", f"RR{d['rr_boost']}"]
            if d["min_pf"] != 1.50: parts.append(f"PF>={d['min_pf']}")
            if d["min_vol"] > 0: parts.append(f"Vol>={d['min_vol']}")
            if d["sl_cap"] != 0.06: parts.append(f"SL{d['sl_cap']*100:.1f}%")
            if d["full_tp"]: parts.append("FullTP")
            if d["sort_cand"]: parts.append("SortCand")
            if d["rsi_s"] != 35.0 or d["rsi_l"] != 62.0: parts.append(f"RSI{int(d['rsi_s'])}-{int(d['rsi_l'])}")
            if float(d.get("sol_sl_min", 0.0)) > 0: parts.append(f"SOL-SL{float(d['sol_sl_min'])*100:.1f}%")
            if d.get("keep_orig_tp_be"): parts.append("OrigTP/BE")
            if float(d.get("stage3_tp_trig", 0.0)) > 0 and float(d.get("stage3_tp_lock", 0.0)) > 0:
                parts.append(f"Lock{int(round(float(d['stage3_tp_trig'])*100))}→{int(round(float(d['stage3_tp_lock'])*100))}%TP")
            if d.get("excluded_strategy_ids"): parts.append("SafeBE")
            return " + ".join(parts)

        # Tight 1-2 gene local hill-climbing around the LATEST Champion's DNA (avoid destructive multi-gene chaos)
        base = dict(champion_dna)
        gene_choices = {
            "adx_max": sorted({round(min(34.0, max(29.0, float(base["adx_max"]) + d)), 2) for d in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)}),
            "rr_boost": sorted({round(min(1.80, max(1.10, float(base["rr_boost"]) + d)), 2) for d in (-0.10, -0.05, -0.03, 0.03, 0.05, 0.10)}),
            "sl_cap": sorted({round(min(0.065, max(0.045, float(base["sl_cap"]) + d)), 4) for d in (-0.01, -0.005, -0.0025, 0.0025, 0.005)}),
            "min_pf": [1.40, 1.45, 1.48, 1.50, 1.52, 1.55, 1.60],
            "min_vol": [0.0, 1.02, 1.05, 1.08, 1.12, 1.18],
            "rsi_s": sorted({round(min(40.0, max(30.0, float(base["rsi_s"]) + d)), 1) for d in (-2.0, -1.0, 1.0, 2.0)}),
            "rsi_l": sorted({round(min(68.0, max(58.0, float(base["rsi_l"]) + d)), 1) for d in (-2.0, -1.0, 1.0, 2.0)}),
            "sort_cand": [not bool(base.get("sort_cand", False))],
            "full_tp": [not bool(base.get("full_tp", False))],
            "sol_sl_min": [0.0, 0.04, 0.045, 0.05],
            "keep_orig_tp_be": [False, True],
        }
        mutation_pool: List[Dict[str, Any]] = []
        for gname, vals in gene_choices.items():
            for v in vals:
                mutation_pool.append(dict(base, **{gname: v}))

        untested: List[Dict[str, Any]] = []
        for cand in mutation_pool:
            hsh = _dna_hash(cand)
            if hsh not in seen_set:
                seen_set.add(hsh)
                untested.append(cand)
        rng = random.Random(int(time.time() * 1000) & 0xFFFFFFFF)
        rng.shuffle(untested)

        # Fallback: strictly mutate ONLY 1 or 2 genes around `base` (keeping the other 7-8 Champion genes locked)
        all_gene_keys = list(gene_choices.keys())
        attempts = 0
        while len(untested) < max(1, n_candidates) and attempts < 120:
            attempts += 1
            cand = dict(base)
            for gname in rng.sample(all_gene_keys, k=rng.choice([1, 2])):
                cand[gname] = rng.choice(gene_choices[gname])
            hsh = _dna_hash(cand)
            if hsh not in seen_set:
                seen_set.add(hsh)
                untested.append(cand)

        promoted_run_id = None
        for h in untested[:max(1, n_candidates)]:
            h_name = _dna_name(h)
            hsh = _dna_hash(h)
            if hsh not in tested_hashes:
                tested_hashes.append(hsh)
            sim_r = run_super_30k_115bbh_portfolio(
                "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
                max_slots=4, max_entries_per_bar=2, min_cand_wr=52.0, min_cand_pf=h["min_pf"],
                exclude_coins=("BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"),
                rsi_short_floor=h["rsi_s"], rsi_long_ceil=h["rsi_l"], sort_by_score=True,
                profit_scale_cap_inr=25000.0, sl_cap_pct=h["sl_cap"], rr_boost=h["rr_boost"],
                full_tp_on_tight_sl=h["full_tp"], sort_cand_by_score=h["sort_cand"], scale_divisor=1,
                clamp_coindcx_lev=True, notional_equiv=False,
                adx_max=h["adx_max"], min_vol_ratio_port=h["min_vol"],
                coin_min_sl_pct=({"SOLUSDT": float(h.get("sol_sl_min", 0.0))} if float(h.get("sol_sl_min", 0.0)) > 0 else None),
                keep_orig_tp_be_on_floor=bool(h.get("keep_orig_tp_be", False)),
                exclude_strategy_ids=tuple(h.get("excluded_strategy_ids") or ()),
                stage3_tp_trig=float(h.get("stage3_tp_trig", 0.0)),
                stage3_tp_lock=float(h.get("stage3_tp_lock", 0.0)),
                persist_run=False,
            )
            m = sim_r.get("metrics", {})
            net_v = float(m.get("final_net_profit_inr", 0.0))
            pf_v = float(m.get("profit_factor", 0.0))
            wr_v = float(m.get("win_rate_pct", 0.0))
            gy_v = int(sim_r.get("green_years", 0))
            is_v = float(sim_r.get("is_pocket_inr", 0.0))
            oos_v = float(sim_r.get("oos_pocket_inr", 0.0))
            min_w = float(sim_r.get("min_eff_wallet", 0.0))

            beats = (
                net_v > champ_net + 500.0
                and is_v > 200000.0 and oos_v > 150000.0
                and pf_v >= 2.50 and wr_v >= 62.0 and gy_v >= 8 and min_w >= 30000.0
            )
            verdict = "PROMOTED_NEW_CHAMPION" if beats else f"Kept Champion (Net ₹{net_v:,.0f} vs ₹{champ_net:,.0f}, PF {pf_v:.2f})"
            if beats:
                saved = run_super_30k_115bbh_portfolio(
                    "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
                    max_slots=4, max_entries_per_bar=2, min_cand_wr=52.0, min_cand_pf=h["min_pf"],
                    exclude_coins=("BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"),
                    rsi_short_floor=h["rsi_s"], rsi_long_ceil=h["rsi_l"], sort_by_score=True,
                    profit_scale_cap_inr=25000.0, sl_cap_pct=h["sl_cap"], rr_boost=h["rr_boost"],
                    full_tp_on_tight_sl=h["full_tp"], sort_cand_by_score=h["sort_cand"], scale_divisor=1,
                    clamp_coindcx_lev=True, notional_equiv=False,
                    adx_max=h["adx_max"], min_vol_ratio_port=h["min_vol"],
                    coin_min_sl_pct=({"SOLUSDT": float(h.get("sol_sl_min", 0.0))} if float(h.get("sol_sl_min", 0.0)) > 0 else None),
                    keep_orig_tp_be_on_floor=bool(h.get("keep_orig_tp_be", False)),
                    exclude_strategy_ids=tuple(h.get("excluded_strategy_ids") or ()),
                    stage3_tp_trig=float(h.get("stage3_tp_trig", 0.0)),
                    stage3_tp_lock=float(h.get("stage3_tp_lock", 0.0)),
                    persist_run=True,
                    strategy_id_tag=f"PORTFOLIO_AUTO_CHAMPION_{int(time.time())}",
                    run_label_str=f"24/7 Auto-Champion: {h_name} (<=₹25K CoinDCX-Real | PF {pf_v:.2f}, +₹{net_v/1e5:.2f}L)",
                )
                promoted_run_id = saved.get("run_id")
                champ_net = net_v
                champion_dna = dict(h)
                champ = {
                    "run_id": promoted_run_id, "strategy_id": "PORTFOLIO_AUTO_CHAMPION", "run_label": h_name,
                    "trades": int(m.get("total_trades", 0)), "wr": wr_v, "pf": pf_v,
                    "dd": float(m.get("max_drawdown_pct", 0.0)), "net_inr": net_v,
                }

            trials_total += 1
            recent_trials.insert(0, {
                "ts": now_str, "name": h_name, "trades": int(m.get("total_trades", 0)),
                "wr": round(wr_v, 1), "pf": round(pf_v, 2), "dd": round(float(m.get("max_drawdown_pct", 0.0)), 1),
                "net_inr": round(net_v, 2), "is_inr": round(is_v, 2), "oos_inr": round(oos_v, 2),
                "green_years": f"{gy_v}/{sim_r.get('total_years', 9)}", "verdict": verdict,
                "run_id": promoted_run_id if beats else None,
            })

        recent_trials = recent_trials[:15]
        tested_hashes = tested_hashes[-500:]
        next_cursor = prev_cursor + len(untested[:max(1, n_candidates)])
        p_state = {
            "champion": champ,
            "champion_dna": champion_dna,
            "mistakes_diagnosed": mistakes_diagnosed,
            "cursor": next_cursor,
            "trials_run_total": trials_total,
            "tested_hashes": tested_hashes,
            "recent_trials": recent_trials,
            "promoted_run_id": promoted_run_id,
            "last_run_at": now_str,
        }
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO bot_health (component, status, cpu_pct, ram_mb, queue_depth, last_heartbeat, details_json)
                    VALUES ('SELF_LEARNING_PORTFOLIO', 'ONLINE', %s, %s, %s, %s, %s)
                    ON DUPLICATE KEY UPDATE
                        status='ONLINE', cpu_pct=VALUES(cpu_pct), ram_mb=VALUES(ram_mb),
                        queue_depth=VALUES(queue_depth), last_heartbeat=VALUES(last_heartbeat),
                        details_json=VALUES(details_json)
                    """,
                    (
                        round(psutil.cpu_percent(interval=None), 1),
                        round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
                        trials_total, now_str, json.dumps(p_state),
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        return p_state
