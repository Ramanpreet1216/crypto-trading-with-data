"""Engine 4 – Strategy Performance Monitor, Degradation Detection & Self-Improvement (Phase 10)."""
import json
from datetime import datetime, timezone
from typing import Dict, Any, List

from superbot.db import get_raw_connection
from superbot.optimizer import run_progressive_discovery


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
                    if coin in ("BNBUSDT", "XRPUSDT", "LINKUSDT"):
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
                          AND s.timeframe='4h' AND oe.win_rate_pct>=52.0 AND oe.profit_factor>=1.35 AND oe.total_trades>=12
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
