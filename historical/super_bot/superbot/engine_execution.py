"""Engine 3 – Centralized Execution & Position Management (Paper-First, Zero-Martingale)."""
import json
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

from superbot.settings import RISK_CONFIG, ACCOUNTING_CONFIG
from superbot.db import get_raw_connection
from superbot.accounting import compute_trade_costs, get_indian_fiscal_year


class ExecutionManager:
    """
    Single unified execution & position manager.
    - Strictly enforces DRY_RUN=True (paper trading) until explicit live approval.
    - Never increases margin on losing trades (no martingale / averaging down).
    - Prevents duplicate positions & logs every state transition to MariaDB.
    """

    def __init__(self):
        self.mode = "PAPER" if (RISK_CONFIG.dry_run or not RISK_CONFIG.live_trading_explicit_approval) else "LIVE"

    def _log_exec(self, coin: str, action: str, status: str, msg: str, details: dict, order_id: str = None):
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO execution_logs (mode, coin_symbol, action, order_status, order_id, message, details_json, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        self.mode, coin, action, status, order_id, msg, json.dumps(details),
                        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    ),
                )
            conn.commit()
        finally:
            conn.close()

    def get_open_positions(self) -> List[Dict[str, Any]]:
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT position_id, mode, coin_symbol, trading_pair, strategy_id, strategy_version,
                           timeframe, side, margin_inr, leverage, qty, entry_price, current_price,
                           stop_loss, take_profit, trailing_stop, breakeven_locked, peak_price,
                           valley_price, unrealized_gross_inr, unrealized_net_inr, status, opened_at
                    FROM active_positions
                    WHERE mode=%s AND status='OPEN'
                    ORDER BY opened_at DESC
                    """,
                    (self.mode,),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, r)) for r in cur.fetchall()]
        finally:
            conn.close()

    def get_paper_wallet_summary(self) -> Dict[str, Any]:
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COALESCE(SUM(net_pnl_inr), 0), COALESCE(SUM(tds_withheld_inr), 0) FROM paper_trades")
                realized_net, tds_held = cur.fetchone()
                cur.execute("SELECT COALESCE(SUM(margin_inr), 0) FROM active_positions WHERE mode='PAPER' AND status='OPEN'")
                locked_margin = cur.fetchone()[0]
                today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                cur.execute("SELECT COALESCE(SUM(net_pnl_inr), 0) FROM paper_trades WHERE DATE(exit_dt)=%s", (today_str,))
                daily_net = cur.fetchone()[0]
            total_equity = RISK_CONFIG.paper_starting_capital_inr + float(realized_net)
            available_margin = max(0.0, total_equity - float(locked_margin))
            withdrawable = max(0.0, available_margin - float(tds_held))
            return {
                "starting_capital_inr": RISK_CONFIG.paper_starting_capital_inr,
                "total_wallet_inr": round(total_equity, 2),
                "locked_margin_inr": round(float(locked_margin), 2),
                "available_margin_inr": round(available_margin, 2),
                "tds_withheld_inr": round(float(tds_held), 2),
                "withdrawable_cash_inr": round(withdrawable, 2),
                "daily_realized_pnl_inr": round(float(daily_net), 2),
            }
        finally:
            conn.close()

    def open_position(self, proposal: Dict[str, Any], sizing: Dict[str, Any]) -> Optional[str]:
        if self.mode == "LIVE" and (RISK_CONFIG.dry_run or not RISK_CONFIG.live_trading_explicit_approval):
            raise RuntimeError("Live execution attempted without explicit DRY_RUN=False and user approval.")

        coin = proposal["coin_symbol"]
        open_pos = self.get_open_positions()
        if any(p["coin_symbol"] == coin for p in open_pos):
            self._log_exec(coin, "OPEN", "REJECTED_DUPLICATE", "Position already open", proposal)
            return None

        pos_id = f"POS_{uuid.uuid4().hex[:10].upper()}"
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        entry_px = float(proposal["price"])

        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO active_positions (
                        position_id, mode, coin_symbol, trading_pair, strategy_id, strategy_version,
                        timeframe, side, margin_inr, leverage, qty, entry_price, current_price,
                        stop_loss, take_profit, trailing_stop, breakeven_locked, peak_price,
                        valley_price, unrealized_gross_inr, unrealized_net_inr, status,
                        exchange_order_id, opened_at, updated_at
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,NULL,0,%s,%s,0,0,'OPEN',%s,%s,%s)
                    """,
                    (
                        pos_id, self.mode, coin, proposal["trading_pair"],
                        proposal["strategy_id"], int(proposal.get("strategy_version", 1)),
                        proposal["timeframe"], proposal["signal"],
                        sizing["margin_inr"], sizing["leverage"], sizing["qty"],
                        entry_px, entry_px, float(proposal["stop_loss"]), float(proposal["take_profit"]),
                        entry_px, entry_px, f"SIM_{pos_id}", now_str, now_str,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

        self._log_exec(coin, "OPEN", "FILLED_PAPER", f"Opened {proposal['signal']} {coin} @ {entry_px}", sizing, pos_id)
        return pos_id

    def _finalize_close_position(
        self,
        pos: Dict[str, Any],
        exit_px: float,
        exit_reason: str,
        now_dt: datetime,
        hold_hrs: float,
    ) -> Dict[str, Any]:
        """Persist closed paper trade, fees/taxes ledger row, delete active position, and log close event."""
        coin = pos["coin_symbol"]
        side = pos["side"]
        entry_px = float(pos["entry_price"])
        sl_px = float(pos["stop_loss"])
        tp_px = float(pos["take_profit"])
        peak = float(pos["peak_price"])
        valley = float(pos["valley_price"])
        opened_dt = pos["opened_at"] if isinstance(pos["opened_at"], datetime) else datetime.fromisoformat(str(pos["opened_at"]))
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

        final_costs = compute_trade_costs(
            side=side, entry_price=entry_px, exit_price=exit_px,
            margin_inr=float(pos["margin_inr"]), leverage=float(pos["leverage"]),
            holding_hours=hold_hrs, cfg=ACCOUNTING_CONFIG,
        )
        mfe_pct = ((peak - entry_px) / entry_px * 100.0) if side == "LONG" else ((entry_px - peak) / entry_px * 100.0)
        mae_pct = ((valley - entry_px) / entry_px * 100.0) if side == "LONG" else ((entry_px - valley) / entry_px * 100.0)

        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COALESCE(SUM(net_pnl_inr), 0) FROM paper_trades")
                prev_net = float(cur.fetchone()[0])
                wallet_after = round(RISK_CONFIG.paper_starting_capital_inr + prev_net + final_costs["cash_pnl_before_tax_inr"], 2)

                cur.execute(
                    """
                    INSERT INTO paper_trades (
                        coin_symbol, trading_pair, strategy_id, strategy_version, timeframe, side,
                        margin_inr, leverage, qty, entry_price, exit_price, stop_loss, take_profit,
                        mfe_pct, mae_pct, exit_reason, gross_pnl_inr, fee_inr, gst_inr, funding_inr,
                        slippage_inr, tds_withheld_inr, tax_estimate_inr, net_pnl_inr, wallet_after_inr,
                        entry_dt, exit_dt, is_simulated
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,%s,%s,%s,%s,1)
                    """,
                    (
                        coin, pos["trading_pair"], pos["strategy_id"], pos["strategy_version"],
                        pos["timeframe"], side, pos["margin_inr"], pos["leverage"], pos["qty"],
                        entry_px, exit_px, sl_px, tp_px, round(mfe_pct, 3), round(mae_pct, 3),
                        exit_reason, final_costs["raw_gross_pnl_inr"], final_costs["fee_inr"],
                        final_costs["gst_inr"], final_costs["funding_inr"], final_costs["slippage_inr"],
                        final_costs["tds_withheld_inr"], final_costs["cash_pnl_before_tax_inr"],
                        wallet_after, opened_dt.strftime("%Y-%m-%d %H:%M:%S"), now_str,
                    ),
                )
                fy = get_indian_fiscal_year(now_dt)
                cur.execute(
                    """
                    INSERT INTO fees_and_taxes (
                        mode, run_id, ref_trade_id, fiscal_year, event_dt, coin_symbol, side,
                        notional_inr, gross_pnl_inr, exchange_fee_inr, gst_inr, funding_inr,
                        slippage_inr, tds_credit_inr, tax_model, taxable_gain_inr, estimated_tax_inr, notes
                    ) VALUES ('PAPER', NULL, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 0, %s)
                    """,
                    (
                        pos["position_id"], fy, now_str, coin, side, final_costs["notional_inr"],
                        final_costs["raw_gross_pnl_inr"], final_costs["fee_inr"], final_costs["gst_inr"],
                        final_costs["funding_inr"], final_costs["slippage_inr"], final_costs["tds_withheld_inr"],
                        ACCOUNTING_CONFIG.tax_model, max(0.0, final_costs["cash_pnl_before_tax_inr"]),
                        f"Paper exit: {exit_reason}",
                    ),
                )
                cur.execute("DELETE FROM active_positions WHERE position_id=%s", (pos["position_id"],))
            conn.commit()
        finally:
            conn.close()

        closed_evt = {
            "position_id": pos["position_id"],
            "coin_symbol": coin,
            "exit_reason": exit_reason,
            "exit_price": exit_px,
            "net_pnl_inr": final_costs["cash_pnl_before_tax_inr"],
        }
        self._log_exec(coin, "CLOSE", exit_reason, f"Closed {coin} ({exit_reason}) @ {exit_px}", {"net": closed_evt["net_pnl_inr"]}, pos["position_id"])
        return closed_evt

    def close_position_manual(self, position_id: str) -> Optional[Dict[str, Any]]:
        """Manually close an open paper position at its latest marked price."""
        open_pos = self.get_open_positions()
        pos = next((p for p in open_pos if p["position_id"] == position_id), None)
        if not pos:
            return None
        now_dt = datetime.now(timezone.utc).replace(tzinfo=None)
        opened_dt = pos["opened_at"] if isinstance(pos["opened_at"], datetime) else datetime.fromisoformat(str(pos["opened_at"]))
        hold_hrs = max(0.0, (now_dt - opened_dt).total_seconds() / 3600.0)
        return self._finalize_close_position(pos, float(pos["current_price"]), "MANUAL_CLOSE", now_dt, hold_hrs)

    def update_and_manage_positions(
        self,
        live_prices: Dict[str, float],
        bar_history: Optional[Dict[str, List[Dict[str, float]]]] = None,
    ) -> List[Dict[str, Any]]:
        open_pos = self.get_open_positions()
        closed_events = []
        now_dt = datetime.now(timezone.utc).replace(tzinfo=None)
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        bar_history = bar_history or {}

        for pos in open_pos:
            coin = pos["coin_symbol"]
            cur_px = float(live_prices.get(coin) or pos["current_price"])
            entry_px = float(pos["entry_price"])
            sl_px = float(pos["stop_loss"])
            tp_px = float(pos["take_profit"])
            side = pos["side"]
            peak = float(pos["peak_price"])
            valley = float(pos["valley_price"])
            be_locked = bool(pos["breakeven_locked"])
            risk_dist = abs(entry_px - sl_px)

            opened_dt = pos["opened_at"] if isinstance(pos["opened_at"], datetime) else datetime.fromisoformat(str(pos["opened_at"]))
            opened_ms = int(opened_dt.replace(tzinfo=timezone.utc).timestamp() * 1000)

            exit_reason = None
            exit_px = cur_px
            exit_dt = now_dt

            # Replay 5m intra-candle highs/lows chronologically since entry so wick SL/TP/BE are never missed
            for bar in bar_history.get(coin, []):
                if int(bar.get("ts", 0)) < opened_ms:
                    continue
                hi = float(bar["high"])
                lo = float(bar["low"])
                peak = max(peak, hi) if side == "LONG" else min(peak, lo)
                valley = min(valley, lo) if side == "LONG" else max(valley, hi)

                if not be_locked and risk_dist > 0:
                    fav_bar = (hi - entry_px) if side == "LONG" else (entry_px - lo)
                    if fav_bar >= risk_dist:
                        sl_px = entry_px + risk_dist * 0.10 if side == "LONG" else entry_px - risk_dist * 0.10
                        be_locked = True

                if side == "LONG":
                    if lo <= sl_px:
                        exit_reason = "BREAKEVEN_LOCK" if be_locked else "SL_HIT"
                        exit_px = sl_px
                    elif hi >= tp_px:
                        exit_reason = "TP_HIT"
                        exit_px = tp_px
                else:
                    if hi >= sl_px:
                        exit_reason = "BREAKEVEN_LOCK" if be_locked else "SL_HIT"
                        exit_px = sl_px
                    elif lo <= tp_px:
                        exit_reason = "TP_HIT"
                        exit_px = tp_px

                if exit_reason:
                    exit_dt = datetime.fromtimestamp(int(bar["ts"]) / 1000.0, tz=timezone.utc).replace(tzinfo=None)
                    break

            # Also evaluate current real-time ticker tick if no historical bar already exited
            if exit_reason is None:
                peak = max(peak, cur_px) if side == "LONG" else min(peak, cur_px)
                valley = min(valley, cur_px) if side == "LONG" else max(valley, cur_px)

                if not be_locked and risk_dist > 0:
                    fav = (cur_px - entry_px) if side == "LONG" else (entry_px - cur_px)
                    if fav >= risk_dist:
                        sl_px = entry_px + risk_dist * 0.10 if side == "LONG" else entry_px - risk_dist * 0.10
                        be_locked = True

                if side == "LONG":
                    if cur_px <= sl_px:
                        exit_reason = "BREAKEVEN_LOCK" if be_locked else "SL_HIT"
                        exit_px = sl_px
                    elif cur_px >= tp_px:
                        exit_reason = "TP_HIT"
                        exit_px = tp_px
                else:
                    if cur_px >= sl_px:
                        exit_reason = "BREAKEVEN_LOCK" if be_locked else "SL_HIT"
                        exit_px = sl_px
                    elif cur_px <= tp_px:
                        exit_reason = "TP_HIT"
                        exit_px = tp_px

            hold_hrs = max(0.0, (exit_dt - opened_dt).total_seconds() / 3600.0)
            est = compute_trade_costs(
                side=side, entry_price=entry_px, exit_price=cur_px,
                margin_inr=float(pos["margin_inr"]), leverage=float(pos["leverage"]),
                holding_hours=hold_hrs, cfg=ACCOUNTING_CONFIG,
            )

            if exit_reason is None:
                conn = get_raw_connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            UPDATE active_positions SET
                                current_price=%s, stop_loss=%s, breakeven_locked=%s,
                                peak_price=%s, valley_price=%s,
                                unrealized_gross_inr=%s, unrealized_net_inr=%s, updated_at=%s
                            WHERE position_id=%s
                            """,
                            (
                                cur_px, sl_px, int(be_locked), peak, valley,
                                est["raw_gross_pnl_inr"], est["cash_pnl_before_tax_inr"], now_str, pos["position_id"],
                            ),
                        )
                    conn.commit()
                finally:
                    conn.close()
            else:
                pos_updated = {**pos, "stop_loss": sl_px, "peak_price": peak, "valley_price": valley}
                closed_events.append(self._finalize_close_position(pos_updated, exit_px, exit_reason, exit_dt, hold_hrs))

        return closed_events
