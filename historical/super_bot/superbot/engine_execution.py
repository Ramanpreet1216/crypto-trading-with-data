"""Engine 3 – Centralized Execution & Position Management (Paper-First, Zero-Martingale)."""
import json
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional

from superbot.settings import RISK_CONFIG, ACCOUNTING_CONFIG
from superbot.db import get_raw_connection
from superbot.accounting import compute_trade_costs, get_indian_fiscal_year
from superbot.coindcx_client import CoinDCXFuturesClient, coindcx_pair_to_symbol, symbol_to_coindcx_pair


class ExecutionManager:
    """
    Single unified execution & position manager.
    - Strictly enforces DRY_RUN=True (paper trading) until explicit live approval.
    - Never increases margin on losing trades (no martingale / averaging down).
    - Prevents duplicate positions & logs every state transition to MariaDB.
    """

    def __init__(self, coindcx_client: Optional[CoinDCXFuturesClient] = None):
        self.mode = "PAPER" if (RISK_CONFIG.dry_run or not RISK_CONFIG.live_trading_explicit_approval) else "LIVE"
        self._lock = threading.RLock()
        self.coindcx = coindcx_client or CoinDCXFuturesClient()

    def set_mode(self, target_mode: str) -> str:
        t = str(target_mode or "PAPER").upper().strip()
        if t == "LIVE":
            if not self.coindcx.is_configured:
                raise RuntimeError("Cannot enable LIVE mode: COINDCX_API_KEY and COINDCX_API_SECRET are not set in .env.")
            self.mode = "LIVE"
        else:
            self.mode = "PAPER"
        return self.mode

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
                           stop_loss, initial_stop_loss, take_profit, trailing_stop, be_trigger_r,
                           breakeven_locked, be_locked_at, stage3_locked, stage3_locked_at, peak_price,
                           valley_price, unrealized_gross_inr, unrealized_net_inr, status, exchange_order_id, opened_at, updated_at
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

    def get_wallet_summary(self) -> Dict[str, Any]:
        if self.mode == "LIVE" and self.coindcx.is_configured:
            try:
                w = self.coindcx.get_futures_wallet_inr()
                conn = get_raw_connection()
                try:
                    with conn.cursor() as cur:
                        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                        cur.execute("SELECT COALESCE(SUM(net_pnl_inr), 0), COALESCE(SUM(tds_withheld_inr), 0) FROM paper_trades WHERE is_simulated=0 AND DATE(exit_dt)=%s", (today_str,))
                        daily_net, tds_held = cur.fetchone()
                finally:
                    conn.close()
                avail = float(w.get("available_margin_inr", 0.0))
                total = float(w.get("total_wallet_inr", avail))
                return {
                    "starting_capital_inr": 50000.0,
                    "total_wallet_inr": round(total, 2),
                    "locked_margin_inr": round(float(w.get("locked_margin_inr", 0.0)), 2),
                    "available_margin_inr": round(avail, 2),
                    "tds_withheld_inr": round(float(tds_held or 0.0), 2),
                    "withdrawable_cash_inr": round(avail, 2),
                    "daily_realized_pnl_inr": round(float(daily_net or 0.0), 2),
                }
            except Exception as e:
                self._log_exec("WALLET", "SYNC", "WARN", f"CoinDCX wallet fetch fallback: {e}", {})
        return self.get_paper_wallet_summary()

    def get_paper_wallet_summary(self) -> Dict[str, Any]:
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                sim_flag = 0 if self.mode == "LIVE" else 1
                cur.execute("SELECT COALESCE(SUM(net_pnl_inr), 0), COALESCE(SUM(tds_withheld_inr), 0) FROM paper_trades WHERE is_simulated=%s", (sim_flag,))
                realized_net, tds_held = cur.fetchone()
                cur.execute("SELECT COALESCE(SUM(margin_inr), 0) FROM active_positions WHERE mode=%s AND status='OPEN'", (self.mode,))
                locked_margin = cur.fetchone()[0]
                today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                cur.execute("SELECT COALESCE(SUM(net_pnl_inr), 0) FROM paper_trades WHERE is_simulated=%s AND DATE(exit_dt)=%s", (sim_flag, today_str))
                daily_net = cur.fetchone()[0]
            base_cap = 50000.0 if self.mode == "LIVE" else RISK_CONFIG.paper_starting_capital_inr
            total_equity = base_cap + float(realized_net)
            available_margin = max(0.0, total_equity - float(locked_margin))
            withdrawable = max(0.0, available_margin - float(tds_held))
            return {
                "starting_capital_inr": base_cap,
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
        if self.mode == "LIVE" and not self.coindcx.is_configured:
            raise RuntimeError("Live execution attempted without COINDCX_API_KEY/SECRET configured.")

        with self._lock:
            coin = proposal["coin_symbol"]
            open_pos = self.get_open_positions()
            if any(p["coin_symbol"] == coin for p in open_pos):
                self._log_exec(coin, "OPEN", "REJECTED_DUPLICATE", "Position already open", proposal)
                return None

            pos_id = f"POS_{uuid.uuid4().hex[:10].upper()}"
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            entry_px = float(proposal["price"])
            sl_px = float(proposal["stop_loss"])
            init_sl_px = float(proposal.get("initial_stop_loss") or sl_px)
            be_trigger_r = float(proposal["be_trigger_r"]) if proposal.get("be_trigger_r") is not None else 1.0
            tp_px = float(proposal["take_profit"])
            exch_order_id = f"SIM_{pos_id}"
            if self.mode == "LIVE":
                resp = self.coindcx.place_market_order(
                    symbol=coin,
                    side=proposal["signal"],
                    qty=float(sizing["qty"]),
                    leverage=float(sizing["leverage"]),
                    sl_price=sl_px,
                    tp_price=tp_px,
                )
                if isinstance(resp, list) and resp:
                    exch_order_id = str(resp[0].get("id") or pos_id)
                elif isinstance(resp, dict):
                    exch_order_id = str(resp.get("id") or resp.get("position_id") or pos_id)
                import time as _t
                pair = symbol_to_coindcx_pair(coin)
                for _attempt in range(4):
                    try:
                        dcx_pos = next((p for p in self.coindcx.get_active_positions() if str(p.get("pair", "")).upper() == pair), None)
                        if dcx_pos and dcx_pos.get("id"):
                            exch_order_id = str(dcx_pos["id"])
                            break
                    except Exception:
                        pass
                    _t.sleep(0.8)

            conn = get_raw_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO active_positions (
                            position_id, mode, coin_symbol, trading_pair, strategy_id, strategy_version,
                            timeframe, side, margin_inr, leverage, qty, entry_price, current_price,
                            stop_loss, initial_stop_loss, take_profit, trailing_stop, be_trigger_r,
                            breakeven_locked, stage3_locked, peak_price, valley_price, unrealized_gross_inr,
                            unrealized_net_inr, status, exchange_order_id, opened_at, updated_at
                        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,NULL,%s,0,0,%s,%s,0,0,'OPEN',%s,%s,%s)
                        """,
                        (
                            pos_id, self.mode, coin, proposal["trading_pair"],
                            proposal["strategy_id"], int(proposal.get("strategy_version", 1)),
                            proposal["timeframe"], proposal["signal"],
                            sizing["margin_inr"], sizing["leverage"], sizing["qty"],
                            entry_px, entry_px, sl_px, init_sl_px, tp_px,
                            be_trigger_r, entry_px, entry_px, exch_order_id, now_str, now_str,
                        ),
                    )
                conn.commit()
            finally:
                conn.close()

            self._log_exec(coin, "OPEN", "FILLED_LIVE" if self.mode == "LIVE" else "FILLED_PAPER", f"Opened {proposal['signal']} {coin} @ {entry_px}", sizing, pos_id)
            return pos_id

    def _finalize_close_position(
        self,
        pos: Dict[str, Any],
        exit_px: float,
        exit_reason: str,
        now_dt: datetime,
        hold_hrs: float,
    ) -> Optional[Dict[str, Any]]:
        """Persist closed paper trade, fees/taxes ledger row, atomically claim/delete active position, and log close event."""
        coin = pos["coin_symbol"]
        side = pos["side"]
        entry_px = float(pos["entry_price"])
        init_sl_px = float(pos.get("initial_stop_loss") or pos["stop_loss"])
        exit_sl_px = float(pos["stop_loss"])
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
                # Claim the open position atomically before inserting closed trade rows to prevent concurrent double-close
                cur.execute("DELETE FROM active_positions WHERE position_id=%s AND status='OPEN'", (pos["position_id"],))
                if cur.rowcount == 0:
                    conn.rollback()
                    return None

                sim_flag = 0 if pos.get("mode", self.mode) == "LIVE" else 1
                base_cap = 50000.0 if sim_flag == 0 else RISK_CONFIG.paper_starting_capital_inr
                cur.execute("SELECT COALESCE(SUM(net_pnl_inr), 0) FROM paper_trades WHERE is_simulated=%s", (sim_flag,))
                prev_net = float(cur.fetchone()[0])
                wallet_after = round(base_cap + prev_net + final_costs["cash_pnl_before_tax_inr"], 2)

                cur.execute(
                    """
                    INSERT INTO paper_trades (
                        coin_symbol, trading_pair, strategy_id, strategy_version, timeframe, side,
                        margin_inr, leverage, qty, entry_price, exit_price, stop_loss, take_profit,
                        mfe_pct, mae_pct, exit_reason, gross_pnl_inr, fee_inr, gst_inr, funding_inr,
                        slippage_inr, tds_withheld_inr, tax_estimate_inr, net_pnl_inr, wallet_after_inr,
                        entry_dt, exit_dt, is_simulated
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,%s,%s,%s,%s,%s)
                    """,
                    (
                        coin, pos["trading_pair"], pos["strategy_id"], pos["strategy_version"],
                        pos["timeframe"], side, pos["margin_inr"], pos["leverage"], pos["qty"],
                        entry_px, exit_px, init_sl_px, tp_px, round(mfe_pct, 3), round(mae_pct, 3),
                        exit_reason, final_costs["raw_gross_pnl_inr"], final_costs["fee_inr"],
                        final_costs["gst_inr"], final_costs["funding_inr"], final_costs["slippage_inr"],
                        final_costs["tds_withheld_inr"], final_costs["cash_pnl_before_tax_inr"],
                        wallet_after, opened_dt.strftime("%Y-%m-%d %H:%M:%S"), now_str, sim_flag,
                    ),
                )
                fy = get_indian_fiscal_year(now_dt)
                trade_mode = pos.get("mode", self.mode)
                cur.execute(
                    """
                    INSERT INTO fees_and_taxes (
                        mode, run_id, ref_trade_id, fiscal_year, event_dt, coin_symbol, side,
                        notional_inr, gross_pnl_inr, exchange_fee_inr, gst_inr, funding_inr,
                        slippage_inr, tds_credit_inr, tax_model, taxable_gain_inr, estimated_tax_inr, notes
                    ) VALUES (%s, NULL, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 0, %s)
                    """,
                    (
                        trade_mode, pos["position_id"], fy, now_str, coin, side, final_costs["notional_inr"],
                        final_costs["raw_gross_pnl_inr"], final_costs["fee_inr"], final_costs["gst_inr"],
                        final_costs["funding_inr"], final_costs["slippage_inr"], final_costs["tds_withheld_inr"],
                        ACCOUNTING_CONFIG.tax_model, max(0.0, final_costs["cash_pnl_before_tax_inr"]),
                        f"{trade_mode} exit: {exit_reason}",
                    ),
                )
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
        self._log_exec(
            coin, "CLOSE", exit_reason,
            f"Closed {coin} ({exit_reason}) @ {exit_px}",
            {"net": closed_evt["net_pnl_inr"], "exit_sl": exit_sl_px, "initial_sl": init_sl_px},
            pos["position_id"],
        )
        return closed_evt

    def close_position_manual(self, position_id: str) -> Optional[Dict[str, Any]]:
        """Manually close an open paper or live position (cuts on CoinDCX too when LIVE)."""
        with self._lock:
            open_pos = self.get_open_positions()
            pos = next((p for p in open_pos if p["position_id"] == position_id), None)
            if not pos:
                return None
            if self.mode == "LIVE" and self.coindcx.is_configured and pos.get("exchange_order_id"):
                try:
                    self.coindcx.exit_position(str(pos["exchange_order_id"]))
                except Exception as e:
                    self._log_exec(pos["coin_symbol"], "CLOSE", "COINDCX_EXIT_ERR", f"CoinDCX exit failed: {e}", {}, position_id)
            now_dt = datetime.now(timezone.utc).replace(tzinfo=None)
            opened_dt = pos["opened_at"] if isinstance(pos["opened_at"], datetime) else datetime.fromisoformat(str(pos["opened_at"]))
            hold_hrs = max(0.0, (now_dt - opened_dt).total_seconds() / 3600.0)
            return self._finalize_close_position(pos, float(pos["current_price"]), "MANUAL_CLOSE", now_dt, hold_hrs)

    def sync_coindcx_positions(self, live_prices: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        2-Way CoinDCX App <-> Website Position Sync (LIVE mode only):
        - Manual open on CoinDCX app -> auto-import into active_positions (counts toward 5 slots).
        - Manual close on CoinDCX app -> auto-close from active_positions and log to Live History.
        """
        if self.mode != "LIVE" or not self.coindcx.is_configured:
            return {"imported": [], "closed": []}
        imported: List[str] = []
        closed_list: List[Dict[str, Any]] = []
        live_prices = live_prices or {}
        with self._lock:
            dcx_open = self.coindcx.get_active_positions()
            local_open = self.get_open_positions()
            dcx_by_pair = {str(p.get("pair", "")).upper(): p for p in dcx_open if p.get("pair")}
            local_by_pair = {str(p.get("trading_pair", "")).upper(): p for p in local_open}

            now_dt = datetime.now(timezone.utc).replace(tzinfo=None)
            now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

            # 1. Import positions opened manually on CoinDCX app (or heal position_id on bot-opened trades)
            for pair, dp in dcx_by_pair.items():
                if pair in local_by_pair:
                    lp = local_by_pair[pair]
                    dcx_pid = str(dp.get("id") or "")
                    updates = {}
                    if dcx_pid and str(lp.get("exchange_order_id") or "") != dcx_pid:
                        updates["exchange_order_id"] = dcx_pid
                    if str(lp.get("strategy_id") or "") == "MANUAL_COINDCX" and not bool(lp.get("breakeven_locked")) and not bool(lp.get("stage3_locked")):
                        dcx_sl = float(dp.get("stop_loss_trigger") or 0.0)
                        dcx_tp = float(dp.get("take_profit_trigger") or 0.0)
                        if dcx_sl > 0 and abs(dcx_sl - float(lp.get("stop_loss") or 0.0)) > 1e-8:
                            updates["stop_loss"] = dcx_sl
                            updates["initial_stop_loss"] = dcx_sl
                        if dcx_tp > 0 and abs(dcx_tp - float(lp.get("take_profit") or 0.0)) > 1e-8:
                            updates["take_profit"] = dcx_tp
                    if updates:
                        conn = get_raw_connection()
                        try:
                            set_sql = ", ".join(f"{k}=%s" for k in updates.keys())
                            with conn.cursor() as cur:
                                cur.execute(f"UPDATE active_positions SET {set_sql} WHERE position_id=%s", (*updates.values(), lp["position_id"]))
                            conn.commit()
                        finally:
                            conn.close()
                    continue
                coin = coindcx_pair_to_symbol(pair)
                raw_qty = float(dp.get("active_pos") or 0.0)
                side = "LONG" if raw_qty > 0 else "SHORT"
                qty = abs(raw_qty)
                entry_px = float(dp.get("avg_price") or dp.get("mark_price") or live_prices.get(coin) or 0.0)
                lev = float(dp.get("leverage") or 5.0)
                raw_locked = float(dp.get("locked_margin") or 0.0)
                fx_inr = float(dp.get("settlement_currency_avg_price") or 90.0)
                est_inr = (qty * entry_px * fx_inr) / max(1.0, lev)
                if raw_locked > 0:
                    margin_inr = (raw_locked * fx_inr) if (raw_locked < est_inr * 0.25) else raw_locked
                else:
                    margin_inr = est_inr
                sl_px = float(dp.get("stop_loss_trigger") or 0.0)
                tp_px = float(dp.get("take_profit_trigger") or 0.0)
                dcx_id = str(dp.get("id") or f"DCX_{uuid.uuid4().hex[:8].upper()}")
                pos_id = f"POS_{uuid.uuid4().hex[:10].upper()}"
                conn = get_raw_connection()
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO active_positions (
                                position_id, mode, coin_symbol, trading_pair, strategy_id, strategy_version,
                                timeframe, side, margin_inr, leverage, qty, entry_price, current_price,
                                stop_loss, initial_stop_loss, take_profit, trailing_stop, be_trigger_r,
                                breakeven_locked, stage3_locked, peak_price, valley_price, unrealized_gross_inr,
                                unrealized_net_inr, status, exchange_order_id, opened_at, updated_at
                            ) VALUES (%s,'LIVE',%s,%s,'MANUAL_COINDCX',1,'4h',%s,%s,%s,%s,%s,%s,%s,%s,%s,NULL,1.0,0,0,%s,%s,0,0,'OPEN',%s,%s,%s)
                            """,
                            (
                                pos_id, coin, pair, side, round(margin_inr, 2), lev, qty,
                                entry_px, float(live_prices.get(coin) or entry_px),
                                sl_px, sl_px, tp_px, entry_px, entry_px, dcx_id, now_str, now_str,
                            ),
                        )
                    conn.commit()
                finally:
                    conn.close()
                imported.append(coin)
                self._log_exec(coin, "SYNC_IMPORT", "OPENED_MANUAL_APP", f"Imported manual CoinDCX {side} {coin} @ {entry_px}", {"dcx_id": dcx_id, "margin_inr": margin_inr, "leverage": lev}, pos_id)

            # 2. Close local positions that were manually closed on CoinDCX app
            for pair, lp in local_by_pair.items():
                if pair in dcx_by_pair:
                    continue
                coin = lp["coin_symbol"]
                exit_px = float(live_prices.get(coin) or lp["current_price"] or lp["entry_price"])
                exit_reason = "COINDCX_APP_CLOSED"
                exit_side = "buy" if str(lp.get("side", "")).upper() == "SHORT" else "sell"
                try:
                    txns = self.coindcx.get_position_transactions(pair, limit=10, exit_side=exit_side)
                    if txns and isinstance(txns[0], dict):
                        px_cand = float(txns[0].get("avg_price") or txns[0].get("price") or 0.0)
                        if px_cand > 0:
                            exit_px = px_cand
                        otype = str(txns[0].get("order_type") or "").lower()
                        if "take_profit" in otype:
                            exit_reason = "TP_HIT"
                        elif "stop" in otype:
                            if bool(lp.get("stage3_locked")):
                                exit_reason = "PROFIT_LOCK_40"
                            elif bool(lp.get("breakeven_locked")):
                                exit_reason = "BREAKEVEN_LOCK"
                            else:
                                exit_reason = "SL_HIT"
                except Exception:
                    pass
                opened_dt = lp["opened_at"] if isinstance(lp["opened_at"], datetime) else datetime.fromisoformat(str(lp["opened_at"]))
                hold_hrs = max(0.0, (now_dt - opened_dt).total_seconds() / 3600.0)
                closed_evt = self._finalize_close_position(lp, exit_px, exit_reason, now_dt, hold_hrs)
                if closed_evt:
                    closed_list.append(closed_evt)

        return {"imported": imported, "closed": closed_list}

    @staticmethod
    def _dt_to_ms(dt_val: Any) -> int:
        if not dt_val:
            return 0
        dt_obj = dt_val if isinstance(dt_val, datetime) else datetime.fromisoformat(str(dt_val))
        return int(dt_obj.replace(tzinfo=timezone.utc).timestamp() * 1000)

    @staticmethod
    def _next_5m_boundary_ms(lock_ms: int) -> int:
        rem = lock_ms % 300_000
        return (lock_ms - rem + 300_000) if rem else lock_ms

    @staticmethod
    def _next_bar_boundary_ms(ts_ms: int, step_ms: int = 60_000) -> int:
        if ts_ms <= 0:
            return 0
        rem = ts_ms % step_ms
        return (ts_ms - rem + step_ms) if rem else ts_ms

    @staticmethod
    def _infer_bar_step_ms(bars: List[Dict[str, float]], default_ms: int = 60_000) -> int:
        if len(bars) >= 2:
            diffs = [int(bars[i]["ts"]) - int(bars[i - 1]["ts"]) for i in range(1, min(len(bars), 5))]
            pos_diffs = [d for d in diffs if d in (60_000, 300_000, 900_000, 3_600_000, 14_400_000)]
            if pos_diffs:
                return min(pos_diffs)
        return default_ms

    @staticmethod
    def _get_stage3_lock_cfg() -> tuple:
        trig = float(RISK_CONFIG.stage3_tp_trig)
        lock = float(RISK_CONFIG.stage3_tp_lock)
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT details_json FROM bot_health WHERE component='SELF_LEARNING_PORTFOLIO'")
                row = cur.fetchone()
                if row and row[0]:
                    dna = json.loads(row[0]).get("champion_dna") or {}
                    if "stage3_tp_trig" in dna and "stage3_tp_lock" in dna:
                        trig = float(dna.get("stage3_tp_trig", trig))
                        lock = float(dna.get("stage3_tp_lock", lock))
        except Exception:
            pass
        finally:
            conn.close()
        return trig, lock

    def update_and_manage_positions(
        self,
        live_prices: Dict[str, float],
        bar_history: Optional[Dict[str, List[Dict[str, float]]]] = None,
        now_dt: Optional[datetime] = None,
        fresh_symbols: Optional[set] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            open_pos = self.get_open_positions()
            closed_events = []
            now_dt = now_dt or datetime.now(timezone.utc).replace(tzinfo=None)
            now_ms = int(now_dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
            now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
            bar_history = bar_history or {}
            s3_trig, s3_lock = self._get_stage3_lock_cfg()
            s3_label = f"PROFIT_LOCK_{int(round(s3_lock * 100))}" if s3_lock > 0 else "PROFIT_LOCK_40"

            for pos in open_pos:
                coin = pos["coin_symbol"]
                has_fresh_tick = (coin in live_prices) and (fresh_symbols is None or coin in fresh_symbols)
                cur_px = float(live_prices.get(coin) or pos["current_price"] or 0.0)
                if cur_px <= 0:
                    continue
                entry_px = float(pos["entry_price"])
                sl_px = float(pos["stop_loss"])
                init_sl_px = float(pos.get("initial_stop_loss") or sl_px)
                tp_px = float(pos["take_profit"])
                side = pos["side"]
                peak = float(pos["peak_price"])
                valley = float(pos["valley_price"])
                be_r = float(pos["be_trigger_r"]) if pos.get("be_trigger_r") is not None else 1.0
                be_locked = bool(pos["breakeven_locked"])
                was_be_locked = be_locked
                be_locked_dt = pos.get("be_locked_at")
                if be_locked_dt and not isinstance(be_locked_dt, datetime):
                    be_locked_dt = datetime.fromisoformat(str(be_locked_dt))
                s3_locked = bool(pos.get("stage3_locked"))
                was_s3_locked = s3_locked
                s3_locked_dt = pos.get("stage3_locked_at")
                if s3_locked_dt and not isinstance(s3_locked_dt, datetime):
                    s3_locked_dt = datetime.fromisoformat(str(s3_locked_dt))

                if pos.get("strategy_id") == "MANUAL_COINDCX" and (sl_px <= 0 or tp_px <= 0):
                    peak = max(peak, cur_px) if side == "LONG" else min(peak, cur_px)
                    valley = min(valley, cur_px) if side == "LONG" else max(valley, cur_px)
                    hold_hrs = max(0.0, (now_dt - opened_dt).total_seconds() / 3600.0)
                    est = compute_trade_costs(
                        side=side, entry_price=entry_px, exit_price=cur_px,
                        margin_inr=float(pos["margin_inr"]), leverage=float(pos["leverage"]),
                        holding_hours=hold_hrs, cfg=ACCOUNTING_CONFIG,
                    )
                    conn = get_raw_connection()
                    try:
                        with conn.cursor() as cur:
                            cur.execute(
                                """
                                UPDATE active_positions SET
                                    current_price=%s, peak_price=%s, valley_price=%s,
                                    unrealized_gross_inr=%s, unrealized_net_inr=%s, updated_at=%s
                                WHERE position_id=%s
                                """,
                                (cur_px, peak, valley, est["raw_gross_pnl_inr"], est["cash_pnl_before_tax_inr"], now_str, pos["position_id"]),
                            )
                        conn.commit()
                    finally:
                        conn.close()
                    continue

                # Always anchor R-distance to immutable initial SL (never shrink after BE / Stage-3 lock)
                risk_dist = abs(entry_px - init_sl_px)
                tp_dist = abs(tp_px - entry_px)

                opened_dt = pos["opened_at"] if isinstance(pos["opened_at"], datetime) else datetime.fromisoformat(str(pos["opened_at"]))
                opened_ms = self._dt_to_ms(opened_dt)
                updated_ms = self._dt_to_ms(pos.get("updated_at"))
                be_locked_ms = self._dt_to_ms(be_locked_dt)
                s3_locked_ms = self._dt_to_ms(s3_locked_dt)

                coin_bars = sorted(bar_history.get(coin, []), key=lambda b: int(b.get("ts", 0)))
                bar_step_ms = self._infer_bar_step_ms(coin_bars, default_ms=60_000)
                opened_floor_ms = self._next_bar_boundary_ms(opened_ms, bar_step_ms)

                # Strictly advance past open minute & past lock minute so pre-entry/pre-lock wicks can never replay
                if s3_locked:
                    check_from_ms = max(opened_floor_ms, self._next_bar_boundary_ms(s3_locked_ms, bar_step_ms) if s3_locked_ms > 0 else updated_ms)
                elif be_locked:
                    check_from_ms = max(opened_floor_ms, self._next_bar_boundary_ms(be_locked_ms, bar_step_ms) if be_locked_ms > 0 else updated_ms)
                else:
                    lookback_ms = max(120_000, bar_step_ms * 2)
                    check_from_ms = max(opened_floor_ms, updated_ms - lookback_ms) if updated_ms > 0 else opened_floor_ms

                exit_reason = None
                exit_px = cur_px
                exit_dt = now_dt

                def _apply_locks_for_price(fav_move: float, lock_dt_val: datetime) -> None:
                    nonlocal sl_px, be_locked, be_locked_dt, s3_locked, s3_locked_dt
                    if be_r > 0 and not be_locked and risk_dist > 0 and fav_move >= risk_dist * be_r:
                        be_pct_floor = float(getattr(RISK_CONFIG, "be_min_profit_pct", 0.0))
                        be_offset = max(risk_dist * 0.10, entry_px * be_pct_floor)
                        cand_be = entry_px + be_offset if side == "LONG" else entry_px - be_offset
                        sl_px = max(sl_px, cand_be) if side == "LONG" else min(sl_px, cand_be)
                        be_locked = True
                        be_locked_dt = be_locked_dt or lock_dt_val
                    if s3_trig > 0 and s3_lock > 0 and not s3_locked and tp_dist > 0 and fav_move >= tp_dist * s3_trig:
                        cand_s3 = entry_px + tp_dist * s3_lock if side == "LONG" else entry_px - tp_dist * s3_lock
                        sl_px = max(sl_px, cand_s3) if side == "LONG" else min(sl_px, cand_s3)
                        be_locked = True
                        be_locked_dt = be_locked_dt or lock_dt_val
                        s3_locked = True
                        s3_locked_dt = s3_locked_dt or lock_dt_val

                # Replay intra-bar highs/lows chronologically (causal: exit check BEFORE BE/Stage-3 activation on that bar)
                for bar in coin_bars:
                    bar_ts = int(bar.get("ts", 0))
                    if bar_ts < check_from_ms or bar_ts > now_ms:
                        continue
                    hi = float(bar["high"])
                    lo = float(bar["low"])
                    peak = max(peak, hi) if side == "LONG" else min(peak, lo)
                    valley = min(valley, lo) if side == "LONG" else max(valley, hi)

                    if side == "LONG":
                        if lo <= sl_px:
                            exit_reason = s3_label if s3_locked else ("BREAKEVEN_LOCK" if be_locked else "SL_HIT")
                            exit_px = sl_px
                        elif hi >= tp_px:
                            exit_reason = "TP_HIT"
                            exit_px = tp_px
                    else:
                        if hi >= sl_px:
                            exit_reason = s3_label if s3_locked else ("BREAKEVEN_LOCK" if be_locked else "SL_HIT")
                            exit_px = sl_px
                        elif lo <= tp_px:
                            exit_reason = "TP_HIT"
                            exit_px = tp_px

                    if exit_reason:
                        exit_dt = datetime.fromtimestamp(min(now_ms, max(opened_ms, bar_ts)) / 1000.0, tz=timezone.utc).replace(tzinfo=None)
                        break

                    fav_bar = (hi - entry_px) if side == "LONG" else (entry_px - lo)
                    bar_end_dt = datetime.fromtimestamp(min(now_ms, bar_ts + bar_step_ms) / 1000.0, tz=timezone.utc).replace(tzinfo=None)
                    _apply_locks_for_price(fav_bar, bar_end_dt)

                # Also evaluate real-time ticker price ONLY when a fresh live tick was received (never on stale/fallback prices)
                if exit_reason is None and has_fresh_tick:
                    peak = max(peak, cur_px) if side == "LONG" else min(peak, cur_px)
                    valley = min(valley, cur_px) if side == "LONG" else max(valley, cur_px)

                    if side == "LONG":
                        if cur_px <= sl_px:
                            exit_reason = s3_label if s3_locked else ("BREAKEVEN_LOCK" if be_locked else "SL_HIT")
                            exit_px = sl_px
                        elif cur_px >= tp_px:
                            exit_reason = "TP_HIT"
                            exit_px = tp_px
                    else:
                        if cur_px >= sl_px:
                            exit_reason = s3_label if s3_locked else ("BREAKEVEN_LOCK" if be_locked else "SL_HIT")
                            exit_px = sl_px
                        elif cur_px <= tp_px:
                            exit_reason = "TP_HIT"
                            exit_px = tp_px

                    if exit_reason is None:
                        fav = (cur_px - entry_px) if side == "LONG" else (entry_px - cur_px)
                        _apply_locks_for_price(fav, now_dt)

                if be_locked and not was_be_locked:
                    be_pct_floor = float(getattr(RISK_CONFIG, "be_min_profit_pct", 0.0))
                    be_offset = max(risk_dist * 0.10, entry_px * be_pct_floor)
                    be_disp = entry_px + be_offset if side == "LONG" else entry_px - be_offset
                    self._log_exec(
                        coin, "UPDATE", "BE_LOCK",
                        f"Locked BE SL (max +0.10R / +{be_pct_floor*100:.2f}%) for {coin} @ {round(be_disp, 6)}",
                        {"stop_loss": round(be_disp, 6), "be_locked_at": (be_locked_dt or now_dt).strftime("%Y-%m-%d %H:%M:%S")},
                        pos["position_id"],
                    )
                if s3_locked and not was_s3_locked:
                    self._log_exec(
                        coin, "UPDATE", "STAGE3_LOCK",
                        f"Locked {int(round(s3_lock*100))}% TP Profit SL for {coin} @ {round(sl_px, 6)}",
                        {"stop_loss": round(sl_px, 6), "stage3_locked_at": (s3_locked_dt or now_dt).strftime("%Y-%m-%d %H:%M:%S")},
                        pos["position_id"],
                    )
                if self.mode == "LIVE" and self.coindcx.is_configured and pos.get("exchange_order_id"):
                    if (be_locked and not was_be_locked) or (s3_locked and not was_s3_locked):
                        try:
                            self.coindcx.update_position_sl_tp(str(pos["exchange_order_id"]), pos["trading_pair"], sl_price=sl_px)
                        except Exception as e:
                            self._log_exec(coin, "UPDATE", "COINDCX_SL_WARN", f"CoinDCX SL update warn: {e}", {}, pos["position_id"])
                    if exit_reason is not None:
                        try:
                            self.coindcx.exit_position(str(pos["exchange_order_id"]))
                        except Exception as e:
                            self._log_exec(coin, "CLOSE", "COINDCX_EXIT_WARN", f"CoinDCX exit warn: {e}", {}, pos["position_id"])

                hold_hrs = max(0.0, (exit_dt - opened_dt).total_seconds() / 3600.0)
                est = compute_trade_costs(
                    side=side, entry_price=entry_px, exit_price=cur_px,
                    margin_inr=float(pos["margin_inr"]), leverage=float(pos["leverage"]),
                    holding_hours=hold_hrs, cfg=ACCOUNTING_CONFIG,
                )

                if exit_reason is None:
                    be_locked_str = be_locked_dt.strftime("%Y-%m-%d %H:%M:%S") if be_locked_dt else None
                    s3_locked_str = s3_locked_dt.strftime("%Y-%m-%d %H:%M:%S") if s3_locked_dt else None
                    conn = get_raw_connection()
                    try:
                        with conn.cursor() as cur:
                            cur.execute(
                                """
                                UPDATE active_positions SET
                                    current_price=%s, stop_loss=%s, breakeven_locked=%s, be_locked_at=%s,
                                    stage3_locked=%s, stage3_locked_at=%s,
                                    peak_price=%s, valley_price=%s,
                                    unrealized_gross_inr=%s, unrealized_net_inr=%s, updated_at=%s
                                WHERE position_id=%s
                                """,
                                (
                                    cur_px, sl_px, int(be_locked), be_locked_str,
                                    int(s3_locked), s3_locked_str, peak, valley,
                                    est["raw_gross_pnl_inr"], est["cash_pnl_before_tax_inr"], now_str, pos["position_id"],
                                ),
                            )
                        conn.commit()
                    finally:
                        conn.close()
                else:
                    pos_updated = {
                        **pos,
                        "stop_loss": sl_px,
                        "initial_stop_loss": init_sl_px,
                        "peak_price": peak,
                        "valley_price": valley,
                    }
                    closed_evt = self._finalize_close_position(pos_updated, exit_px, exit_reason, exit_dt, hold_hrs)
                    if closed_evt is not None:
                        closed_events.append(closed_evt)

            return closed_events
