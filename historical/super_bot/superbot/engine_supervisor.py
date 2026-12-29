"""Engine 2 – Independent Trade Supervisor with Absolute Veto Authority."""
import json
from datetime import datetime, timezone
from typing import Dict, Any, List, Tuple

from superbot.settings import RISK_CONFIG, ACCOUNTING_CONFIG, LIVE_10COIN_WHITELIST, get_coindcx_safe_leverage, get_live_max_leverage_cap, get_live_tiered_leverage
from superbot.db import get_raw_connection
from superbot.accounting import compute_trade_costs


class IndependentSupervisor:
    """
    Independently validates every proposed signal from Engine 1.
    Never rubber-stamps scanner proposals; enforces risk, correlation,
    higher-TF regime, wick safety, margin limits, and net expectancy after costs.
    """

    def _log_risk_event(self, mode: str, severity: str, coin: str, event_type: str, msg: str, details: dict):
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO risk_events (mode, severity, engine_source, coin_symbol, event_type, message, details_json, created_at)
                    VALUES (%s, %s, 'SUPERVISOR', %s, %s, %s, %s, %s)
                    """,
                    (
                        mode, severity, coin, event_type, msg, json.dumps(details),
                        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    ),
                )
            conn.commit()
        finally:
            conn.close()

    def validate_trade(
        self,
        proposal: Dict[str, Any],
        open_positions: List[Dict[str, Any]],
        available_margin_inr: float,
        daily_realized_pnl_inr: float,
        total_wallet_inr: float,
        mode: str = "PAPER",
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Return (approved: bool, reason: str, approved_sizing: dict)."""
        coin = proposal["coin_symbol"]
        side = proposal["signal"]
        if side not in ("LONG", "SHORT"):
            return False, "No directional signal proposed.", {}

        # 0. Hard Coin Eligibility / Blacklist Gate (Vol + BTC Corr + Clean Wicks + Safe Champion Pool)
        excluded_portfolio_coins = {"BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"}
        if coin in excluded_portfolio_coins:
            msg = f"VETO: {coin} is blacklisted (excluded from validated Champion pool)."
            self._log_risk_event(mode, "WARNING", coin, "VETO_BLACKLISTED_COIN", msg, {"reason": "Excluded Champion coin"})
            return False, msg, {}

        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT is_eligible, exclusion_reason FROM coins WHERE symbol=%s", (coin,))
                c_row = cur.fetchone()
                if (not c_row or not c_row[0]) and not (mode == "LIVE" and coin in LIVE_10COIN_WHITELIST):
                    reason = c_row[1] if c_row else "Coin not in eligible registry"
                    msg = f"VETO: {coin} is blacklisted ({reason})."
                    self._log_risk_event(mode, "WARNING", coin, "VETO_BLACKLISTED_COIN", msg, {"reason": reason})
                    return False, msg, {}
                cur.execute("SELECT details_json FROM bot_health WHERE component='SELF_LEARNING_AI'")
                sl_row = cur.fetchone()
                if sl_row and sl_row[0]:
                    sl_state = json.loads(sl_row[0])
                    if f"{coin}:{side}" in sl_state.get("blocked_pairs", []):
                        msg = f"VETO: 24/7 Mistake-Guard paused {coin} {side} (consecutive losses; awaiting <=₹25k re-evolution)."
                        self._log_risk_event(mode, "WARNING", coin, "VETO_MISTAKE_GUARD", msg, {"pair": f"{coin}:{side}"})
                        return False, msg, {}
        finally:
            conn.close()

        # 1. Strategy Reliability Check (must have positive OOS expectancy & PF > 1.1)
        if proposal.get("oos_pf", 0.0) < 1.10 or proposal.get("oos_expectancy", 0.0) <= 0.0:
            msg = f"VETO: {coin} strategy {proposal['strategy_id']} lacks validated OOS positive edge."
            self._log_risk_event(mode, "WARNING", coin, "VETO_UNVALIDATED", msg, proposal)
            return False, msg, {}

        # 2. Daily Loss Limit Check
        if mode == "LIVE" and LIVE_10COIN_WHITELIST and coin not in LIVE_10COIN_WHITELIST:
            return False, f"VETO: {coin} not in 9-coin (+BTC) live whitelist.", {}

        max_daily_loss = total_wallet_inr * RISK_CONFIG.max_daily_loss_pct
        if daily_realized_pnl_inr <= -max_daily_loss:
            msg = f"VETO: Daily loss limit reached (₹{daily_realized_pnl_inr:.2f} <= -₹{max_daily_loss:.2f})."
            self._log_risk_event(mode, "CRITICAL", coin, "VETO_DAILY_LOSS", msg, {"daily_pnl": daily_realized_pnl_inr})
            return False, msg, {}

        # 3. Duplicate Symbol & Portfolio Exposure / Correlation Check
        # Note: Manual CoinDCX trades (MANUAL_COINDCX) do NOT consume the bot's automated slots,
        # though same-coin duplicate is still blocked so CoinDCX one-way mode won't merge positions.
        if any(p["coin_symbol"] == coin for p in open_positions):
            return False, f"VETO: Already holding an active position in {coin}.", {}

        bot_positions = [p for p in open_positions if str(p.get("strategy_id") or "") != "MANUAL_COINDCX"]
        max_slots = RISK_CONFIG.live_max_open_positions if mode == "LIVE" else RISK_CONFIG.max_open_positions
        max_same_dir = RISK_CONFIG.live_max_same_direction if mode == "LIVE" else RISK_CONFIG.max_same_direction
        if len(bot_positions) >= max_slots:
            return False, f"VETO: Max concurrent bot slots ({max_slots}) already occupied.", {}

        same_dir_count = sum(1 for p in bot_positions if p["side"] == side)
        if same_dir_count >= max_same_dir:
            msg = f"VETO: Correlated exposure guard — already {same_dir_count} open bot {side} positions."
            self._log_risk_event(mode, "INFO", coin, "VETO_CORRELATION", msg, {"same_dir": same_dir_count})
            return False, msg, {}

        # 4. Wick Risk & Liquidity Trap Check
        if proposal.get("wick_trap", False) or proposal.get("market_condition") == "LIQUIDITY_TRAP":
            msg = f"VETO: High wick rejection / liquidity trap risk on {coin}."
            self._log_risk_event(mode, "INFO", coin, "VETO_WICK_TRAP", msg, {"uw": proposal.get("upper_wick_pct"), "lw": proposal.get("lower_wick_pct")})
            return False, msg, {}

        # 5. Higher-Timeframe & BTC Macro Regime Conflict Check
        # Note: 1d EMA21 HTF veto is gated by RISK_CONFIG.enforce_htf_ema21_veto (default False)
        # so live execution matches the D197/R231 backtest (it previously vetoed -84.6% of net profit).
        htf = proposal.get("htf_trend", "NEUTRAL")
        btc_reg = proposal.get("btc_regime", "NEUTRAL")
        btc_corr = abs(float(proposal.get("btc_correlation", 0.7)))
        if RISK_CONFIG.enforce_htf_ema21_veto:
            if side == "LONG" and htf == "BEARISH":
                msg = f"VETO: Higher-timeframe trend is BEARISH against LONG proposal on {coin}."
                self._log_risk_event(mode, "INFO", coin, "VETO_HTF_CONFLICT", msg, {"htf": htf})
                return False, msg, {}
            if side == "SHORT" and htf == "BULLISH":
                msg = f"VETO: Higher-timeframe trend is BULLISH against SHORT proposal on {coin}."
                self._log_risk_event(mode, "INFO", coin, "VETO_HTF_CONFLICT", msg, {"htf": htf})
                return False, msg, {}
        if btc_corr >= 0.55 and coin != "BTCUSDT":
            if side == "LONG" and btc_reg == "BEARISH":
                msg = f"VETO: High BTC correlation ({btc_corr:.2f}) while BTC regime is BEARISH."
                self._log_risk_event(mode, "INFO", coin, "VETO_BTC_REGIME", msg, {"btc_regime": btc_reg})
                return False, msg, {}
            if side == "SHORT" and btc_reg == "BULLISH":
                msg = f"VETO: High BTC correlation ({btc_corr:.2f}) while BTC regime is BULLISH."
                self._log_risk_event(mode, "INFO", coin, "VETO_BTC_REGIME", msg, {"btc_regime": btc_reg})
                return False, msg, {}

        # 6. Stop-Loss, Risk-to-Reward & Post-Cost Net Expectancy Check
        entry_px = float(proposal["price"])
        sl_px = float(proposal["stop_loss"])
        tp_px = float(proposal["take_profit"])
        sl_dist_pct = abs(entry_px - sl_px) / max(1e-12, entry_px)
        tp_dist_pct = abs(tp_px - entry_px) / max(1e-12, entry_px)
        rr = tp_dist_pct / max(1e-12, sl_dist_pct)

        if sl_dist_pct < 0.005 or sl_dist_pct > (RISK_CONFIG.sl_cap_pct + 0.001):
            return False, f"VETO: Stop-loss distance ({sl_dist_pct*100:.2f}%) outside safe [0.5%, {RISK_CONFIG.sl_cap_pct*100:.1f}%] band.", {}
        if rr < RISK_CONFIG.min_risk_reward:
            return False, f"VETO: R:R {rr:.2f} below minimum {RISK_CONFIG.min_risk_reward:.2f}.", {}

        # 7. Strategy Sizing: CONST_RISK 7% (default) / Legacy FIXED_PCT Compounding in LIVE mode, or Paper Cap
        lev_cap = get_live_max_leverage_cap() if mode == "LIVE" else min(RISK_CONFIG.default_leverage, RISK_CONFIG.max_leverage_cap)
        lev = get_coindcx_safe_leverage(coin, lev_cap)
        deployed_margin = sum(float(p["margin_inr"]) for p in bot_positions)
        target_risk_inr = 0.0
        sizing_mode = str(getattr(RISK_CONFIG, "sizing_mode", "CONST_RISK")).upper()
        if mode == "LIVE" and sizing_mode == "CONST_RISK" and float(RISK_CONFIG.risk_per_trade_pct) > 0.0:
            min_reserve = total_wallet_inr * max(0.0, float(RISK_CONFIG.reserve_pct))
            usable_wallet = max(0.0, total_wallet_inr - min_reserve)
            target_risk_inr = total_wallet_inr * float(RISK_CONFIG.risk_per_trade_pct)
            raw_margin = target_risk_inr / max(1e-6, sl_dist_pct * lev)
            cap_margin = total_wallet_inr * float(RISK_CONFIG.const_risk_margin_cap_pct)
            target_margin = max(500.0, (min(raw_margin, cap_margin) // 100.0) * 100.0)
            max_by_usable = max(0.0, usable_wallet - deployed_margin)
            max_by_avail = max(0.0, available_margin_inr - min_reserve)
            margin_inr = round(min(target_margin, max_by_usable, max_by_avail), 2)
        elif mode == "LIVE" and RISK_CONFIG.compound_pct > 0.0:
            min_reserve = total_wallet_inr * max(0.0, float(RISK_CONFIG.reserve_pct))
            usable_wallet = max(0.0, total_wallet_inr - min_reserve)
            target_margin = max(500.0, round((total_wallet_inr * float(RISK_CONFIG.compound_pct)) / 100.0) * 100.0)
            max_by_usable = max(0.0, usable_wallet - deployed_margin)
            max_by_avail = max(0.0, available_margin_inr - min_reserve)
            margin_inr = round(min(target_margin, max_by_usable, max_by_avail), 2)
        else:
            max_exposure = total_wallet_inr * RISK_CONFIG.max_portfolio_exposure_pct
            hard_cap = min(25000.0, float(RISK_CONFIG.max_margin_cap_inr))
            target_margin = min(
                hard_cap,
                max(min(hard_cap, RISK_CONFIG.base_margin_inr), round((total_wallet_inr / max(1, RISK_CONFIG.max_open_positions)) / 500.0) * 500.0),
            )
            margin_inr = round(min(25000.0, target_margin, max(0.0, max_exposure - deployed_margin), available_margin_inr), 2)

        if margin_inr < 3000.0:
            return False, f"VETO: Available Strategy-9 margin (₹{margin_inr:.2f}) below ₹3,000 minimum.", {}

        if mode == "LIVE":
            lev = get_live_tiered_leverage(coin, margin_inr, lev_cap)
            min_notional_usd = 60.0 if coin == "BTCUSDT" else (24.0 if coin in ("ETHUSDT", "LTCUSDT") else 6.0)
            min_notional_inr = min_notional_usd * max(float(ACCOUNTING_CONFIG.usd_inr_rate), 106.0)
            if (margin_inr * lev) < min_notional_inr:
                return False, f"VETO: Notional (₹{margin_inr * lev:.2f}) below CoinDCX minimum (~₹{min_notional_inr:.0f} / ${min_notional_usd:.0f}).", {}

        # Check expected net profit at TP after fees, GST & slippage
        tp_costs = compute_trade_costs(
            side=side, entry_price=entry_px, exit_price=tp_px,
            margin_inr=margin_inr, leverage=lev, holding_hours=4.0, cfg=ACCOUNTING_CONFIG,
        )
        sl_costs = compute_trade_costs(
            side=side, entry_price=entry_px, exit_price=sl_px,
            margin_inr=margin_inr, leverage=lev, holding_hours=4.0, cfg=ACCOUNTING_CONFIG,
        )
        net_tp = tp_costs["cash_pnl_before_tax_inr"]
        net_sl = abs(sl_costs["cash_pnl_before_tax_inr"])
        if net_tp <= 0 or (net_tp / max(1.0, net_sl)) < 1.25:
            msg = f"VETO: Fee-adjusted R:R too weak (Net TP ₹{net_tp:.2f} vs Net SL ₹{net_sl:.2f})."
            self._log_risk_event(mode, "INFO", coin, "VETO_NET_EXPECTANCY", msg, {"net_tp": net_tp, "net_sl": net_sl})
            return False, msg, {}

        sizing = {
            "margin_inr": margin_inr,
            "leverage": lev,
            "qty": round((margin_inr * lev) / entry_px, 6),
            "expected_net_tp_inr": net_tp,
            "expected_net_sl_inr": -net_sl,
            "sizing_mode": sizing_mode if mode == "LIVE" else "PAPER_CAP",
            "target_risk_inr": round(target_risk_inr, 2),
        }
        return True, f"APPROVED: {coin} {side} ({sizing['sizing_mode']}, Margin ₹{margin_inr:.0f} @ {lev}x, Fee-Adj R:R {net_tp/net_sl:.2f})", sizing
