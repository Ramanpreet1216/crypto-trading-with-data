"""
Unified 9.3-Year Chronological Multi-Timeframe Portfolio Backtester (20 Clean Coins Only).
Includes Shield 2 (ADX > 20, BTC ATR >= 0.8%, Skip 12:00-16:00 IST Chop) and
Safe Risk-Capped Compounding (25% wallet margin up to ₹1,00,000 cap, max 2.5% risk/trade, 4 slots).
"""
import json
from datetime import datetime, timezone
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

from superbot.settings import ACCOUNTING_CONFIG, AccountingConfig, RISK_CONFIG, get_coindcx_safe_leverage
from superbot.db import get_raw_connection
from superbot.indicators import compute_full_indicators
from superbot.backtester import load_candles, _compute_summary_metrics, persist_backtest_run
from superbot.accounting import compute_trade_costs


def _eval_candidate_signal(cfg: Dict[str, Any], a: Dict[str, Any], k: int) -> str | None:
    """Evaluate closed bar k against a single strategy config; returns 'LONG', 'SHORT', or None."""
    p = cfg["params"]
    c_prev = float(a["close"][k])
    rsi_v = float(a["rsi"][k])
    atr_v = float(a["atr"][k])
    adx_v = float(a["adx"][k])
    vol_v = float(a["vol_ratio"][k])
    if np.isnan(rsi_v) or np.isnan(atr_v) or atr_v <= 0:
        return None
    if adx_v < float(p.get("min_adx", 18.0)) or vol_v < float(p.get("min_vol_ratio", 1.1)):
        return None
    ef = float(a["ema_fast"][k])
    em = float(a["ema_mid"][k])
    et = float(a["ema_trend"][k])
    uw = float(a["upper_wick_pct"][k])
    lw = float(a["lower_wick_pct"][k])
    max_w = float(p.get("max_wick_ratio", 0.45))
    u200 = bool(p.get("use_ema200", True))
    fam = p.get("family", "EMA_RSI_PULLBACK")
    s = None
    if fam == "DONCHIAN_BREAKOUT":
        dh, dl = float(a["donchian_high_20"][k]), float(a["donchian_low_20"][k])
        if not np.isnan(dh) and c_prev > dh and p["rsi_long_min"] <= rsi_v <= p["rsi_long_max"] and (not u200 or c_prev > et) and uw <= max_w:
            s = "LONG"
        elif not np.isnan(dl) and c_prev < dl and p["rsi_short_min"] <= rsi_v <= p["rsi_short_max"] and (not u200 or c_prev < et) and lw <= max_w:
            s = "SHORT"
    elif fam == "MEAN_REVERSION_RSI":
        if (not u200 or c_prev > et) and p["rsi_long_min"] <= rsi_v <= p["rsi_long_max"] and lw <= max_w:
            s = "LONG"
        elif (not u200 or c_prev < et) and p["rsi_short_min"] <= rsi_v <= p["rsi_short_max"] and uw <= max_w:
            s = "SHORT"
    else:
        bull = (ef > em) and (c_prev >= em * 0.992) and (not u200 or c_prev > et)
        bear = (ef < em) and (c_prev <= em * 1.008) and (not u200 or c_prev < et)
        if p.get("use_macd_confirm", False):
            bull = bull and float(a["macd_hist"][k]) > 0
            bear = bear and float(a["macd_hist"][k]) < 0
        if bull and p["rsi_long_min"] <= rsi_v <= p["rsi_long_max"] and uw <= max_w:
            s = "LONG"
        elif bear and p["rsi_short_min"] <= rsi_v <= p["rsi_short_max"] and lw <= max_w:
            s = "SHORT"
    sm = p.get("side_mode", "BOTH")
    if sm == "LONG_ONLY" and s == "SHORT":
        s = None
    elif sm == "SHORT_ONLY" and s == "LONG":
        s = None
    return s


def _try_bar_exit(
    sym: str,
    hi: float,
    lo: float,
    ts: int,
    base_timeframe: str,
    open_positions: Dict[str, Dict[str, Any]],
    last_exit_ts: Dict[str, int],
    trades: List[Dict[str, Any]],
    wallet: float,
    peak_wallet: float,
    max_dd_inr: float,
    max_dd_pct: float,
    cl: float = 0.0,
    atr_v: float = 0.0,
    acct_cfg: AccountingConfig = ACCOUNTING_CONFIG,
    tax_per_trade_115bbh: bool = False,
    ltf_15m_bars: List[Tuple[int, float, float, float]] = None,
    anti_whale_15m_sl: bool = False,
    strict_15m_sl: bool = False,
) -> Tuple[bool, float, float, float, float]:
    """Check SL/TP intra-bar (SL conservatively prioritized on ambiguity), then update causal BE/trailing."""
    pos = open_positions[sym]
    side = pos["side"]

    if (anti_whale_15m_sl or strict_15m_sl) and ltf_15m_bars:
        be_r = float(pos.get("be_trigger_r", 0.0))
        tr_m = float(pos.get("trail_atr_mult", 0.0))
        s3_trig = float(pos.get("stage3_tp_trig", 0.0))
        s3_lock = float(pos.get("stage3_tp_lock", 0.0))
        rd = float(pos.get("risk_dist", 0.0))
        tp_dist = abs(float(pos["tp_px"]) - float(pos["entry_px"]))
        hard_sl = (pos["entry_px"] - rd * 1.50) if side == "LONG" else (pos["entry_px"] + rd * 1.50)

        hit_sl = False
        hit_tp = False
        is_amb = False
        exit_px = pos["sl_px"]
        exit_reason = "SL_HIT"

        be_pct_floor = float(pos.get("be_min_profit_pct", 0.0))
        be_offset = max(rd * 0.10, pos["entry_px"] * be_pct_floor)
        exit_ts_actual = ts
        for b_ts, b_hi, b_lo, b_cl in ltf_15m_bars:
            if side == "LONG":
                if b_hi > pos["mfe_px"]:
                    pos["mfe_px"] = b_hi
                if b_lo < pos["mae_px"]:
                    pos["mae_px"] = b_lo
                if strict_15m_sl:
                    hit_sl_b = b_lo <= pos["sl_px"]
                    hit_tp_b = b_hi >= pos["tp_px"]
                    if hit_sl_b or hit_tp_b:
                        hit_sl = hit_sl_b
                        hit_tp = hit_tp_b
                        is_amb = hit_sl_b and hit_tp_b
                        exit_px = pos["sl_px"] if hit_sl_b else pos["tp_px"]
                        exit_reason = ("PROFIT_LOCK_40" if pos.get("s3_active") else ("BREAKEVEN_LOCK" if pos.get("be_active") else "SL_HIT")) if hit_sl_b else "TP_HIT"
                        exit_ts_actual = int(b_ts)
                        break
                elif not pos.get("be_active"):
                    hit_hard = b_lo <= hard_sl
                    hit_tp_b = b_hi >= pos["tp_px"]
                    hit_close_sl = b_cl <= pos["sl_px"]
                    if hit_hard:
                        hit_sl = True
                        exit_px = hard_sl
                        exit_reason = "SL_HIT"
                        is_amb = hit_tp_b
                        exit_ts_actual = int(b_ts)
                        break
                    if hit_tp_b:
                        hit_tp = True
                        exit_px = pos["tp_px"]
                        exit_reason = "TP_HIT"
                        exit_ts_actual = int(b_ts)
                        break
                    if hit_close_sl:
                        hit_sl = True
                        exit_px = b_cl
                        exit_reason = "SL_HIT"
                        exit_ts_actual = int(b_ts)
                        break
                else:
                    hit_sl_b = b_lo <= pos["sl_px"]
                    hit_tp_b = b_hi >= pos["tp_px"]
                    if hit_sl_b or hit_tp_b:
                        hit_sl = hit_sl_b
                        hit_tp = hit_tp_b
                        is_amb = hit_sl_b and hit_tp_b
                        exit_px = pos["sl_px"] if hit_sl_b else pos["tp_px"]
                        exit_reason = ("PROFIT_LOCK_40" if pos.get("s3_active") else "BREAKEVEN_LOCK") if hit_sl_b else "TP_HIT"
                        exit_ts_actual = int(b_ts)
                        break
                fav_max = pos["mfe_px"] - pos["entry_px"]
                if rd > 0 and be_r > 0 and not pos.get("be_active") and fav_max >= rd * be_r:
                    pos["sl_px"] = max(pos["sl_px"], pos["entry_px"] + be_offset)
                    pos["be_active"] = True
                if rd > 0 and s3_trig > 0 and s3_lock > 0 and tp_dist > 0 and not pos.get("s3_active") and fav_max >= tp_dist * s3_trig:
                    pos["sl_px"] = max(pos["sl_px"], pos["entry_px"] + tp_dist * s3_lock)
                    pos["be_active"] = True
                    pos["s3_active"] = True
                if strict_15m_sl and tr_m > 0 and b_cl > 0 and not np.isnan(atr_v):
                    cand = b_cl - atr_v * tr_m
                    if cand > pos["sl_px"]:
                        pos["sl_px"] = cand
                        if pos["sl_px"] > pos["entry_px"]:
                            pos["be_active"] = True
            else:
                if b_lo < pos["mfe_px"]:
                    pos["mfe_px"] = b_lo
                if b_hi > pos["mae_px"]:
                    pos["mae_px"] = b_hi
                if strict_15m_sl:
                    hit_sl_b = b_hi >= pos["sl_px"]
                    hit_tp_b = b_lo <= pos["tp_px"]
                    if hit_sl_b or hit_tp_b:
                        hit_sl = hit_sl_b
                        hit_tp = hit_tp_b
                        is_amb = hit_sl_b and hit_tp_b
                        exit_px = pos["sl_px"] if hit_sl_b else pos["tp_px"]
                        exit_reason = ("PROFIT_LOCK_40" if pos.get("s3_active") else ("BREAKEVEN_LOCK" if pos.get("be_active") else "SL_HIT")) if hit_sl_b else "TP_HIT"
                        exit_ts_actual = int(b_ts)
                        break
                elif not pos.get("be_active"):
                    hit_hard = b_hi >= hard_sl
                    hit_tp_b = b_lo <= pos["tp_px"]
                    hit_close_sl = b_cl >= pos["sl_px"]
                    if hit_hard:
                        hit_sl = True
                        exit_px = hard_sl
                        exit_reason = "SL_HIT"
                        is_amb = hit_tp_b
                        exit_ts_actual = int(b_ts)
                        break
                    if hit_tp_b:
                        hit_tp = True
                        exit_px = pos["tp_px"]
                        exit_reason = "TP_HIT"
                        exit_ts_actual = int(b_ts)
                        break
                    if hit_close_sl:
                        hit_sl = True
                        exit_px = b_cl
                        exit_reason = "SL_HIT"
                        exit_ts_actual = int(b_ts)
                        break
                else:
                    hit_sl_b = b_hi >= pos["sl_px"]
                    hit_tp_b = b_lo <= pos["tp_px"]
                    if hit_sl_b or hit_tp_b:
                        hit_sl = hit_sl_b
                        hit_tp = hit_tp_b
                        is_amb = hit_sl_b and hit_tp_b
                        exit_px = pos["sl_px"] if hit_sl_b else pos["tp_px"]
                        exit_reason = ("PROFIT_LOCK_40" if pos.get("s3_active") else "BREAKEVEN_LOCK") if hit_sl_b else "TP_HIT"
                        exit_ts_actual = int(b_ts)
                        break
                fav_max = pos["entry_px"] - pos["mfe_px"]
                if rd > 0 and be_r > 0 and not pos.get("be_active") and fav_max >= rd * be_r:
                    pos["sl_px"] = min(pos["sl_px"], pos["entry_px"] - be_offset)
                    pos["be_active"] = True
                if rd > 0 and s3_trig > 0 and s3_lock > 0 and tp_dist > 0 and not pos.get("s3_active") and fav_max >= tp_dist * s3_trig:
                    pos["sl_px"] = min(pos["sl_px"], pos["entry_px"] - tp_dist * s3_lock)
                    pos["be_active"] = True
                    pos["s3_active"] = True
                if strict_15m_sl and tr_m > 0 and b_cl > 0 and not np.isnan(atr_v):
                    cand = b_cl + atr_v * tr_m
                    if cand < pos["sl_px"]:
                        pos["sl_px"] = cand
                        if pos["sl_px"] < pos["entry_px"]:
                            pos["be_active"] = True

        if not hit_sl and not hit_tp:
            return False, wallet, peak_wallet, max_dd_inr, max_dd_pct
        ts_exit = exit_ts_actual
        # Fall through to shared trade close accounting below using exit_px, exit_reason, is_amb
    else:
        if side == "LONG":
            if hi > pos["mfe_px"]:
                pos["mfe_px"] = hi
            if lo < pos["mae_px"]:
                pos["mae_px"] = lo
            hit_sl = lo <= pos["sl_px"]
            hit_tp = hi >= pos["tp_px"]
        else:
            if lo < pos["mfe_px"]:
                pos["mfe_px"] = lo
            if hi > pos["mae_px"]:
                pos["mae_px"] = hi
            hit_sl = hi >= pos["sl_px"]
            hit_tp = lo <= pos["tp_px"]

        if not hit_sl and not hit_tp:
            be_r = float(pos.get("be_trigger_r", 0.0))
            tr_m = float(pos.get("trail_atr_mult", 0.0))
            s3_trig = float(pos.get("stage3_tp_trig", 0.0))
            s3_lock = float(pos.get("stage3_tp_lock", 0.0))
            rd = float(pos.get("risk_dist", 0.0))
            tp_dist = abs(float(pos["tp_px"]) - float(pos["entry_px"]))
            if rd > 0 and (be_r > 0 or tr_m > 0 or (s3_trig > 0 and s3_lock > 0)):
                be_offset = max(rd * 0.10, pos["entry_px"] * float(pos.get("be_min_profit_pct", 0.0)))
                if side == "LONG":
                    fav_max = pos["mfe_px"] - pos["entry_px"]
                    if be_r > 0 and not pos.get("be_active") and fav_max >= rd * be_r:
                        pos["sl_px"] = max(pos["sl_px"], pos["entry_px"] + be_offset)
                        pos["be_active"] = True
                    if s3_trig > 0 and s3_lock > 0 and tp_dist > 0 and not pos.get("s3_active") and fav_max >= tp_dist * s3_trig:
                        pos["sl_px"] = max(pos["sl_px"], pos["entry_px"] + tp_dist * s3_lock)
                        pos["be_active"] = True
                        pos["s3_active"] = True
                    if tr_m > 0 and cl > 0 and not np.isnan(atr_v):
                        cand = cl - atr_v * tr_m
                        if cand > pos["sl_px"]:
                            pos["sl_px"] = cand
                            if pos["sl_px"] > pos["entry_px"]:
                                pos["be_active"] = True
                else:
                    fav_max = pos["entry_px"] - pos["mfe_px"]
                    if be_r > 0 and not pos.get("be_active") and fav_max >= rd * be_r:
                        pos["sl_px"] = min(pos["sl_px"], pos["entry_px"] - be_offset)
                        pos["be_active"] = True
                    if s3_trig > 0 and s3_lock > 0 and tp_dist > 0 and not pos.get("s3_active") and fav_max >= tp_dist * s3_trig:
                        pos["sl_px"] = min(pos["sl_px"], pos["entry_px"] - tp_dist * s3_lock)
                        pos["be_active"] = True
                        pos["s3_active"] = True
                    if tr_m > 0 and cl > 0 and not np.isnan(atr_v):
                        cand = cl + atr_v * tr_m
                        if cand < pos["sl_px"]:
                            pos["sl_px"] = cand
                            if pos["sl_px"] < pos["entry_px"]:
                                pos["be_active"] = True
            return False, wallet, peak_wallet, max_dd_inr, max_dd_pct

        is_amb = hit_sl and hit_tp
        exit_px = pos["sl_px"] if hit_sl else pos["tp_px"]
        exit_reason = ("PROFIT_LOCK_40" if pos.get("s3_active") else ("BREAKEVEN_LOCK" if pos.get("be_active") else "SL_HIT")) if hit_sl else "TP_HIT"
        ts_exit = ts

    hold_hrs = max(0.0, (ts_exit - pos["entry_ts"]) / 3_600_000.0)
    costs = compute_trade_costs(
        side=side,
        entry_price=pos["entry_px"],
        exit_price=exit_px,
        margin_inr=pos["margin_inr"],
        leverage=pos["leverage"],
        holding_hours=hold_hrs,
        cfg=acct_cfg,
        coin_symbol=sym,
    )
    cash_net = costs["cash_pnl_before_tax_inr"]
    tax_est = round(max(0.0, costs["raw_gross_pnl_inr"]) * 0.312, 2) if tax_per_trade_115bbh else 0.0
    wallet += cash_net
    eff_wallet = wallet - (sum(t["tax_estimate_inr"] for t in trades) + tax_est) if tax_per_trade_115bbh else wallet
    if eff_wallet > peak_wallet:
        peak_wallet = eff_wallet
    dd_inr = peak_wallet - eff_wallet
    dd_pct = (dd_inr / max(1.0, peak_wallet)) * 100.0
    if dd_inr > max_dd_inr:
        max_dd_inr = dd_inr
    if dd_pct > max_dd_pct:
        max_dd_pct = dd_pct

    mfe_pct = ((pos["mfe_px"] - pos["entry_px"]) / pos["entry_px"] * 100.0) if side == "LONG" else ((pos["entry_px"] - pos["mfe_px"]) / pos["entry_px"] * 100.0)
    mae_pct = ((pos["mae_px"] - pos["entry_px"]) / pos["entry_px"] * 100.0) if side == "LONG" else ((pos["entry_px"] - pos["mae_px"]) / pos["entry_px"] * 100.0)

    trades.append({
        "coin_symbol": sym,
        "trading_pair": f"B-{sym.replace('USDT', '')}_USDT",
        "strategy_id": pos["strategy_id"],
        "strategy_version": pos["version"],
        "timeframe": base_timeframe,
        "signal_candle_ts": pos["sig_ts"],
        "entry_ts": pos["entry_ts"],
        "entry_dt": datetime.fromtimestamp(pos["entry_ts"] / 1000.0, tz=timezone.utc).replace(tzinfo=None),
        "exit_ts": ts_exit,
        "exit_dt": datetime.fromtimestamp(ts_exit / 1000.0, tz=timezone.utc).replace(tzinfo=None),
        "side": side,
        "margin_inr": pos["margin_inr"],
        "leverage": pos["leverage"],
        "position_size_inr": costs["notional_inr"],
        "qty": pos["qty"],
        "entry_price": round(pos["entry_px"], 6),
        "exit_price": round(exit_px, 6),
        "stop_loss": round(pos["init_sl_px"], 6),
        "take_profit": round(pos["tp_px"], 6),
        "mfe_pct": round(mfe_pct, 3),
        "mae_pct": round(mae_pct, 3),
        "ltf_resolved": False,
        "is_ambiguous": is_amb,
        "exit_reason": exit_reason,
        "gross_pnl_inr": costs["raw_gross_pnl_inr"],
        "fee_inr": costs["fee_inr"],
        "gst_inr": costs["gst_inr"],
        "funding_inr": costs["funding_inr"],
        "slippage_inr": costs["slippage_inr"],
        "tds_withheld_inr": costs["tds_withheld_inr"],
        "tax_estimate_inr": tax_est,
        "net_pnl_inr": round(cash_net, 2),
        "indicators_json": pos["ind_json"],
        "is_simulated": True,
        "wallet_after": round(eff_wallet, 2),
    })
    del open_positions[sym]
    last_exit_ts[sym] = ts
    return True, wallet, peak_wallet, max_dd_inr, max_dd_pct


def get_eligible_coins_best_strategies(timeframe: str = "4h", prioritize_net: bool = False) -> Dict[str, Dict[str, Any]]:
    """Fetch each eligible coin's top OOS-validated strategy (or best available on preferred TF)."""
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT symbol FROM coins WHERE is_eligible=1 ORDER BY avg_daily_vol_usdt DESC")
            eligible = [r[0] for r in cur.fetchall()]

            chosen: Dict[str, Dict[str, Any]] = {}
            order_expr = "oe.net_profit_inr DESC, oe.composite_score DESC" if prioritize_net else "(s.timeframe = %s) DESC, oe.composite_score DESC"
            for sym in eligible:
                sql = (
                    f"""
                    SELECT s.strategy_id, s.timeframe, s.version, sp.params_json, oe.composite_score
                    FROM strategies s
                    JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id
                    JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id
                    WHERE s.coin_symbol = %s
                      AND oe.split_type = 'OUT_OF_SAMPLE'
                      AND oe.walk_forward_pass = 1
                      AND s.status IN ('VALIDATED', 'PAPER_ACTIVE')
                    ORDER BY {order_expr}
                    LIMIT 1
                    """
                )
                cur.execute(sql, (sym,) if prioritize_net else (sym, timeframe))
                row = cur.fetchone()
                if row:
                    chosen[sym] = {
                        "strategy_id": row[0],
                        "timeframe": row[1],
                        "version": int(row[2]),
                        "params": json.loads(row[3]),
                        "oos_score": float(row[4]),
                    }
            return chosen
    finally:
        conn.close()


def run_20coin_portfolio_backtest(
    base_timeframe: str = "4h",
    compounding: bool = True,
    max_margin_cap: float = 100000.0,
    max_slots: int = 4,
    risk_cap_pct: float = 0.025,
    use_shield_2: bool = True,
    use_shield_3: bool = False,
    fixed_margin_inr: float = 0.0,
    fixed_leverage: float = 0.0,
) -> Dict[str, Any]:
    coin_strats = get_eligible_coins_best_strategies(timeframe=base_timeframe)
    if not coin_strats:
        return {"error": "No OOS-validated strategies found for eligible coins."}

    btc4 = compute_full_indicators(load_candles("BTCUSDT", "4h", prefer_db=True))
    btc4_atr_map = btc4.set_index("timestamp")["atr_pct"].to_dict()

    coin_frames: Dict[str, Dict[str, Any]] = {}
    all_timestamps = set()
    cols_needed = [
        "open", "high", "low", "close", "rsi", "atr", "adx", "vol_ratio",
        "ema_fast", "ema_mid", "ema_trend", "upper_wick_pct", "lower_wick_pct",
        "donchian_high_20", "donchian_low_20", "macd_hist",
    ]
    for sym, cfg in coin_strats.items():
        df = load_candles(sym, base_timeframe, prefer_db=True)
        if len(df) < 220:
            continue
        p = cfg["params"]
        ind = compute_full_indicators(
            df,
            ema_fast=int(p.get("ema_fast", 9)),
            ema_mid=int(p.get("ema_mid", 21)),
            ema_slow=int(p.get("ema_slow", 50)),
            ema_trend=int(p.get("ema_trend", 200)),
            rsi_period=int(p.get("rsi_period", 14)),
        ).iloc[205:].reset_index(drop=True)
        ts_list = ind["timestamp"].to_numpy(dtype=np.int64)
        all_timestamps.update(ts_list.tolist())
        arr = {c: ind[c].to_numpy(dtype=np.float64) for c in cols_needed}
        coin_frames[sym] = {
            "ts": ts_list,
            "arr": arr,
            "ts_to_idx": {int(t): idx for idx, t in enumerate(ts_list)},
            "cfg": cfg,
        }

    timeline = sorted(all_timestamps)
    if not timeline:
        return {"error": "Empty timeline."}

    wallet = float(ACCOUNTING_CONFIG.starting_capital_inr)
    peak_wallet = wallet
    max_dd_inr = 0.0
    max_dd_pct = 0.0

    open_positions: Dict[str, Dict[str, Any]] = {}
    last_exit_ts: Dict[str, int] = {}
    trades: List[Dict[str, Any]] = []
    cap_limit = max_margin_cap if compounding else 10000.0

    for ts in timeline:
        # 1. Manage open positions at bar ts
        for sym in list(open_positions.keys()):
            cdata = coin_frames[sym]
            idx = cdata["ts_to_idx"].get(ts)
            if idx is None:
                continue
            a = cdata["arr"]
            _, wallet, peak_wallet, max_dd_inr, max_dd_pct = _try_bar_exit(
                sym, float(a["high"][idx]), float(a["low"][idx]), ts, base_timeframe,
                open_positions, last_exit_ts, trades, wallet, peak_wallet, max_dd_inr, max_dd_pct,
            )

        if len(open_positions) >= max_slots or wallet < 1500.0:
            continue

        # Shield 2 Gates: avoid 12:00-16:00 IST chop & dead BTC ATR < 0.8%
        if use_shield_2:
            ist_hr = (((ts // 1000) + 19800) % 86400) // 3600
            if 12 <= ist_hr < 16:
                continue
            if float(btc4_atr_map.get(ts - 14_400_000, 1.0)) < 0.8:
                continue

        avail_margin = wallet - sum(p["margin_inr"] for p in open_positions.values())
        if avail_margin < 1000.0:
            continue

        for sym, cdata in coin_frames.items():
            if len(open_positions) >= max_slots:
                break
            if sym in open_positions or ts - last_exit_ts.get(sym, 0) < 8 * 3_600_000:
                continue

            idx = cdata["ts_to_idx"].get(ts)
            if idx is None or idx < 1:
                continue

            a = cdata["arr"]
            k = idx - 1
            p = cdata["cfg"]["params"]

            rsi_v = float(a["rsi"][k])
            atr_v = float(a["atr"][k])
            adx_v = float(a["adx"][k])
            vol_v = float(a["vol_ratio"][k])
            min_adx = max(float(p.get("min_adx", 18.0)), 20.5 if use_shield_2 else 0.0)
            if np.isnan(rsi_v) or np.isnan(atr_v) or atr_v <= 0 or adx_v < min_adx or vol_v < float(p.get("min_vol_ratio", 1.1)):
                continue
            if use_shield_3 and 1.2 < vol_v <= 1.5:
                continue

            o_prev = float(a["open"][k])
            hi_prev = float(a["high"][k])
            lo_prev = float(a["low"][k])
            c_prev = float(a["close"][k])
            if use_shield_3 and (abs(c_prev - o_prev) / max(1e-9, hi_prev - lo_prev)) < 0.25:
                continue
            uw = float(a["upper_wick_pct"][k])
            lw = float(a["lower_wick_pct"][k])
            et = float(a["ema_trend"][k])
            ef = float(a["ema_fast"][k])
            em = float(a["ema_mid"][k])
            max_w = float(p.get("max_wick_ratio", 0.45))
            use_200 = bool(p.get("use_ema200", True))

            fam = p.get("family", "EMA_RSI_PULLBACK")
            sig_side = None
            if fam == "DONCHIAN_BREAKOUT":
                dh = float(a["donchian_high_20"][k])
                dl = float(a["donchian_low_20"][k])
                if not np.isnan(dh) and c_prev > dh and p["rsi_long_min"] <= rsi_v <= p["rsi_long_max"] and (not use_200 or c_prev > et) and uw <= max_w:
                    sig_side = "LONG"
                elif not np.isnan(dl) and c_prev < dl and p["rsi_short_min"] <= rsi_v <= p["rsi_short_max"] and (not use_200 or c_prev < et) and lw <= max_w:
                    sig_side = "SHORT"
            elif fam == "MEAN_REVERSION_RSI":
                if (not use_200 or c_prev > et) and p["rsi_long_min"] <= rsi_v <= p["rsi_long_max"] and lw <= max_w:
                    sig_side = "LONG"
                elif (not use_200 or c_prev < et) and p["rsi_short_min"] <= rsi_v <= p["rsi_short_max"] and uw <= max_w:
                    sig_side = "SHORT"
            else:
                bull = (ef > em) and (c_prev >= em * 0.992) and (not use_200 or c_prev > et)
                bear = (ef < em) and (c_prev <= em * 1.008) and (not use_200 or c_prev < et)
                if p.get("use_macd_confirm", False):
                    bull = bull and float(a["macd_hist"][k]) > 0
                    bear = bear and float(a["macd_hist"][k]) < 0
                if bull and p["rsi_long_min"] <= rsi_v <= p["rsi_long_max"] and uw <= max_w:
                    sig_side = "LONG"
                elif bear and p["rsi_short_min"] <= rsi_v <= p["rsi_short_max"] and lw <= max_w:
                    sig_side = "SHORT"

            sm = p.get("side_mode", "BOTH")
            if sm == "LONG_ONLY" and sig_side == "SHORT": sig_side = None
            elif sm == "SHORT_ONLY" and sig_side == "LONG": sig_side = None
            if not sig_side:
                continue

            if sum(1 for op in open_positions.values() if op["side"] == sig_side) >= max(2, max_slots - 1):
                continue

            entry_px = float(a["open"][idx])
            if entry_px <= 0:
                continue
            raw_sl = (atr_v * float(p.get("atr_sl_mult", 2.0))) if p.get("sl_mode") == "ATR" else (entry_px * float(p.get("sl_pct", 0.02)))
            risk_dist = max(entry_px * 0.005, min(entry_px * 0.06, raw_sl))
            rr = float(p.get("rr_ratio", 2.0))
            sl_px = entry_px - risk_dist if sig_side == "LONG" else entry_px + risk_dist
            tp_px = entry_px + risk_dist * rr if sig_side == "LONG" else entry_px - risk_dist * rr

            if fixed_leverage > 0:
                lev = float(fixed_leverage)
            else:
                lev = min(float(p.get("leverage", 3.0)), RISK_CONFIG.max_leverage_cap)
            if fixed_margin_inr > 0:
                margin_inr = round(min(float(fixed_margin_inr), avail_margin), 2)
            else:
                sl_pct = risk_dist / entry_px
                risk_cap_m = (wallet * risk_cap_pct) / max(1e-6, sl_pct * lev)
                margin_inr = round(min(wallet * 0.25, avail_margin, cap_limit, risk_cap_m), 2)
            if margin_inr < 500.0:
                continue

            open_positions[sym] = {
                "side": sig_side,
                "strategy_id": cdata["cfg"]["strategy_id"],
                "version": cdata["cfg"]["version"],
                "sig_ts": int(cdata["ts"][k]),
                "entry_ts": ts,
                "entry_px": entry_px,
                "sl_px": sl_px,
                "init_sl_px": sl_px,
                "tp_px": tp_px,
                "margin_inr": margin_inr,
                "leverage": lev,
                "qty": round((margin_inr * lev) / entry_px, 6),
                "mfe_px": entry_px,
                "mae_px": entry_px,
                "ind_json": json.dumps({"rsi": round(rsi_v, 2), "adx": round(adx_v, 2), "vol_ratio": round(vol_v, 2)}),
            }
            avail_margin -= margin_inr
            # Immediately check intra-bar SL/TP on entry candle itself (conservative SL-first)
            _, wallet, peak_wallet, max_dd_inr, max_dd_pct = _try_bar_exit(
                sym, float(a["high"][idx]), float(a["low"][idx]), ts, base_timeframe,
                open_positions, last_exit_ts, trades, wallet, peak_wallet, max_dd_inr, max_dd_pct,
            )

    metrics = _compute_summary_metrics(
        trades, ACCOUNTING_CONFIG.starting_capital_inr, wallet, max_dd_inr, max_dd_pct, ACCOUNTING_CONFIG
    )
    if fixed_margin_inr > 0 and use_shield_3:
        strat_tag = f"PORTFOLIO_SHIELD3_FIXED_{int(fixed_margin_inr)}_{int(fixed_leverage or 4)}X"
        lbl = f"Strategy 3: Shield 3 Loss-Cutter (Fixed ₹{int(fixed_margin_inr):,} × {int(fixed_leverage or 4)}x Lev | No 1.2-1.5x Vol + Body>=25%)"
    elif fixed_margin_inr > 0:
        strat_tag = f"PORTFOLIO_FIXED_{int(fixed_margin_inr)}_{int(fixed_leverage or 4)}X_SHIELD2"
        lbl = f"Strategy 2: 9.3-Year Fixed ₹{int(fixed_margin_inr):,} Margin × {int(fixed_leverage or 4)}x Lev (No Compounding + Shield 2)"
    else:
        strat_tag = "PORTFOLIO_COMPOUND_SHIELD2" if (compounding and use_shield_2) else "PORTFOLIO_20COINS_9Y"
        lbl = f"Strategy 1: 9.3-Year 20-Coin {'Compounding + Shield 2' if compounding else 'Fixed Cap'} ({base_timeframe})"
    run_id = persist_backtest_run(
        {"trades": trades, "forensics": [], "metrics": metrics},
        strategy_id=strat_tag,
        run_label=lbl,
        coin_symbol="20_COINS",
        timeframe=base_timeframe,
        initial_capital_inr=ACCOUNTING_CONFIG.starting_capital_inr,
    )
    return {"run_id": run_id, "coins_used": list(coin_frames.keys()), "metrics": metrics}


def get_eligible_coins_regime_strategies(timeframe: str = "4h") -> Dict[str, Dict[str, Any]]:
    """Fetch top OOS strategies per eligible coin across families for regime-adaptive switching."""
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT symbol FROM coins WHERE is_eligible=1 ORDER BY avg_daily_vol_usdt DESC")
            eligible = [r[0] for r in cur.fetchall()]
            out: Dict[str, Dict[str, Any]] = {}
            for sym in eligible:
                cur.execute(
                    """
                    SELECT s.strategy_id, s.timeframe, s.version, s.family, sp.params_json, oe.net_profit_inr, oe.composite_score
                    FROM strategies s
                    JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id
                    JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id
                    WHERE s.coin_symbol = %s AND oe.split_type = 'OUT_OF_SAMPLE'
                      AND oe.walk_forward_pass = 1 AND s.status IN ('VALIDATED', 'PAPER_ACTIVE')
                    ORDER BY oe.composite_score DESC, oe.net_profit_inr DESC
                    LIMIT 5
                    """,
                    (sym,),
                )
                rows = cur.fetchall()
                if not rows:
                    continue
                by_tf = {}
                for r in rows:
                    tf = r[1]
                    if tf != timeframe:
                        continue
                    cfg = {
                        "strategy_id": r[0], "timeframe": tf, "version": int(r[2]),
                        "family": r[3], "params": json.loads(r[4]), "oos_net": float(r[5]),
                    }
                    by_tf.setdefault("ALL", []).append(cfg)
                if by_tf.get("ALL"):
                    out[sym] = {"candidates": by_tf["ALL"]}
            return out
    finally:
        conn.close()


def run_adaptive_regime_portfolio(
    base_timeframe: str = "4h",
    fixed_margin_inr: float = 7500.0,
    fixed_leverage: float = 10.0,
    max_slots: int = 8,
    compounding: bool = False,
    max_margin_cap: float = 150000.0,
    risk_cap_pct: float = 0.025,
    strict_btc_align: bool = False,
    be_trigger_r: float = 0.0,
    max_adx: float = 999.0,
    exclude_coins: Tuple[str, ...] = (),
    strategy_id_tag: str = "PORTFOLIO_STRICT7500_10X_SWITCH_10L",
    run_label_str: str = "Strategy 4: Strict ₹7,500 Margin × 10x | 20-Coin Regime Switch + Shield 3 (Audited)",
) -> Dict[str, Any]:
    """
    Adaptive Regime-Switching Portfolio across 20 clean coins with Shield 2 + Shield 3
    and optional Loss-Cutter Shield 4 (Strict BTC Align, ADX ceiling, BE Lock, Exclude Bleeders).
    """
    regime_pool = get_eligible_coins_regime_strategies(timeframe=base_timeframe)
    if not regime_pool:
        return {"error": "No OOS candidates found."}

    btc4 = compute_full_indicators(load_candles("BTCUSDT", "4h", prefer_db=True))
    btc4_atr_map = btc4.set_index("timestamp")["atr_pct"].to_dict()
    btc4_bull_map = (btc4["close"] > btc4["ema_trend"]).set_axis(btc4["timestamp"]).to_dict()

    coin_frames: Dict[str, Dict[str, Any]] = {}
    all_timestamps = set()
    cols_needed = [
        "open", "high", "low", "close", "rsi", "atr", "adx", "vol_ratio",
        "ema_fast", "ema_mid", "ema_trend", "upper_wick_pct", "lower_wick_pct",
        "donchian_high_20", "donchian_low_20", "macd_hist",
    ]
    for sym, pool in regime_pool.items():
        df = load_candles(sym, base_timeframe, prefer_db=True)
        if len(df) < 220:
            continue
        cands = pool["candidates"]
        p0 = cands[0]["params"]
        ind = compute_full_indicators(
            df, ema_fast=int(p0.get("ema_fast", 9)), ema_mid=int(p0.get("ema_mid", 21)),
            ema_slow=int(p0.get("ema_slow", 50)), ema_trend=int(p0.get("ema_trend", 200)),
            rsi_period=int(p0.get("rsi_period", 14)),
        ).iloc[205:].reset_index(drop=True)
        ts_list = ind["timestamp"].to_numpy(dtype=np.int64)
        all_timestamps.update(ts_list.tolist())
        coin_frames[sym] = {
            "ts": ts_list, "arr": {c: ind[c].to_numpy(dtype=np.float64) for c in cols_needed},
            "ts_to_idx": {int(t): idx for idx, t in enumerate(ts_list)}, "cands": cands,
        }

    timeline = sorted(all_timestamps)
    wallet = float(ACCOUNTING_CONFIG.starting_capital_inr)
    peak_wallet = wallet
    max_dd_inr = 0.0
    max_dd_pct = 0.0
    open_positions: Dict[str, Dict[str, Any]] = {}
    last_exit_ts: Dict[str, int] = {}
    trades: List[Dict[str, Any]] = []

    for ts in timeline:
        for sym in list(open_positions.keys()):
            cdata = coin_frames[sym]
            idx = cdata["ts_to_idx"].get(ts)
            if idx is None:
                continue
            a = cdata["arr"]
            _, wallet, peak_wallet, max_dd_inr, max_dd_pct = _try_bar_exit(
                sym, float(a["high"][idx]), float(a["low"][idx]), ts, base_timeframe,
                open_positions, last_exit_ts, trades, wallet, peak_wallet, max_dd_inr, max_dd_pct,
                cl=float(a["close"][idx]), atr_v=float(a["atr"][idx]),
            )

        if len(open_positions) >= max_slots or wallet < 1500.0:
            continue
        ist_hr = (((ts // 1000) + 19800) % 86400) // 3600
        if 12 <= ist_hr < 16:
            continue
        if float(btc4_atr_map.get(ts - 14_400_000, 1.0)) < 0.8:
            continue
        btc_is_bull = bool(btc4_bull_map.get(ts - 14_400_000, True))
        avail_margin = wallet - sum(p["margin_inr"] for p in open_positions.values())
        if avail_margin < 1500.0:
            continue

        for sym, cdata in coin_frames.items():
            if len(open_positions) >= max_slots:
                break
            if sym in exclude_coins or sym in open_positions or ts - last_exit_ts.get(sym, 0) < 8 * 3_600_000:
                continue
            idx = cdata["ts_to_idx"].get(ts)
            if idx is None or idx < 1:
                continue
            a, k = cdata["arr"], idx - 1
            rsi_v, atr_v, adx_v, vol_v = float(a["rsi"][k]), float(a["atr"][k]), float(a["adx"][k]), float(a["vol_ratio"][k])
            if np.isnan(rsi_v) or np.isnan(atr_v) or atr_v <= 0 or adx_v < 20.5 or adx_v > max_adx:
                continue
            if 1.2 < vol_v <= 1.5:
                continue
            o_p, hi_p, lo_p, c_prev = float(a["open"][k]), float(a["high"][k]), float(a["low"][k]), float(a["close"][k])
            if (abs(c_prev - o_p) / max(1e-9, hi_p - lo_p)) < 0.25:
                continue

            chosen_cfg, sig_side = None, None
            for cfg in cdata["cands"]:
                s = _eval_candidate_signal(cfg, a, k)
                if not s:
                    continue
                if strict_btc_align:
                    if (btc_is_bull and s == "LONG") or (not btc_is_bull and s == "SHORT"):
                        chosen_cfg, sig_side = cfg, s
                        break
                elif (btc_is_bull and s == "LONG") or (not btc_is_bull and s == "SHORT") or adx_v >= 28.0:
                    chosen_cfg, sig_side = cfg, s
                    break
            if not sig_side or not chosen_cfg:
                continue
            if sum(1 for op in open_positions.values() if op["side"] == sig_side) >= max(2, max_slots - 1):
                continue

            entry_px = float(a["open"][idx])
            if entry_px <= 0:
                continue
            p = chosen_cfg["params"]
            raw_sl = (atr_v * float(p.get("atr_sl_mult", 2.0))) if p.get("sl_mode") == "ATR" else (entry_px * float(p.get("sl_pct", 0.02)))
            risk_dist = max(entry_px * 0.005, min(entry_px * 0.06, raw_sl))
            rr = float(p.get("rr_ratio", 2.0))
            sl_px = entry_px - risk_dist if sig_side == "LONG" else entry_px + risk_dist
            tp_px = entry_px + risk_dist * rr if sig_side == "LONG" else entry_px - risk_dist * rr
            lev = float(fixed_leverage) if fixed_leverage > 0 else min(float(p.get("leverage", 3.0)), RISK_CONFIG.max_leverage_cap)
            if not compounding and fixed_margin_inr > 0:
                margin_inr = round(min(float(fixed_margin_inr), avail_margin), 2)
            else:
                sl_pct = risk_dist / entry_px
                risk_cap_m = (wallet * risk_cap_pct) / max(1e-6, sl_pct * lev)
                margin_inr = round(min(wallet * 0.25, avail_margin, max_margin_cap, risk_cap_m), 2)
            if margin_inr < 1000.0:
                continue
            open_positions[sym] = {
                "side": sig_side, "strategy_id": chosen_cfg["strategy_id"], "version": chosen_cfg["version"],
                "sig_ts": int(cdata["ts"][k]), "entry_ts": ts, "entry_px": entry_px,
                "sl_px": sl_px, "init_sl_px": sl_px, "tp_px": tp_px, "risk_dist": risk_dist,
                "be_trigger_r": float(be_trigger_r), "trail_atr_mult": 0.0, "be_active": False,
                "margin_inr": margin_inr, "leverage": lev, "qty": round((margin_inr * lev) / entry_px, 6),
                "mfe_px": entry_px, "mae_px": entry_px,
                "ind_json": json.dumps({"rsi": round(rsi_v, 2), "adx": round(adx_v, 2), "vol_ratio": round(vol_v, 2), "regime_bull": btc_is_bull}),
            }
            avail_margin -= margin_inr
            # Immediately check intra-bar SL/TP on entry candle itself (conservative SL-first)
            _, wallet, peak_wallet, max_dd_inr, max_dd_pct = _try_bar_exit(
                sym, float(a["high"][idx]), float(a["low"][idx]), ts, base_timeframe,
                open_positions, last_exit_ts, trades, wallet, peak_wallet, max_dd_inr, max_dd_pct,
                cl=float(a["close"][idx]), atr_v=float(a["atr"][idx]),
            )

    metrics = _compute_summary_metrics(trades, ACCOUNTING_CONFIG.starting_capital_inr, wallet, max_dd_inr, max_dd_pct, ACCOUNTING_CONFIG)
    run_id = persist_backtest_run(
        {"trades": trades, "forensics": [], "metrics": metrics},
        strategy_id=strategy_id_tag,
        run_label=run_label_str,
        coin_symbol=f"{len(coin_frames) - len([c for c in exclude_coins if c in coin_frames])}_COINS" if exclude_coins else "20_COINS",
        timeframe=base_timeframe, initial_capital_inr=ACCOUNTING_CONFIG.starting_capital_inr,
    )
    return {"run_id": run_id, "coins_used": list(coin_frames.keys()), "metrics": metrics}


INDIVIDUAL_115BBH_ELITE_IDS = (
    "STRAT_AAVEUSDT_4H_54B1C634",
    "STRAT_ADAUSDT_4H_150C8DEE",
    "STRAT_FETUSDT_4H_5D8684E7",
    "STRAT_AVAXUSDT_4H_786AA2A4",
    "STRAT_SUIUSDT_4H_357258FD",
    "STRAT_LTCUSDT_4H_F4688F24",
    "STRAT_TAOUSDT_4H_CD03B27E",
)


def run_individual_115bbh_portfolio(
    base_timeframe: str = "4h",
    fixed_margin_inr: float = 5000.0,
    fixed_leverage: float = 4.0,
    max_slots: int = 4,
) -> Dict[str, Any]:
    """
    Strategy 5: Individual Sec 115BBH Safe Portfolio (₹5,000 × 4x | 7 High-WR 4h Coins).
    - Designed for Individual Indian VDA Sec 115BBH tax (31.2% on every winning trade, ZERO loss offset).
    - Wallet-safe sizing: strict ₹5,000 fixed margin × 4x lev, max 4 slots (₹20k max margin on ₹30k wallet).
    - Drops low-WR tax-bleeding churners and enforces causal breakeven/trailing + entry-bar SL checks.
    """
    vda_cfg = AccountingConfig(tax_model="VDA_115BBH", effective_slab_rate=0.312)
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT s.strategy_id, s.coin_symbol, s.timeframe, s.version, s.family, sp.params_json
                FROM strategies s
                JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id
                JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id
                WHERE oe.split_type = 'OUT_OF_SAMPLE'
                  AND s.strategy_id IN %s
                ORDER BY oe.profit_factor DESC
                """,
                (INDIVIDUAL_115BBH_ELITE_IDS,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        return {"error": "No Strategy 5 elite candidates found in DB."}

    cols_needed = [
        "open", "high", "low", "close", "rsi", "atr", "adx", "vol_ratio",
        "ema_fast", "ema_mid", "ema_trend", "upper_wick_pct", "lower_wick_pct",
        "donchian_high_20", "donchian_low_20", "macd_hist",
    ]
    cands_by_coin: Dict[str, List[Dict[str, Any]]] = {}
    all_timestamps = set()
    for sid, sym, tf, ver, fam, pjson in rows:
        p = json.loads(pjson)
        df = load_candles(sym, tf, prefer_db=True)
        if len(df) < 220:
            continue
        ind = compute_full_indicators(
            df,
            ema_fast=int(p.get("ema_fast", 9)),
            ema_mid=int(p.get("ema_mid", 21)),
            ema_slow=int(p.get("ema_slow", 50)),
            ema_trend=int(p.get("ema_trend", 200)),
            rsi_period=int(p.get("rsi_period", 14)),
        ).iloc[205:].reset_index(drop=True)
        ts_list = ind["timestamp"].to_numpy(dtype=np.int64)
        all_timestamps.update(ts_list.tolist())
        cands_by_coin.setdefault(sym, []).append({
            "strategy_id": sid,
            "timeframe": tf,
            "version": int(ver),
            "family": fam,
            "params": p,
            "ts": ts_list,
            "arr": {col: ind[col].to_numpy(dtype=np.float64) for col in cols_needed},
            "ts_to_idx": {int(t): i for i, t in enumerate(ts_list)},
        })

    timeline = sorted(all_timestamps)
    wallet = float(ACCOUNTING_CONFIG.starting_capital_inr)
    peak_wallet = wallet
    max_dd_inr = 0.0
    max_dd_pct = 0.0
    open_positions: Dict[str, Dict[str, Any]] = {}
    last_exit_ts: Dict[str, int] = {}
    trades: List[Dict[str, Any]] = []

    for ts in timeline:
        for sym in list(open_positions.keys()):
            pos = open_positions[sym]
            cfg = pos["cfg"]
            idx = cfg["ts_to_idx"].get(ts)
            if idx is None:
                continue
            a = cfg["arr"]
            _, wallet, peak_wallet, max_dd_inr, max_dd_pct = _try_bar_exit(
                sym, float(a["high"][idx]), float(a["low"][idx]), ts, cfg["timeframe"],
                open_positions, last_exit_ts, trades, wallet, peak_wallet, max_dd_inr, max_dd_pct,
                cl=float(a["close"][idx]), atr_v=float(a["atr"][idx]),
                acct_cfg=vda_cfg, tax_per_trade_115bbh=True,
            )

        cum_tax = sum(t["tax_estimate_inr"] for t in trades)
        eff_wallet = wallet - cum_tax
        if len(open_positions) >= max_slots or eff_wallet < fixed_margin_inr:
            continue
        avail_margin = eff_wallet - sum(p["margin_inr"] for p in open_positions.values())
        if avail_margin < fixed_margin_inr:
            continue

        for sym, cands in cands_by_coin.items():
            if len(open_positions) >= max_slots or sym in open_positions:
                continue
            cd_ms = int(cands[0]["params"].get("cooldown_bars", 2)) * 14_400_000
            if ts - last_exit_ts.get(sym, 0) < cd_ms:
                continue

            chosen_cfg, sig_side, chosen_idx = None, None, None
            for cfg in cands:
                idx = cfg["ts_to_idx"].get(ts)
                if idx is None or idx < 1:
                    continue
                s = _eval_candidate_signal(cfg, cfg["arr"], idx - 1)
                if s:
                    chosen_cfg, sig_side, chosen_idx = cfg, s, idx
                    break
            if not chosen_cfg or not sig_side or avail_margin < fixed_margin_inr:
                continue

            a = chosen_cfg["arr"]
            k = chosen_idx - 1
            entry_px = float(a["open"][chosen_idx])
            atr_v = float(a["atr"][k])
            if entry_px <= 0:
                continue
            p = chosen_cfg["params"]
            raw_sl = (atr_v * float(p.get("atr_sl_mult", 2.0))) if p.get("sl_mode") == "ATR" else (entry_px * float(p.get("sl_pct", 0.02)))
            risk_dist = max(entry_px * 0.005, min(entry_px * 0.06, raw_sl))
            rr = float(p.get("rr_ratio", 2.0))
            sl_px = entry_px - risk_dist if sig_side == "LONG" else entry_px + risk_dist
            tp_px = entry_px + risk_dist * rr if sig_side == "LONG" else entry_px - risk_dist * rr
            margin_inr = round(min(float(fixed_margin_inr), avail_margin), 2)
            lev = float(fixed_leverage)

            open_positions[sym] = {
                "cfg": chosen_cfg, "side": sig_side, "strategy_id": chosen_cfg["strategy_id"], "version": chosen_cfg["version"],
                "sig_ts": int(chosen_cfg["ts"][k]), "entry_ts": ts, "entry_px": entry_px,
                "sl_px": sl_px, "init_sl_px": sl_px, "tp_px": tp_px, "risk_dist": risk_dist,
                "be_trigger_r": float(p.get("be_trigger_r", 0.0)), "trail_atr_mult": float(p.get("trail_atr_mult", 0.0)),
                "be_active": False, "margin_inr": margin_inr, "leverage": lev,
                "qty": round((margin_inr * lev) / entry_px, 6), "mfe_px": entry_px, "mae_px": entry_px,
                "ind_json": json.dumps({"rsi": round(float(a["rsi"][k]), 2), "adx": round(float(a["adx"][k]), 2), "vol_ratio": round(float(a["vol_ratio"][k]), 2), "tax_mode": "VDA_115BBH"}),
            }
            avail_margin -= margin_inr
            _, wallet, peak_wallet, max_dd_inr, max_dd_pct = _try_bar_exit(
                sym, float(a["high"][chosen_idx]), float(a["low"][chosen_idx]), ts, chosen_cfg["timeframe"],
                open_positions, last_exit_ts, trades, wallet, peak_wallet, max_dd_inr, max_dd_pct,
                cl=float(a["close"][chosen_idx]), atr_v=float(a["atr"][chosen_idx]),
                acct_cfg=vda_cfg, tax_per_trade_115bbh=True,
            )

    metrics = _compute_summary_metrics(trades, ACCOUNTING_CONFIG.starting_capital_inr, wallet, max_dd_inr, max_dd_pct, vda_cfg)
    run_id = persist_backtest_run(
        {"trades": trades, "forensics": [], "metrics": metrics},
        strategy_id="PORTFOLIO_INDIVIDUAL_115BBH_V1",
        run_label="Strategy 5: Individual Sec 115BBH Safe (₹5,000 × 4x | 7 Elite 4h Coins, 55%+ WR)",
        coin_symbol="7_ELITE_4H", timeframe=base_timeframe, initial_capital_inr=ACCOUNTING_CONFIG.starting_capital_inr,
    )
    return {"run_id": run_id, "coins_used": list(cands_by_coin.keys()), "metrics": metrics}


def run_super_30k_115bbh_portfolio(
    base_timeframe: str = "4h",
    starting_wallet: float = 30000.0,
    fixed_margin_inr: float = 7500.0,
    fixed_leverage: float = 10.0,
    max_slots: int = 3,
    max_entries_per_bar: int = 1,
    min_cand_wr: float = 55.0,
    min_cand_pf: float = 1.35,
    exclude_coins: Tuple[str, ...] = ("BNBUSDT", "XRPUSDT", "LINKUSDT"),
    rsi_short_floor: float = 0.0,
    rsi_long_ceil: float = 100.0,
    sort_by_score: bool = False,
    profit_scale_cap_inr: float = 0.0,
    sl_cap_pct: float = 0.06,
    rr_boost: float = 1.0,
    full_tp_on_tight_sl: bool = False,
    sort_cand_by_score: bool = False,
    scale_divisor: int = 0,
    clamp_coindcx_lev: bool = False,
    notional_equiv: bool = False,
    adx_max: float = 38.0,
    min_vol_ratio_port: float = 0.0,
    coin_min_sl_pct: Dict[str, float] = None,
    keep_orig_tp_be_on_floor: bool = False,
    exclude_strategy_ids: Tuple[str, ...] = (),
    stage3_tp_trig: float = 0.0,
    stage3_tp_lock: float = 0.0,
    compound_pct: float = 0.0,
    reserve_pct: float = 0.0,
    extra_coin_candidates: Dict[str, List[Dict[str, Any]]] = None,
    anti_whale_15m_sl: bool = False,
    strict_15m_sl: bool = False,
    sizing_mode: str = "FIXED_PCT",
    risk_per_trade_pct: float = 0.07,
    const_risk_margin_cap_pct: float = 0.35,
    be_min_profit_pct: float = 0.0,
    clamp_partial: bool = False,
    min_entry_margin_inr: float = 0.0,
    persist_run: bool = True,
    strategy_id_tag: str = "PORTFOLIO_SUPER_30K_115BBH_V1",
    run_label_str: str = "Strategy 7: Super ₹30K Sec 115BBH (Strict ₹7,500 × 10x × 3 Slots | Anti-Cluster + BTC 1h+4h)",
) -> Dict[str, Any]:
    """
    Strategy 7: ₹30,000 Fixed-Margin Sec 115BBH Anti-Cluster Portfolio (₹7,500 × 10x × 3 Slots).
    - Strict fixed ₹7,500 margin & 10x leverage (max ₹22,500 concurrent on ₹30,000 wallet, ₹7,500 reserve).
    - Prevents correlated multi-coin crashes via max 1 entry per 4h bar + BTC 4h & 1h dual confirmation.
    - Enforces 20 <= ADX <= 38, btc4_atr >= 0.8, and drops only IS (2017-2022) underperformers.
    """
    vda_cfg = AccountingConfig(tax_model="VDA_115BBH", effective_slab_rate=0.312)
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT s.strategy_id, s.coin_symbol, s.timeframe, s.version, s.family, sp.params_json,
                       oe.win_rate_pct, oe.profit_factor
                FROM strategies s
                JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id
                JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id
                JOIN coins c ON s.coin_symbol = c.symbol
                WHERE c.is_eligible = 1
                  AND oe.split_type = 'OUT_OF_SAMPLE'
                  AND oe.walk_forward_pass = 1
                  AND s.status IN ('VALIDATED', 'PAPER_ACTIVE')
                  AND oe.win_rate_pct >= %s
                  AND (oe.profit_factor >= %s OR (s.coin_symbol = 'BTCUSDT' AND oe.profit_factor >= 1.30))
                  AND oe.total_trades >= 12
                  AND s.timeframe = %s
                ORDER BY oe.win_rate_pct DESC, oe.profit_factor DESC
                """,
                (min_cand_wr, min_cand_pf, base_timeframe),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        return {"error": "No Strategy 7 high-WR OOS candidates found in DB."}

    btc4 = compute_full_indicators(load_candles("BTCUSDT", "4h", prefer_db=True))
    btc4_atr = btc4.set_index("timestamp")["atr_pct"].to_dict()
    btc4_bull = (btc4["close"] > btc4["ema_trend"]).set_axis(btc4["timestamp"]).to_dict()
    btc1 = compute_full_indicators(load_candles("BTCUSDT", "1h", prefer_db=True))
    btc1_bull = ((btc1["close"] > btc1["ema_mid"]) & (btc1["rsi"] >= 48)).set_axis(btc1["timestamp"]).to_dict()
    btc1_bear = ((btc1["close"] < btc1["ema_mid"]) & (btc1["rsi"] <= 52)).set_axis(btc1["timestamp"]).to_dict()

    cols_needed = [
        "open", "high", "low", "close", "rsi", "atr", "adx", "vol_ratio",
        "ema_fast", "ema_mid", "ema_trend", "upper_wick_pct", "lower_wick_pct",
        "donchian_high_20", "donchian_low_20", "macd_hist",
    ]
    streams: Dict[str, Dict[str, Any]] = {}
    all_ts = set()
    for sid, sym, tf, ver, fam, pjson, wr, pf in rows:
        if sym in exclude_coins or (exclude_strategy_ids and sid in exclude_strategy_ids):
            continue
        p = json.loads(pjson)
        df = load_candles(sym, tf, prefer_db=True)
        if len(df) < 220:
            continue
        if sym not in streams:
            ind_key0 = (
                int(p.get("ema_fast", 9)), int(p.get("ema_mid", 21)),
                int(p.get("ema_slow", 50)), int(p.get("ema_trend", 200)),
                int(p.get("rsi_period", 14)),
            )
            ind = compute_full_indicators(
                df,
                ema_fast=ind_key0[0], ema_mid=ind_key0[1],
                ema_slow=ind_key0[2], ema_trend=ind_key0[3],
                rsi_period=ind_key0[4],
            ).iloc[205:].reset_index(drop=True)
            ts_arr = ind["timestamp"].to_numpy(dtype=np.int64)
            all_ts.update(ts_arr.tolist())
            arr0 = {col: ind[col].to_numpy(dtype=np.float64) for col in cols_needed}
            streams[sym] = {
                "ts": ts_arr,
                "arr": arr0,
                "arr_by_key": {ind_key0: arr0},
                "df_raw": df,
                "ts_to_idx": {int(t): i for i, t in enumerate(ts_arr)},
                "cands": [],
            }
        ind_key = (
            int(p.get("ema_fast", 9)), int(p.get("ema_mid", 21)),
            int(p.get("ema_slow", 50)), int(p.get("ema_trend", 200)),
            int(p.get("rsi_period", 14)),
        )
        if ind_key not in streams[sym]["arr_by_key"]:
            ind_k = compute_full_indicators(
                streams[sym]["df_raw"],
                ema_fast=ind_key[0], ema_mid=ind_key[1],
                ema_slow=ind_key[2], ema_trend=ind_key[3],
                rsi_period=ind_key[4],
            ).iloc[205:].reset_index(drop=True)
            streams[sym]["arr_by_key"][ind_key] = {col: ind_k[col].to_numpy(dtype=np.float64) for col in cols_needed}
        streams[sym]["cands"].append({
            "strategy_id": sid, "version": int(ver), "family": fam, "params": p,
            "wr": float(wr), "pf": float(pf), "ind_key": ind_key,
        })

    if extra_coin_candidates:
        for sym, cand_list in extra_coin_candidates.items():
            if sym in exclude_coins or not cand_list:
                continue
            df = load_candles(sym, base_timeframe, prefer_db=True)
            if len(df) < 220:
                continue
            p0 = cand_list[0]["params"]
            if sym not in streams:
                ind = compute_full_indicators(
                    df,
                    ema_fast=int(p0.get("ema_fast", 9)), ema_mid=int(p0.get("ema_mid", 21)),
                    ema_slow=int(p0.get("ema_slow", 50)), ema_trend=int(p0.get("ema_trend", 200)),
                    rsi_period=int(p0.get("rsi_period", 14)),
                ).iloc[205:].reset_index(drop=True)
                ts_arr = ind["timestamp"].to_numpy(dtype=np.int64)
                all_ts.update(ts_arr.tolist())
                streams[sym] = {
                    "ts": ts_arr,
                    "arr": {col: ind[col].to_numpy(dtype=np.float64) for col in cols_needed},
                    "ts_to_idx": {int(t): i for i, t in enumerate(ts_arr)},
                    "cands": [],
                }
            streams[sym]["cands"].extend(cand_list)

    if anti_whale_15m_sl or strict_15m_sl:
        step_ms = 14_400_000 if base_timeframe == "4h" else 3_600_000
        for sym, st in streams.items():
            df15 = load_candles(sym, "15m", prefer_db=False)
            lmap: Dict[int, List[Tuple[int, float, float, float]]] = {}
            if not df15.empty:
                ts_15 = df15["timestamp"].to_numpy(dtype=np.int64)
                hi_15 = df15["high"].to_numpy(dtype=np.float64)
                lo_15 = df15["low"].to_numpy(dtype=np.float64)
                cl_15 = df15["close"].to_numpy(dtype=np.float64)
                for b_t, b_h, b_l, b_c in zip(ts_15, hi_15, lo_15, cl_15):
                    bucket = int(b_t - (b_t % step_ms))
                    lmap.setdefault(bucket, []).append((int(b_t), float(b_h), float(b_l), float(b_c)))
            st["ltf_15m_map"] = lmap

    timeline = sorted(all_ts)
    wallet = float(starting_wallet)
    peak_wallet = wallet
    min_eff_wallet = wallet
    max_dd_inr, max_dd_pct = 0.0, 0.0
    open_positions: Dict[str, Dict[str, Any]] = {}
    last_exit_ts: Dict[str, int] = {}
    trades: List[Dict[str, Any]] = []

    for ts in timeline:
        for sym in list(open_positions.keys()):
            st = streams[sym]
            idx = st["ts_to_idx"].get(ts)
            if idx is None:
                continue
            a = st["arr"]
            pos_ind_key = open_positions[sym].get("ind_key")
            pos_a = st["arr_by_key"].get(pos_ind_key, st["arr"]) if "arr_by_key" in st else st["arr"]
            exit_atr_v = (
                (float(pos_a["atr"][idx - 1]) if idx >= 1 else float("nan"))
                if strict_15m_sl
                else float(pos_a["atr"][idx])
            )
            closed, wallet, peak_wallet, max_dd_inr, max_dd_pct = _try_bar_exit(
                sym, float(a["high"][idx]), float(a["low"][idx]), ts, base_timeframe,
                open_positions, last_exit_ts, trades, wallet, peak_wallet, max_dd_inr, max_dd_pct,
                cl=float(a["close"][idx]), atr_v=exit_atr_v,
                acct_cfg=vda_cfg, tax_per_trade_115bbh=True,
                ltf_15m_bars=st.get("ltf_15m_map", {}).get(ts) if (anti_whale_15m_sl or strict_15m_sl) else None,
                anti_whale_15m_sl=anti_whale_15m_sl,
                strict_15m_sl=strict_15m_sl,
            )
            if closed:
                min_eff_wallet = min(min_eff_wallet, trades[-1]["wallet_after"])

        cum_tax = sum(t["tax_estimate_inr"] for t in trades)
        eff_wallet = wallet - cum_tax
        div = scale_divisor if scale_divisor > 0 else max_slots
        if compound_pct > 0.0:
            raw_cm = max(500.0, round((eff_wallet * float(compound_pct)) / 100.0) * 100.0)
            trade_margin = min(float(profit_scale_cap_inr), raw_cm) if profit_scale_cap_inr > 0 else raw_cm
        else:
            trade_margin = (
                min(float(profit_scale_cap_inr), max(float(fixed_margin_inr), round((eff_wallet / div) / 500.0) * 500.0))
                if profit_scale_cap_inr > 0
                else float(fixed_margin_inr)
            )
        min_free = eff_wallet * max(0.0, float(reserve_pct))
        sizing_mode_upper = str(sizing_mode).upper()
        if len(open_positions) >= max_slots or eff_wallet < (500.0 if (compound_pct > 0.0 or sizing_mode_upper == "CONST_RISK") else fixed_margin_inr):
            continue
        avail_margin = eff_wallet - sum(p["margin_inr"] for p in open_positions.values()) - min_free
        min_req_margin = max(500.0, float(min_entry_margin_inr))
        if (sizing_mode_upper == "CONST_RISK" and avail_margin < min_req_margin) or (sizing_mode_upper != "CONST_RISK" and not clamp_partial and avail_margin < trade_margin) or (clamp_partial and avail_margin < min_req_margin):
            continue

        prev4 = ts - 14_400_000
        if float(btc4_atr.get(prev4, 1.0)) < 0.8:
            continue
        btc_b = bool(btc4_bull.get(prev4, True))
        b1_bull = bool(btc1_bull.get(ts - 3_600_000, True))
        b1_bear = bool(btc1_bear.get(ts - 3_600_000, True))

        eligible = []
        for sym, st in streams.items():
            if sym in open_positions or ts - last_exit_ts.get(sym, 0) < 14_400_000 * 2:
                continue
            idx = st["ts_to_idx"].get(ts)
            if idx is None or idx < 1:
                continue
            k = idx - 1
            a = st["arr"]
            cands_iter = sorted(st["cands"], key=lambda x: x["wr"] * x["pf"], reverse=True) if sort_cand_by_score else st["cands"]
            for cfg in cands_iter:
                ca = st["arr_by_key"][cfg["ind_key"]] if ("arr_by_key" in st and "ind_key" in cfg) else a
                c_adx, c_atr, c_rsi, c_vol = float(ca["adx"][k]), float(ca["atr"][k]), float(ca["rsi"][k]), float(ca["vol_ratio"][k])
                if np.isnan(c_atr) or c_atr <= 0 or c_adx < 20.0 or c_adx > adx_max:
                    continue
                if min_vol_ratio_port > 0 and c_vol < min_vol_ratio_port:
                    continue
                s = _eval_candidate_signal(cfg, ca, k)
                if not s:
                    continue
                if s == "LONG" and (not btc_b or not b1_bull or c_rsi > rsi_long_ceil):
                    continue
                if s == "SHORT" and (btc_b or not b1_bear or c_rsi < rsi_short_floor):
                    continue
                eligible.append((cfg["wr"] * cfg["pf"], sym, st, idx, k, cfg, s, c_atr, c_adx, c_rsi, c_vol))
                break

        if sort_by_score:
            eligible.sort(key=lambda x: x[0], reverse=True)

        opened_this_bar = 0
        for _, sym, st, idx, k, chosen_cfg, sig_side, atr_v, adx_v, rsi_v, vol_v in eligible:
            if len(open_positions) >= max_slots or opened_this_bar >= max_entries_per_bar:
                break
            a = st["arr"]
            ep = float(a["open"][idx])
            if ep <= 0:
                continue
            p = chosen_cfg["params"]
            base_sl = (atr_v * float(p.get("atr_sl_mult", 2.0))) if p.get("sl_mode") == "ATR" else (ep * float(p.get("sl_pct", 0.02)))
            raw_sl = (
                max(base_sl, ep * float(coin_min_sl_pct[sym]))
                if (coin_min_sl_pct and sym in coin_min_sl_pct and float(coin_min_sl_pct[sym]) > 0)
                else base_sl
            )
            rd_tp = max(ep * 0.005, min(ep * 0.06, base_sl if keep_orig_tp_be_on_floor else raw_sl))
            rd_base = max(ep * 0.005, min(ep * sl_cap_pct, base_sl))
            rd = max(ep * 0.005, min(ep * sl_cap_pct, raw_sl))
            rr = float(p.get("rr_ratio", 2.0)) * rr_boost
            tp_dist = (rd_tp * rr) if (full_tp_on_tight_sl or keep_orig_tp_be_on_floor) else (rd * rr)
            be_r_val = float(p.get("be_trigger_r", 0.0))
            if keep_orig_tp_be_on_floor and be_r_val > 0 and rd > rd_base:
                be_r_val = be_r_val * (rd_base / rd)
            trade_lev = get_coindcx_safe_leverage(sym, float(fixed_leverage)) if clamp_coindcx_lev else float(fixed_leverage)
            if str(sizing_mode).upper() == "CONST_RISK":
                sl_dist_pct = rd / ep
                raw_cr = (eff_wallet * float(risk_per_trade_pct)) / max(1e-6, sl_dist_pct * trade_lev)
                cap_cr = eff_wallet * float(const_risk_margin_cap_pct)
                entry_margin = max(500.0, (min(raw_cr, cap_cr) // 100.0) * 100.0)
            else:
                entry_margin = float(trade_margin)
                if notional_equiv and trade_lev < float(fixed_leverage):
                    # Boost margin proportionally when CoinDCX caps coin leverage (<12x) if spare cash exists
                    want_tm = round(((float(trade_margin) * float(fixed_leverage)) / trade_lev) / 500.0) * 500.0
                    entry_margin = max(float(trade_margin), min(float(want_tm), float(avail_margin) * 0.90))
            if clamp_partial:
                entry_margin = min(entry_margin, (max(0.0, avail_margin) // 100.0) * 100.0)
            if entry_margin < max(500.0, float(min_entry_margin_inr)) or avail_margin < entry_margin:
                continue
            open_positions[sym] = {
                "tf": base_timeframe, "side": sig_side, "strategy_id": chosen_cfg["strategy_id"], "version": chosen_cfg["version"],
                "ind_key": chosen_cfg.get("ind_key"),
                "sig_ts": int(st["ts"][k]), "entry_ts": ts, "entry_px": ep,
                "sl_px": ep - rd if sig_side == "LONG" else ep + rd,
                "init_sl_px": ep - rd if sig_side == "LONG" else ep + rd,
                "tp_px": ep + tp_dist if sig_side == "LONG" else ep - tp_dist,
                "risk_dist": rd,
                "be_trigger_r": be_r_val, "be_min_profit_pct": float(be_min_profit_pct), "trail_atr_mult": float(p.get("trail_atr_mult", 0.0)),
                "stage3_tp_trig": float(stage3_tp_trig), "stage3_tp_lock": float(stage3_tp_lock),
                "be_active": False, "s3_active": False, "margin_inr": float(entry_margin), "leverage": trade_lev,
                "qty": round((entry_margin * trade_lev) / ep, 6), "mfe_px": ep, "mae_px": ep,
                "ind_json": json.dumps({"rsi": round(rsi_v, 2), "adx": round(adx_v, 2), "vol_ratio": round(vol_v, 2), "tax_mode": "VDA_115BBH"}),
            }
            avail_margin -= float(entry_margin)
            opened_this_bar += 1
            closed, wallet, peak_wallet, max_dd_inr, max_dd_pct = _try_bar_exit(
                sym, float(a["high"][idx]), float(a["low"][idx]), ts, base_timeframe,
                open_positions, last_exit_ts, trades, wallet, peak_wallet, max_dd_inr, max_dd_pct,
                cl=float(a["close"][idx]),
                atr_v=(float(atr_v) if strict_15m_sl else float(st["arr_by_key"].get(chosen_cfg.get("ind_key"), a)["atr"][idx] if "arr_by_key" in st else a["atr"][idx])),
                acct_cfg=vda_cfg, tax_per_trade_115bbh=True,
                ltf_15m_bars=st.get("ltf_15m_map", {}).get(ts) if (anti_whale_15m_sl or strict_15m_sl) else None,
                anti_whale_15m_sl=anti_whale_15m_sl,
                strict_15m_sl=strict_15m_sl,
            )
            if closed:
                min_eff_wallet = min(min_eff_wallet, trades[-1]["wallet_after"])

    metrics = _compute_summary_metrics(trades, float(starting_wallet), wallet, max_dd_inr, max_dd_pct, vda_cfg)
    yrs_pkt: Dict[int, float] = {}
    is_pkt, oos_pkt = 0.0, 0.0
    for t in trades:
        yr = datetime.fromtimestamp(t["exit_ts"] / 1000, tz=timezone.utc).year
        pkt = float(t["net_pnl_inr"]) - float(t["tax_estimate_inr"])
        yrs_pkt[yr] = yrs_pkt.get(yr, 0.0) + pkt
        if yr <= 2022:
            is_pkt += pkt
        else:
            oos_pkt += pkt
    green_years = sum(1 for v in yrs_pkt.values() if v > 0)
    true_years = max(1e-6, (trades[-1]["exit_ts"] - trades[0]["entry_ts"]) / (365.25 * 86400_000.0)) if trades else 1.0
    end_pkt_wallet = float(starting_wallet) + sum(float(t["net_pnl_inr"]) - float(t["tax_estimate_inr"]) for t in trades)
    cagr_pct = ((max(1.0, end_pkt_wallet) / max(1.0, float(starting_wallet))) ** (1.0 / true_years) - 1.0) * 100.0
    calmar_ratio = cagr_pct / max(1e-6, max_dd_pct)
    run_id = None
    if persist_run:
        run_id = persist_backtest_run(
            {"trades": trades, "forensics": [], "metrics": metrics},
            strategy_id=strategy_id_tag,
            run_label=run_label_str,
            coin_symbol="17_ELITE_4H", timeframe=base_timeframe, initial_capital_inr=float(starting_wallet),
        )
    return {
        "run_id": run_id,
        "coins_used": list(streams.keys()),
        "min_eff_wallet": round(min_eff_wallet, 2),
        "is_pocket_inr": round(is_pkt, 2),
        "oos_pocket_inr": round(oos_pkt, 2),
        "green_years": green_years,
        "total_years": len(yrs_pkt),
        "true_years": round(true_years, 4),
        "cagr_pct": round(cagr_pct, 2),
        "calmar_ratio": round(calmar_ratio, 3),
        "yearly_pocket": {str(k): round(v, 2) for k, v in sorted(yrs_pkt.items())},
        "metrics": metrics,
        "trades": trades,
    }


if __name__ == "__main__":
    import sys
    if "--strategy13" in sys.argv:
        res = run_super_30k_115bbh_portfolio(
            "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
            max_slots=4, max_entries_per_bar=2, min_cand_wr=52.0, min_cand_pf=1.50,
            exclude_coins=("BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"),
            rsi_short_floor=35.0, rsi_long_ceil=62.0, sort_by_score=True,
            profit_scale_cap_inr=25000.0, sl_cap_pct=0.06, rr_boost=1.35,
            full_tp_on_tight_sl=False, sort_cand_by_score=False, scale_divisor=1,
            clamp_coindcx_lev=True, notional_equiv=False, adx_max=32.0, min_vol_ratio_port=0.0,
            strategy_id_tag="PORTFOLIO_STRAT13_ADX32_COINDCX_V1",
            run_label_str="Strategy 13: Mistake-Fixed <=₹25K CoinDCX-Real (ADX<=32 + 1.35x TP | PF 2.89, 65.4% WR, +₹4.63L Pocket)",
        )
    elif "--strategy13s" in sys.argv:
        res = run_super_30k_115bbh_portfolio(
            "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
            max_slots=4, max_entries_per_bar=2, min_cand_wr=52.0, min_cand_pf=1.50,
            exclude_coins=("BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"),
            rsi_short_floor=35.0, rsi_long_ceil=62.0, sort_by_score=True,
            profit_scale_cap_inr=25000.0, sl_cap_pct=0.06, rr_boost=1.20,
            full_tp_on_tight_sl=False, sort_cand_by_score=False, scale_divisor=1,
            clamp_coindcx_lev=True, notional_equiv=False, adx_max=32.0, min_vol_ratio_port=1.5,
            strategy_id_tag="PORTFOLIO_STRAT13S_ALLGREEN_V1",
            run_label_str="Strategy 13-Safe: 9/9 Green Years <=₹25K CoinDCX-Real (ADX<=32 + Vol>=1.5 | PF 3.18, DD 25.5%, +₹3.75L Pocket)",
        )
    elif "--strategy12" in sys.argv:
        res = run_super_30k_115bbh_portfolio(
            "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
            max_slots=4, max_entries_per_bar=2, min_cand_wr=52.0, min_cand_pf=1.50,
            exclude_coins=("BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"),
            rsi_short_floor=35.0, rsi_long_ceil=62.0, sort_by_score=True,
            profit_scale_cap_inr=25000.0, sl_cap_pct=0.06, rr_boost=1.20,
            full_tp_on_tight_sl=False, sort_cand_by_score=False, scale_divisor=2,
            clamp_coindcx_lev=True, notional_equiv=False,
            strategy_id_tag="PORTFOLIO_STRAT12_STRICT25K_COINDCX_V1",
            run_label_str="Strategy 12: Strict <=₹25K CoinDCX-Real (₹10k→₹25k Cap × <=12x | PF>=1.50 | 8/9 Yrs Green, DD 35.1%, +₹4.30L Pocket)",
        )
    elif "--strategy11b" in sys.argv:
        res = run_super_30k_115bbh_portfolio(
            "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
            max_slots=4, max_entries_per_bar=2, min_cand_wr=52.0, min_cand_pf=1.50,
            exclude_coins=("BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"),
            rsi_short_floor=35.0, rsi_long_ceil=62.0, sort_by_score=True,
            profit_scale_cap_inr=40000.0, sl_cap_pct=0.06, rr_boost=1.20,
            full_tp_on_tight_sl=False, sort_cand_by_score=False, scale_divisor=3,
            clamp_coindcx_lev=True, notional_equiv=True,
            strategy_id_tag="PORTFOLIO_STRAT11B_NOTIONALEQ_V1",
            run_label_str="Strategy 11B: CoinDCX Notional-Eq Max-Profit (₹10k→₹40k Boosted Margin × <=12x | PF>=1.50 | +₹7.61L Pocket)",
        )
    elif "--strategy11" in sys.argv:
        res = run_super_30k_115bbh_portfolio(
            "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
            max_slots=4, max_entries_per_bar=2, min_cand_wr=52.0, min_cand_pf=1.50,
            exclude_coins=("BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"),
            rsi_short_floor=35.0, rsi_long_ceil=62.0, sort_by_score=True,
            profit_scale_cap_inr=45000.0, sl_cap_pct=0.06, rr_boost=1.20,
            full_tp_on_tight_sl=False, sort_cand_by_score=False, scale_divisor=3,
            clamp_coindcx_lev=True,
            strategy_id_tag="PORTFOLIO_STRAT11_COINDCX_MAXPROFIT_V1",
            run_label_str="Strategy 11: CoinDCX-Real Max-Profit 4-Slot ₹30K (₹10k→₹45k × <=12x CoinDCX Caps | PF>=1.50 | +₹6.02L Pocket, 8/9 Green Yrs)",
        )
    elif "--strategy10" in sys.argv:
        res = run_super_30k_115bbh_portfolio(
            "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
            max_slots=4, max_entries_per_bar=2, min_cand_wr=52.0, min_cand_pf=1.35,
            exclude_coins=("BNBUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "PEPEUSDT"),
            rsi_short_floor=35.0, rsi_long_ceil=62.0, sort_by_score=True,
            profit_scale_cap_inr=25000.0, sl_cap_pct=0.06, rr_boost=1.20,
            full_tp_on_tight_sl=False, sort_cand_by_score=False, scale_divisor=3,
            strategy_id_tag="PORTFOLIO_STRAT10_MAXPROFIT_4SLOTS_V2",
            run_label_str="Strategy 10: Max-Profit 4-Slot ₹30K (₹10k→₹25k × 12x | 1.2x TP + 5Y+ Clean Coins | +₹5.31L, 8/9 Yrs Green)",
        )
    elif "--profitscale30k" in sys.argv:
        res = run_super_30k_115bbh_portfolio(
            "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
            max_slots=3, max_entries_per_bar=2, min_cand_wr=52.0, min_cand_pf=1.35,
            rsi_short_floor=35.0, rsi_long_ceil=62.0, sort_by_score=True, profit_scale_cap_inr=25000.0,
            strategy_id_tag="PORTFOLIO_PROFIT_SCALE_30K_V1",
            run_label_str="Strategy 9: Profit-Scale ₹30K Sec 115BBH (₹10k→₹25k Realized Scaling × 12x | RSI 35-62 + ScoreOrder)",
        )
    elif "--maxpocket30k" in sys.argv:
        res = run_super_30k_115bbh_portfolio(
            "4h", starting_wallet=30000.0, fixed_margin_inr=10000.0, fixed_leverage=12.0,
            max_slots=3, max_entries_per_bar=1, min_cand_wr=55.0, min_cand_pf=1.35,
            rsi_short_floor=35.0, rsi_long_ceil=62.0,
            strategy_id_tag="PORTFOLIO_MAX_POCKET_30K_V1",
            run_label_str="Strategy 8: Max-Pocket ₹30K (₹10,000 × 12x × 3 Slots | RSI 35-62 Non-Exhaustion | 65.8% WR, Min Wallet ₹30k)",
        )
    elif "--super30k" in sys.argv:
        res = run_super_30k_115bbh_portfolio("4h", starting_wallet=30000.0, fixed_margin_inr=7500.0, fixed_leverage=10.0, max_slots=3)
    elif "--losscut7500" in sys.argv:
        res = run_adaptive_regime_portfolio(
            "4h", fixed_margin_inr=7500.0, fixed_leverage=10.0, max_slots=8,
            compounding=False,
            strict_btc_align=True, be_trigger_r=1.00, max_adx=38.0, exclude_coins=("LTCUSDT",),
            strategy_id_tag="PORTFOLIO_LOSS_CUT_STRICT7500_10X",
            run_label_str="Strategy 6B: Strict ₹7,500 × 10x | Loss-Cutter Shield 4 (-55% SL Hits via BTC Align + BE@1.0R + ADX<=38)",
        )
    elif "--losscut" in sys.argv:
        res = run_adaptive_regime_portfolio(
            "4h", fixed_margin_inr=0.0, fixed_leverage=0.0, max_slots=4,
            compounding=True, max_margin_cap=150000.0, risk_cap_pct=0.025,
            strict_btc_align=True, be_trigger_r=1.15, max_adx=38.0, exclude_coins=("LTCUSDT",),
            strategy_id_tag="PORTFOLIO_LOSS_CUT_SHIELD4_V1",
            run_label_str="Strategy 6: Loss-Cutter Shield 4 (₹14.34L Net | -51% Fewer SL Hits via BTC Align + BE@1.15R + ADX<=38)",
        )
    elif "--individual115" in sys.argv:
        res = run_individual_115bbh_portfolio("4h", fixed_margin_inr=5000.0, fixed_leverage=4.0, max_slots=4)
    elif "--adaptive10l" in sys.argv:
        res = run_adaptive_regime_portfolio("4h", fixed_margin_inr=7500.0, fixed_leverage=10.0, max_slots=8)
    elif "--shield3" in sys.argv:
        res = run_20coin_portfolio_backtest(
            "4h", compounding=False, max_margin_cap=7500.0, max_slots=4,
            risk_cap_pct=1.0, use_shield_2=True, use_shield_3=True,
            fixed_margin_inr=7500.0, fixed_leverage=4.0,
        )
    elif "--fixed7500" in sys.argv:
        res = run_20coin_portfolio_backtest(
            "4h", compounding=False, max_margin_cap=7500.0, max_slots=4,
            risk_cap_pct=1.0, use_shield_2=True, fixed_margin_inr=7500.0, fixed_leverage=4.0,
        )
    else:
        res = run_20coin_portfolio_backtest("4h", compounding=True, max_margin_cap=100000.0, max_slots=4, risk_cap_pct=0.025, use_shield_2=True)
    print("Portfolio Run ID:", res.get("run_id"))
    print("Coins traded:", len(res.get("coins_used", [])), res.get("coins_used"))
    m = res.get("metrics", {})
    print(f"Total Trades={m.get('total_trades')}, WR={m.get('win_rate_pct')}%, PF={m.get('profit_factor')}, MaxDD={m.get('max_drawdown_pct')}%, EstTax=₹{m.get('estimated_tax_inr')}, FinalNet=₹{m.get('final_net_profit_inr')}")
