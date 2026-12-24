"""
Zero-Lookahead Chronological Historical Backtesting Engine (Phase 4, 5, 8, 9).
- Reads real candles from MariaDB (`historical_candles`) or directly from `data/historical/*.csv`.
- Resolves intra-candle SL/TP ambiguity using lower-timeframe (`15m`) data when available;
  otherwise flags `is_ambiguous=True` and assumes conservative SL-first execution.
- Computes full Phase 8 metrics (Net Expectancy, Profit Factor, Sharpe, Sortino, Max DD, Recovery Factor).
- Persists `backtest_runs`, `backtest_trades`, `wick_forensics`, `daily_metrics`,
  `monthly_metrics`, `yearly_metrics`, and `fees_and_taxes` to MariaDB.
"""
import os
import json
import uuid
import math
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd

from superbot.settings import HISTORICAL_DIR, ACCOUNTING_CONFIG, RISK_CONFIG, AccountingConfig
from superbot.db import get_engine, get_raw_connection
from superbot.indicators import compute_full_indicators
from superbot.accounting import compute_trade_costs, compute_period_tax_liability, evaluate_target_feasibility, get_indian_fiscal_year
from superbot.wick_analyzer import analyze_trade_wick_forensics

TF_MS = {
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
    "1w": 604_800_000,
}


def load_candles(symbol: str, timeframe: str, prefer_db: bool = True) -> pd.DataFrame:
    """Load chronological OHLCV candles from MariaDB or CSV fallback."""
    if prefer_db:
        try:
            conn = get_raw_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT coin_id FROM coins WHERE symbol=%s", (symbol,))
                    row = cur.fetchone()
                    if row:
                        coin_id = row[0]
                        cur.execute(
                            "SELECT timestamp_ms AS timestamp, candle_dt AS datetime, open, high, low, close, volume "
                            "FROM historical_candles WHERE coin_id=%s AND timeframe=%s ORDER BY timestamp_ms ASC",
                            (coin_id, timeframe),
                        )
                        rows = cur.fetchall()
                        if rows:
                            df = pd.DataFrame(rows, columns=["timestamp", "datetime", "open", "high", "low", "close", "volume"])
                            return df
            finally:
                conn.close()
        except Exception:
            pass

    csv_path = os.path.join(HISTORICAL_DIR, f"{symbol}_{timeframe}.csv")
    if not os.path.exists(csv_path):
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return df


def _resolve_ambiguous_bar_ltf(
    ltf_ts: Optional[np.ndarray],
    ltf_high: Optional[np.ndarray],
    ltf_low: Optional[np.ndarray],
    bar_start_ms: int,
    bar_end_ms: int,
    side: str,
    sl_price: float,
    tp_price: float,
) -> Tuple[str, bool, bool]:
    """
    Attempt to resolve SL vs TP order inside a higher-timeframe bar using 15m data.
    Returns: (winner: 'SL' or 'TP', ltf_resolved: bool, is_ambiguous: bool)
    """
    if ltf_ts is None or len(ltf_ts) == 0:
        return "SL", False, True

    left = int(np.searchsorted(ltf_ts, bar_start_ms, side="left"))
    right = int(np.searchsorted(ltf_ts, bar_end_ms, side="left"))
    if right <= left:
        return "SL", False, True

    for k in range(left, right):
        hi = ltf_high[k]
        lo = ltf_low[k]
        if side == "LONG":
            hit_sl = lo <= sl_price
            hit_tp = hi >= tp_price
        else:
            hit_sl = hi >= sl_price
            hit_tp = lo <= tp_price

        if hit_sl and hit_tp:
            # Ambiguous even inside 15m candle -> conservative SL first
            return "SL", False, True
        if hit_sl:
            return "SL", True, False
        if hit_tp:
            return "TP", True, False

    return "SL", False, True


def simulate_strategy_on_df(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    params: Dict[str, Any],
    strategy_id: str = "CUSTOM",
    strategy_version: int = 1,
    initial_capital_inr: float = 30000.0,
    acct_cfg: AccountingConfig = ACCOUNTING_CONFIG,
    ltf_df: Optional[pd.DataFrame] = None,
    collect_forensics: bool = True,
    max_bars: Optional[int] = None,
    precomputed_ind: Optional[pd.DataFrame] = None,
    max_margin_inr: float = 0.0,
) -> Dict[str, Any]:
    """
    Simulate one strategy on one coin & timeframe strictly chronologically.
    Signals computed on closed candle i-1 execute at candle i OPEN (zero lookahead).
    """
    if precomputed_ind is None and (df is None or len(df) < 220):
        return {"trades": [], "metrics": _empty_metrics(initial_capital_inr, acct_cfg.tax_model)}

    if precomputed_ind is not None:
        ind_df = precomputed_ind
    else:
        work_df = df.iloc[-max_bars:].reset_index(drop=True) if max_bars and len(df) > max_bars else df
        ema_f = int(params.get("ema_fast", 9))
        ema_m = int(params.get("ema_mid", 21))
        ema_s = int(params.get("ema_slow", 50))
        ema_t = int(params.get("ema_trend", 200))
        rsi_p = int(params.get("rsi_period", 14))
        atr_p = int(params.get("atr_period", 14))

        ind_df = compute_full_indicators(
            work_df,
            ema_fast=ema_f,
            ema_mid=ema_m,
            ema_slow=ema_s,
            ema_trend=ema_t,
            rsi_period=rsi_p,
            atr_period=atr_p,
        )

    if len(ind_df) < 220:
        return {"trades": [], "metrics": _empty_metrics(initial_capital_inr, acct_cfg.tax_model)}

    ts_arr = ind_df["timestamp"].to_numpy(dtype=np.int64)
    open_arr = ind_df["open"].to_numpy(dtype=np.float64)
    high_arr = ind_df["high"].to_numpy(dtype=np.float64)
    low_arr = ind_df["low"].to_numpy(dtype=np.float64)
    close_arr = ind_df["close"].to_numpy(dtype=np.float64)
    rsi_arr = ind_df["rsi"].to_numpy(dtype=np.float64)
    atr_arr = ind_df["atr"].to_numpy(dtype=np.float64)
    adx_arr = ind_df["adx"].to_numpy(dtype=np.float64)
    ef_arr = ind_df["ema_fast"].to_numpy(dtype=np.float64)
    em_arr = ind_df["ema_mid"].to_numpy(dtype=np.float64)
    es_arr = ind_df["ema_slow"].to_numpy(dtype=np.float64)
    et_arr = ind_df["ema_trend"].to_numpy(dtype=np.float64)
    vol_r_arr = ind_df["vol_ratio"].to_numpy(dtype=np.float64)
    uw_arr = ind_df["upper_wick_pct"].to_numpy(dtype=np.float64)
    lw_arr = ind_df["lower_wick_pct"].to_numpy(dtype=np.float64)
    dh20_arr = ind_df["donchian_high_20"].to_numpy(dtype=np.float64)
    dl20_arr = ind_df["donchian_low_20"].to_numpy(dtype=np.float64)
    macd_h_arr = ind_df["macd_hist"].to_numpy(dtype=np.float64)

    ltf_ts = ltf_high = ltf_low = None
    if ltf_df is not None and len(ltf_df) > 0 and timeframe != "15m":
        ltf_ts = ltf_df["timestamp"].to_numpy(dtype=np.int64)
        ltf_high = ltf_df["high"].to_numpy(dtype=np.float64)
        ltf_low = ltf_df["low"].to_numpy(dtype=np.float64)

    # Strategy parameters
    family = params.get("family", "EMA_RSI_PULLBACK")
    side_mode = params.get("side_mode", "BOTH")  # BOTH, LONG_ONLY, SHORT_ONLY
    rsi_l_min = float(params.get("rsi_long_min", 40.0))
    rsi_l_max = float(params.get("rsi_long_max", 62.0))
    rsi_s_min = float(params.get("rsi_short_min", 38.0))
    rsi_s_max = float(params.get("rsi_short_max", 60.0))
    min_adx = float(params.get("min_adx", 18.0))
    min_vol_ratio = float(params.get("min_vol_ratio", 1.1))
    max_wick_ratio = float(params.get("max_wick_ratio", 0.45))
    use_trend_ema200 = bool(params.get("use_ema200", True))
    use_macd_confirm = bool(params.get("use_macd_confirm", False))
    shield3_filter = bool(params.get("shield3_filter", False))

    sl_mode = params.get("sl_mode", "ATR")  # ATR or PCT
    atr_sl_mult = float(params.get("atr_sl_mult", 2.0))
    sl_pct = float(params.get("sl_pct", 0.02))
    rr_ratio = float(params.get("rr_ratio", 2.0))
    be_trigger_r = float(params.get("be_trigger_r", 1.0))  # move SL to +0.1R after +1.0R favorable move
    trail_atr_mult = float(params.get("trail_atr_mult", 0.0))  # 0 = disabled

    margin_pct = float(params.get("margin_pct", 0.25))  # max 25% wallet margin per trade
    leverage = min(float(params.get("leverage", 3.0)), RISK_CONFIG.max_leverage_cap)
    cooldown_bars = int(params.get("cooldown_bars", 2))

    wallet = float(initial_capital_inr)
    peak_wallet = wallet
    max_dd_inr = 0.0
    max_dd_pct = 0.0

    trades: List[Dict[str, Any]] = []
    forensics: List[Dict[str, Any]] = []

    in_pos = False
    pos_side = ""
    entry_idx = 0
    sig_ts = 0
    entry_ts = 0
    entry_px = 0.0
    sl_px = 0.0
    init_sl_px = 0.0
    tp_px = 0.0
    risk_dist = 0.0
    margin_inr = 0.0
    qty = 0.0
    mfe_px = 0.0
    mae_px = 0.0
    be_active = False
    last_exit_bar = -999
    sig_indicators = {}

    bar_ms = TF_MS.get(timeframe, 3_600_000)
    n = len(ind_df)

    for i in range(205, n):
        if wallet <= 500.0:
            break

        if not in_pos:
            if (i - last_exit_bar) < cooldown_bars:
                continue

            # Evaluate strictly on CLOSED bar i-1, enter on bar i OPEN
            c_prev = close_arr[i - 1]
            rsi_prev = rsi_arr[i - 1]
            atr_prev = atr_arr[i - 1]
            adx_prev = adx_arr[i - 1]
            vol_prev = vol_r_arr[i - 1]

            if np.isnan(rsi_prev) or np.isnan(atr_prev) or atr_prev <= 0 or adx_prev < min_adx or vol_prev < min_vol_ratio:
                continue
            if shield3_filter:
                if 1.2 < vol_prev <= 1.5:
                    continue
                body_r = abs(c_prev - open_arr[i - 1]) / max(1e-9, high_arr[i - 1] - low_arr[i - 1])
                if body_r < 0.25:
                    continue

            long_sig = False
            short_sig = False

            if family == "DONCHIAN_BREAKOUT":
                dh = dh20_arr[i - 1]
                dl = dl20_arr[i - 1]
                if not np.isnan(dh) and c_prev > dh and (rsi_l_min <= rsi_prev <= rsi_l_max):
                    if (not use_trend_ema200 or c_prev > et_arr[i - 1]) and uw_arr[i - 1] <= max_wick_ratio:
                        long_sig = True
                elif not np.isnan(dl) and c_prev < dl and (rsi_s_min <= rsi_prev <= rsi_s_max):
                    if (not use_trend_ema200 or c_prev < et_arr[i - 1]) and lw_arr[i - 1] <= max_wick_ratio:
                        short_sig = True
            elif family == "MEAN_REVERSION_RSI":
                if (not use_trend_ema200 or c_prev > et_arr[i - 1]) and (rsi_l_min <= rsi_prev <= rsi_l_max) and lw_arr[i - 1] <= max_wick_ratio:
                    long_sig = True
                elif (not use_trend_ema200 or c_prev < et_arr[i - 1]) and (rsi_s_min <= rsi_prev <= rsi_s_max) and uw_arr[i - 1] <= max_wick_ratio:
                    short_sig = True
            else:  # EMA_RSI_PULLBACK / TREND_MOMENTUM
                bull_ema = (ef_arr[i - 1] > em_arr[i - 1]) and (c_prev >= em_arr[i - 1] * 0.992)
                bear_ema = (ef_arr[i - 1] < em_arr[i - 1]) and (c_prev <= em_arr[i - 1] * 1.008)
                if use_trend_ema200:
                    bull_ema = bull_ema and (c_prev > et_arr[i - 1])
                    bear_ema = bear_ema and (c_prev < et_arr[i - 1])
                if use_macd_confirm:
                    bull_ema = bull_ema and (macd_h_arr[i - 1] > 0)
                    bear_ema = bear_ema and (macd_h_arr[i - 1] < 0)

                if bull_ema and (rsi_l_min <= rsi_prev <= rsi_l_max) and uw_arr[i - 1] <= max_wick_ratio:
                    long_sig = True
                elif bear_ema and (rsi_s_min <= rsi_prev <= rsi_s_max) and lw_arr[i - 1] <= max_wick_ratio:
                    short_sig = True

            if side_mode == "LONG_ONLY":
                short_sig = False
            elif side_mode == "SHORT_ONLY":
                long_sig = False

            if not (long_sig or short_sig):
                continue

            pos_side = "LONG" if long_sig else "SHORT"
            entry_idx = i
            sig_ts = int(ts_arr[i - 1])
            entry_ts = int(ts_arr[i])
            entry_px = float(open_arr[i])
            if entry_px <= 0:
                continue

            raw_sl_dist = (atr_prev * atr_sl_mult) if sl_mode == "ATR" else (entry_px * sl_pct)
            # Enforce minimum stop distance (0.5%) and max stop distance (6%)
            risk_dist = max(entry_px * 0.005, min(entry_px * 0.06, raw_sl_dist))
            if pos_side == "LONG":
                sl_px = entry_px - risk_dist
                tp_px = entry_px + (risk_dist * rr_ratio)
            else:
                sl_px = entry_px + risk_dist
                tp_px = entry_px - (risk_dist * rr_ratio)
            init_sl_px = sl_px

            margin_cap = float(max_margin_inr) if max_margin_inr > 0 else 10000.0
            margin_inr = min(wallet * margin_pct, margin_cap)
            if margin_inr < 500.0:
                continue
            qty = (margin_inr * leverage) / entry_px
            mfe_px = entry_px
            mae_px = entry_px
            be_active = False
            in_pos = True
            sig_indicators = {
                "rsi": round(float(rsi_prev), 2),
                "adx": round(float(adx_prev), 2),
                "atr_pct": round(float(atr_prev / entry_px * 100.0), 3),
                "vol_ratio": round(float(vol_prev), 2),
                "upper_wick": round(float(uw_arr[i - 1]), 3),
                "lower_wick": round(float(lw_arr[i - 1]), 3),
            }
            continue

        # Manage Open Position on bar i
        hi = float(high_arr[i])
        lo = float(low_arr[i])
        cl = float(close_arr[i])

        if pos_side == "LONG":
            if hi > mfe_px:
                mfe_px = hi
            if lo < mae_px:
                mae_px = lo
            hit_sl = lo <= sl_px
            hit_tp = hi >= tp_px
        else:
            if lo < mfe_px:
                mfe_px = lo
            if hi > mae_px:
                mae_px = hi
            hit_sl = hi >= sl_px
            hit_tp = lo <= tp_px

        exit_reason = None
        exit_px = 0.0
        ltf_resolved = False
        is_ambiguous = False

        if hit_sl and hit_tp:
            winner, ltf_resolved, is_ambiguous = _resolve_ambiguous_bar_ltf(
                ltf_ts, ltf_high, ltf_low, int(ts_arr[i]), int(ts_arr[i]) + bar_ms,
                pos_side, sl_px, tp_px,
            )
            if winner == "TP":
                exit_px = tp_px
                exit_reason = "TP_HIT"
            else:
                exit_px = sl_px
                exit_reason = "BREAKEVEN_LOCK" if be_active else "SL_HIT"
        elif hit_sl:
            exit_px = sl_px
            exit_reason = "BREAKEVEN_LOCK" if be_active else "SL_HIT"
        elif hit_tp:
            exit_px = tp_px
            exit_reason = "TP_HIT"

        # Update trailing / breakeven AFTER exit check for bar i (causal intra-bar protection)
        if exit_reason is None:
            if pos_side == "LONG":
                fav_move = mfe_px - entry_px
                if be_trigger_r > 0 and not be_active and fav_move >= risk_dist * be_trigger_r:
                    sl_px = max(sl_px, entry_px + risk_dist * 0.10)
                    be_active = True
                if trail_atr_mult > 0 and not np.isnan(atr_arr[i]):
                    trail_cand = cl - (atr_arr[i] * trail_atr_mult)
                    if trail_cand > sl_px:
                        sl_px = trail_cand
                        if sl_px > entry_px:
                            be_active = True
            else:
                fav_move = entry_px - mfe_px
                if be_trigger_r > 0 and not be_active and fav_move >= risk_dist * be_trigger_r:
                    sl_px = min(sl_px, entry_px - risk_dist * 0.10)
                    be_active = True
                if trail_atr_mult > 0 and not np.isnan(atr_arr[i]):
                    trail_cand = cl + (atr_arr[i] * trail_atr_mult)
                    if trail_cand < sl_px:
                        sl_px = trail_cand
                        if sl_px < entry_px:
                            be_active = True
            continue

        # Close trade & compute costs
        exit_ts = int(ts_arr[i])
        hold_hours = max(0.0, (exit_ts - entry_ts) / 3_600_000.0)
        costs = compute_trade_costs(
            side=pos_side,
            entry_price=entry_px,
            exit_price=exit_px,
            margin_inr=margin_inr,
            leverage=leverage,
            holding_hours=hold_hours,
            cfg=acct_cfg,
        )
        cash_net = costs["cash_pnl_before_tax_inr"]
        wallet += cash_net
        if wallet > peak_wallet:
            peak_wallet = wallet
        dd_inr = peak_wallet - wallet
        dd_pct = (dd_inr / max(1.0, peak_wallet)) * 100.0
        if dd_inr > max_dd_inr:
            max_dd_inr = dd_inr
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        mfe_pct = ((mfe_px - entry_px) / entry_px * 100.0) if pos_side == "LONG" else ((entry_px - mfe_px) / entry_px * 100.0)
        mae_pct = ((mae_px - entry_px) / entry_px * 100.0) if pos_side == "LONG" else ((entry_px - mae_px) / entry_px * 100.0)

        entry_dt = datetime.fromtimestamp(entry_ts / 1000.0, tz=timezone.utc).replace(tzinfo=None)
        exit_dt = datetime.fromtimestamp(exit_ts / 1000.0, tz=timezone.utc).replace(tzinfo=None)

        trade_rec = {
            "coin_symbol": symbol,
            "trading_pair": f"B-{symbol.replace('USDT','')}_USDT",
            "strategy_id": strategy_id,
            "strategy_version": strategy_version,
            "timeframe": timeframe,
            "signal_candle_ts": sig_ts,
            "entry_ts": entry_ts,
            "entry_dt": entry_dt,
            "exit_ts": exit_ts,
            "exit_dt": exit_dt,
            "side": pos_side,
            "margin_inr": round(margin_inr, 2),
            "leverage": leverage,
            "position_size_inr": costs["notional_inr"],
            "qty": round(qty, 6),
            "entry_price": round(entry_px, 6),
            "exit_price": round(exit_px, 6),
            "stop_loss": round(init_sl_px, 6),
            "take_profit": round(tp_px, 6),
            "mfe_pct": round(mfe_pct, 3),
            "mae_pct": round(mae_pct, 3),
            "ltf_resolved": ltf_resolved,
            "is_ambiguous": is_ambiguous,
            "exit_reason": exit_reason,
            "gross_pnl_inr": costs["raw_gross_pnl_inr"],
            "fee_inr": costs["fee_inr"],
            "gst_inr": costs["gst_inr"],
            "funding_inr": costs["funding_inr"],
            "slippage_inr": costs["slippage_inr"],
            "tds_withheld_inr": costs["tds_withheld_inr"],
            "tax_estimate_inr": 0.0,
            "net_pnl_inr": round(cash_net, 2),
            "indicators_json": json.dumps(sig_indicators),
            "is_simulated": True,
            "wallet_after": round(wallet, 2),
        }
        trades.append(trade_rec)

        if collect_forensics and (cash_net <= 0 or "SL" in exit_reason):
            f_rec = analyze_trade_wick_forensics(
                ind_df, entry_idx, i, pos_side, entry_px, init_sl_px, cash_net, exit_reason
            )
            f_rec.update({
                "coin_symbol": symbol,
                "timeframe": timeframe,
                "side": pos_side,
                "entry_dt": entry_dt,
                "exit_dt": exit_dt,
            })
            forensics.append(f_rec)

        in_pos = False
        last_exit_bar = i

    metrics = _compute_summary_metrics(trades, initial_capital_inr, wallet, max_dd_inr, max_dd_pct, acct_cfg)
    return {"trades": trades, "forensics": forensics, "metrics": metrics}


def _empty_metrics(initial_capital: float, tax_model: str) -> Dict[str, Any]:
    return {
        "total_trades": 0, "wins": 0, "losses": 0, "breakevens": 0,
        "win_rate_pct": 0.0, "profit_factor": 0.0, "expectancy_inr": 0.0,
        "sharpe_ratio": 0.0, "sortino_ratio": 0.0,
        "max_drawdown_inr": 0.0, "max_drawdown_pct": 0.0, "recovery_factor": 0.0,
        "gross_profit_inr": 0.0, "gross_loss_inr": 0.0,
        "total_fees_inr": 0.0, "total_gst_inr": 0.0, "total_funding_inr": 0.0,
        "total_slippage_inr": 0.0, "total_tds_withheld_inr": 0.0,
        "estimated_tax_inr": 0.0, "final_net_profit_inr": 0.0,
        "ending_wallet_inr": initial_capital, "tax_model": tax_model,
        "avg_win_inr": 0.0, "avg_loss_inr": 0.0, "composite_score": -999.0,
        "target_10k_achievable": False, "feasibility_notes": "No trades executed.",
    }


def _compute_summary_metrics(
    trades: List[Dict[str, Any]],
    initial_capital: float,
    ending_wallet: float,
    max_dd_inr: float,
    max_dd_pct: float,
    acct_cfg: AccountingConfig,
) -> Dict[str, Any]:
    if not trades:
        return _empty_metrics(initial_capital, acct_cfg.tax_model)

    nets = np.array([t["net_pnl_inr"] for t in trades], dtype=np.float64)
    grosses = np.array([t["gross_pnl_inr"] for t in trades], dtype=np.float64)
    is_be = np.array(["BREAKEVEN" in str(t.get("exit_reason", "")).upper() for t in trades], dtype=bool)
    wins_mask = (nets > 0) & (~is_be)
    losses_mask = (nets < 0) & (~is_be)
    wins = int(wins_mask.sum())
    losses = int(losses_mask.sum())
    breakevens = len(trades) - wins - losses
    decided = wins + losses
    win_rate = (wins / decided) * 100.0 if decided > 0 else 0.0

    gross_profit = float(grosses[grosses > 0].sum())
    gross_loss = float(grosses[grosses < 0].sum())
    net_wins = float(nets[wins_mask].sum()) if wins > 0 else 0.0
    net_losses = abs(float(nets[losses_mask].sum())) if losses > 0 else 0.0

    profit_factor = round(net_wins / max(1e-6, net_losses), 3) if net_losses > 0 else (99.0 if net_wins > 0 else 0.0)
    expectancy = float(nets.mean())
    avg_win = float(nets[wins_mask].mean()) if wins > 0 else 0.0
    avg_loss = float(nets[losses_mask].mean()) if losses > 0 else 0.0

    # Sharpe & Sortino on per-trade returns
    rets = nets / initial_capital
    std_all = float(np.std(rets))
    downside = rets[rets < 0]
    std_down = float(np.std(downside)) if len(downside) > 0 else 0.0
    span_years = max(0.05, (trades[-1]["exit_ts"] - trades[0]["entry_ts"]) / (365.25 * 86400 * 1000.0))
    trades_per_year = len(trades) / span_years
    ann_factor = math.sqrt(max(1.0, trades_per_year))
    sharpe = (float(rets.mean()) / std_all * ann_factor) if std_all > 1e-9 else 0.0
    sortino = (float(rets.mean()) / std_down * ann_factor) if std_down > 1e-9 else 0.0

    tax_info = compute_period_tax_liability(trades, acct_cfg)
    est_tax = tax_info["total_estimated_tax_inr"]
    cash_profit = ending_wallet - initial_capital
    final_net_profit = cash_profit - est_tax
    recovery_factor = (final_net_profit / max_dd_inr) if max_dd_inr > 1e-6 else 0.0

    months_count = max(1.0, span_years * 12.0)
    monthly_avg = final_net_profit / months_count
    feasibility = evaluate_target_feasibility(
        initial_capital, acct_cfg.monthly_target_net_inr, monthly_avg, max_dd_pct
    )

    # Composite Phase 8 ranking score (penalizes low trade counts & high drawdown)
    trade_support = min(1.0, len(trades) / 30.0)
    composite_score = (
        (expectancy / 100.0) * 0.35
        + min(profit_factor, 5.0) * 1.5
        + max(-3.0, min(sharpe, 5.0)) * 1.2
        - (max_dd_pct / 15.0)
    ) * trade_support

    return {
        "total_trades": len(trades),
        "wins": wins,
        "losses": losses,
        "breakevens": breakevens,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3),
        "expectancy_inr": round(expectancy, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_drawdown_inr": round(max_dd_inr, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "recovery_factor": round(recovery_factor, 3),
        "gross_profit_inr": round(gross_profit, 2),
        "gross_loss_inr": round(gross_loss, 2),
        "total_fees_inr": round(sum(t["fee_inr"] for t in trades), 2),
        "total_gst_inr": round(sum(t["gst_inr"] for t in trades), 2),
        "total_funding_inr": round(sum(t["funding_inr"] for t in trades), 2),
        "total_slippage_inr": round(sum(t["slippage_inr"] for t in trades), 2),
        "total_tds_withheld_inr": round(sum(t["tds_withheld_inr"] for t in trades), 2),
        "estimated_tax_inr": round(est_tax, 2),
        "final_net_profit_inr": round(final_net_profit, 2),
        "ending_wallet_inr": round(ending_wallet - est_tax, 2),
        "avg_win_inr": round(avg_win, 2),
        "avg_loss_inr": round(avg_loss, 2),
        "monthly_avg_inr": round(monthly_avg, 2),
        "composite_score": round(composite_score, 4),
        "tax_model": acct_cfg.tax_model,
        "target_10k_achievable": feasibility["target_achievable"],
        "feasibility_notes": feasibility["notes"],
        "tax_breakdown": tax_info,
    }


def persist_backtest_run(
    sim_result: Dict[str, Any],
    strategy_id: str,
    run_label: str,
    coin_symbol: str,
    timeframe: str,
    initial_capital_inr: float = 30000.0,
) -> str:
    """Persist run, trades, wick forensics, daily/monthly/yearly rollups & tax ledger into MariaDB."""
    run_id = f"RUN_{uuid.uuid4().hex[:12].upper()}"
    trades = sim_result["trades"]
    forensics = sim_result["forensics"]
    m = sim_result["metrics"]
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            start_dt = trades[0]["entry_dt"].strftime("%Y-%m-%d %H:%M:%S") if trades else None
            end_dt = trades[-1]["exit_dt"].strftime("%Y-%m-%d %H:%M:%S") if trades else None
            cur.execute(
                """
                INSERT INTO backtest_runs (
                    run_id, strategy_id, run_label, coin_symbol, timeframe, start_dt, end_dt,
                    initial_capital_inr, tax_model, total_trades, wins, losses, breakevens,
                    win_rate_pct, profit_factor, expectancy_inr, sharpe_ratio, sortino_ratio,
                    max_drawdown_inr, max_drawdown_pct, recovery_factor, gross_profit_inr, gross_loss_inr,
                    total_fees_inr, total_gst_inr, total_funding_inr, total_slippage_inr,
                    total_tds_withheld_inr, estimated_tax_inr, final_net_profit_inr,
                    ending_wallet_inr, target_10k_achievable, feasibility_notes, created_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    run_id, strategy_id, run_label, coin_symbol, timeframe, start_dt, end_dt,
                    initial_capital_inr, m["tax_model"], m["total_trades"], m["wins"], m["losses"], m["breakevens"],
                    m["win_rate_pct"], m["profit_factor"], m["expectancy_inr"], m["sharpe_ratio"], m["sortino_ratio"],
                    m["max_drawdown_inr"], m["max_drawdown_pct"], m["recovery_factor"], m["gross_profit_inr"], m["gross_loss_inr"],
                    m["total_fees_inr"], m["total_gst_inr"], m["total_funding_inr"], m["total_slippage_inr"],
                    m["total_tds_withheld_inr"], m["estimated_tax_inr"], m["final_net_profit_inr"],
                    m["ending_wallet_inr"], int(m["target_10k_achievable"]), m["feasibility_notes"], now_str,
                ),
            )

            if trades:
                trade_rows = [
                    (
                        run_id, t["coin_symbol"], t["trading_pair"], t["strategy_id"], t["strategy_version"],
                        t["timeframe"], t["signal_candle_ts"], t["entry_ts"], t["entry_dt"].strftime("%Y-%m-%d %H:%M:%S"),
                        t["exit_ts"], t["exit_dt"].strftime("%Y-%m-%d %H:%M:%S"), t["side"], t["margin_inr"],
                        t["leverage"], t["position_size_inr"], t["qty"], t["entry_price"], t["exit_price"],
                        t["stop_loss"], t["take_profit"], t["mfe_pct"], t["mae_pct"],
                        int(t["ltf_resolved"]), int(t["is_ambiguous"]), t["exit_reason"],
                        t["gross_pnl_inr"], t["fee_inr"], t["gst_inr"], t["funding_inr"], t["slippage_inr"],
                        t["tds_withheld_inr"], t["tax_estimate_inr"], t["net_pnl_inr"], t["indicators_json"], 1,
                    )
                    for t in trades
                ]
                cur.executemany(
                    """
                    INSERT INTO backtest_trades (
                        run_id, coin_symbol, trading_pair, strategy_id, strategy_version, timeframe,
                        signal_candle_ts, entry_ts, entry_dt, exit_ts, exit_dt, side, margin_inr,
                        leverage, position_size_inr, qty, entry_price, exit_price, stop_loss, take_profit,
                        mfe_pct, mae_pct, ltf_resolved, is_ambiguous, exit_reason, gross_pnl_inr,
                        fee_inr, gst_inr, funding_inr, slippage_inr, tds_withheld_inr, tax_estimate_inr,
                        net_pnl_inr, indicators_json, is_simulated
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    trade_rows,
                )

                # Daily, Monthly, Yearly & Tax Ledger rollups
                tdf = pd.DataFrame(trades)
                tdf["exit_date"] = pd.to_datetime(tdf["exit_dt"]).dt.date
                tdf["month_key"] = pd.to_datetime(tdf["exit_dt"]).dt.strftime("%Y-%m")
                tdf["year"] = pd.to_datetime(tdf["exit_dt"]).dt.year

                daily_rows = []
                for d_val, grp in tdf.groupby("exit_date"):
                    daily_rows.append((
                        run_id, "BACKTEST", str(d_val), len(grp),
                        int((grp["net_pnl_inr"] > 0).sum()), int((grp["net_pnl_inr"] <= 0).sum()),
                        int((grp["exit_reason"] == "TP_HIT").sum()), int((grp["exit_reason"] == "SL_HIT").sum()),
                        round(float(grp["gross_pnl_inr"].sum()), 2),
                        round(float((grp["fee_inr"] + grp["gst_inr"] + grp["funding_inr"] + grp["slippage_inr"]).sum()), 2),
                        round(float(grp["tds_withheld_inr"].sum()), 2),
                        round(float(grp["net_pnl_inr"].sum()), 2),
                        round(float(grp["wallet_after"].iloc[-1]), 2),
                    ))
                cur.executemany(
                    """
                    INSERT INTO daily_metrics (
                        run_id, mode, metric_date, trades_count, wins, losses, tp_hits, sl_hits,
                        gross_pnl_inr, fees_and_charges_inr, tds_withheld_inr, net_pnl_inr, ending_balance_inr
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    daily_rows,
                )

                monthly_rows = []
                for mk, grp in tdf.groupby("month_key"):
                    wins_m = int((grp["net_pnl_inr"] > 0).sum())
                    net_m = float(grp["net_pnl_inr"].sum())
                    exp_m = float((grp["fee_inr"] + grp["gst_inr"] + grp["funding_inr"] + grp["slippage_inr"]).sum())
                    monthly_rows.append((
                        run_id, "BACKTEST", mk, int(mk[:4]), int(mk[5:7]), len(grp),
                        int((grp["side"] == "LONG").sum()), int((grp["side"] == "SHORT").sum()),
                        wins_m, len(grp) - wins_m, round(wins_m / len(grp) * 100.0, 2),
                        round(float(grp["gross_pnl_inr"].sum()), 2), round(exp_m, 2),
                        round(float(grp["tds_withheld_inr"].sum()), 2), 0.0,
                        round(net_m, 2), round((net_m / initial_capital_inr) * 100.0, 2), 0.0,
                    ))
                cur.executemany(
                    """
                    INSERT INTO monthly_metrics (
                        run_id, mode, month_key, year, month, total_trades, long_trades, short_trades,
                        wins, losses, win_rate_pct, gross_pnl_inr, total_expenses_inr, tds_withheld_inr,
                        tax_estimate_inr, net_pnl_inr, monthly_roi_pct, max_drawdown_pct
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    monthly_rows,
                )

                yearly_rows = []
                fy_tax = m.get("tax_breakdown", {}).get("fiscal_years", {})
                for yr, grp in tdf.groupby("year"):
                    wins_y = int((grp["net_pnl_inr"] > 0).sum())
                    losses_y = int((grp["net_pnl_inr"] < 0).sum())
                    be_y = len(grp) - wins_y - losses_y
                    net_y = float(grp["net_pnl_inr"].sum())
                    gp_y = float(grp.loc[grp["gross_pnl_inr"] > 0, "gross_pnl_inr"].sum())
                    gl_y = float(grp.loc[grp["gross_pnl_inr"] < 0, "gross_pnl_inr"].sum())
                    yearly_rows.append((
                        run_id, "BACKTEST", int(yr), len(grp), wins_y, losses_y, be_y,
                        int((grp["exit_reason"] == "TP_HIT").sum()), int((grp["exit_reason"] == "SL_HIT").sum()),
                        round(gp_y, 2), round(gl_y, 2),
                        round(float((grp["fee_inr"] + grp["gst_inr"]).sum()), 2),
                        round(float(grp["funding_inr"].sum()), 2),
                        round(float(grp["tds_withheld_inr"].sum()), 2),
                        0.0, round(net_y, 2), m["max_drawdown_pct"],
                        round(net_y / max(1, grp["month_key"].nunique()), 2),
                        round((net_y / initial_capital_inr) * 100.0, 2),
                    ))
                cur.executemany(
                    """
                    INSERT INTO yearly_metrics (
                        run_id, mode, year, total_trades, wins, losses, breakevens, tp_hits, sl_hits,
                        gross_profit_inr, gross_loss_inr, total_fees_inr, total_funding_inr,
                        total_tds_inr, estimated_tax_inr, net_profit_inr, max_drawdown_pct,
                        monthly_avg_inr, annual_roi_pct
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    yearly_rows,
                )

                # Fees & Taxes ledger entries
                ledger_rows = []
                for idx_t, t in enumerate(trades, 1):
                    fy = get_indian_fiscal_year(t["exit_dt"])
                    ledger_rows.append((
                        "BACKTEST", run_id, f"{run_id}_{idx_t}", fy, t["exit_dt"].strftime("%Y-%m-%d %H:%M:%S"),
                        t["coin_symbol"], t["side"], t["position_size_inr"], t["gross_pnl_inr"],
                        t["fee_inr"], t["gst_inr"], t["funding_inr"], t["slippage_inr"],
                        t["tds_withheld_inr"], m["tax_model"], max(0.0, t["net_pnl_inr"]), 0.0,
                        f"Simulated {t['exit_reason']}",
                    ))
                cur.executemany(
                    """
                    INSERT INTO fees_and_taxes (
                        mode, run_id, ref_trade_id, fiscal_year, event_dt, coin_symbol, side,
                        notional_inr, gross_pnl_inr, exchange_fee_inr, gst_inr, funding_inr,
                        slippage_inr, tds_credit_inr, tax_model, taxable_gain_inr, estimated_tax_inr, notes
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    ledger_rows,
                )

            if forensics:
                f_rows = [
                    (
                        run_id, None, f["coin_symbol"], f["timeframe"], f["side"],
                        f["entry_dt"].strftime("%Y-%m-%d %H:%M:%S"), f["exit_dt"].strftime("%Y-%m-%d %H:%M:%S"),
                        f["upper_wick_pct"], f["lower_wick_pct"], f["body_pct"],
                        f["volume_spike_ratio"], f["pre_atr_pct"], f["pre_rsi"],
                        f["ema_distance_pct"], f["sl_distance_pct"],
                        int(f["reversed_after_wick"]), int(f["ltf_would_prevent"]),
                        f["wick_classification"], f["net_pnl_inr"],
                    )
                    for f in forensics
                ]
                cur.executemany(
                    """
                    INSERT INTO wick_forensics (
                        run_id, trade_id, coin_symbol, timeframe, side, entry_dt, exit_dt,
                        upper_wick_pct, lower_wick_pct, body_pct, volume_spike_ratio, pre_atr_pct,
                        pre_rsi, ema_distance_pct, sl_distance_pct, reversed_after_wick,
                        ltf_would_prevent, wick_classification, net_pnl_inr
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    """,
                    f_rows,
                )

        conn.commit()
    finally:
        conn.close()
    return run_id
