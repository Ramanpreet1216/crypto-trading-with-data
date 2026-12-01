"""Historical Wick Forensics & Liquidity-Sweep Classification Engine (Phase 9)."""
from typing import Dict, Any
import pandas as pd


def analyze_trade_wick_forensics(
    df: pd.DataFrame,
    entry_idx: int,
    exit_idx: int,
    side: str,
    entry_price: float,
    stop_loss: float,
    net_pnl_inr: float,
    exit_reason: str,
) -> Dict[str, Any]:
    """
    Inspect candle wick geometry, volatility, RSI, EMA distance, and post-exit behavior
    to classify whether a losing trade was a liquidity sweep, false breakout, genuine reversal,
    or normal volatility stop-out.
    """
    sig_idx = max(0, entry_idx - 1)
    sig_row = df.iloc[sig_idx]
    exit_row = df.iloc[min(len(df) - 1, exit_idx)]

    upper_wick = float(exit_row.get("upper_wick_pct", 0.0) or 0.0) * 100.0
    lower_wick = float(exit_row.get("lower_wick_pct", 0.0) or 0.0) * 100.0
    body_pct = float(exit_row.get("body_pct", 0.0) or 0.0) * 100.0
    vol_spike = float(sig_row.get("vol_ratio", 1.0) or 1.0)
    pre_atr = float(sig_row.get("atr_pct", 0.0) or 0.0)
    pre_rsi = float(sig_row.get("rsi", 50.0) or 50.0)
    ema_dist = float(sig_row.get("ema_dist_pct", 0.0) or 0.0)
    sl_dist = abs(entry_price - stop_loss) / max(1e-12, entry_price) * 100.0

    # Check post-exit 3-bar trajectory (only for post-mortem analysis, NEVER used for trade signal)
    reversed_after = False
    end_look = min(len(df), exit_idx + 4)
    if exit_idx + 1 < end_look:
        post_slice = df.iloc[exit_idx + 1:end_look]
        if side == "LONG" and float(post_slice["close"].max()) > entry_price * 1.004:
            reversed_after = True
        elif side == "SHORT" and float(post_slice["close"].min()) < entry_price * 0.996:
            reversed_after = True

    sig_wick = float(sig_row.get("upper_wick_pct", 0.0) if side == "LONG" else sig_row.get("lower_wick_pct", 0.0))
    ltf_would_prevent = bool(sig_wick > 0.35 or (vol_spike < 1.0 and "SL" in exit_reason))

    # Classify wick cause
    if "SL" not in exit_reason:
        classification = "WIN_OR_TRAILING"
    elif side == "LONG" and lower_wick >= 45.0 and reversed_after:
        classification = "LIQUIDITY_SWEEP"
    elif side == "SHORT" and upper_wick >= 45.0 and reversed_after:
        classification = "LIQUIDITY_SWEEP"
    elif sig_wick >= 0.35:
        classification = "FALSE_BREAKOUT"
    elif body_pct >= 65.0 and not reversed_after:
        classification = "GENUINE_REVERSAL"
    else:
        classification = "NORMAL_VOLATILITY"

    return {
        "upper_wick_pct": round(upper_wick, 2),
        "lower_wick_pct": round(lower_wick, 2),
        "body_pct": round(body_pct, 2),
        "volume_spike_ratio": round(vol_spike, 2),
        "pre_atr_pct": round(pre_atr, 3),
        "pre_rsi": round(pre_rsi, 2),
        "ema_distance_pct": round(ema_dist, 3),
        "sl_distance_pct": round(sl_dist, 3),
        "reversed_after_wick": reversed_after,
        "ltf_would_prevent": ltf_would_prevent,
        "wick_classification": classification,
        "net_pnl_inr": round(net_pnl_inr, 2),
    }
