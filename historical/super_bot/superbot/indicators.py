"""Vectorized Technical Indicators & Candle Structure Features for Super Bot."""
import numpy as np
import pandas as pd


def compute_full_indicators(
    df: pd.DataFrame,
    ema_fast: int = 9,
    ema_mid: int = 21,
    ema_slow: int = 50,
    ema_trend: int = 200,
    rsi_period: int = 14,
    atr_period: int = 14,
    adx_period: int = 14,
    vol_sma_period: int = 20,
) -> pd.DataFrame:
    """Compute indicators strictly causally (no future bar leakage)."""
    out = df.copy()
    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)
    v = out["volume"].astype(float)

    # EMAs
    out["ema_fast"] = c.ewm(span=ema_fast, adjust=False).mean()
    out["ema_mid"] = c.ewm(span=ema_mid, adjust=False).mean()
    out["ema_slow"] = c.ewm(span=ema_slow, adjust=False).mean()
    out["ema_trend"] = c.ewm(span=ema_trend, adjust=False).mean()

    # MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Wilder's RSI
    delta = c.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    # True Range & ATR
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr"] = tr.ewm(alpha=1.0 / atr_period, min_periods=atr_period, adjust=False).mean()
    out["atr_pct"] = (out["atr"] / (c + 1e-12)) * 100.0

    # Wilder's ADX
    up_move = h - h.shift(1)
    down_move = l.shift(1) - l
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_adx = tr.ewm(alpha=1.0 / adx_period, min_periods=adx_period, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1.0 / adx_period, adjust=False).mean() / (atr_adx + 1e-12)
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1.0 / adx_period, adjust=False).mean() / (atr_adx + 1e-12)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)
    out["adx"] = dx.ewm(alpha=1.0 / adx_period, adjust=False).mean()

    # Volume & Volume Velocity
    out["vol_sma"] = v.rolling(vol_sma_period, min_periods=1).mean()
    out["vol_ratio"] = v / (out["vol_sma"] + 1e-12)
    out["vol_velocity"] = out["vol_ratio"] - out["vol_ratio"].shift(1).fillna(1.0)

    # Candle Geometry (Body & Wick Ratios)
    rng = (h - l).replace(0, np.nan)
    body_top = np.maximum(o, c)
    body_bot = np.minimum(o, c)
    out["upper_wick_pct"] = ((h - body_top) / rng).fillna(0.0).clip(0.0, 1.0)
    out["lower_wick_pct"] = ((body_bot - l) / rng).fillna(0.0).clip(0.0, 1.0)
    out["body_pct"] = ((body_top - body_bot) / rng).fillna(0.0).clip(0.0, 1.0)
    out["ema_dist_pct"] = ((c - out["ema_mid"]) / (out["ema_mid"] + 1e-12)) * 100.0

    # Causal Support / Resistance & Donchian Breakout Levels (shifted by 1!)
    out["donchian_high_20"] = h.rolling(20).max().shift(1)
    out["donchian_low_20"] = l.rolling(20).min().shift(1)
    out["donchian_high_55"] = h.rolling(55).max().shift(1)
    out["donchian_low_55"] = l.rolling(55).min().shift(1)

    return out
