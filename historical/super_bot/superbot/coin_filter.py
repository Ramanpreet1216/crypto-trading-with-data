"""
Coin Quality, Liquidity, Fake-Wick & BTC-Correlation Blacklist Engine.
Evaluates every coin from real historical data and updates `coins.is_eligible`
and `strategies.status` so low-volume, fake-wick, or decoupled coins are blacklisted.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from superbot.settings import (
    EXCLUDED_SYMBOLS,
    MIN_DAILY_VOL_USDT,
    MIN_BTC_CORRELATION,
    MAX_FAKE_WICK_RATE_PCT,
    MIN_1H_CANDLES,
)
from superbot.db import get_raw_connection
from superbot.backtester import load_candles


def ensure_coin_quality_columns():
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            for col_def in [
                "ALTER TABLE coins ADD COLUMN IF NOT EXISTS avg_daily_vol_usdt DOUBLE NOT NULL DEFAULT 0",
                "ALTER TABLE coins ADD COLUMN IF NOT EXISTS btc_correlation DOUBLE NOT NULL DEFAULT 0",
                "ALTER TABLE coins ADD COLUMN IF NOT EXISTS fake_wick_rate_pct DOUBLE NOT NULL DEFAULT 0",
                "ALTER TABLE coins MODIFY COLUMN exclusion_reason VARCHAR(255) NULL",
            ]:
                cur.execute(col_def)
        conn.commit()
    finally:
        conn.close()


def apply_coin_quality_filter(
    min_daily_vol_usdt: float = MIN_DAILY_VOL_USDT,
    min_btc_corr: float = MIN_BTC_CORRELATION,
    max_fake_wick_pct: float = MAX_FAKE_WICK_RATE_PCT,
    min_1h_candles: int = MIN_1H_CANDLES,
) -> dict:
    """Measure every coin's volume, fake-wick rate & BTC correlation and blacklist failures."""
    ensure_coin_quality_columns()
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT symbol FROM coins ORDER BY symbol")
            symbols = [r[0] for r in cur.fetchall()]
    finally:
        conn.close()

    btc_1h = load_candles("BTCUSDT", "1h", prefer_db=True)
    btc_ret = btc_1h.set_index("timestamp")["close"].pct_change().dropna().tail(3000)

    approved = []
    blacklisted = []
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            for sym in symbols:
                reasons = []
                avg_vol_usdt = 0.0
                fake_wick_pct = 100.0
                btc_corr = 0.0

                if sym in EXCLUDED_SYMBOLS:
                    reasons.append("Pegged/Stable/Non-directional asset")
                if not sym.isascii() or not sym.isalnum():
                    reasons.append("Non-ASCII/Malformed symbol")

                df1h = load_candles(sym, "1h", prefer_db=True)
                df1d = load_candles(sym, "1d", prefer_db=True)

                if len(df1h) < min_1h_candles:
                    reasons.append(f"Low 1h history ({len(df1h)} < {min_1h_candles})")

                if len(df1h) >= 200:
                    if len(df1d) >= 15:
                        d30 = df1d.tail(30)
                        avg_vol_usdt = float((d30["close"] * d30["volume"]).mean())
                    else:
                        h720 = df1h.tail(720)
                        avg_vol_usdt = float((h720["close"] * h720["volume"]).sum() / max(1.0, len(h720) / 24.0))

                    if avg_vol_usdt < min_daily_vol_usdt:
                        reasons.append(f"Low 24h volume (${avg_vol_usdt/1e6:.2f}M < ${min_daily_vol_usdt/1e6:.0f}M)")

                    sub = df1h.tail(2000)
                    rng = (sub["high"] - sub["low"]).replace(0, np.nan)
                    bt = np.maximum(sub["open"], sub["close"])
                    bb = np.minimum(sub["open"], sub["close"])
                    uw = ((sub["high"] - bt) / rng).fillna(0.0)
                    lw = ((bb - sub["low"]) / rng).fillna(0.0)
                    max_w = np.maximum(uw, lw)
                    bar_pct = (rng / sub["close"]).fillna(0.0) * 100.0
                    fake_wick_pct = float((((max_w >= 0.65) & (bar_pct >= 2.0)) | (sub["volume"] <= 0)).mean() * 100.0)

                    if fake_wick_pct > max_fake_wick_pct:
                        reasons.append(f"High fake-wick rate ({fake_wick_pct:.2f}% > {max_fake_wick_pct:.1f}%)")

                    if sym == "BTCUSDT":
                        btc_corr = 1.0
                    else:
                        s_ret = df1h.set_index("timestamp")["close"].pct_change().dropna()
                        joined = pd.concat([btc_ret, s_ret], axis=1, join="inner").dropna()
                        btc_corr = float(joined.iloc[:, 0].corr(joined.iloc[:, 1])) if len(joined) >= 100 else 0.0
                        if np.isnan(btc_corr):
                            btc_corr = 0.0

                    if btc_corr < min_btc_corr:
                        reasons.append(f"Weak BTC trend correlation ({btc_corr:.3f} < {min_btc_corr:.2f})")

                is_elig = len(reasons) == 0
                excl_reason = (" | ".join(reasons))[:250] if reasons else None

                cur.execute(
                    """
                    UPDATE coins SET
                        avg_daily_vol_usdt=%s,
                        btc_correlation=%s,
                        fake_wick_rate_pct=%s,
                        is_eligible=%s,
                        exclusion_reason=%s,
                        updated_at=%s
                    WHERE symbol=%s
                    """,
                    (round(avg_vol_usdt, 2), round(btc_corr, 3), round(fake_wick_pct, 2), int(is_elig), excl_reason, now_str, sym),
                )

                if is_elig:
                    approved.append({
                        "symbol": sym,
                        "vol_m": round(avg_vol_usdt / 1e6, 2),
                        "btc_corr": round(btc_corr, 3),
                        "fake_wick_pct": round(fake_wick_pct, 2),
                    })
                else:
                    blacklisted.append({"symbol": sym, "reason": excl_reason})
                    cur.execute(
                        "UPDATE strategies SET status='BLACKLISTED' WHERE coin_symbol=%s AND status != 'BLACKLISTED'",
                        (sym,),
                    )
        conn.commit()
    finally:
        conn.close()

    return {
        "approved_count": len(approved),
        "blacklisted_count": len(blacklisted),
        "approved_coins": approved,
        "blacklisted_sample": blacklisted[:20],
    }


if __name__ == "__main__":
    res = apply_coin_quality_filter()
    print(f"Approved High-Vol BTC-Aligned Clean Coins ({res['approved_count']}):")
    for c in sorted(res["approved_coins"], key=lambda x: x["vol_m"], reverse=True):
        print(f"  ✅ {c['symbol']:<12} Vol=${c['vol_m']:>7.2f}M | BTC_Corr={c['btc_corr']:.3f} | FakeWick={c['fake_wick_pct']:.2f}%")
    print(f"\nBlacklisted / Rejected Coins: {res['blacklisted_count']}")
    for b in res["blacklisted_sample"][:15]:
        print(f"  ❌ {b['symbol']:<12} -> {b['reason']}")
