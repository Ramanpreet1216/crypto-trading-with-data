"""
Empirical RSI (0-100) Transition, High-Volume Stability & Time-of-Day Analyzer.
Scans real historical data for all eligible coins without fabricating probabilities.
"""
import os
import json
from typing import Dict, Any, List
import numpy as np
import pandas as pd

from superbot.settings import DATA_DIR
from superbot.db import get_raw_connection
from superbot.backtester import load_candles
from superbot.indicators import compute_full_indicators


def analyze_coin_rsi_0_100(
    symbol: str,
    timeframe: str = "1h",
    vol_threshold: float = 1.5,
    bin_size: int = 2,
    horizon: int = 3,
    min_samples: int = 30,
) -> Dict[str, Any]:
    """
    Scan RSI from 0 to 100 in `bin_size`-point buckets on a single coin.
    Measures:
    - Where RSI goes next (avg_next_1_rsi, avg_next_h_rsi, prob_rsi_up, prob_rsi_down)
    - Price directional certainty (prob_price_up_h, prob_price_down_h, avg_price_ret_pct)
    - High-Volume (`vol_ratio >= vol_threshold`) subset vs All-Volume
    - Best IST time window for the strongest RSI zone
    """
    df = load_candles(symbol, timeframe, prefer_db=True)
    if len(df) < 300:
        return {"symbol": symbol, "timeframe": timeframe, "status": "INSUFFICIENT_DATA", "candles": len(df)}

    ind = compute_full_indicators(df)
    rsi = ind["rsi"].to_numpy(dtype=np.float64)
    close = ind["close"].to_numpy(dtype=np.float64)
    vol_r = ind["vol_ratio"].to_numpy(dtype=np.float64)
    ts_ms = ind["timestamp"].to_numpy(dtype=np.int64)

    # IST is UTC + 5h30m = +19800s
    ist_hours = (((ts_ms // 1000) + 19800) % 86400) // 3600

    n = len(ind)
    valid_end = n - horizon
    if valid_end <= 50:
        return {"symbol": symbol, "timeframe": timeframe, "status": "INSUFFICIENT_DATA", "candles": len(df)}

    r_now = rsi[30:valid_end]
    r_next1 = rsi[31:valid_end + 1]
    r_next_h = rsi[30 + horizon:valid_end + horizon]
    c_now = close[30:valid_end]
    c_next_h = close[30 + horizon:valid_end + horizon]
    v_now = vol_r[30:valid_end]
    hr_now = ist_hours[30:valid_end]

    mask = (~np.isnan(r_now)) & (~np.isnan(r_next1)) & (~np.isnan(r_next_h)) & (c_now > 0)
    r_now = r_now[mask]
    r_next1 = r_next1[mask]
    r_next_h = r_next_h[mask]
    ret_h = ((c_next_h[mask] - c_now[mask]) / c_now[mask]) * 100.0
    v_now = v_now[mask]
    hr_now = hr_now[mask]

    bins_all = []
    bins_high_vol = []

    for lo in range(0, 100, bin_size):
        hi = lo + bin_size
        in_bin = (r_now >= lo) & (r_now < hi if hi < 100 else r_now <= 100)

        for subset_name, sub_mask, out_list in [
            ("ALL", in_bin, bins_all),
            ("HIGH_VOL", in_bin & (v_now >= vol_threshold), bins_high_vol),
        ]:
            cnt = int(sub_mask.sum())
            if cnt < min_samples:
                continue
            rn = r_now[sub_mask]
            r1 = r_next1[sub_mask]
            rh = r_next_h[sub_mask]
            rt = ret_h[sub_mask]
            hrs = hr_now[sub_mask]

            p_rsi_up1 = float((r1 > rn).mean() * 100.0)
            p_rsi_up_h = float((rh > rn).mean() * 100.0)
            p_px_up = float((rt > 0).mean() * 100.0)
            p_px_dn = float((rt < 0).mean() * 100.0)
            avg_r_now = float(rn.mean())
            avg_r1 = float(r1.mean())
            avg_rh = float(rh.mean())
            avg_ret = float(rt.mean())

            # Find best 4-hour IST block in this RSI bin
            best_win = "-"
            best_win_acc = 0.0
            target_up = p_px_up >= p_px_dn
            for b_start in range(0, 24, 4):
                hm = (hrs >= b_start) & (hrs < b_start + 4)
                if hm.sum() >= max(8, min_samples // 4):
                    acc = float(((rt[hm] > 0) if target_up else (rt[hm] < 0)).mean() * 100.0)
                    if acc > best_win_acc:
                        best_win_acc = acc
                        best_win = f"{b_start:02d}:00-{b_start+4:02d}:00 IST ({acc:.1f}%, n={int(hm.sum())})"

            out_list.append({
                "rsi_range": f"{lo}-{hi}",
                "rsi_mid": round(avg_r_now, 2),
                "samples": cnt,
                "avg_rsi_next1": round(avg_r1, 2),
                "avg_rsi_next_h": round(avg_rh, 2),
                "rsi_drift_1bar": round(avg_r1 - avg_r_now, 2),
                "rsi_drift_hbar": round(avg_rh - avg_r_now, 2),
                "prob_rsi_up_1bar_pct": round(p_rsi_up1, 1),
                "prob_rsi_up_hbar_pct": round(p_rsi_up_h, 1),
                "prob_price_up_pct": round(p_px_up, 1),
                "prob_price_down_pct": round(p_px_dn, 1),
                "avg_price_ret_pct": round(avg_ret, 3),
                "dominant_bias": "BULLISH_CONT" if p_px_up >= 55.0 else ("BEARISH_CONT" if p_px_dn >= 55.0 else "MIXED"),
                "best_ist_window": best_win,
            })

    # Pick strongest high-volume continuation/reversion zones
    def _best_zones(b_list):
        if not b_list:
            return None, None
        best_bull = max(b_list, key=lambda x: (x["prob_price_up_pct"], x["avg_price_ret_pct"]))
        best_bear = max(b_list, key=lambda x: (x["prob_price_down_pct"], -x["avg_price_ret_pct"]))
        return best_bull, best_bear

    bull_hv, bear_hv = _best_zones(bins_high_vol)
    bull_all, bear_all = _best_zones(bins_all)

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "candles": len(df),
        "horizon_bars": horizon,
        "vol_threshold": vol_threshold,
        "best_high_vol_bull": bull_hv,
        "best_high_vol_bear": bear_hv,
        "best_all_bull": bull_all,
        "best_all_bear": bear_all,
        "bins_all": bins_all,
        "bins_high_vol": bins_high_vol,
    }


def scan_all_coins_rsi(timeframe: str = "1h", vol_threshold: float = 1.5, bin_size: int = 2, horizon: int = 3) -> Dict[str, Any]:
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT symbol FROM coins WHERE is_eligible=1 ORDER BY total_candles DESC")
            coins = [r[0] for r in cur.fetchall()]
    finally:
        conn.close()

    reports = []
    for c in coins:
        res = analyze_coin_rsi_0_100(
            c, timeframe=timeframe, vol_threshold=vol_threshold,
            bin_size=bin_size, horizon=horizon, min_samples=25,
        )
        if res.get("bins_all"):
            reports.append(res)

    out_path = os.path.join(DATA_DIR, f"rsi_0_100_all_coins_{timeframe}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)

    return {"coins_analyzed": len(reports), "timeframe": timeframe, "output_file": out_path, "reports": reports}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Analyze 0-100 RSI Stability across all coins")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--bin-size", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--vol", type=float, default=1.5)
    args = parser.parse_args()

    res = scan_all_coins_rsi(args.timeframe, args.vol, args.bin_size, args.horizon)
    print(f"Analyzed {res['coins_analyzed']} coins on {args.timeframe} -> saved to {res['output_file']}")

    # Print top 15 coins with highest High-Volume Bullish & Bearish RSI zones
    hv_bulls = [r for r in res["reports"] if r.get("best_high_vol_bull")]
    hv_bulls.sort(key=lambda x: (x["best_high_vol_bull"]["prob_price_up_pct"], x["best_high_vol_bull"]["samples"]), reverse=True)
    print("\n=== TOP 15 HIGH-VOLUME BULLISH RSI ZONES (Next 3-bar Price Up % & RSI Drift) ===")
    for r in hv_bulls[:15]:
        b = r["best_high_vol_bull"]
        print(
            f"{r['symbol']:<12} RSI {b['rsi_range']:<6} -> Next3Avg {b['avg_rsi_next_h']:<5} "
            f"| PriceUp={b['prob_price_up_pct']:>5.1f}% (Avg {b['avg_price_ret_pct']:+.2f}%) "
            f"| n={b['samples']:<4} | BestTime: {b['best_ist_window']}"
        )

    hv_bears = [r for r in res["reports"] if r.get("best_high_vol_bear")]
    hv_bears.sort(key=lambda x: (x["best_high_vol_bear"]["prob_price_down_pct"], x["best_high_vol_bear"]["samples"]), reverse=True)
    print("\n=== TOP 15 HIGH-VOLUME BEARISH RSI ZONES (Next 3-bar Price Down % & RSI Drift) ===")
    for r in hv_bears[:15]:
        b = r["best_high_vol_bear"]
        print(
            f"{r['symbol']:<12} RSI {b['rsi_range']:<6} -> Next3Avg {b['avg_rsi_next_h']:<5} "
            f"| PriceDn={b['prob_price_down_pct']:>5.1f}% (Avg {b['avg_price_ret_pct']:+.2f}%) "
            f"| n={b['samples']:<4} | BestTime: {b['best_ist_window']}"
        )
