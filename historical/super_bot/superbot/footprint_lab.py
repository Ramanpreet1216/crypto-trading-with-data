"""Isolated Order-Flow Footprint (Taker Buy/Sell Delta) Live Scanner & 1-Year Daily-Trade Lab."""
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from superbot.accounting import compute_trade_costs
from superbot.settings import ACCOUNTING_CONFIG, BASE_DIR

FOOTPRINT_COINS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "ADAUSDT",
    "AAVEUSDT", "FETUSDT", "TAOUSDT", "LTCUSDT", "XRPUSDT",
    "BNBUSDT", "LINKUSDT", "AVAXUSDT", "SUIUSDT", "NEARUSDT",
]

CACHE_PATH = os.path.join(BASE_DIR, "footprint_1y_cache.json")


def _fetch_binance_klines(symbol: str, interval: str = "1h", limit: int = 1500, end_time: Optional[int] = None) -> List[list]:
    url = f"https://fapi.binance.com/fapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}"
    if end_time is not None:
        url += f"&endTime={int(end_time)}"
    raw = json.loads(urllib.request.urlopen(url, timeout=10).read())
    # Compact tuple: [open_ts_ms, open, high, low, close, total_vol, taker_buy_vol]
    return [
        [int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[9])]
        for r in raw
    ]


def _download_1y_1h(symbol: str, days: int = 365) -> List[list]:
    target_bars = days * 24 + 220
    all_bars: List[list] = []
    end_ms: Optional[int] = None
    for _ in range(8):
        chunk = _fetch_binance_klines(symbol, "1h", limit=1500, end_time=end_ms)
        if not chunk:
            break
        all_bars = chunk + all_bars
        if len(all_bars) >= target_bars or len(chunk) < 1500:
            break
        end_ms = int(chunk[0][0]) - 1
    # Deduplicate & sort ascending by timestamp
    dedup = {b[0]: b for b in all_bars}
    ordered = [dedup[k] for k in sorted(dedup.keys())]
    return ordered[-target_bars:]


def ensure_1y_cache(force_refresh: bool = False) -> Dict[str, Any]:
    """Load cached 1-Year (365d) 1h Binance Delta candles, downloading if missing or stale (>6h)."""
    if not force_refresh and os.path.exists(CACHE_PATH):
        age_sec = time.time() - os.path.getmtime(CACHE_PATH)
        if age_sec < 6 * 3600:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)

    data: Dict[str, List[list]] = {}
    for sym in FOOTPRINT_COINS:
        try:
            data[sym] = _download_1y_1h(sym, days=365)
        except Exception:
            data[sym] = []
    payload = {"updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "coins": data}
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload


def _eval_backtest_for_coin(symbol: str, bars: List[list], margin_inr: float, leverage: float) -> Dict[str, Any]:
    if len(bars) < 260:
        return {
            "symbol": symbol, "days_traded": 0, "total_trades": 0, "tp_hits": 0, "be_hits": 0, "sl_hits": 0,
            "win_rate_pct": 0.0, "tp_sl_wr_pct": 0.0, "profit_factor": 0.0,
            "gross_wins_inr": 0.0, "sl_losses_inr": 0.0, "total_costs_inr": 0.0,
            "tax_312_inr": 0.0, "net_pocket_inr": 0.0, "verdict": "NO_DATA",
            "reason_simple": "Not enough 1h history.", "trades": [],
        }

    arr = np.array(bars, dtype=np.float64)
    ts = arr[:, 0].astype(np.int64)
    op, hi, lo, cl, vol, tb = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    tsell = np.maximum(0.0, vol - tb)
    delta_pct = np.where(vol > 0, ((tb - tsell) / vol) * 100.0, 0.0)
    buy_pct = np.where(vol > 0, (tb / vol) * 100.0, 50.0)

    c_ser = pd.Series(cl)
    e21 = c_ser.ewm(span=21, adjust=False).mean().to_numpy(dtype=np.float64)
    e200 = c_ser.ewm(span=200, adjust=False).mean().to_numpy(dtype=np.float64)
    dates = pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m-%d").to_numpy()
    dt_strs = pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M").to_numpy()

    # Exact 365-day window (after 220-bar EMA200 warmup)
    start_idx = max(210, len(bars) - 365 * 24)
    traded_days = set()
    trades: List[Dict[str, Any]] = []
    i = start_idx

    while i < len(bars) - 2:
        day_s = str(dates[i])
        if day_s in traded_days:
            i += 1
            continue

        sig = None
        if cl[i] > e21[i] > e200[i] and delta_pct[i] > 12.0:
            sig = "LONG"
        elif cl[i] < e21[i] < e200[i] and delta_pct[i] < -12.0:
            sig = "SHORT"

        if not sig:
            i += 1
            continue

        traded_days.add(day_s)
        ep = float(cl[i])
        rd = ep * 0.015
        init_sl = ep - rd if sig == "LONG" else ep + rd
        tp = ep + rd * 1.50 if sig == "LONG" else ep - rd * 1.50
        be_trig_px = ep + rd if sig == "LONG" else ep - rd
        be_lock_px = ep + rd * 0.10 if sig == "LONG" else ep - rd * 0.10

        sl = init_sl
        be_on = False
        exit_idx = None
        exit_px = float(cl[-1])
        exit_reason = "OPEN_END"

        for k in range(i + 1, len(bars)):
            hk, lk = float(hi[k]), float(lo[k])
            if sig == "LONG":
                if lk <= sl:
                    exit_idx, exit_px = k, sl
                    exit_reason = "BREAKEVEN_LOCK" if be_on else "SL_HIT"
                    break
                if hk >= tp:
                    exit_idx, exit_px, exit_reason = k, tp, "TP_HIT"
                    break
                if not be_on and hk >= be_trig_px:
                    sl = be_lock_px
                    be_on = True
            else:
                if hk >= sl:
                    exit_idx, exit_px = k, sl
                    exit_reason = "BREAKEVEN_LOCK" if be_on else "SL_HIT"
                    break
                if lk <= tp:
                    exit_idx, exit_px, exit_reason = k, tp, "TP_HIT"
                    break
                if not be_on and lk <= be_trig_px:
                    sl = be_lock_px
                    be_on = True

        if exit_idx is None:
            break  # still open at end of dataset

        hold_h = max(1.0, (int(ts[exit_idx]) - int(ts[i])) / 3_600_000.0)
        costs = compute_trade_costs(sig, ep, exit_px, margin_inr, leverage, hold_h, cfg=ACCOUNTING_CONFIG)
        net_pre = float(costs["cash_pnl_before_tax_inr"])
        tax_312 = round(net_pre * 0.312, 2) if net_pre > 0.0 else 0.0
        net_pocket = round(net_pre - tax_312, 2)

        trades.append({
            "trade_no": len(trades) + 1,
            "symbol": symbol,
            "side": sig,
            "entry_ts": int(ts[i]),
            "exit_ts": int(ts[exit_idx]),
            "entry_dt": str(dt_strs[i]),
            "exit_dt": str(dt_strs[exit_idx]),
            "duration_hrs": round(hold_h, 1),
            "entry_price": round(ep, 6),
            "exit_price": round(exit_px, 6),
            "initial_sl": round(init_sl, 6),
            "be_trigger": round(be_trig_px, 6),
            "be_lock": round(be_lock_px, 6),
            "take_profit": round(tp, 6),
            "exit_reason": exit_reason,
            "buy_pct": round(float(buy_pct[i]), 1),
            "delta_pct": round(float(delta_pct[i]), 1),
            "gross_pnl_inr": round(float(costs["raw_gross_pnl_inr"]), 2),
            "costs_inr": round(float(costs["total_trading_expenses_inr"]), 2),
            "pre_tax_net_inr": round(net_pre, 2),
            "tax_312_inr": tax_312,
            "net_pocket_inr": net_pocket,
        })
        i = exit_idx + 1  # causal: next scan only after trade closes

    tp_h = sum(1 for t in trades if t["exit_reason"] == "TP_HIT")
    be_h = sum(1 for t in trades if t["exit_reason"] == "BREAKEVEN_LOCK")
    sl_h = sum(1 for t in trades if t["exit_reason"] == "SL_HIT")
    tot = len(trades)
    wr = round((tp_h + be_h) / tot * 100.0, 1) if tot else 0.0
    tp_sl_wr = round(tp_h / (tp_h + sl_h) * 100.0, 1) if (tp_h + sl_h) else 0.0

    gross_wins = round(sum(t["gross_pnl_inr"] for t in trades if t["gross_pnl_inr"] > 0), 2)
    sl_losses = round(sum(t["gross_pnl_inr"] for t in trades if t["gross_pnl_inr"] <= 0), 2)
    tot_costs = round(sum(t["costs_inr"] for t in trades), 2)
    tot_tax = round(sum(t["tax_312_inr"] for t in trades), 2)
    net_pocket = round(sum(t["net_pocket_inr"] for t in trades), 2)

    win_sum = sum(t["net_pocket_inr"] for t in trades if t["net_pocket_inr"] > 0)
    loss_sum = sum(abs(t["net_pocket_inr"]) for t in trades if t["net_pocket_inr"] <= 0)
    pf = round(win_sum / loss_sum, 2) if loss_sum > 0 else (9.99 if win_sum > 0 else 0.0)

    if net_pocket > 0 and pf >= 1.25 and tot >= 20:
        verdict = "GOOD COIN"
        reason = f"Profitable after 31.2% tax (+₹{net_pocket:,.0f} net, PF {pf}, {tp_h} TP vs {sl_h} SL)."
    elif net_pocket > 0:
        verdict = "MARGINAL"
        reason = f"Slightly green (+₹{net_pocket:,.0f}) — thin edge after fees & 31.2% tax (PF {pf})."
    else:
        verdict = "SKIP (LOSS)"
        reason = f"Lost -₹{abs(net_pocket):,.0f} after fees & 31.2% tax ({tp_h} TP vs {sl_h} SL)."

    return {
        "symbol": symbol,
        "days_traded": tot,
        "total_trades": tot,
        "tp_hits": tp_h,
        "be_hits": be_h,
        "sl_hits": sl_h,
        "win_rate_pct": wr,
        "tp_sl_wr_pct": tp_sl_wr,
        "profit_factor": pf,
        "gross_wins_inr": gross_wins,
        "sl_losses_inr": sl_losses,
        "total_costs_inr": tot_costs,
        "tax_312_inr": tot_tax,
        "net_pocket_inr": net_pocket,
        "verdict": verdict,
        "reason_simple": reason,
        "trades": trades,
    }


def run_1y_footprint_backtest(margin_inr: float = 25000.0, leverage: float = 5.0, force_refresh: bool = False) -> Dict[str, Any]:
    cache = ensure_1y_cache(force_refresh=force_refresh)
    coins_map = cache.get("coins", {})
    leaderboard = []
    trades_by_coin = {}
    for sym in FOOTPRINT_COINS:
        res = _eval_backtest_for_coin(sym, coins_map.get(sym, []), margin_inr=margin_inr, leverage=leverage)
        trades_by_coin[sym] = list(reversed(res.pop("trades", [])))  # newest first for UI
        leaderboard.append(res)
    leaderboard.sort(key=lambda x: x["net_pocket_inr"], reverse=True)
    return {
        "updated_utc": cache.get("updated_utc"),
        "margin_inr": margin_inr,
        "leverage": leverage,
        "rules_summary": "Max 1 trade/day • 1h EMA21/EMA200 Trend + Inner-Candle Delta (> +12% LONG / < -12% SHORT) • SL 1.5% • TP 2.25% (1.5R) • +1.0R → +0.10R BE Lock • 31.2% Per-Win Tax (Zero Loss Offset)",
        "leaderboard": leaderboard,
        "trades_by_coin": trades_by_coin,
    }


def get_trade_chart_bars(symbol: str, entry_ts: int, exit_ts: int) -> List[Dict[str, Any]]:
    cache = ensure_1y_cache(force_refresh=False)
    bars = cache.get("coins", {}).get(symbol.upper(), [])
    if not bars:
        return []
    pad_before = 8 * 3_600_000
    pad_after = 6 * 3_600_000
    lo_ts = entry_ts - pad_before
    hi_ts = exit_ts + pad_after
    out = []
    for b in bars:
        if lo_ts <= b[0] <= hi_ts:
            v = max(1e-9, b[5])
            buy_pct = round((b[6] / v) * 100.0, 1)
            out.append({
                "ts": b[0],
                "dt": datetime.fromtimestamp(b[0] / 1000.0, tz=timezone.utc).strftime("%m-%d %H:%M"),
                "open": b[1], "high": b[2], "low": b[3], "close": b[4],
                "vol": b[5], "buy_pct": buy_pct, "delta_pct": round((buy_pct - 50.0) * 2.0, 1),
            })
    return out


def scan_live_footprint() -> Dict[str, Any]:
    rows = []
    for sym in FOOTPRINT_COINS:
        try:
            b1h = _fetch_binance_klines(sym, "1h", limit=220)
            b15 = _fetch_binance_klines(sym, "15m", limit=20)
            if len(b1h) < 205:
                continue
            arr = np.array(b1h, dtype=np.float64)
            cl, op, hi, lo, vol, tb = arr[:, 4], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 5], arr[:, 6]
            c_ser = pd.Series(cl)
            e21 = c_ser.ewm(span=21, adjust=False).mean().to_numpy()
            e200 = c_ser.ewm(span=200, adjust=False).mean().to_numpy()

            k = -2  # last closed 1h bar
            live_px = float(cl[-1])
            v_k = max(1e-9, float(vol[k]))
            buy_pct_1h = round(float(tb[k]) / v_k * 100.0, 1)
            sell_pct_1h = round(100.0 - buy_pct_1h, 1)
            delta_1h = round(buy_pct_1h - sell_pct_1h, 1)

            # Live forming/latest 15m candle pressure
            b15_k = b15[-2] if len(b15) >= 2 else b15[-1]
            v15 = max(1e-9, float(b15_k[5]))
            buy_pct_15m = round(float(b15_k[6]) / v15 * 100.0, 1)
            delta_15m = round(buy_pct_15m - (100.0 - buy_pct_15m), 1)

            bull_trend = bool(cl[k] > e21[k] > e200[k])
            bear_trend = bool(cl[k] < e21[k] < e200[k])
            trend_lbl = "BULLISH" if bull_trend else ("BEARISH" if bear_trend else "CHOPPY")

            # Absorption / Imbalance detection on last closed 1h bar
            is_green = cl[k] > op[k]
            if delta_1h < -10.0 and is_green:
                flow_tag = "BULL ABSORPTION"
            elif delta_1h > 10.0 and not is_green:
                flow_tag = "BEAR ABSORPTION"
            elif delta_1h > 12.0:
                flow_tag = "BUY IMBALANCE"
            elif delta_1h < -12.0:
                flow_tag = "SELL IMBALANCE"
            else:
                flow_tag = "BALANCED"

            sig = "WAIT"
            if bull_trend and delta_1h > 12.0:
                sig = "BUY LONG"
            elif bear_trend and delta_1h < -12.0:
                sig = "SELL SHORT"

            ep = live_px
            rd = ep * 0.015
            if sig == "BUY LONG" or (sig == "WAIT" and bull_trend):
                sl, be_t, be_l, tp = ep - rd, ep + rd, ep + rd * 0.10, ep + rd * 1.50
            else:
                sl, be_t, be_l, tp = ep + rd, ep - rd, ep - rd * 0.10, ep - rd * 1.50

            rows.append({
                "symbol": sym,
                "live_price": live_px,
                "trend": trend_lbl,
                "buy_pct_1h": buy_pct_1h,
                "sell_pct_1h": sell_pct_1h,
                "delta_1h": delta_1h,
                "delta_15m": delta_15m,
                "flow_tag": flow_tag,
                "signal": sig,
                "entry": round(ep, 6),
                "sl": round(sl, 6),
                "be_trigger": round(be_t, 6),
                "be_lock": round(be_l, 6),
                "tp": round(tp, 6),
            })
        except Exception:
            pass
    rows.sort(key=lambda r: (0 if r["signal"] != "WAIT" else 1, -abs(r["delta_1h"])))
    return {"scanned_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "coins": rows}
