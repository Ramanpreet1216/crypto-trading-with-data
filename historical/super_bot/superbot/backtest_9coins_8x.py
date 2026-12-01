"""
9.3-Year Chronological Multi-Timeframe Portfolio Backtest (8x Leverage, 2.3:1 TP/SL)
Coins: AVAXUSDT, LINKUSDT, XLMUSDT, AAVEUSDT, HBARUSDT, FETUSDT, BNBUSDT, SOLUSDT, XRPUSDT
- Uses pure NumPy arrays for fast execution (~5s for 9.3 years across 9 coins).
- 4h LONG: RSI 10-20 high-volume (>=1.5x) bounce + optional 4h trend setups
- 1h SHORT: RSI 85-95 high-volume (>=1.5x) exhaustion
- 8x Leverage (with strict SL <= 3.5% spot cap to stay well inside 12.5% liquidation boundary)
- 2.3:1 TP/SL Ratio (with 15m LTF ambiguity check when available)
"""
import json
from datetime import datetime, timezone
from typing import Dict, Any, List
import numpy as np
import pandas as pd

from superbot.settings import ACCOUNTING_CONFIG
from superbot.indicators import compute_full_indicators
from superbot.backtester import load_candles, _compute_summary_metrics, persist_backtest_run, _resolve_ambiguous_bar_ltf
from superbot.accounting import compute_trade_costs
from superbot.wick_analyzer import analyze_trade_wick_forensics

TARGET_9_COINS = [
    "AVAXUSDT", "LINKUSDT", "XLMUSDT", "AAVEUSDT", "HBARUSDT",
    "FETUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
]


def _df_to_arrays(ind: pd.DataFrame) -> Dict[str, np.ndarray]:
    return {
        "ts": ind["timestamp"].to_numpy(dtype=np.int64),
        "open": ind["open"].to_numpy(dtype=np.float64),
        "high": ind["high"].to_numpy(dtype=np.float64),
        "low": ind["low"].to_numpy(dtype=np.float64),
        "close": ind["close"].to_numpy(dtype=np.float64),
        "rsi": ind["rsi"].to_numpy(dtype=np.float64),
        "atr": ind["atr"].to_numpy(dtype=np.float64),
        "adx": ind["adx"].to_numpy(dtype=np.float64),
        "vol_ratio": ind["vol_ratio"].to_numpy(dtype=np.float64),
        "ef": ind["ema_fast"].to_numpy(dtype=np.float64),
        "em": ind["ema_mid"].to_numpy(dtype=np.float64),
        "et": ind["ema_trend"].to_numpy(dtype=np.float64),
        "uw": ind["upper_wick_pct"].to_numpy(dtype=np.float64),
        "lw": ind["lower_wick_pct"].to_numpy(dtype=np.float64),
    }


def load_9coin_datasets() -> dict:
    data_1h, data_4h, data_15m = {}, {}, {}
    timeline_1h = set()
    for sym in TARGET_9_COINS:
        df1h = load_candles(sym, "1h", prefer_db=True)
        df4h = load_candles(sym, "4h", prefer_db=True)
        df15m = load_candles(sym, "15m", prefer_db=False)
        if len(df1h) < 250 or len(df4h) < 220:
            continue
        ind1h = compute_full_indicators(df1h).iloc[205:].reset_index(drop=True)
        ind4h = compute_full_indicators(df4h).iloc[205:].reset_index(drop=True)
        arr1 = _df_to_arrays(ind1h)
        arr4 = _df_to_arrays(ind4h)
        timeline_1h.update(arr1["ts"].tolist())
        data_1h[sym] = {"df": ind1h, "arr": arr1, "ts_map": {int(t): i for i, t in enumerate(arr1["ts"])}}
        data_4h[sym] = {"df": ind4h, "arr": arr4, "ts_map": {int(t): i for i, t in enumerate(arr4["ts"])}}
        if len(df15m) > 0:
            data_15m[sym] = (
                df15m["timestamp"].to_numpy(dtype=np.int64),
                df15m["high"].to_numpy(dtype=np.float64),
                df15m["low"].to_numpy(dtype=np.float64),
            )
    return {"1h": data_1h, "4h": data_4h, "15m": data_15m, "timeline": sorted(timeline_1h)}


def run_9coin_8x_backtest(
    bundle: dict,
    include_4h_trend: bool = True,
    leverage: float = 8.0,
    rr_ratio: float = 2.3,
    margin_pct: float = 0.15,
    max_sl_spot_pct: float = 0.035,
    be_trigger_r: float = 1.0,
    persist: bool = True,
) -> Dict[str, Any]:
    data_1h, data_4h, data_15m, timeline = bundle["1h"], bundle["4h"], bundle["15m"], bundle["timeline"]

    wallet = float(ACCOUNTING_CONFIG.starting_capital_inr)
    peak_wallet = wallet
    max_dd_inr = 0.0
    max_dd_pct = 0.0
    liquidation_warnings = 0

    open_positions: Dict[str, Dict[str, Any]] = {}
    last_exit_ts: Dict[str, int] = {}
    trades: List[Dict[str, Any]] = []
    forensics: List[Dict[str, Any]] = []

    strat_id = "9COINS_8X_23R_BOUNCE_TREND" if include_4h_trend else "9COINS_8X_23R_EXTREME_ONLY"

    for ts in timeline:
        # 1. Manage Open Positions
        for sym in list(open_positions.keys()):
            idx1 = data_1h[sym]["ts_map"].get(ts)
            if idx1 is None:
                continue
            arr1 = data_1h[sym]["arr"]
            pos = open_positions[sym]
            hi = float(arr1["high"][idx1])
            lo = float(arr1["low"][idx1])
            side = pos["side"]

            if side == "LONG":
                if hi > pos["mfe_px"]: pos["mfe_px"] = hi
                if lo < pos["mae_px"]: pos["mae_px"] = lo
                adv_pct = (pos["entry_px"] - lo) / pos["entry_px"] * 100.0
                hit_sl = lo <= pos["sl_px"]
                hit_tp = hi >= pos["tp_px"]
            else:
                if lo < pos["mfe_px"]: pos["mfe_px"] = lo
                if hi > pos["mae_px"]: pos["mae_px"] = hi
                adv_pct = (hi - pos["entry_px"]) / pos["entry_px"] * 100.0
                hit_sl = hi >= pos["sl_px"]
                hit_tp = lo <= pos["tp_px"]

            if adv_pct >= (100.0 / leverage) * 0.90:
                liquidation_warnings += 1

            exit_reason = None
            exit_px = 0.0
            ltf_resolved = False
            is_amb = False

            if hit_sl and hit_tp:
                ltf = data_15m.get(sym)
                if ltf is not None:
                    winner, ltf_resolved, is_amb = _resolve_ambiguous_bar_ltf(
                        ltf[0], ltf[1], ltf[2], ts, ts + 3_600_000, side, pos["sl_px"], pos["tp_px"]
                    )
                else:
                    winner, ltf_resolved, is_amb = "SL", False, True
                if winner == "TP":
                    exit_px, exit_reason = pos["tp_px"], "TP_HIT"
                else:
                    exit_px = pos["sl_px"]
                    exit_reason = "BREAKEVEN_LOCK" if pos["be_active"] else "SL_HIT"
            elif hit_sl:
                exit_px = pos["sl_px"]
                exit_reason = "BREAKEVEN_LOCK" if pos["be_active"] else "SL_HIT"
            elif hit_tp:
                exit_px, exit_reason = pos["tp_px"], "TP_HIT"

            if exit_reason is None:
                if be_trigger_r > 0 and not pos["be_active"]:
                    fav = (pos["mfe_px"] - pos["entry_px"]) if side == "LONG" else (pos["entry_px"] - pos["mfe_px"])
                    if fav >= pos["risk_dist"] * be_trigger_r:
                        pos["sl_px"] = (
                            pos["entry_px"] + pos["risk_dist"] * 0.15
                            if side == "LONG"
                            else pos["entry_px"] - pos["risk_dist"] * 0.15
                        )
                        pos["be_active"] = True
                continue

            hold_hrs = max(0.0, (ts - pos["entry_ts"]) / 3_600_000.0)
            costs = compute_trade_costs(
                side=side, entry_price=pos["entry_px"], exit_price=exit_px,
                margin_inr=pos["margin_inr"], leverage=leverage,
                holding_hours=hold_hrs, cfg=ACCOUNTING_CONFIG,
            )
            cash_net = costs["cash_pnl_before_tax_inr"]
            wallet += cash_net
            if wallet > peak_wallet:
                peak_wallet = wallet
            dd_inr = peak_wallet - wallet
            dd_pct = (dd_inr / max(1.0, peak_wallet)) * 100.0
            if dd_inr > max_dd_inr: max_dd_inr = dd_inr
            if dd_pct > max_dd_pct: max_dd_pct = dd_pct

            mfe_pct = ((pos["mfe_px"] - pos["entry_px"]) / pos["entry_px"] * 100.0) if side == "LONG" else ((pos["entry_px"] - pos["mfe_px"]) / pos["entry_px"] * 100.0)
            mae_pct = ((pos["mae_px"] - pos["entry_px"]) / pos["entry_px"] * 100.0) if side == "LONG" else ((pos["entry_px"] - pos["mae_px"]) / pos["entry_px"] * 100.0)
            entry_dt = datetime.fromtimestamp(pos["entry_ts"] / 1000.0, tz=timezone.utc).replace(tzinfo=None)
            exit_dt = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).replace(tzinfo=None)

            trades.append({
                "coin_symbol": sym,
                "trading_pair": f"B-{sym.replace('USDT', '')}_USDT",
                "strategy_id": strat_id,
                "strategy_version": 1,
                "timeframe": pos["entry_tf"],
                "signal_candle_ts": pos["sig_ts"],
                "entry_ts": pos["entry_ts"],
                "entry_dt": entry_dt,
                "exit_ts": ts,
                "exit_dt": exit_dt,
                "side": side,
                "margin_inr": pos["margin_inr"],
                "leverage": leverage,
                "position_size_inr": costs["notional_inr"],
                "qty": pos["qty"],
                "entry_price": round(pos["entry_px"], 6),
                "exit_price": round(exit_px, 6),
                "stop_loss": round(pos["init_sl_px"], 6),
                "take_profit": round(pos["tp_px"], 6),
                "mfe_pct": round(mfe_pct, 3),
                "mae_pct": round(mae_pct, 3),
                "ltf_resolved": ltf_resolved,
                "is_ambiguous": is_amb,
                "exit_reason": exit_reason,
                "gross_pnl_inr": costs["raw_gross_pnl_inr"],
                "fee_inr": costs["fee_inr"],
                "gst_inr": costs["gst_inr"],
                "funding_inr": costs["funding_inr"],
                "slippage_inr": costs["slippage_inr"],
                "tds_withheld_inr": costs["tds_withheld_inr"],
                "tax_estimate_inr": 0.0,
                "net_pnl_inr": round(cash_net, 2),
                "indicators_json": pos["ind_json"],
                "is_simulated": True,
                "wallet_after": round(wallet, 2),
                "setup_tag": pos["setup_tag"],
            })

            if cash_net <= 0 or "SL" in exit_reason:
                f_rec = analyze_trade_wick_forensics(
                    data_1h[sym]["df"], pos["entry_idx1"], idx1, side,
                    pos["entry_px"], pos["init_sl_px"], cash_net, exit_reason
                )
                f_rec.update({"coin_symbol": sym, "timeframe": pos["entry_tf"], "side": side, "entry_dt": entry_dt, "exit_dt": exit_dt})
                forensics.append(f_rec)

            del open_positions[sym]
            last_exit_ts[sym] = ts

        # 2. Check New Entries
        if len(open_positions) >= 3 or wallet < 2000.0:
            continue
        avail_margin = wallet - sum(p["margin_inr"] for p in open_positions.values())
        if avail_margin < 1000.0:
            continue

        for sym in TARGET_9_COINS:
            if len(open_positions) >= 3:
                break
            if sym in open_positions or sym not in data_1h:
                continue
            if ts - last_exit_ts.get(sym, 0) < 4 * 3_600_000:
                continue

            idx1 = data_1h[sym]["ts_map"].get(ts)
            if idx1 is None or idx1 < 1:
                continue

            sig_side = None
            entry_tf = "1h"
            setup_tag = ""
            atr_v = rsi_v = vol_v = 0.0

            # A. 4h LONG Check
            idx4 = data_4h[sym]["ts_map"].get(ts)
            if idx4 is not None and idx4 >= 1:
                arr4 = data_4h[sym]["arr"]
                k4 = idx4 - 1
                r4 = float(arr4["rsi"][k4])
                v4 = float(arr4["vol_ratio"][k4])
                a4 = float(arr4["atr"][k4])
                adx4 = float(arr4["adx"][k4])
                c4 = float(arr4["close"][k4])
                ef4 = float(arr4["ef"][k4])
                em4 = float(arr4["em"][k4])
                et4 = float(arr4["et"][k4])
                uw4 = float(arr4["uw"][k4])

                if not np.isnan(r4) and not np.isnan(a4) and a4 > 0:
                    if 10.0 <= r4 <= 20.0 and v4 >= 1.5:
                        sig_side, entry_tf, setup_tag = "LONG", "4h", "4H_RSI_10_20_BOUNCE"
                        atr_v, rsi_v, vol_v = a4, r4, v4
                    elif include_4h_trend and (c4 > et4) and (ef4 > em4) and (c4 >= em4 * 0.992) and (42.0 <= r4 <= 58.0) and (adx4 >= 20.0) and (v4 >= 1.2) and (uw4 <= 0.35):
                        sig_side, entry_tf, setup_tag = "LONG", "4h", "4H_TREND_PULLBACK"
                        atr_v, rsi_v, vol_v = a4, r4, v4

            # B. 1h SHORT Exhaustion Check
            if sig_side is None:
                arr1 = data_1h[sym]["arr"]
                k1 = idx1 - 1
                r1 = float(arr1["rsi"][k1])
                v1 = float(arr1["vol_ratio"][k1])
                a1 = float(arr1["atr"][k1])
                lw1 = float(arr1["lw"][k1])
                if not np.isnan(r1) and not np.isnan(a1) and a1 > 0:
                    if 85.0 <= r1 <= 95.0 and v1 >= 1.5 and lw1 <= 0.45:
                        sig_side, entry_tf, setup_tag = "SHORT", "1h", "1H_RSI_85_95_EXHAUSTION"
                        atr_v, rsi_v, vol_v = a1, r1, v1

            if sig_side is None:
                continue

            if sum(1 for op in open_positions.values() if op["side"] == sig_side) >= 2:
                continue

            entry_px = float(data_1h[sym]["arr"]["open"][idx1])
            if entry_px <= 0:
                continue

            raw_sl_dist = atr_v * 1.8
            risk_dist = max(entry_px * 0.010, min(entry_px * max_sl_spot_pct, raw_sl_dist))
            sl_px = entry_px - risk_dist if sig_side == "LONG" else entry_px + risk_dist
            tp_px = entry_px + (risk_dist * rr_ratio) if sig_side == "LONG" else entry_px - (risk_dist * rr_ratio)

            margin_inr = round(min(wallet * margin_pct, avail_margin, 15000.0), 2)
            if margin_inr < 500.0:
                continue

            open_positions[sym] = {
                "side": sig_side,
                "entry_tf": entry_tf,
                "setup_tag": setup_tag,
                "sig_ts": ts - (14_400_000 if entry_tf == "4h" else 3_600_000),
                "entry_ts": ts,
                "entry_idx1": idx1,
                "entry_px": entry_px,
                "sl_px": sl_px,
                "init_sl_px": sl_px,
                "tp_px": tp_px,
                "risk_dist": risk_dist,
                "margin_inr": margin_inr,
                "qty": round((margin_inr * leverage) / entry_px, 6),
                "mfe_px": entry_px,
                "mae_px": entry_px,
                "be_active": False,
                "ind_json": json.dumps({"setup": setup_tag, "rsi": round(rsi_v, 2), "vol_ratio": round(vol_v, 2), "lev": leverage}),
            }
            avail_margin -= margin_inr

    metrics = _compute_summary_metrics(
        trades, ACCOUNTING_CONFIG.starting_capital_inr, wallet, max_dd_inr, max_dd_pct, ACCOUNTING_CONFIG
    )
    metrics["liquidation_warnings"] = liquidation_warnings
    run_id = None
    if persist:
        run_id = persist_backtest_run(
            {"trades": trades, "forensics": forensics, "metrics": metrics},
            strategy_id=strat_id,
            run_label=f"9-Coin 8x Lev 2.3:1 R:R ({'Bounce+Trend' if include_4h_trend else 'Extreme RSI Only'})",
            coin_symbol="9_ELITE_COINS",
            timeframe="4h+1h",
            initial_capital_inr=ACCOUNTING_CONFIG.starting_capital_inr,
        )
    return {"run_id": run_id, "trades": trades, "metrics": metrics}


if __name__ == "__main__":
    print("Loading 9-coin 1h/4h/15m datasets...", flush=True)
    bundle = load_9coin_datasets()
    print(f"Loaded {len(bundle['1h'])} coins across {len(bundle['timeline']):,} hourly bars.", flush=True)

    for mode_name, inc_trend in [("EXTREME_ONLY (4h RSI 10-20 + 1h RSI 85-95)", False), ("BOUNCE + 4H TREND + 1H SHORT EXHAUSTION", True)]:
        print(f"\n==================== {mode_name} | 8x Lev | 2.3:1 TP/SL ====================", flush=True)
        res = run_9coin_8x_backtest(bundle, include_4h_trend=inc_trend, leverage=8.0, rr_ratio=2.3, margin_pct=0.15, persist=True)
        m = res["metrics"]
        print(f"Run ID: {res['run_id']}", flush=True)
        print(f"Trades: {m['total_trades']} (W={m['wins']} / L={m['losses']}) | WR: {m['win_rate_pct']}% | PF: {m['profit_factor']} | Sharpe: {m['sharpe_ratio']} | MaxDD: {m['max_drawdown_pct']}% | LiqWarn: {m['liquidation_warnings']}", flush=True)
        print(f"GrossP: ₹{m['gross_profit_inr']:,.2f} | GrossL: ₹{m['gross_loss_inr']:,.2f} | Fees: ₹{m['total_fees_inr']:,.2f} | GST: ₹{m['total_gst_inr']:,.2f} | Funding: ₹{m['total_funding_inr']:,.2f} | Slip: ₹{m['total_slippage_inr']:,.2f}", flush=True)
        print(f"Est Tax: ₹{m['estimated_tax_inr']:,.2f} | FINAL NET PROFIT: ₹{m['final_net_profit_inr']:,.2f} | Ending Wallet: ₹{m['ending_wallet_inr']:,.2f}", flush=True)
        print("Feasibility:", m["feasibility_notes"], flush=True)

        tdf = pd.DataFrame(res["trades"])
        if len(tdf) > 0:
            tdf["year"] = pd.to_datetime(tdf["exit_dt"]).dt.year
            print("By Setup:", flush=True)
            for st, grp in tdf.groupby("setup_tag"):
                print(f"  {st:<26} Trades={len(grp):<4} Wins={int((grp['net_pnl_inr']>0).sum()):<3} WR={(grp['net_pnl_inr']>0).mean()*100:>5.1f}% CashNet=₹{grp['net_pnl_inr'].sum():>10,.2f}", flush=True)
            print("By Year (2017-2026):", flush=True)
            for yr, grp in tdf.groupby("year"):
                print(f"  {yr}: Trades={len(grp):<3} Wins={int((grp['net_pnl_inr']>0).sum()):<3} WR={(grp['net_pnl_inr']>0).mean()*100:>5.1f}% CashNet=₹{grp['net_pnl_inr'].sum():>10,.2f}", flush=True)
            print("By Coin:", flush=True)
            for cn, grp in tdf.groupby("coin_symbol"):
                print(f"  {cn:<10}: Trades={len(grp):<3} Wins={int((grp['net_pnl_inr']>0).sum()):<3} WR={(grp['net_pnl_inr']>0).mean()*100:>5.1f}% CashNet=₹{grp['net_pnl_inr'].sum():>10,.2f}", flush=True)
