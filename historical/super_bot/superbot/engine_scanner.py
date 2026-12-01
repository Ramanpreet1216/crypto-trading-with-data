"""Engine 1 – Intelligent Multi-Coin Market Scanner."""
import json
import time
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

from superbot.db import get_raw_connection
from superbot.indicators import compute_full_indicators
from superbot.backtester import load_candles


class IntelligentScanner:
    """
    Continuously evaluates eligible coins using coin-specific validated strategies,
    BTC correlation/regime, liquidity filters, and multi-timeframe alignment.
    """

    def __init__(self):
        self.last_scan_results: List[Dict[str, Any]] = []
        self.last_btc_regime: Dict[str, Any] = {"regime": "NEUTRAL", "rsi": 50.0, "adx": 20.0}
        self.last_scan_at: Optional[str] = None

    def fetch_live_candles(self, symbol: str, interval: str = "1h", limit: int = 220) -> pd.DataFrame:
        """Fetch live candles from Binance/CoinDCX public API; fall back to local historical CSV/DB."""
        try:
            r = requests.get(
                "https://api.binance.com/api/v3/klines",
                params={"symbol": symbol, "interval": interval, "limit": limit},
                timeout=4.0,
            )
            if r.status_code == 200:
                raw = r.json()
                if isinstance(raw, list) and len(raw) >= 50:
                    rows = [
                        {
                            "timestamp": int(c[0]),
                            "datetime": datetime.fromtimestamp(c[0] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                            "open": float(c[1]),
                            "high": float(c[2]),
                            "low": float(c[3]),
                            "close": float(c[4]),
                            "volume": float(c[5]),
                        }
                        for c in raw
                    ]
                    return pd.DataFrame(rows)
        except Exception:
            pass

        # Offline / localhost fallback from verified CSV/MariaDB data
        df = load_candles(symbol, interval, prefer_db=True)
        if len(df) > limit:
            df = df.iloc[-limit:].reset_index(drop=True)
        return df

    def get_btc_macro_state(self, prefer_offline: bool = False) -> Dict[str, Any]:
        df = load_candles("BTCUSDT", "1h", prefer_db=True).tail(250) if prefer_offline else self.fetch_live_candles("BTCUSDT", "1h", 250)
        if len(df) < 55:
            return self.last_btc_regime
        ind = compute_full_indicators(df)
        last = ind.iloc[-1]
        close = float(last["close"])
        ema50 = float(last["ema_slow"])
        ema200 = float(last["ema_trend"])
        rsi = float(last["rsi"])
        adx = float(last["adx"])
        atr_pct = float(last["atr_pct"])

        if adx < 16.0:
            regime = "SIDEWAYS"
        elif atr_pct > 2.5:
            regime = "HIGH_VOLATILITY"
        elif close > ema50 and close > ema200 and rsi >= 52.0:
            regime = "BULLISH"
        elif close < ema50 and close < ema200 and rsi <= 48.0:
            regime = "BEARISH"
        else:
            regime = "NEUTRAL"

        self.last_btc_regime = {
            "regime": regime,
            "close": round(close, 2),
            "rsi": round(rsi, 2),
            "adx": round(adx, 2),
            "atr_pct": round(atr_pct, 3),
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
        return self.last_btc_regime

    def _get_validated_coin_strategies(self, limit: int = 80) -> List[Dict[str, Any]]:
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT s.strategy_id, s.coin_symbol, s.timeframe, s.family, s.version,
                           sp.params_json, oe.composite_score, oe.profit_factor, oe.expectancy_inr,
                           oe.win_rate_pct
                    FROM strategies s
                    JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id
                    JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id
                    JOIN coins c ON s.coin_symbol = c.symbol
                    WHERE s.status IN ('VALIDATED', 'PAPER_ACTIVE')
                      AND oe.split_type = 'OUT_OF_SAMPLE'
                      AND oe.walk_forward_pass = 1
                      AND c.is_eligible = 1
                      AND s.timeframe = '4h'
                      AND oe.win_rate_pct >= 52.0
                      AND oe.profit_factor >= 1.35
                      AND oe.total_trades >= 12
                      AND s.coin_symbol NOT IN ('BNBUSDT', 'XRPUSDT', 'LINKUSDT')
                    ORDER BY oe.win_rate_pct DESC, oe.profit_factor DESC
                    LIMIT %s
                    """,
                    (limit * 4,),
                )
                rows = cur.fetchall()
                by_coin: Dict[str, Dict[str, Any]] = {}
                for r in rows:
                    coin = r[1]
                    cand = {
                        "strategy_id": r[0],
                        "coin_symbol": coin,
                        "timeframe": r[2],
                        "family": r[3],
                        "version": r[4],
                        "params": json.loads(r[5]),
                        "oos_score": float(r[6]),
                        "oos_pf": float(r[7]),
                        "oos_expectancy": float(r[8]),
                        "oos_wr": float(r[9]),
                    }
                    if coin not in by_coin:
                        by_coin[coin] = {**cand, "candidates": [cand]}
                    else:
                        by_coin[coin]["candidates"].append(cand)
                ranked = sorted(by_coin.values(), key=lambda x: x["oos_wr"] * x["oos_pf"], reverse=True)
                return ranked[:limit]
        finally:
            conn.close()

    def scan_market(self, prefer_offline: bool = False, max_coins: int = 30) -> List[Dict[str, Any]]:
        """Scan validated coin-strategy pairs and return structured candidate signals."""
        btc_state = self.get_btc_macro_state(prefer_offline=prefer_offline)
        btc_df = load_candles("BTCUSDT", "1h", prefer_db=True).tail(100) if prefer_offline else self.fetch_live_candles("BTCUSDT", "1h", 100)
        btc_ret = btc_df["close"].pct_change().dropna() if len(btc_df) > 20 else pd.Series(dtype=float)
        btc4_df = load_candles("BTCUSDT", "4h", prefer_db=True).tail(250) if prefer_offline else self.fetch_live_candles("BTCUSDT", "4h", 250)
        btc4_ind = compute_full_indicators(btc4_df).iloc[-2] if len(btc4_df) >= 210 else None
        btc1_ind = compute_full_indicators(btc_df).iloc[-2] if len(btc_df) >= 30 else None
        btc4_bull = bool(float(btc4_ind["close"]) > float(btc4_ind["ema_trend"]) and float(btc4_ind["atr_pct"]) >= 0.8) if btc4_ind is not None else True
        btc4_bear = bool(float(btc4_ind["close"]) < float(btc4_ind["ema_trend"]) and float(btc4_ind["atr_pct"]) >= 0.8) if btc4_ind is not None else True
        btc1_bull = bool(float(btc1_ind["close"]) > float(btc1_ind["ema_mid"]) and float(btc1_ind["rsi"]) >= 48.0) if btc1_ind is not None else True
        btc1_bear = bool(float(btc1_ind["close"]) < float(btc1_ind["ema_mid"]) and float(btc1_ind["rsi"]) <= 52.0) if btc1_ind is not None else True

        strats = self._get_validated_coin_strategies(limit=max_coins * 3)
        if not strats:
            self.last_scan_results = []
            self.last_scan_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            return []

        results = []
        for s in strats[:max_coins]:
            coin = s["coin_symbol"]
            tf = s["timeframe"]
            p = s["params"]
            df = load_candles(coin, tf, prefer_db=True).tail(250) if prefer_offline else self.fetch_live_candles(coin, tf, 250)
            if len(df) < 210:
                continue

            ind = compute_full_indicators(
                df,
                ema_fast=int(p.get("ema_fast", 9)),
                ema_mid=int(p.get("ema_mid", 21)),
                ema_slow=int(p.get("ema_slow", 50)),
                ema_trend=int(p.get("ema_trend", 200)),
                rsi_period=int(p.get("rsi_period", 14)),
            )
            # Evaluate on last COMPLETED bar (-2) to avoid unclosed-wick false entries
            row = ind.iloc[-2] if len(ind) >= 2 else ind.iloc[-1]
            o_px = float(row["open"])
            h_px = float(row["high"])
            l_px = float(row["low"])
            c = float(row["close"])
            body_ratio = abs(c - o_px) / max(1e-9, h_px - l_px)
            rsi = float(row["rsi"])
            adx = float(row["adx"])
            atr = float(row["atr"])
            atr_pct = float(row["atr_pct"])
            vol_r = float(row["vol_ratio"])
            uw = float(row["upper_wick_pct"])
            lw = float(row["lower_wick_pct"])
            ef = float(row["ema_fast"])
            em = float(row["ema_mid"])
            et = float(row["ema_trend"])
            macd_h = float(row["macd_hist"])

            # Higher-timeframe (4h or 1d) trend context
            htf_tf = "4h" if tf in ("15m", "1h") else "1d"
            htf_df = load_candles(coin, htf_tf, prefer_db=True).tail(60) if prefer_offline else self.fetch_live_candles(coin, htf_tf, 60)
            htf_trend = "NEUTRAL"
            if len(htf_df) >= 25:
                htf_ind = compute_full_indicators(htf_df)
                h_last = htf_ind.iloc[-1]
                htf_trend = "BULLISH" if float(h_last["close"]) > float(h_last["ema_mid"]) else "BEARISH"

            # Correlation with BTC
            btc_corr = 0.75
            if len(btc_ret) >= 30 and len(df) >= 35:
                c_ret = df["close"].pct_change().dropna().tail(len(btc_ret))
                min_len = min(len(btc_ret), len(c_ret))
                if min_len >= 20:
                    corr_val = float(np.corrcoef(btc_ret.tail(min_len), c_ret.tail(min_len))[0, 1])
                    if not np.isnan(corr_val):
                        btc_corr = round(corr_val, 3)

            # Evaluate Strategy 9 candidate pool for coin (first valid RSI 35-62 + BTC 4h/1h signal wins)
            signal_side = None
            wick_trap = False
            chosen_cand = s
            family = s.get("family") or p.get("family", "EMA_RSI_PULLBACK")
            shield3_ok = (not (1.2 < vol_r <= 1.5)) and (body_ratio >= 0.25)

            if 20.0 <= adx <= 38.0 and vol_r >= float(p.get("min_vol_ratio", 1.1)) and shield3_ok:
                for cand in s.get("candidates", [s]):
                    cp = cand["params"]
                    cfam = cp.get("family", "EMA_RSI_PULLBACK")
                    smode = cp.get("side_mode", "BOTH")
                    if vol_r < float(cp.get("min_vol_ratio", 1.1)) or adx < float(cp.get("min_adx", 18.0)):
                        continue
                    c_sig, c_trap = None, False
                    if cfam == "DONCHIAN_BREAKOUT":
                        dh, dl = float(row["donchian_high_20"]), float(row["donchian_low_20"])
                        if c > dh and cp["rsi_long_min"] <= rsi <= cp["rsi_long_max"] and (not cp.get("use_ema200", True) or c > et):
                            c_sig, c_trap = "LONG", uw > float(cp.get("max_wick_ratio", 0.45))
                        elif c < dl and cp["rsi_short_min"] <= rsi <= cp["rsi_short_max"] and (not cp.get("use_ema200", True) or c < et):
                            c_sig, c_trap = "SHORT", lw > float(cp.get("max_wick_ratio", 0.45))
                    elif cfam == "MEAN_REVERSION_RSI":
                        if (not cp.get("use_ema200", True) or c > et) and cp["rsi_long_min"] <= rsi <= cp["rsi_long_max"]:
                            c_sig, c_trap = "LONG", lw > float(cp.get("max_wick_ratio", 0.45))
                        elif (not cp.get("use_ema200", True) or c < et) and cp["rsi_short_min"] <= rsi <= cp["rsi_short_max"]:
                            c_sig, c_trap = "SHORT", uw > float(cp.get("max_wick_ratio", 0.45))
                    else:
                        bull_ema = (ef > em) and (c >= em * 0.992) and (not cp.get("use_ema200", True) or c > et)
                        bear_ema = (ef < em) and (c <= em * 1.008) and (not cp.get("use_ema200", True) or c < et)
                        if cp.get("use_macd_confirm", False):
                            bull_ema = bull_ema and macd_h > 0
                            bear_ema = bear_ema and macd_h < 0
                        if bull_ema and cp["rsi_long_min"] <= rsi <= cp["rsi_long_max"]:
                            c_sig, c_trap = "LONG", uw > float(cp.get("max_wick_ratio", 0.45))
                        elif bear_ema and cp["rsi_short_min"] <= rsi <= cp["rsi_short_max"]:
                            c_sig, c_trap = "SHORT", lw > float(cp.get("max_wick_ratio", 0.45))

                    if c_sig == "LONG" and (smode == "SHORT_ONLY" or rsi > 62.0 or not btc4_bull or not btc1_bull):
                        c_sig = None
                    elif c_sig == "SHORT" and (smode == "LONG_ONLY" or rsi < 35.0 or not btc4_bear or not btc1_bear):
                        c_sig = None
                    if c_sig:
                        signal_side, wick_trap, chosen_cand = c_sig, c_trap, cand
                        p = cp
                        family = cfam
                        break

            raw_sl = (atr * float(p.get("atr_sl_mult", 2.0))) if p.get("sl_mode") == "ATR" else (c * float(p.get("sl_pct", 0.02)))
            risk_dist = max(c * 0.005, min(c * 0.06, raw_sl))
            rr = float(p.get("rr_ratio", 2.0))
            sl_px = (c - risk_dist) if signal_side == "LONG" else (c + risk_dist)
            tp_px = (c + risk_dist * rr) if signal_side == "LONG" else (c - risk_dist * rr)

            market_cond = "LIQUIDITY_TRAP" if wick_trap else (
                "SIDEWAYS" if adx < 16.0 else ("HIGH_VOLATILITY" if atr_pct > 2.5 else ("BULLISH" if c > em else "BEARISH"))
            )

            results.append({
                "coin_symbol": coin,
                "trading_pair": f"B-{coin.replace('USDT', '')}_USDT",
                "timeframe": tf,
                "strategy_id": chosen_cand["strategy_id"],
                "strategy_version": chosen_cand["version"],
                "family": family,
                "params": p,
                "signal": signal_side or "NONE",
                "market_condition": market_cond,
                "wick_trap": wick_trap,
                "price": round(c, 6),
                "stop_loss": round(sl_px, 6),
                "take_profit": round(tp_px, 6),
                "risk_reward": rr,
                "rsi": round(rsi, 2),
                "adx": round(adx, 2),
                "atr_pct": round(atr_pct, 3),
                "vol_ratio": round(vol_r, 2),
                "upper_wick_pct": round(uw * 100.0, 1),
                "lower_wick_pct": round(lw * 100.0, 1),
                "htf_trend": htf_trend,
                "btc_regime": btc_state["regime"],
                "btc_correlation": btc_corr,
                "oos_score": chosen_cand["oos_score"],
                "oos_pf": chosen_cand["oos_pf"],
                "oos_wr": chosen_cand.get("oos_wr", 55.0),
                "oos_expectancy": chosen_cand["oos_expectancy"],
                "scanned_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            })

        self.last_scan_results = results
        self.last_scan_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        return results
