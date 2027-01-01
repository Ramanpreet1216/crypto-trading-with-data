"""Engine 1 – Intelligent Multi-Coin Market Scanner."""
import json
import logging
import math
import os
import time
import requests
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

from superbot.db import get_raw_connection
from superbot.settings import DATA_DIR, RISK_CONFIG, get_coin_min_sl_pct
from superbot.indicators import compute_full_indicators
from superbot.backtester import load_candles

logger = logging.getLogger(__name__)
SHADOW_LOG_PATH = os.path.join(DATA_DIR, "shadow_ou_vr.jsonl")


def compute_shadow_ou120_vr8(
    closed_closes,
    ema_len: int = 120,
    ou_win: int = 120,
    vr_q: int = 8,
    vr_win: int = 180,
) -> Dict[str, Optional[float]]:
    """Compute passive, read-only OU half-life (120) and variance ratio (q=8, win=180).

    Caller MUST pass strictly closed 4h close prices (excluding any live unclosed bar).
    Matches physics_math_lab `ou_half_life(logc, 120, 120)` and `variance_ratio(lr, 8, 180)`,
    returning `None` on insufficient history, invalid prices, or degenerate zero variance
    so values are always JSON-safe (never NaN/Inf).
    """
    ou_hl_120: Optional[float] = None
    vr_8: Optional[float] = None
    try:
        arr = np.asarray(closed_closes, dtype=np.float64)
    except Exception:
        return {"ou_hl_120": None, "vr_8": None}

    if arr.ndim != 1 or arr.size == 0:
        return {"ou_hl_120": None, "vr_8": None}

    # Trim strictly to the contiguous finite positive suffix so an ancient corrupt bar
    # cannot poison clean recent history, while never bridging across a bad bar inside a window.
    bad_idx = np.flatnonzero(~np.isfinite(arr) | (arr <= 0.0))
    if bad_idx.size > 0:
        arr = arr[int(bad_idx[-1]) + 1:]
    if arr.size == 0:
        return {"ou_hl_120": None, "vr_8": None}

    logc = np.log(arr)
    n = logc.size

    # OU half-life on x = log(close) - EMA(log(close), ema_len) over last ou_win transitions
    if ema_len >= 2 and ou_win >= 3 and n >= ou_win + 2:
        ema_arr = pd.Series(logc).ewm(span=ema_len, adjust=False).mean().to_numpy(dtype=np.float64)
        x = logc - ema_arr
        xl_w = x[-(ou_win + 1):-1]
        dx_w = x[-ou_win:] - xl_w
        xm = xl_w - float(np.mean(xl_w))
        ym = dx_w - float(np.mean(dx_w))
        denom = float(np.sum(xm * xm))
        if math.isfinite(denom) and denom > 1e-18:
            b = float(np.sum(xm * ym)) / denom
            if math.isfinite(b):
                hl = min(999.0, -math.log(2.0) / b) if b < -1e-4 else 999.0
                if math.isfinite(hl):
                    ou_hl_120 = round(float(hl), 2)

    # 8-bar Variance Ratio VR(q=8) over rolling vr_win log returns (matches research lab win=180)
    if vr_q >= 2 and vr_win > vr_q and n >= vr_win + vr_q + 1:
        lr = np.diff(logc)
        lr_w = lr[-vr_win:]
        v1 = float(np.var(lr_w))
        if math.isfinite(v1) and v1 > 1e-18:
            rq = logc[vr_q:] - logc[:-vr_q]
            m = vr_win - vr_q
            rq_w = rq[-m:]
            vq = float(np.var(rq_w))
            if math.isfinite(vq):
                val = vq / (float(vr_q) * v1)
                if math.isfinite(val):
                    vr_8 = round(float(val), 4)

    return {"ou_hl_120": ou_hl_120, "vr_8": vr_8}


class IntelligentScanner:
    """
    Continuously evaluates eligible coins using coin-specific validated strategies,
    BTC correlation/regime, liquidity filters, and multi-timeframe alignment.
    """

    def __init__(self):
        self.last_scan_results: List[Dict[str, Any]] = []
        self.last_btc_regime: Dict[str, Any] = {"regime": "NEUTRAL", "rsi": 50.0, "adx": 20.0}
        self.last_scan_at: Optional[str] = None
        self._http = requests.Session()
        self._logged_shadow_keys: Dict[tuple, int] = {}
        self._shadow_fng_cache: Dict[str, Any] = {"ts": 0.0, "val": None, "day": None}

    def _get_shadow_fng_prev(self, prefer_offline: bool = False) -> Optional[int]:
        """Passive, cached (30m TTL) prior-day Crypto Fear & Greed score for 2027 shadow logging."""
        if prefer_offline:
            return None
        now = time.time()
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._shadow_fng_cache.get("day") == today_utc and (now - float(self._shadow_fng_cache.get("ts") or 0.0)) < 1800.0:
            return self._shadow_fng_cache.get("val")
        val: Optional[int] = None
        try:
            resp = self._http.get("https://api.alternative.me/fng/?limit=3&format=json", timeout=2.5)
            if resp.status_code == 200:
                rows = resp.json().get("data") or []
                for item in rows:
                    ts_s = int(item["timestamp"])
                    d_str = datetime.fromtimestamp(ts_s, tz=timezone.utc).strftime("%Y-%m-%d")
                    if d_str < today_utc:
                        val = int(item["value"])
                        break
        except Exception:
            val = None
        self._shadow_fng_cache = {"ts": now, "val": val, "day": today_utc}
        return val

    def _record_shadow_ou_vr(
        self,
        coin: str,
        side: str,
        strategy_id: str,
        tf: str,
        sig_ts: int,
        price: float,
        closed_px: float,
        shadow_stats: Dict[str, Optional[float]],
        prefer_offline: bool,
        fng_prev: Optional[int] = None,
    ) -> None:
        """Passive, deduped, fault-tolerant shadow logger (never blocks or alters signals)."""
        try:
            key = (coin, side, strategy_id, int(sig_ts), bool(prefer_offline))
            if key in self._logged_shadow_keys:
                return
            self._logged_shadow_keys[key] = 1
            if len(self._logged_shadow_keys) > 2000:
                self._logged_shadow_keys.pop(next(iter(self._logged_shadow_keys)))
            logger.info(
                "SHADOW_OU_VR coin=%s side=%s strategy_id=%s sig_ts=%s ou_hl_120=%s vr_8=%s fng_prev=%s",
                coin, side, strategy_id, int(sig_ts),
                shadow_stats["ou_hl_120"], shadow_stats["vr_8"], fng_prev,
            )
            if not prefer_offline:
                rec = {
                    "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "signal_candle_ts": int(sig_ts),
                    "coin_symbol": coin,
                    "side": side,
                    "strategy_id": strategy_id,
                    "timeframe": tf,
                    "price": round(float(price), 6) if math.isfinite(float(price)) else None,
                    "closed_bar_price": round(float(closed_px), 6) if math.isfinite(float(closed_px)) else None,
                    "ou_hl_120": shadow_stats["ou_hl_120"],
                    "vr_8": shadow_stats["vr_8"],
                    "fng_prev": fng_prev,
                }
                line = json.dumps(rec, allow_nan=False)
                if SHADOW_LOG_PATH:
                    parent = os.path.dirname(SHADOW_LOG_PATH)
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                    with open(SHADOW_LOG_PATH, "a", encoding="utf-8") as fp:
                        fp.write(line + "\n")
                if not logger.hasHandlers():
                    print(f"SHADOW_OU_VR {line}", flush=True)
        except Exception:
            pass

    def fetch_live_candles(self, symbol: str, interval: str = "1h", limit: int = 220) -> pd.DataFrame:
        """Fetch live candles from Binance Futures (fallback Spot), then local CSV/DB."""
        for url in (
            "https://fapi.binance.com/fapi/v1/klines",
            "https://api.binance.com/api/v3/klines",
        ):
            try:
                r = self._http.get(
                    url,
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
                continue

        # Offline / localhost fallback from verified CSV/MariaDB data
        df = load_candles(symbol, interval, prefer_db=True)
        if len(df) > limit:
            df = df.iloc[-limit:].reset_index(drop=True)
        return df

    def fetch_live_ticker_prices(self, symbols: List[str]) -> Dict[str, float]:
        """Fetch real-time Futures last prices for active symbols from Binance Futures."""
        wanted = {s.upper() for s in symbols if s}
        if not wanted:
            return {}
        prices: Dict[str, float] = {}
        url = "https://fapi.binance.com/fapi/v1/ticker/price"
        try:
            if len(wanted) == 1:
                sym = next(iter(wanted))
                r = self._http.get(url, params={"symbol": sym}, timeout=4.0)
                if r.status_code == 200:
                    item = r.json()
                    if isinstance(item, dict) and item.get("price") is not None:
                        prices[sym] = float(item["price"])
            else:
                r = self._http.get(url, timeout=5.0)
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, list):
                        for item in data:
                            sym = str(item.get("symbol", "")).upper()
                            if sym in wanted and sym not in prices:
                                prices[sym] = float(item["price"])
        except Exception:
            pass
        return prices

    def fetch_bars_since(self, symbol: str, since_ms: int, interval: str = "1m", max_pages: int = 5) -> List[Dict[str, float]]:
        """Fetch recent intra-bar high/low candles since `since_ms`, paginating forward up to current time."""
        step_map = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
        step_ms = step_map.get(interval, 60_000)
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        for url in (
            "https://fapi.binance.com/fapi/v1/klines",
            "https://api.binance.com/api/v3/klines",
        ):
            try:
                all_bars: Dict[int, Dict[str, float]] = {}
                cursor_ms = int(since_ms)
                for _ in range(max_pages):
                    r = requests.get(
                        url,
                        params={"symbol": symbol.upper(), "interval": interval, "startTime": cursor_ms, "limit": 1000},
                        timeout=3.5,
                    )
                    if r.status_code != 200:
                        break
                    raw = r.json()
                    if not isinstance(raw, list) or not raw:
                        break
                    for c in raw:
                        ts = int(c[0])
                        all_bars[ts] = {
                            "ts": ts,
                            "open": float(c[1]),
                            "high": float(c[2]),
                            "low": float(c[3]),
                            "close": float(c[4]),
                        }
                    last_ts = int(raw[-1][0])
                    if len(raw) < 1000 or last_ts + step_ms >= now_ms:
                        break
                    cursor_ms = last_ts + step_ms
                if all_bars:
                    return [all_bars[k] for k in sorted(all_bars.keys())]
            except Exception:
                continue
        return []

    def get_btc_macro_state(self, prefer_offline: bool = False) -> Dict[str, Any]:
        lim = max(250, int(RISK_CONFIG.scanner_lookback_bars))
        df = load_candles("BTCUSDT", "1h", prefer_db=True).tail(lim) if prefer_offline else self.fetch_live_candles("BTCUSDT", "1h", lim)
        if len(df) < 55:
            return self.last_btc_regime
        ind = compute_full_indicators(df)
        # Strictly evaluate last COMPLETED 1h candle (iloc[-2]), never unclosed iloc[-1].
        last = ind.iloc[-2] if len(ind) >= 2 else ind.iloc[-1]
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

    def _get_live_champion_dna(self) -> Dict[str, Any]:
        """Load active Champion DNA from `SELF_LEARNING_PORTFOLIO` (falls back to RUN_F2A1D804F92A defaults)."""
        always_excluded = {"STRAT_TAOUSDT_4H_408B2917"}
        dna = {
            "adx_max": float(RISK_CONFIG.adx_max_cap),
            "rr_boost": float(RISK_CONFIG.rr_boost),
            "sl_cap": float(RISK_CONFIG.sl_cap_pct),
            "min_pf": 1.50,
            "min_vol": 0.0,
            "rsi_s": float(RISK_CONFIG.rsi_short_floor),
            "rsi_l": float(RISK_CONFIG.rsi_long_ceil),
            "full_tp": False,
            "sort_cand": False,
            "excluded_strategy_ids": sorted(always_excluded),
        }
        conn = get_raw_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT details_json FROM bot_health WHERE component='SELF_LEARNING_PORTFOLIO'")
                row = cur.fetchone()
                if row and row[0]:
                    parsed = json.loads(row[0])
                    if parsed.get("champion_dna"):
                        dna.update(parsed["champion_dna"])
        except Exception:
            pass
        finally:
            conn.close()
        merged_excl = sorted(set(dna.get("excluded_strategy_ids") or []) | always_excluded)
        dna["excluded_strategy_ids"] = merged_excl
        return dna

    def _get_validated_coin_strategies(
        self,
        limit: int = 80,
        min_pf: float = 1.50,
        sort_cand: bool = False,
        excluded_strategy_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        excluded_set = set(excluded_strategy_ids or [])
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
                      AND (oe.profit_factor >= %s OR (s.coin_symbol = 'BTCUSDT' AND oe.profit_factor >= 1.30))
                      AND oe.total_trades >= 12
                      AND s.coin_symbol NOT IN ('BNBUSDT', 'XRPUSDT', 'LINKUSDT', 'SUIUSDT', 'PEPEUSDT')
                    ORDER BY oe.win_rate_pct DESC, oe.profit_factor DESC
                    LIMIT %s
                    """,
                    (float(min_pf), max(500, limit * 25)),
                )
                rows = cur.fetchall()
                by_coin: Dict[str, Dict[str, Any]] = {}
                for r in rows:
                    if r[0] in excluded_set:
                        continue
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
                if sort_cand:
                    for entry in by_coin.values():
                        entry["candidates"].sort(key=lambda x: x["oos_wr"] * x["oos_pf"], reverse=True)
                        top = entry["candidates"][0]
                        for k in ("strategy_id", "timeframe", "family", "version", "params", "oos_score", "oos_pf", "oos_expectancy", "oos_wr"):
                            entry[k] = top[k]
                ranked = sorted(by_coin.values(), key=lambda x: x["oos_wr"] * x["oos_pf"], reverse=True)
                return ranked[:limit]
        finally:
            conn.close()

    def scan_market(self, prefer_offline: bool = False, max_coins: int = 30) -> List[Dict[str, Any]]:
        """Scan validated coin-strategy pairs synced to the latest 24/7 Champion DNA."""
        champ_dna = self._get_live_champion_dna()
        adx_max = float(champ_dna.get("adx_max", 32.5))
        rr_boost = float(champ_dna.get("rr_boost", 1.45))
        sl_cap = float(champ_dna.get("sl_cap", 0.06))
        min_pf = float(champ_dna.get("min_pf", 1.50))
        min_vol_port = float(champ_dna.get("min_vol", 0.0))
        rsi_s_floor = float(champ_dna.get("rsi_s", 33.0))
        rsi_l_ceil = float(champ_dna.get("rsi_l", 64.0))
        full_tp = bool(champ_dna.get("full_tp", False))
        sort_cand = bool(champ_dna.get("sort_cand", False))

        lookback = max(250, int(RISK_CONFIG.scanner_lookback_bars))
        btc_state = self.get_btc_macro_state(prefer_offline=prefer_offline)
        btc_df = load_candles("BTCUSDT", "1h", prefer_db=True).tail(100) if prefer_offline else self.fetch_live_candles("BTCUSDT", "1h", 100)
        btc4_df = load_candles("BTCUSDT", "4h", prefer_db=True).tail(lookback) if prefer_offline else self.fetch_live_candles("BTCUSDT", "4h", lookback)
        # Compute BTC correlation on MATCHED timeframes (4h vs 4h for 4h strategies, 1h vs 1h for 1h).
        btc_ret_by_tf = {
            "1h": btc_df["close"].pct_change().dropna() if len(btc_df) > 20 else pd.Series(dtype=float),
            "4h": btc4_df["close"].pct_change().dropna() if len(btc4_df) > 20 else pd.Series(dtype=float),
        }
        btc4_ind = compute_full_indicators(btc4_df).iloc[-2] if len(btc4_df) >= 210 else None
        btc1_ind = compute_full_indicators(btc_df).iloc[-2] if len(btc_df) >= 30 else None
        btc4_bull = bool(float(btc4_ind["close"]) > float(btc4_ind["ema_trend"]) and float(btc4_ind["atr_pct"]) >= 0.8) if btc4_ind is not None else True
        btc4_bear = bool(float(btc4_ind["close"]) < float(btc4_ind["ema_trend"]) and float(btc4_ind["atr_pct"]) >= 0.8) if btc4_ind is not None else True
        btc1_bull = bool(float(btc1_ind["close"]) > float(btc1_ind["ema_mid"]) and float(btc1_ind["rsi"]) >= 48.0) if btc1_ind is not None else True
        btc1_bear = bool(float(btc1_ind["close"]) < float(btc1_ind["ema_mid"]) and float(btc1_ind["rsi"]) <= 52.0) if btc1_ind is not None else True

        strats = self._get_validated_coin_strategies(
            limit=max_coins * 3,
            min_pf=min_pf,
            sort_cand=sort_cand,
            excluded_strategy_ids=champ_dna.get("excluded_strategy_ids") or [],
        )
        if not strats:
            self.last_scan_results = []
            self.last_scan_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            return []

        prefetched: Dict[tuple, pd.DataFrame] = {}
        if not prefer_offline:
            jobs = []
            for s in strats[:max_coins]:
                c_sym, c_tf = s["coin_symbol"], s["timeframe"]
                htf = "4h" if c_tf in ("15m", "1h") else "1d"
                jobs.append((c_sym, c_tf, lookback))
                jobs.append((c_sym, htf, 120))
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = {(c_sym, t_f): pool.submit(self.fetch_live_candles, c_sym, t_f, lim) for (c_sym, t_f, lim) in set(jobs)}
                for k, fut in futs.items():
                    try:
                        prefetched[k] = fut.result(timeout=8.0)
                    except Exception:
                        pass

        results = []
        ind_cache: Dict[tuple, pd.DataFrame] = {}
        for s in strats[:max_coins]:
            coin = s["coin_symbol"]
            tf = s["timeframe"]
            p = s["params"]
            df = load_candles(coin, tf, prefer_db=True).tail(lookback) if prefer_offline else prefetched.get((coin, tf), self.fetch_live_candles(coin, tf, lookback))
            if len(df) < 210:
                continue

            def _get_ind_row(cp_map: Dict[str, Any]):
                key = (
                    coin, tf,
                    int(cp_map.get("ema_fast", 9)),
                    int(cp_map.get("ema_mid", 21)),
                    int(cp_map.get("ema_slow", 50)),
                    int(cp_map.get("ema_trend", 200)),
                    int(cp_map.get("rsi_period", 14)),
                )
                if key not in ind_cache:
                    ind_cache[key] = compute_full_indicators(
                        df,
                        ema_fast=key[2], ema_mid=key[3], ema_slow=key[4],
                        ema_trend=key[5], rsi_period=key[6],
                    )
                cdf = ind_cache[key]
                return cdf, (cdf.iloc[-2] if len(cdf) >= 2 else cdf.iloc[-1])

            ind, row = _get_ind_row(p)
            # Evaluate on last COMPLETED bar (-2) for signal; track live bar close (-1) for display
            live_c = float(ind.iloc[-1]["close"])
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

            # Real 10-bar linear slope velocity (% per candle)
            slope_series = ind["close"].iloc[-11:-1] if len(ind) >= 12 else ind["close"].tail(10)
            slope_pct = 0.0
            if len(slope_series) >= 3 and c > 0:
                x_idx = np.arange(len(slope_series), dtype=float)
                slope_raw = float(np.polyfit(x_idx, slope_series.values.astype(float), 1)[0])
                slope_pct = round((slope_raw / c) * 100.0, 2)

            # Higher-timeframe (4h or 1d) trend context — strictly CLOSED bar (iloc[-2]).
            htf_tf = "4h" if tf in ("15m", "1h") else "1d"
            htf_df = load_candles(coin, htf_tf, prefer_db=True).tail(120) if prefer_offline else prefetched.get((coin, htf_tf), self.fetch_live_candles(coin, htf_tf, 120))
            htf_trend = "NEUTRAL"
            if len(htf_df) >= 26:
                htf_ind = compute_full_indicators(htf_df)
                h_last = htf_ind.iloc[-2]
                htf_trend = "BULLISH" if float(h_last["close"]) > float(h_last["ema_mid"]) else "BEARISH"

            # Correlation with BTC on MATCHED timeframe (4h vs 4h / 1h vs 1h)
            btc_corr = 0.75
            btc_ret = btc_ret_by_tf.get(tf, btc_ret_by_tf["4h"])
            if len(btc_ret) >= 30 and len(df) >= 35:
                c_ret = df["close"].pct_change().dropna().tail(len(btc_ret))
                min_len = min(len(btc_ret), len(c_ret))
                if min_len >= 20:
                    corr_val = float(np.corrcoef(btc_ret.tail(min_len), c_ret.tail(min_len))[0, 1])
                    if not np.isnan(corr_val):
                        btc_corr = round(corr_val, 3)

            # Evaluate Strategy 9 candidate pool per strategy's OWN true indicators (no indicator sharing!).
            # shield3_ok is gated by RISK_CONFIG.enable_shield3_filter (default False for D197 parity).
            signal_side = None
            wick_trap = False
            chosen_cand = s
            family = s.get("family") or p.get("family", "EMA_RSI_PULLBACK")
            shield3_ok = (not RISK_CONFIG.enable_shield3_filter) or ((not (1.2 < vol_r <= 1.5)) and (body_ratio >= 0.25))

            if 20.0 <= adx <= adx_max and vol_r >= min_vol_port and shield3_ok:
                for cand in s.get("candidates", [s]):
                    cp = cand["params"]
                    cfam = cp.get("family", "EMA_RSI_PULLBACK")
                    smode = cp.get("side_mode", "BOTH")
                    _, crow = _get_ind_row(cp)
                    c_c = float(crow["close"])
                    c_rsi = float(crow["rsi"])
                    c_adx = float(crow["adx"])
                    c_atr = float(crow["atr"])
                    c_vr = float(crow["vol_ratio"])
                    c_uw = float(crow["upper_wick_pct"])
                    c_lw = float(crow["lower_wick_pct"])
                    c_ef = float(crow["ema_fast"])
                    c_em = float(crow["ema_mid"])
                    c_et = float(crow["ema_trend"])
                    c_mh = float(crow["macd_hist"])
                    if np.isnan(c_rsi) or np.isnan(c_atr) or c_atr <= 0 or c_adx < 20.0 or c_adx > adx_max:
                        continue
                    if c_vr < max(float(cp.get("min_vol_ratio", 1.1)), min_vol_port) or c_adx < float(cp.get("min_adx", 18.0)):
                        continue
                    c_sig, c_trap = None, False
                    if cfam == "DONCHIAN_BREAKOUT":
                        dh, dl = float(crow["donchian_high_20"]), float(crow["donchian_low_20"])
                        if c_c > dh and cp["rsi_long_min"] <= c_rsi <= cp["rsi_long_max"] and (not cp.get("use_ema200", True) or c_c > c_et):
                            c_sig, c_trap = "LONG", c_uw > float(cp.get("max_wick_ratio", 0.45))
                        elif c_c < dl and cp["rsi_short_min"] <= c_rsi <= cp["rsi_short_max"] and (not cp.get("use_ema200", True) or c_c < c_et):
                            c_sig, c_trap = "SHORT", c_lw > float(cp.get("max_wick_ratio", 0.45))
                    elif cfam == "MEAN_REVERSION_RSI":
                        if (not cp.get("use_ema200", True) or c_c > c_et) and cp["rsi_long_min"] <= c_rsi <= cp["rsi_long_max"]:
                            c_sig, c_trap = "LONG", c_lw > float(cp.get("max_wick_ratio", 0.45))
                        elif (not cp.get("use_ema200", True) or c_c < c_et) and cp["rsi_short_min"] <= c_rsi <= cp["rsi_short_max"]:
                            c_sig, c_trap = "SHORT", c_uw > float(cp.get("max_wick_ratio", 0.45))
                    else:
                        bull_ema = (c_ef > c_em) and (c_c >= c_em * 0.992) and (not cp.get("use_ema200", True) or c_c > c_et)
                        bear_ema = (c_ef < c_em) and (c_c <= c_em * 1.008) and (not cp.get("use_ema200", True) or c_c < c_et)
                        if cp.get("use_macd_confirm", False):
                            bull_ema = bull_ema and c_mh > 0
                            bear_ema = bear_ema and c_mh < 0
                        if bull_ema and cp["rsi_long_min"] <= c_rsi <= cp["rsi_long_max"]:
                            c_sig, c_trap = "LONG", c_uw > float(cp.get("max_wick_ratio", 0.45))
                        elif bear_ema and cp["rsi_short_min"] <= c_rsi <= cp["rsi_short_max"]:
                            c_sig, c_trap = "SHORT", c_lw > float(cp.get("max_wick_ratio", 0.45))

                    if c_sig == "LONG" and (smode == "SHORT_ONLY" or c_rsi > rsi_l_ceil or not btc4_bull or not btc1_bull):
                        c_sig = None
                    elif c_sig == "SHORT" and (smode == "LONG_ONLY" or c_rsi < rsi_s_floor or not btc4_bear or not btc1_bear):
                        c_sig = None
                    if c_sig:
                        signal_side, wick_trap, chosen_cand = c_sig, c_trap, cand
                        p = cp
                        family = cfam
                        rsi, adx, atr, vol_r, uw, lw = c_rsi, c_adx, c_atr, c_vr, c_uw, c_lw
                        ef, em, et, macd_h = c_ef, c_em, c_et, c_mh
                        break

            base_sl = (atr * float(p.get("atr_sl_mult", 2.0))) if p.get("sl_mode") == "ATR" else (live_c * float(p.get("sl_pct", 0.02)))
            coin_sl_floor = float(champ_dna.get("sol_sl_min") or 0.0) if coin == "SOLUSDT" else 0.0
            coin_sl_floor = max(coin_sl_floor, get_coin_min_sl_pct(coin))
            raw_sl = max(base_sl, live_c * coin_sl_floor) if coin_sl_floor > 0 else base_sl
            keep_orig = bool(champ_dna.get("keep_orig_tp_be", False))
            rd_base = max(live_c * 0.005, min(live_c * sl_cap, base_sl))
            rd_tp = max(live_c * 0.005, min(live_c * 0.06, base_sl if keep_orig else raw_sl))
            risk_dist = max(live_c * 0.005, min(live_c * sl_cap, raw_sl))
            rr = float(p.get("rr_ratio", 2.0)) * rr_boost
            tp_dist = (rd_tp * rr) if (full_tp or keep_orig) else (risk_dist * rr)
            be_r_val = float(p.get("be_trigger_r", 0.0))
            if keep_orig and be_r_val > 0 and risk_dist > rd_base:
                be_r_val = be_r_val * (rd_base / risk_dist)

            # Real 5-factor MTF directional alignment + confidence score + reasons
            mtf_checks = [
                live_c > ef,
                ef > em,
                live_c > et,
                htf_trend == "BULLISH",
                btc_state.get("regime") == "BULLISH",
            ]
            mtf_up = sum(1 for v in mtf_checks if v)
            mtf_down = 5 - mtf_up
            bias_side = signal_side or ("LONG" if mtf_up >= mtf_down else "SHORT")
            is_bull_bias = bias_side == "LONG"

            sl_px = (live_c - risk_dist) if is_bull_bias else (live_c + risk_dist)
            tp_px = (live_c + tp_dist) if is_bull_bias else (live_c - tp_dist)

            reasons = []
            conf_pts = 0
            ema_f_n = int(p.get("ema_fast", 9))
            ema_m_n = int(p.get("ema_mid", 21))
            if is_bull_bias and live_c > ef and ef > em:
                reasons.append(f"Bullish Trend: Price > EMA {ema_f_n} > EMA {ema_m_n} (+25%)")
                conf_pts += 25
            elif (not is_bull_bias) and live_c < ef and ef < em:
                reasons.append(f"Bearish Trend: Price < EMA {ema_f_n} < EMA {ema_m_n} (+25%)")
                conf_pts += 25
            elif (is_bull_bias and live_c > et) or ((not is_bull_bias) and live_c < et):
                reasons.append(f"{'Bullish' if is_bull_bias else 'Bearish'} Macro Filter: Price {'above' if is_bull_bias else 'below'} EMA 200 (+15%)")
                conf_pts += 15

            if (is_bull_bias and slope_pct > 0.05) or ((not is_bull_bias) and slope_pct < -0.05):
                reasons.append(f"{'Upward' if is_bull_bias else 'Downward'} Linear Slope velocity: {slope_pct:+.2f}%/candle (+20%)")
                conf_pts += 20
            if (is_bull_bias and rsi >= 50.0) or ((not is_bull_bias) and rsi <= 50.0):
                reasons.append(f"{'Bullish' if is_bull_bias else 'Bearish'} RSI: {rsi:.1f} {'above' if is_bull_bias else 'below'} midpoint (+20%)")
                conf_pts += 20
            if 20.0 <= adx <= adx_max:
                reasons.append(f"ADX {adx:.1f} within Champion zone (<= {adx_max}) • OOS WR {chosen_cand.get('oos_wr', 55.0):.1f}% (+20%)")
                conf_pts += 20
            if signal_side in ("LONG", "SHORT"):
                conf_pts += 15
            elif (is_bull_bias and mtf_up >= 4) or ((not is_bull_bias) and mtf_down >= 4):
                conf_pts += 10
            confidence_pct = max(35, min(98, conf_pts))

            market_cond = "LIQUIDITY_TRAP" if wick_trap else (
                "SIDEWAYS" if adx < 16.0 else ("HIGH_VOLATILITY" if atr_pct > 2.5 else ("BULLISH" if c > em else "BEARISH"))
            )

            # Passive read-only shadow-logging (OU120, VR8 & prior-day F&G on live signals, zero gating).
            shadow_close = (
                df["close"].iloc[:-1]
                if tf == "4h"
                else (htf_df["close"].iloc[:-1] if htf_tf == "4h" else pd.Series(dtype=float))
            )
            shadow_stats = compute_shadow_ou120_vr8(shadow_close)
            fng_prev_val: Optional[int] = None
            if signal_side in ("LONG", "SHORT"):
                fng_prev_val = self._get_shadow_fng_prev(prefer_offline=prefer_offline)
                sig_ts = int(row["timestamp"]) if "timestamp" in row.index else 0
                self._record_shadow_ou_vr(
                    coin=coin,
                    side=signal_side,
                    strategy_id=chosen_cand["strategy_id"],
                    tf=tf,
                    sig_ts=sig_ts,
                    price=live_c,
                    closed_px=c,
                    shadow_stats=shadow_stats,
                    prefer_offline=prefer_offline,
                    fng_prev=fng_prev_val,
                )

            results.append({
                "coin_symbol": coin,
                "trading_pair": f"B-{coin.replace('USDT', '')}_USDT",
                "perp_symbol": f"{coin}.P",
                "timeframe": tf,
                "strategy_id": chosen_cand["strategy_id"],
                "strategy_version": chosen_cand["version"],
                "family": family,
                "params": p,
                "signal": signal_side or "NONE",
                "bias_side": bias_side,
                "mtf_up": mtf_up,
                "mtf_down": mtf_down,
                "confidence_pct": confidence_pct,
                "slope_pct": slope_pct,
                "reasons": reasons,
                "market_condition": market_cond,
                "wick_trap": wick_trap,
                "price": round(live_c, 6),
                "closed_bar_price": round(c, 6),
                "stop_loss": round(sl_px, 6),
                "initial_stop_loss": round(sl_px, 6),
                "take_profit": round(tp_px, 6),
                "be_trigger_r": round(be_r_val, 4),
                "risk_reward": round(tp_dist / max(1e-9, risk_dist), 2),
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
                "ou_hl_120": shadow_stats["ou_hl_120"],
                "vr_8": shadow_stats["vr_8"],
                "fng_prev": fng_prev_val,
                "scanned_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            })

        self.last_scan_results = results
        self.last_scan_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        return results
