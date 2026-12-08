"""
Engine 4 – Progressive Autonomous Strategy Discovery, Bayesian Optimization & Walk-Forward Validator.
- Supports progressive search budgets: 1,000 -> 5,000 -> 10,000 -> 50,000 -> 100,000 configs.
- Deduplicates parameters via SHA-256 `param_hash` and skips already-tested experiments.
- Enforces strict 70% In-Sample / 30% Out-of-Sample Walk-Forward validation before promoting any strategy.
- Throttles automatically using `psutil` when CPU or RAM exceeds 85%.
"""
import hashlib
import json
import time
import uuid
import random
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
import optuna
import psutil

from superbot.settings import ACCOUNTING_CONFIG, AccountingConfig, RISK_CONFIG, get_coindcx_safe_leverage
from superbot.db import get_raw_connection
from superbot.indicators import compute_full_indicators
from superbot.backtester import load_candles, simulate_strategy_on_df, persist_backtest_run

optuna.logging.set_verbosity(optuna.logging.WARNING)


def hash_params(params: Dict[str, Any]) -> str:
    canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def sample_candidate_params(rng: random.Random) -> Dict[str, Any]:
    """Generate a diverse, realistic candidate parameter set across families & RSI bands."""
    family = rng.choice(["EMA_RSI_PULLBACK", "DONCHIAN_BREAKOUT", "MEAN_REVERSION_RSI"])
    side_mode = rng.choice(["BOTH", "LONG_ONLY", "SHORT_ONLY"])

    rsi_long_bands = [(35, 50), (37, 45), (40, 55), (45, 62), (50, 65), (52, 70), (30, 42)]
    rsi_short_bands = [(30, 45), (38, 52), (42, 58), (50, 62), (55, 68), (58, 72), (55, 60)]
    rl_min, rl_max = rng.choice(rsi_long_bands)
    rs_min, rs_max = rng.choice(rsi_short_bands)

    ema_f, ema_m, ema_s, ema_t = rng.choice([
        (9, 21, 50, 200),
        (12, 26, 50, 200),
        (8, 21, 55, 200),
        (13, 34, 89, 200),
        (5, 13, 34, 144),
    ])

    sl_mode = rng.choice(["ATR", "PCT"])
    return {
        "family": family,
        "side_mode": side_mode,
        "ema_fast": ema_f,
        "ema_mid": ema_m,
        "ema_slow": ema_s,
        "ema_trend": ema_t,
        "rsi_period": rng.choice([10, 14, 21]),
        "rsi_long_min": rl_min,
        "rsi_long_max": rl_max,
        "rsi_short_min": rs_min,
        "rsi_short_max": rs_max,
        "min_adx": rng.choice([15.0, 18.0, 20.5, 24.0, 28.0]),
        "min_vol_ratio": rng.choice([0.9, 1.1, 1.35, 1.55, 1.8]),
        "max_wick_ratio": rng.choice([0.30, 0.35, 0.45, 0.60, 1.0]),
        "use_ema200": rng.choice([True, False]),
        "use_macd_confirm": rng.choice([True, False]),
        "shield3_filter": rng.choice([True, False]),
        "sl_mode": sl_mode,
        "atr_sl_mult": rng.choice([1.5, 2.0, 2.5, 3.0]) if sl_mode == "ATR" else 2.0,
        "sl_pct": rng.choice([0.015, 0.020, 0.025, 0.030]) if sl_mode == "PCT" else 0.02,
        "rr_ratio": rng.choice([1.5, 2.0, 2.3, 2.5, 3.0]),
        "be_trigger_r": rng.choice([0.0, 0.8, 1.0, 1.5]),
        "trail_atr_mult": rng.choice([0.0, 1.5, 2.0, 2.5]),
        "margin_pct": rng.choice([0.20, 0.25, 0.33]),
        "leverage": rng.choice([2.0, 3.0, 4.0, 5.0]),
        "cooldown_bars": rng.choice([1, 2, 4]),
    }


def _throttle_if_busy():
    """Resource-aware scheduling (Phase 13): pause briefly if CPU or RAM > 85%."""
    cpu = psutil.cpu_percent(interval=0.05)
    ram = psutil.virtual_memory().percent
    if cpu > 85.0 or ram > 85.0:
        time.sleep(0.5)


def _record_experiment_batch(conn, batch_id: str, rows: list):
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with conn.cursor() as cur:
        for r in rows:
            strat_id = r["strategy_id"]
            p_hash = r["param_hash"]
            cur.execute(
                """
                INSERT IGNORE INTO strategies (
                    strategy_id, name, family, version, coin_symbol, timeframe, status, description, created_at
                ) VALUES (%s, %s, %s, 1, %s, %s, %s, %s, %s)
                """,
                (
                    strat_id, r["name"], r["params"]["family"], r["coin"], r["timeframe"],
                    "VALIDATED" if r["wf_pass"] else "CANDIDATE",
                    f"Auto-discovered {r['params']['family']} on {r['coin']} {r['timeframe']}",
                    now_str,
                ),
            )
            cur.execute(
                """
                INSERT IGNORE INTO strategy_parameters (strategy_id, param_hash, params_json, created_at)
                VALUES (%s, %s, %s, %s)
                """,
                (strat_id, p_hash, json.dumps(r["params"], sort_keys=True), now_str),
            )
            cur.execute(
                """
                INSERT IGNORE INTO optimization_experiments (
                    batch_id, strategy_id, param_hash, coin_symbol, timeframe, split_type, status,
                    composite_score, expectancy_inr, profit_factor, sharpe_ratio, sortino_ratio,
                    max_drawdown_pct, recovery_factor, win_rate_pct, total_trades,
                    avg_win_inr, avg_loss_inr, net_profit_inr, walk_forward_pass, created_at
                ) VALUES (%s,%s,%s,%s,%s,%s,'COMPLETED',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    batch_id, strat_id, p_hash, r["coin"], r["timeframe"], r["split_type"],
                    r["m"]["composite_score"], r["m"]["expectancy_inr"], r["m"]["profit_factor"],
                    r["m"]["sharpe_ratio"], r["m"]["sortino_ratio"], r["m"]["max_drawdown_pct"],
                    r["m"]["recovery_factor"], r["m"]["win_rate_pct"], r["m"]["total_trades"],
                    r["m"]["avg_win_inr"], r["m"]["avg_loss_inr"], r["m"]["final_net_profit_inr"],
                    int(r["wf_pass"]), now_str,
                ),
            )
            if r["wf_pass"] and r["split_type"] == "OUT_OF_SAMPLE":
                cur.execute(
                    "UPDATE strategies SET status='VALIDATED' WHERE strategy_id=%s",
                    (strat_id,),
                )
    conn.commit()


def run_progressive_discovery(
    coins: List[str],
    timeframes: List[str] = None,
    total_budget: int = 1000,
    seed: int = 42,
    job_id: Optional[str] = None,
    bayesian_refine_per_pair: int = 15,
) -> Dict[str, Any]:
    """
    Execute controlled strategy discovery across `(coin, timeframe)` pairs.
    Enforces 70% In-Sample -> 30% Out-of-Sample Walk-Forward validation.
    Skips duplicate `(coin, timeframe, param_hash)` experiments automatically.
    """
    timeframes = timeframes or ["1h", "4h"]
    rng = random.Random(seed)
    batch_id = f"OPT_{uuid.uuid4().hex[:10].upper()}"
    job_key = job_id or batch_id
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    pairs = []
    for c in coins:
        for tf in timeframes:
            df = load_candles(c, tf, prefer_db=True)
            if len(df) >= 500:
                pairs.append((c, tf, df))

    if not pairs:
        return {"status": "NO_DATA", "experiments": 0, "validated": 0}

    per_pair_budget = max(5, total_budget // len(pairs))
    conn = get_raw_connection()
    total_planned = per_pair_budget * len(pairs)
    completed = 0
    validated_count = 0

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO background_jobs (job_id, job_type, status, total_items, processed_items, pause_requested, started_at, updated_at)
                VALUES (%s, 'STRATEGY_DISCOVERY', 'RUNNING', %s, 0, 0, %s, %s)
                ON DUPLICATE KEY UPDATE status='RUNNING', total_items=%s, updated_at=%s
                """,
                (job_key, total_planned, now_str, now_str, total_planned, now_str),
            )
            cur.execute("SELECT coin_symbol, timeframe, param_hash FROM optimization_experiments WHERE split_type='IN_SAMPLE'")
            seen_experiments = {(r[0], r[1], r[2]) for r in cur.fetchall()}
        conn.commit()

        for coin, tf, df in pairs:
            split_idx = int(len(df) * 0.70)
            is_df = df.iloc[:split_idx].reset_index(drop=True)
            oos_df = df.iloc[max(0, split_idx - 210):].reset_index(drop=True)
            if len(is_df) < 300 or len(oos_df) < 250:
                continue

            pending_rows = []
            top_is_candidates = []
            ind_cache = {}

            def _get_ind(split_tag: str, src_df, p: Dict[str, Any]):
                key = (
                    split_tag, int(p.get("ema_fast", 9)), int(p.get("ema_mid", 21)),
                    int(p.get("ema_slow", 50)), int(p.get("ema_trend", 200)), int(p.get("rsi_period", 14)),
                )
                if key not in ind_cache:
                    ind_cache[key] = compute_full_indicators(
                        src_df, ema_fast=key[1], ema_mid=key[2], ema_slow=key[3], ema_trend=key[4], rsi_period=key[5],
                    )
                return ind_cache[key]

            # Phase A: Diverse Random/Stratified Exploration
            explore_n = max(3, per_pair_budget - bayesian_refine_per_pair)
            for _ in range(explore_n):
                _throttle_if_busy()
                with conn.cursor() as cur:
                    cur.execute("SELECT pause_requested FROM background_jobs WHERE job_id=%s", (job_key,))
                    pr = cur.fetchone()
                    if pr and pr[0]:
                        cur.execute("UPDATE background_jobs SET status='PAUSED', updated_at=%s WHERE job_id=%s", (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), job_key))
                        conn.commit()
                        return {"status": "PAUSED", "batch_id": batch_id, "completed": completed, "validated": validated_count}

                params = sample_candidate_params(rng)
                p_hash = hash_params(params)
                if (coin, tf, p_hash) in seen_experiments:
                    completed += 1
                    continue
                seen_experiments.add((coin, tf, p_hash))

                strat_id = f"STRAT_{coin}_{tf}_{p_hash[:8]}".upper()
                is_res = simulate_strategy_on_df(
                    is_df, coin, tf, params, strategy_id=strat_id,
                    acct_cfg=ACCOUNTING_CONFIG, collect_forensics=False,
                    precomputed_ind=_get_ind("IS", is_df, params),
                )
                is_m = is_res["metrics"]
                is_pass = (
                    is_m["total_trades"] >= 15
                    and is_m["final_net_profit_inr"] > 0
                    and is_m["profit_factor"] >= 1.15
                    and is_m["max_drawdown_pct"] < 35.0
                )
                pending_rows.append({
                    "strategy_id": strat_id,
                    "name": f"{coin}_{tf}_{params['family']}_{p_hash[:6]}",
                    "coin": coin, "timeframe": tf, "params": params,
                    "param_hash": p_hash, "split_type": "IN_SAMPLE",
                    "m": is_m, "wf_pass": is_pass,
                })
                if is_pass:
                    top_is_candidates.append((strat_id, params, p_hash, is_m))

                completed += 1

            # Phase B: Optuna Bayesian Refinement around coin/tf
            if bayesian_refine_per_pair > 0:
                def objective(trial: optuna.Trial) -> float:
                    p = {
                        "family": trial.suggest_categorical("family", ["EMA_RSI_PULLBACK", "DONCHIAN_BREAKOUT", "MEAN_REVERSION_RSI"]),
                        "side_mode": trial.suggest_categorical("side_mode", ["BOTH", "LONG_ONLY", "SHORT_ONLY"]),
                        "ema_fast": trial.suggest_categorical("ema_fast", [8, 9, 12]),
                        "ema_mid": trial.suggest_categorical("ema_mid", [21, 26]),
                        "ema_slow": trial.suggest_categorical("ema_slow", [50, 55]),
                        "ema_trend": 200,
                        "rsi_period": 14,
                        "rsi_long_min": trial.suggest_int("rsi_long_min", 35, 52),
                        "rsi_long_max": trial.suggest_int("rsi_long_max", 53, 72),
                        "rsi_short_min": trial.suggest_int("rsi_short_min", 28, 48),
                        "rsi_short_max": trial.suggest_int("rsi_short_max", 49, 68),
                        "min_adx": trial.suggest_float("min_adx", 15.0, 27.5, step=2.5),
                        "min_vol_ratio": trial.suggest_float("min_vol_ratio", 0.9, 1.65, step=0.15),
                        "max_wick_ratio": trial.suggest_float("max_wick_ratio", 0.30, 0.70, step=0.10),
                        "use_ema200": trial.suggest_categorical("use_ema200", [True, False]),
                        "use_macd_confirm": trial.suggest_categorical("use_macd_confirm", [True, False]),
                        "shield3_filter": trial.suggest_categorical("shield3_filter", [True, False]),
                        "sl_mode": "ATR",
                        "atr_sl_mult": trial.suggest_float("atr_sl_mult", 1.5, 3.0, step=0.5),
                        "sl_pct": 0.02,
                        "rr_ratio": trial.suggest_float("rr_ratio", 1.5, 3.0, step=0.5),
                        "be_trigger_r": trial.suggest_categorical("be_trigger_r", [0.0, 1.0, 1.5]),
                        "trail_atr_mult": trial.suggest_categorical("trail_atr_mult", [0.0, 2.0]),
                        "margin_pct": 0.25,
                        "leverage": trial.suggest_categorical("leverage", [2.0, 3.0, 4.0, 5.0]),
                        "cooldown_bars": 2,
                    }
                    ph = hash_params(p)
                    if (coin, tf, ph) in seen_experiments:
                        return -50.0
                    seen_experiments.add((coin, tf, ph))
                    sid = f"STRAT_{coin}_{tf}_{ph[:8]}".upper()
                    res = simulate_strategy_on_df(
                        is_df, coin, tf, p, strategy_id=sid, acct_cfg=ACCOUNTING_CONFIG,
                        collect_forensics=False, precomputed_ind=_get_ind("IS", is_df, p),
                    )
                    m = res["metrics"]
                    ok = m["total_trades"] >= 15 and m["final_net_profit_inr"] > 0 and m["profit_factor"] >= 1.15 and m["max_drawdown_pct"] < 35.0
                    pending_rows.append({
                        "strategy_id": sid, "name": f"{coin}_{tf}_{p['family']}_{ph[:6]}",
                        "coin": coin, "timeframe": tf, "params": p, "param_hash": ph,
                        "split_type": "IN_SAMPLE", "m": m, "wf_pass": ok,
                    })
                    if ok:
                        top_is_candidates.append((sid, p, ph, m))
                    return m["composite_score"]

                study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
                study.optimize(objective, n_trials=bayesian_refine_per_pair, show_progress_bar=False)
                completed += bayesian_refine_per_pair

            # Phase C: Out-of-Sample Walk-Forward Verification on top 25 In-Sample winners
            top_is_candidates.sort(key=lambda x: x[3]["composite_score"], reverse=True)
            for sid, params, p_hash, _ in top_is_candidates[:25]:
                oos_res = simulate_strategy_on_df(
                    oos_df, coin, tf, params, strategy_id=sid,
                    acct_cfg=ACCOUNTING_CONFIG, collect_forensics=False,
                    precomputed_ind=_get_ind("OOS", oos_df, params),
                )
                oos_m = oos_res["metrics"]
                oos_pass = (
                    oos_m["total_trades"] >= 6
                    and oos_m["final_net_profit_inr"] > 0
                    and oos_m["profit_factor"] >= 1.10
                    and oos_m["max_drawdown_pct"] < 30.0
                )
                pending_rows.append({
                    "strategy_id": sid, "name": f"{coin}_{tf}_{params['family']}_{p_hash[:6]}",
                    "coin": coin, "timeframe": tf, "params": params, "param_hash": p_hash,
                    "split_type": "OUT_OF_SAMPLE", "m": oos_m, "wf_pass": oos_pass,
                })
                if oos_pass:
                    validated_count += 1

            if pending_rows:
                _record_experiment_batch(conn, batch_id, pending_rows)
                pending_rows.clear()

            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE background_jobs SET processed_items=%s, last_checkpoint=%s, updated_at=%s WHERE job_id=%s",
                    (min(completed, total_planned), f"{coin}_{tf}", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), job_key),
                )
            conn.commit()
            print(f"[Optimizer] {coin} {tf}: IS_pass={len(top_is_candidates)}, OOS_validated={validated_count} ({completed}/{total_planned})", flush=True)

        with conn.cursor() as cur:
            cur.execute(
                "UPDATE background_jobs SET status='COMPLETED', processed_items=%s, updated_at=%s WHERE job_id=%s",
                (total_planned, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), job_key),
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "status": "COMPLETED",
        "batch_id": batch_id,
        "experiments_evaluated": completed,
        "validated_strategies": validated_count,
    }


def _fetch_fresh_4h_candles(coin: str, limit: int = 200) -> Optional[Any]:
    """Pull recent closed 4h candles from Binance public API; fallback silently to local data."""
    try:
        import requests
        import pandas as pd
        r = requests.get(
            "https://api.binance.com/api/v3/klines",
            params={"symbol": coin, "interval": "4h", "limit": limit},
            timeout=4.0,
        )
        if r.status_code == 200:
            raw = r.json()
            if isinstance(raw, list) and len(raw) >= 50:
                return pd.DataFrame([
                    {
                        "timestamp": int(c[0]),
                        "datetime": datetime.fromtimestamp(c[0] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                        "open": float(c[1]),
                        "high": float(c[2]),
                        "low": float(c[3]),
                        "close": float(c[4]),
                        "volume": float(c[5]),
                    }
                    for c in raw[:-1]
                ])
    except Exception:
        pass
    return None


def run_strategy12_evolution(
    coins: List[str],
    timeframe: str = "4h",
    n_trials_per_coin: int = 20,
    job_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    24/7 Self-Learning Bayesian Optimizer strictly enforcing Strategy 12 constraints:
    - Hard margin cap <= ₹25,000 per trade
    - Per-coin CoinDCX max leverage clamp <= 12x
    - Sec 115BBH tax model (31.2% tax on every winning trade, no loss offset)
    - Promotes only if OOS WR >= 52%, PF >= 1.50, and post-115BBH Net Profit > 0.
    """
    import pandas as pd
    vda_cfg = AccountingConfig(tax_model="VDA_115BBH", effective_slab_rate=0.312)
    hard_margin = min(25000.0, float(RISK_CONFIG.max_margin_cap_inr))
    batch_id = f"S12_EVO_{uuid.uuid4().hex[:8]}"
    job_key = job_id or f"JOB_{batch_id}"
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    evaluated = 0
    promoted = []

    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO background_jobs (job_id, job_type, status, total_items, processed_items, pause_requested, started_at, updated_at)
                VALUES (%s, 'S12_SELF_LEARNING', 'RUNNING', %s, 0, 0, %s, %s)
                ON DUPLICATE KEY UPDATE status='RUNNING', updated_at=%s
                """,
                (job_key, len(coins) * n_trials_per_coin, now_str, now_str, now_str),
            )
            cur.execute("SELECT coin_symbol, timeframe, param_hash FROM optimization_experiments WHERE split_type='IN_SAMPLE'")
            seen = {(r[0], r[1], r[2]) for r in cur.fetchall()}
        conn.commit()

        for coin in coins:
            _throttle_if_busy()
            df = load_candles(coin, timeframe, prefer_db=True)
            fresh = _fetch_fresh_4h_candles(coin, limit=250)
            if fresh is not None and len(fresh) > 0 and len(df) > 0:
                df = (
                    pd.concat([df, fresh], ignore_index=True)
                    .drop_duplicates(subset=["timestamp"], keep="last")
                    .sort_values("timestamp")
                    .reset_index(drop=True)
                )
            if len(df) < 500:
                continue

            lev = get_coindcx_safe_leverage(coin, min(12.0, float(RISK_CONFIG.max_leverage_cap)))
            split_idx = int(len(df) * 0.70)
            is_df = df.iloc[:split_idx].reset_index(drop=True)
            oos_df = df.iloc[max(0, split_idx - 210):].reset_index(drop=True)
            if len(is_df) < 300 or len(oos_df) < 250:
                continue

            ind_cache: Dict[Any, Any] = {}

            def _get_ind(tag: str, src_df, p: Dict[str, Any]):
                key = (tag, int(p.get("ema_fast", 9)), int(p.get("ema_mid", 21)), int(p.get("ema_slow", 50)), int(p.get("ema_trend", 200)), int(p.get("rsi_period", 14)))
                if key not in ind_cache:
                    ind_cache[key] = compute_full_indicators(
                        src_df, ema_fast=key[1], ema_mid=key[2], ema_slow=key[3], ema_trend=key[4], rsi_period=key[5]
                    )
                return ind_cache[key]

            pending = []
            is_winners = []

            def objective(trial: optuna.Trial) -> float:
                nonlocal evaluated
                _throttle_if_busy()
                p = {
                    "family": trial.suggest_categorical("family", ["DONCHIAN_BREAKOUT", "EMA_RSI_PULLBACK", "MEAN_REVERSION_RSI"]),
                    "side_mode": trial.suggest_categorical("side_mode", ["BOTH", "LONG_ONLY", "SHORT_ONLY"]),
                    "ema_fast": trial.suggest_categorical("ema_fast", [8, 9, 12]),
                    "ema_mid": trial.suggest_categorical("ema_mid", [21, 26]),
                    "ema_slow": trial.suggest_categorical("ema_slow", [50, 55]),
                    "ema_trend": 200,
                    "rsi_period": 14,
                    "rsi_long_min": trial.suggest_int("rsi_long_min", 36, 50),
                    "rsi_long_max": trial.suggest_int("rsi_long_max", 52, 62),
                    "rsi_short_min": trial.suggest_int("rsi_short_min", 35, 48),
                    "rsi_short_max": trial.suggest_int("rsi_short_max", 49, 64),
                    "min_adx": trial.suggest_float("min_adx", 18.0, 26.0, step=2.0),
                    "min_vol_ratio": trial.suggest_float("min_vol_ratio", 1.0, 1.6, step=0.2),
                    "max_wick_ratio": trial.suggest_float("max_wick_ratio", 0.30, 0.60, step=0.10),
                    "use_ema200": True,
                    "use_macd_confirm": trial.suggest_categorical("use_macd_confirm", [True, False]),
                    "shield3_filter": trial.suggest_categorical("shield3_filter", [True, False]),
                    "sl_mode": "ATR",
                    "atr_sl_mult": trial.suggest_float("atr_sl_mult", 1.5, 2.5, step=0.5),
                    "sl_pct": 0.02,
                    "rr_ratio": trial.suggest_float("rr_ratio", 1.8, 3.0, step=0.3),
                    "be_trigger_r": trial.suggest_categorical("be_trigger_r", [0.8, 1.0, 1.2]),
                    "trail_atr_mult": trial.suggest_categorical("trail_atr_mult", [0.0, 2.0]),
                    "margin_pct": 1.0,
                    "leverage": lev,
                    "cooldown_bars": 2,
                }
                ph = hash_params(p)
                if (coin, timeframe, ph) in seen:
                    return -50.0
                seen.add((coin, timeframe, ph))
                evaluated += 1
                sid = f"S12_{coin}_{timeframe}_{ph[:8]}".upper()
                res = simulate_strategy_on_df(
                    is_df, coin, timeframe, p, strategy_id=sid, initial_capital_inr=30000.0,
                    acct_cfg=vda_cfg, collect_forensics=False,
                    precomputed_ind=_get_ind("IS", is_df, p), max_margin_inr=hard_margin,
                )
                m = res["metrics"]
                ok = (
                    m["total_trades"] >= 12
                    and m["final_net_profit_inr"] > 0
                    and m["profit_factor"] >= 1.35
                    and m["win_rate_pct"] >= 50.0
                    and m["max_drawdown_pct"] < 40.0
                )
                pending.append({
                    "strategy_id": sid, "name": f"S12_{coin}_{timeframe}_{p['family']}_{ph[:6]}",
                    "coin": coin, "timeframe": timeframe, "params": p, "param_hash": ph,
                    "split_type": "IN_SAMPLE", "m": m, "wf_pass": ok,
                })
                if ok:
                    is_winners.append((sid, p, ph, m))
                return float(m["composite_score"])

            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=int(time.time()) % 100000))
            study.optimize(objective, n_trials=n_trials_per_coin, show_progress_bar=False)

            is_winners.sort(key=lambda x: x[3]["composite_score"], reverse=True)
            for sid, params, ph, _ in is_winners[:10]:
                oos_res = simulate_strategy_on_df(
                    oos_df, coin, timeframe, params, strategy_id=sid, initial_capital_inr=30000.0,
                    acct_cfg=vda_cfg, collect_forensics=False,
                    precomputed_ind=_get_ind("OOS", oos_df, params), max_margin_inr=hard_margin,
                )
                oos_m = oos_res["metrics"]
                oos_pass = (
                    oos_m["total_trades"] >= 8
                    and oos_m["final_net_profit_inr"] > 0
                    and oos_m["profit_factor"] >= 1.50
                    and oos_m["win_rate_pct"] >= 52.0
                    and oos_m["max_drawdown_pct"] < 35.0
                )
                pending.append({
                    "strategy_id": sid, "name": f"S12_{coin}_{timeframe}_{params['family']}_{ph[:6]}",
                    "coin": coin, "timeframe": timeframe, "params": params, "param_hash": ph,
                    "split_type": "OUT_OF_SAMPLE", "m": oos_m, "wf_pass": oos_pass,
                })
                if oos_pass:
                    promoted.append({
                        "coin": coin, "strategy_id": sid, "leverage": lev, "max_margin_inr": hard_margin,
                        "oos_wr": round(float(oos_m["win_rate_pct"]), 2),
                        "oos_pf": round(float(oos_m["profit_factor"]), 2),
                        "oos_net_inr": round(float(oos_m["final_net_profit_inr"]), 2),
                    })

            if pending:
                _record_experiment_batch(conn, batch_id, pending)
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE background_jobs SET processed_items=%s, last_checkpoint=%s, updated_at=%s WHERE job_id=%s",
                    (evaluated, f"S12_{coin}_{timeframe}", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), job_key),
                )
            conn.commit()

        with conn.cursor() as cur:
            cur.execute(
                "UPDATE background_jobs SET status='COMPLETED', processed_items=%s, updated_at=%s WHERE job_id=%s",
                (evaluated, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), job_key),
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "status": "COMPLETED",
        "batch_id": batch_id,
        "evaluated": evaluated,
        "promoted_count": len(promoted),
        "promoted": promoted[:10],
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Super Bot Progressive Strategy Discovery")
    parser.add_argument("--coins", nargs="*", default=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"])
    parser.add_argument("--timeframes", nargs="*", default=["1h", "4h"])
    parser.add_argument("--budget", type=int, default=1000)
    args = parser.parse_args()
    print(run_progressive_discovery(args.coins, args.timeframes, total_budget=args.budget))
