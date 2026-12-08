"""Unified Super Bot Localhost Flask Server & REST APIs (Phase 11 & 12)."""
import os
import io
import csv
import json
import threading
import time
import psutil
from decimal import Decimal
from datetime import datetime, date, timezone
from flask import Flask, jsonify, request, send_file, Response

from superbot.settings import BASE_DIR, WEB_DIR, HISTORICAL_DIR, ACCOUNTING_CONFIG, AccountingConfig, RISK_CONFIG, get_coindcx_safe_leverage
from superbot.db import get_raw_connection, init_schema, backup_database
from superbot.csv_ingestor import ingest_all_csvs, register_coins_from_csvs
from superbot.optimizer import run_progressive_discovery
from superbot.portfolio_backtest import run_super_30k_115bbh_portfolio
from superbot.backtester import load_candles, simulate_strategy_on_df, persist_backtest_run
from superbot.accounting import compute_period_tax_liability
from superbot.orchestrator import superbot_app
from superbot.rsi_research import analyze_coin_rsi_0_100

app = Flask(__name__, static_folder=WEB_DIR, static_url_path="/static")


def _json_safe(val):
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, (datetime, date)):
        return val.isoformat(sep=" ") if isinstance(val, datetime) else val.isoformat()
    return val


def _query_dicts(sql: str, params: tuple = ()) -> list:
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [{k: _json_safe(v) for k, v in zip(cols, r)} for r in cur.fetchall()]
    finally:
        conn.close()


_TRADE_AGG_COLS = (
    "COUNT(*) AS trades, "
    "SUM(CASE WHEN net_pnl_inr > 0 THEN 1 ELSE 0 END) AS wins, "
    "SUM(CASE WHEN net_pnl_inr <= 0 THEN 1 ELSE 0 END) AS losses, "
    "SUM(CASE WHEN side = 'LONG' THEN 1 ELSE 0 END) AS longs, "
    "SUM(CASE WHEN side = 'SHORT' THEN 1 ELSE 0 END) AS shorts, "
    "SUM(CASE WHEN exit_reason IN ('TP', 'TP_HIT') THEN 1 ELSE 0 END) AS tp_hits, "
    "SUM(CASE WHEN exit_reason IN ('SL', 'SL_HIT') THEN 1 ELSE 0 END) AS sl_hits, "
    "SUM(CASE WHEN exit_reason = 'BREAKEVEN_LOCK' THEN 1 ELSE 0 END) AS be_hits, "
    "ROUND(100.0 * SUM(CASE WHEN net_pnl_inr > 0 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS win_rate_pct, "
    "GROUP_CONCAT(DISTINCT REPLACE(coin_symbol, 'USDT', '') ORDER BY coin_symbol SEPARATOR ', ') AS unique_coins, "
    "ROUND(AVG((exit_ts - entry_ts) / 3600000.0), 2) AS avg_duration_hours, "
    "ROUND(AVG(CASE WHEN exit_reason IN ('TP', 'TP_HIT') THEN (exit_ts - entry_ts) / 3600000.0 END), 2) AS avg_tp_hours, "
    "ROUND(AVG(CASE WHEN exit_reason IN ('SL', 'SL_HIT') THEN (exit_ts - entry_ts) / 3600000.0 END), 2) AS avg_sl_hours, "
    "ROUND(COALESCE(SUM(gross_pnl_inr), 0), 2) AS gross_pnl_inr, "
    "ROUND(COALESCE(SUM(CASE WHEN gross_pnl_inr > 0 THEN gross_pnl_inr ELSE 0 END), 0), 2) AS gross_wins_inr, "
    "ROUND(COALESCE(SUM(CASE WHEN gross_pnl_inr <= 0 THEN gross_pnl_inr ELSE 0 END), 0), 2) AS gross_losses_inr, "
    "ROUND(COALESCE(SUM(fee_inr + gst_inr + funding_inr + slippage_inr), 0), 2) AS expenses_inr, "
    "ROUND(COALESCE(SUM(tds_withheld_inr), 0), 2) AS tds_inr, "
    "ROUND(COALESCE(SUM(tax_estimate_inr), 0), 2) AS tax_inr, "
    "ROUND(COALESCE(SUM(CASE WHEN tax_estimate_inr > 0 THEN tax_estimate_inr WHEN net_pnl_inr > 0 THEN ROUND(net_pnl_inr * 0.312, 2) ELSE 0 END), 0), 2) AS sum_115bbh_tax_inr, "
    "ROUND(COALESCE(SUM(net_pnl_inr), 0), 2) AS net_pnl_inr"
)


def _trade_where_from_args(args, default_run_id: str = "") -> tuple:
    where = ["1=1"]
    params = []
    run_id = args.get("run_id", default_run_id).strip()
    if run_id:
        where.append("run_id = %s")
        params.append(run_id)
    for key, col in [
        ("coin", "coin_symbol"), ("timeframe", "timeframe"),
        ("strategy_id", "strategy_id"), ("side", "side"),
    ]:
        val = args.get(key, "").strip()
        if val:
            where.append(f"{col} = %s")
            params.append(val)
    er = args.get("exit_reason", "").strip().upper()
    if er in ("TP", "TP_HIT", "TAKE_PROFIT"):
        where.append("exit_reason IN ('TP', 'TP_HIT')")
    elif er in ("SL", "SL_HIT", "STOP_LOSS"):
        where.append("exit_reason IN ('SL', 'SL_HIT')")
    elif er:
        where.append("exit_reason = %s")
        params.append(er)
    yr = args.get("year", "").strip()
    if yr:
        where.append("YEAR(exit_dt) = %s")
        params.append(int(yr))
    mo = args.get("month", "").strip()
    if mo:
        where.append("DATE_FORMAT(exit_dt, '%%Y-%%m') = %s")
        params.append(mo)
    dt = args.get("date", "").strip()
    if dt:
        where.append("DATE(exit_dt) = %s")
        params.append(dt)
    wl = args.get("outcome", "").strip().upper()
    if wl == "WIN":
        where.append("net_pnl_inr > 0")
    elif wl == "LOSS":
        where.append("net_pnl_inr <= 0")
    return " AND ".join(where), params


@app.route("/")
def index():
    return send_file(os.path.join(WEB_DIR, "index.html"))


@app.route("/bot4.html")
@app.route("/strategy/<strategy_id>")
def bot4_page(strategy_id=None):
    return send_file(os.path.join(WEB_DIR, "bot4.html"))


_BOT4_SIM_CACHE: dict = {}


def _get_or_sim_strategy(strategy_id: str, fixed_margin: float = 7500.0):
    cache_key = f"{strategy_id}_{int(fixed_margin)}"
    if cache_key in _BOT4_SIM_CACHE:
        return _BOT4_SIM_CACHE[cache_key]

    rows = _query_dicts(
        "SELECT s.strategy_id, s.coin_symbol, s.timeframe, s.family, s.status, sp.params_json "
        "FROM strategies s JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id "
        "WHERE s.strategy_id=%s LIMIT 1",
        (strategy_id,),
    )
    if not rows:
        return None
    srow = rows[0]
    params = json.loads(srow["params_json"])
    params_sim = dict(params)
    is_s12 = strategy_id.startswith("S12_")
    if is_s12:
        params_sim["margin_pct"] = 1.0
        params_sim["leverage"] = get_coindcx_safe_leverage(srow["coin_symbol"], min(12.0, float(RISK_CONFIG.max_leverage_cap)))
        sim_margin_cap = min(25000.0, float(RISK_CONFIG.max_margin_cap_inr))
        sim_acct = AccountingConfig(tax_model="VDA_115BBH", effective_slab_rate=0.312)
    else:
        params_sim["margin_pct"] = 0.25
        sim_margin_cap = fixed_margin
        sim_acct = ACCOUNTING_CONFIG
    df = load_candles(srow["coin_symbol"], srow["timeframe"], prefer_db=True)
    if len(df) < 220:
        return None

    res = simulate_strategy_on_df(
        df, srow["coin_symbol"], srow["timeframe"], params_sim,
        strategy_id=strategy_id, initial_capital_inr=30000.0,
        acct_cfg=sim_acct, collect_forensics=False,
        max_margin_inr=sim_margin_cap,
    )
    # Build Year, Month, Day & paginated trade list with strict <=7500 note + true pocket post-tax
    trades = res.get("trades", [])
    by_y, by_m, by_d = {}, {}, {}
    for idx_t, t in enumerate(trades):
        t_copy = dict(t)
        t_copy["trade_id"] = t_copy.get("trade_id") or (idx_t + 1)
        t_copy["entry_dt"] = str(t_copy["entry_dt"])
        t_copy["exit_dt"] = str(t_copy["exit_dt"])
        t_copy["duration_hours"] = round((t_copy["exit_ts"] - t_copy["entry_ts"]) / 3600000.0, 2)
        _attach_post_tax(t_copy)
        trades[idx_t] = t_copy

        yr = str(t_copy["exit_dt"])[:4]
        mo = str(t_copy["exit_dt"])[:7]
        dy = str(t_copy["exit_dt"])[:10]
        for bucket, key in ((by_y, yr), (by_m, mo), (by_d, dy)):
            b = bucket.setdefault(key, {
                "key": key, "trades": 0, "wins": 0, "losses": 0, "tp_hits": 0, "sl_hits": 0, "be_hits": 0,
                "tp_hrs": [], "sl_hrs": [], "gross_pnl_inr": 0.0, "expenses_inr": 0.0,
                "tds_inr": 0.0, "net_pnl_inr": 0.0, "coins": set(),
            })
            b["trades"] += 1
            b["wins"] += 1 if t_copy["net_pnl_inr"] > 0 else 0
            b["losses"] += 1 if t_copy["net_pnl_inr"] <= 0 else 0
            er = (t_copy.get("exit_reason") or "").upper()
            if "TP" in er:
                b["tp_hits"] += 1
                b["tp_hrs"].append(t_copy["duration_hours"])
            elif "SL" in er:
                b["sl_hits"] += 1
                b["sl_hrs"].append(t_copy["duration_hours"])
            elif "BREAKEVEN" in er:
                b["be_hits"] += 1
            b["gross_pnl_inr"] += float(t_copy["gross_pnl_inr"])
            b["expenses_inr"] += float(t_copy["fee_inr"] + t_copy["gst_inr"] + t_copy["funding_inr"] + t_copy["slippage_inr"])
            b["tds_inr"] += float(t_copy["tds_withheld_inr"])
            b["net_pnl_inr"] += float(t_copy["net_pnl_inr"])
            b["coins"].add(t_copy["coin_symbol"].replace("USDT", ""))

    def _finalize(b_dict, sort_asc=True):
        out = []
        for k in sorted(b_dict.keys(), reverse=not sort_asc):
            b = dict(b_dict[k])
            b["win_rate_pct"] = round(b["wins"] / max(1, b["trades"]) * 100.0, 1)
            b["avg_tp_hours"] = round(sum(b["tp_hrs"]) / len(b["tp_hrs"]), 1) if b["tp_hrs"] else None
            b["avg_sl_hours"] = round(sum(b["sl_hrs"]) / len(b["sl_hrs"]), 1) if b["sl_hrs"] else None
            b["unique_coins"] = ", ".join(sorted(b.pop("coins")))
            b.pop("tp_hrs"); b.pop("sl_hrs")
            for fk in ("gross_pnl_inr", "expenses_inr", "tds_inr", "net_pnl_inr"):
                b[fk] = round(b[fk], 2)
            _attach_post_tax(b)
            b["annual_roi_pct"] = round(b["net_post_tax_inr"] / 30000.0 * 100.0, 2)
            out.append(b)
        return out

    yearly = _finalize(by_y, sort_asc=True)
    eq = 30000.0
    equity_curve = [eq]
    for y in yearly:
        y["year"] = y["key"]
        eq += y["net_post_tax_inr"]
        equity_curve.append(round(eq, 2))
    monthly = _finalize(by_m, sort_asc=True)
    for m in monthly:
        m["month_key"] = m["key"]
    daily = _finalize(by_d, sort_asc=False)
    for d in daily:
        d["trade_date"] = d["key"]

    payload = {
        "meta": srow, "params": params, "metrics": res["metrics"],
        "equity_curve": equity_curve, "yearly": yearly, "monthly": monthly,
        "daily": daily, "trades": list(reversed(trades)),
    }
    if len(_BOT4_SIM_CACHE) >= 20:
        _BOT4_SIM_CACHE.pop(next(iter(_BOT4_SIM_CACHE)))
    _BOT4_SIM_CACHE[cache_key] = payload
    return payload


@app.route("/api/bot4/status")
def api_bot4_status():
    exps = _query_dicts("SELECT COUNT(*) AS rows_cnt, COUNT(DISTINCT strategy_id) AS strats_cnt FROM optimization_experiments")[0]
    val_cnt = _query_dicts("SELECT COUNT(*) AS cnt FROM strategies WHERE status IN ('VALIDATED','PAPER_ACTIVE')")[0]["cnt"]
    coins_cnt = _query_dicts("SELECT COUNT(*) AS total, SUM(is_eligible) AS eligible FROM coins")[0]
    runs = _query_dicts(
        "SELECT run_id, strategy_id, run_label, coin_symbol, timeframe, total_trades, win_rate_pct, "
        "profit_factor, max_drawdown_pct, estimated_tax_inr, final_net_profit_inr "
        "FROM backtest_runs ORDER BY created_at DESC LIMIT 20"
    )
    jobs = _query_dicts("SELECT * FROM background_jobs ORDER BY updated_at DESC LIMIT 5")
    return jsonify({
        "total_strategies_evaluated": int(exps["strats_cnt"] or 0),
        "total_experiment_rows": int(exps["rows_cnt"] or 0),
        "validated_count": int(val_cnt or 0),
        "coins": coins_cnt,
        "portfolio_runs": runs,
        "jobs": jobs,
        "autonomous_running": superbot_app.running,
    })


@app.route("/api/bot4/strategies")
def api_bot4_strategies():
    page = max(1, int(request.args.get("page", "1")))
    limit = min(100, max(5, int(request.args.get("limit", "25"))))
    search = request.args.get("search", "").strip().upper()
    family = request.args.get("family", "ALL").strip().upper()
    tf = request.args.get("tf", "ALL").strip()
    split = request.args.get("split", "ALL").strip().upper()
    min_wr = float(request.args.get("min_wr", "0") or 0)
    sort = request.args.get("sort", "net_desc").strip()

    where = ["1=1"]
    params = []
    if split == "VALIDATED":
        where.append("oe.split_type = 'OUT_OF_SAMPLE' AND oe.walk_forward_pass = 1")
    else:
        # Show all 10,210+ distinct strategies cleanly (prefer OOS row if exists, else IN_SAMPLE via subquery/filter)
        where.append("oe.split_type = IF(s.status IN ('VALIDATED','PAPER_ACTIVE'), 'OUT_OF_SAMPLE', 'IN_SAMPLE')")
    if search:
        where.append("(UPPER(s.strategy_id) LIKE %s OR UPPER(s.coin_symbol) LIKE %s OR UPPER(s.family) LIKE %s)")
        like = f"%{search}%"
        params.extend([like, like, like])
    if family != "ALL":
        where.append("UPPER(s.family) = %s")
        params.append(family)
    if tf != "ALL":
        where.append("s.timeframe = %s")
        params.append(tf)
    if min_wr > 0:
        where.append("oe.win_rate_pct >= %s")
        params.append(min_wr)

    order_map = {
        "net_desc": "oe.net_profit_inr DESC",
        "net_asc": "oe.net_profit_inr ASC",
        "pf_desc": "oe.profit_factor DESC",
        "wr_desc": "oe.win_rate_pct DESC",
        "dd_asc": "oe.max_drawdown_pct ASC",
        "id_asc": "s.strategy_id ASC",
    }
    order_sql = order_map.get(sort, "oe.net_profit_inr DESC")
    where_sql = " AND ".join(where)

    cnt_sql = (
        f"SELECT COUNT(DISTINCT s.strategy_id) AS cnt FROM strategies s "
        f"JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id WHERE {where_sql}"
    )
    total = int(_query_dicts(cnt_sql, tuple(params))[0]["cnt"])
    total_pages = max(1, (total + limit - 1) // limit)
    page = min(page, total_pages)
    offset = (page - 1) * limit

    data_sql = (
        f"SELECT s.strategy_id, s.name, s.coin_symbol, s.timeframe, s.family, s.status, sp.params_json, "
        f"MAX(oe.split_type) AS split_type, MAX(oe.win_rate_pct) AS win_rate_pct, MAX(oe.profit_factor) AS profit_factor, "
        f"MIN(oe.max_drawdown_pct) AS max_drawdown_pct, MAX(oe.total_trades) AS total_trades, "
        f"MAX(oe.net_profit_inr) AS net_profit_inr, MAX(oe.composite_score) AS composite_score "
        f"FROM strategies s JOIN strategy_parameters sp ON s.strategy_id = sp.strategy_id "
        f"JOIN optimization_experiments oe ON s.strategy_id = oe.strategy_id "
        f"WHERE {where_sql} GROUP BY s.strategy_id, s.name, s.coin_symbol, s.timeframe, s.family, s.status, sp.params_json "
        f"ORDER BY {order_sql} LIMIT %s OFFSET %s"
    )
    rows = _query_dicts(data_sql, tuple(params + [limit, offset]))
    return jsonify({"page": page, "limit": limit, "total": total, "total_pages": total_pages, "strategies": rows})


@app.route("/api/bot4/strategy_detail/<item_id>")
def api_bot4_strategy_detail(item_id):
    if item_id.startswith("RUN_"):
        # Reuse existing portfolio drilldown directly
        return api_backtest_drilldown(item_id)
    sim = _get_or_sim_strategy(item_id)
    if not sim:
        return jsonify({"error": f"Strategy {item_id} not found"}), 404
    return jsonify({
        "run": {
            "run_id": item_id, "strategy_id": item_id,
            "coin_symbol": sim["meta"]["coin_symbol"], "timeframe": sim["meta"]["timeframe"],
            "initial_capital_inr": 30000.0,
            "total_trades": sim["metrics"]["total_trades"],
            "win_rate_pct": sim["metrics"]["win_rate_pct"],
            "profit_factor": sim["metrics"]["profit_factor"],
            "sharpe_ratio": sim["metrics"]["sharpe_ratio"],
            "max_drawdown_pct": sim["metrics"]["max_drawdown_pct"],
            "estimated_tax_inr": sim["metrics"]["estimated_tax_inr"],
            "final_net_profit_inr": sim["metrics"]["final_net_profit_inr"],
            "feasibility_notes": sim["metrics"]["feasibility_notes"],
        },
        "meta": sim["meta"], "params": sim["params"], "equity_curve": sim["equity_curve"],
        "yearly": sim["yearly"], "monthly": sim["monthly"], "daily": sim["daily"][:30],
    })


@app.route("/api/bot4/strategy_trades")
def api_bot4_strategy_trades():
    item_id = request.args.get("id", "").strip()
    if not item_id:
        return jsonify({"error": "Missing id"}), 400
    if item_id.startswith("RUN_"):
        return api_backtest_trades()

    sim = _get_or_sim_strategy(item_id)
    if not sim:
        return jsonify({"trades": [], "page": 1, "page_size": 25, "total_count": 0, "total_pages": 1})

    year = request.args.get("year", "").strip()
    month = request.args.get("month", "").strip()
    dt = request.args.get("date", "").strip()
    er = request.args.get("exit_reason", "").strip().upper()
    page = max(1, int(request.args.get("page", "1")))
    ps = min(200, max(1, int(request.args.get("page_size", request.args.get("limit", "25")))))

    filtered = []
    for t in sim["trades"]:
        edt = t["exit_dt"]
        if year and not edt.startswith(year): continue
        if month and not edt.startswith(month): continue
        if dt and not edt.startswith(dt): continue
        ter = (t.get("exit_reason") or "").upper()
        if er in ("TP", "TP_HIT") and "TP" not in ter: continue
        if er in ("SL", "SL_HIT") and "SL" not in ter: continue
        if er == "BREAKEVEN_LOCK" and "BREAKEVEN" not in ter: continue
        filtered.append(t)

    total = len(filtered)
    total_pages = max(1, (total + ps - 1) // ps)
    page = min(page, total_pages)
    start = (page - 1) * ps
    return jsonify({
        "trades": filtered[start:start + ps], "page": page, "page_size": ps,
        "total_count": total, "total_pages": total_pages,
    })


@app.route("/api/overview")
def api_overview():
    init_schema()
    if superbot_app.execution.get_open_positions():
        superbot_app.refresh_open_positions_live(check_bars=True)
    wallet = superbot_app.execution.get_paper_wallet_summary()
    open_pos = superbot_app.execution.get_open_positions()
    top_runs = _query_dicts(
        "SELECT * FROM backtest_runs ORDER BY final_net_profit_inr DESC LIMIT 20"
    )
    validated_cnt = _query_dicts("SELECT COUNT(*) AS cnt FROM strategies WHERE status IN ('VALIDATED','PAPER_ACTIVE')")[0]["cnt"]
    coins_cnt = _query_dicts("SELECT COUNT(*) AS total, SUM(is_eligible) AS eligible FROM coins")[0]
    exp_cnt = _query_dicts("SELECT COUNT(*) AS cnt FROM optimization_experiments")[0]["cnt"]
    jobs = _query_dicts("SELECT * FROM background_jobs ORDER BY updated_at DESC LIMIT 5")
    health = _query_dicts("SELECT * FROM bot_health")
    return jsonify({
        "mode": superbot_app.execution.mode,
        "dry_run": RISK_CONFIG.dry_run,
        "live_enabled": False,
        "accounting": {
            "tax_model": ACCOUNTING_CONFIG.tax_model,
            "tds_rate_futures": ACCOUNTING_CONFIG.tds_rate_on_futures,
            "taker_fee": ACCOUNTING_CONFIG.taker_fee_rate,
            "gst_on_fee": ACCOUNTING_CONFIG.gst_on_fee_rate,
        },
        "wallet": wallet,
        "open_positions": open_pos,
        "max_slots": RISK_CONFIG.max_open_positions,
        "coins_summary": coins_cnt,
        "experiments_count": exp_cnt,
        "validated_strategies": validated_cnt,
        "top_backtest_runs": top_runs,
        "background_jobs": jobs,
        "health": health,
        "btc_regime": superbot_app.scanner.last_btc_regime,
        "scanner_running": superbot_app.running,
    })


@app.route("/api/coins")
def api_coins():
    rows = _query_dicts(
        "SELECT coin_id, symbol, base_asset, listing_dt, last_dt, timeframes_csv, has_all_tfs, "
        "total_candles, gap_count, avg_daily_vol_usdt, btc_correlation, fake_wick_rate_pct, "
        "is_eligible, exclusion_reason "
        "FROM coins ORDER BY is_eligible DESC, avg_daily_vol_usdt DESC, total_candles DESC"
    )
    return jsonify({"coins": rows})


@app.route("/api/scanner")
def api_scanner():
    refresh = request.args.get("refresh", "0") == "1"
    offline = request.args.get("offline", "1") == "1"
    if refresh or not superbot_app.scanner.last_scan_results:
        superbot_app.scanner.scan_market(prefer_offline=offline, max_coins=25)
    return jsonify({
        "btc_regime": superbot_app.scanner.last_btc_regime,
        "scanned_at": superbot_app.scanner.last_scan_at,
        "signals": superbot_app.scanner.last_scan_results,
    })


@app.route("/api/paper/cycle", methods=["POST"])
def api_paper_cycle():
    body = request.get_json(silent=True) or {}
    offline = bool(body.get("offline", True))
    res = superbot_app.run_single_cycle(prefer_offline=offline)
    return jsonify(res)


@app.route("/api/paper/toggle", methods=["POST"])
def api_paper_toggle():
    body = request.get_json(silent=True) or {}
    action = body.get("action", "start")
    if action == "start":
        superbot_app.start_background(interval_sec=30)
    else:
        superbot_app.stop_background()
    return jsonify({"running": superbot_app.running, "mode": superbot_app.execution.mode})


@app.route("/api/paper/trades")
def api_paper_trades():
    trades = _query_dicts("SELECT * FROM paper_trades ORDER BY trade_id DESC LIMIT 200")
    risk_evts = _query_dicts("SELECT * FROM risk_events ORDER BY event_id DESC LIMIT 100")
    exec_logs = _query_dicts("SELECT * FROM execution_logs ORDER BY log_id DESC LIMIT 100")
    return jsonify({"trades": trades, "risk_events": risk_evts, "execution_logs": exec_logs})


@app.route("/api/paper/close", methods=["POST"])
def api_paper_close():
    body = request.get_json(silent=True) or {}
    position_id = str(body.get("position_id", "")).strip()
    if not position_id:
        return jsonify({"status": "ERROR", "message": "position_id is required"}), 400
    closed = superbot_app.execution.close_position_manual(position_id)
    if not closed:
        return jsonify({"status": "ERROR", "message": "Open position not found"}), 404
    return jsonify({"status": "CLOSED", "closed": closed})


@app.route("/api/strategies/leaderboard")
def api_leaderboard():
    coin = request.args.get("coin", "").strip().upper()
    tf = request.args.get("timeframe", "").strip()
    split = request.args.get("split", "OUT_OF_SAMPLE").strip()
    where = ["oe.split_type = %s"]
    params = [split]
    if coin:
        where.append("oe.coin_symbol = %s")
        params.append(coin)
    if tf:
        where.append("oe.timeframe = %s")
        params.append(tf)
    sql = (
        "SELECT oe.*, s.name, s.family, s.status, s.version, sp.params_json "
        "FROM optimization_experiments oe "
        "JOIN strategies s ON oe.strategy_id = s.strategy_id "
        "LEFT JOIN strategy_parameters sp ON oe.param_hash = sp.param_hash "
        f"WHERE {' AND '.join(where)} "
        "ORDER BY oe.composite_score DESC LIMIT 200"
    )
    rows = _query_dicts(sql, tuple(params))
    return jsonify({"strategies": rows})


@app.route("/api/backtest/runs")
def api_backtest_runs():
    runs = _query_dicts("SELECT * FROM backtest_runs ORDER BY created_at DESC LIMIT 100")
    return jsonify({"runs": runs})


@app.route("/api/backtest/reports/<run_id>")
def api_backtest_reports(run_id):
    run = _query_dicts("SELECT * FROM backtest_runs WHERE run_id=%s", (run_id,))
    yearly = _query_dicts("SELECT * FROM yearly_metrics WHERE run_id=%s ORDER BY year ASC", (run_id,))
    dur_by_year = _query_dicts(
        f"SELECT YEAR(exit_dt) AS year, {_TRADE_AGG_COLS} FROM backtest_trades WHERE run_id=%s GROUP BY YEAR(exit_dt)",
        (run_id,),
    )
    dur_map = {int(r["year"]): r for r in dur_by_year if r.get("year") is not None}
    for y in yearly:
        d = dur_map.get(int(y["year"]), {})
        y["avg_duration_hours"] = d.get("avg_duration_hours")
        y["avg_tp_hours"] = d.get("avg_tp_hours")
        y["avg_sl_hours"] = d.get("avg_sl_hours")
        y["tds_inr"] = d.get("tds_inr", 0.0)
        y["tax_inr"] = d.get("tax_inr", 0.0)

    monthly = _query_dicts("SELECT * FROM monthly_metrics WHERE run_id=%s ORDER BY month_key DESC", (run_id,))
    daily = _query_dicts("SELECT * FROM daily_metrics WHERE run_id=%s ORDER BY metric_date DESC LIMIT 365", (run_id,))
    wick = _query_dicts(
        "SELECT wick_classification, COUNT(*) AS count, ROUND(AVG(net_pnl_inr), 2) AS avg_net_inr, "
        "ROUND(AVG(upper_wick_pct), 1) AS avg_upper_wick, ROUND(AVG(lower_wick_pct), 1) AS avg_lower_wick "
        "FROM wick_forensics WHERE run_id=%s GROUP BY wick_classification",
        (run_id,),
    )
    return jsonify({
        "run": run[0] if run else None,
        "yearly": yearly,
        "monthly": monthly,
        "daily": daily,
        "wick_summary": wick,
    })


def _resolve_tax_mode(req_mode: str, run_row: dict | None = None) -> str:
    m = (req_mode or "auto").strip().lower()
    if m in ("115bbh", "vda_115bbh", "no_offset"):
        return "115bbh"
    if m in ("43_5", "derivatives_business_43_5", "offset"):
        return "43_5"
    if run_row and str(run_row.get("tax_model", "")).upper() == "VDA_115BBH":
        return "115bbh"
    return "43_5"


def _attach_post_tax(row: dict, tax_mode: str = "115bbh") -> dict:
    """
    Attach consistent 31.2% tax & True Net in Pocket across Trades, Days, Months & Years:
    - '115bbh': Every winning trade taxed at 31.2% with ZERO loss offset; Days/Months/Years sum exact per-win trade tax.
    - '43_5': Losses offset profits within each period; trade rows show 0 per-trade reserve & periods tax positive net.
    """
    net_pre = float(row.get("net_pnl_inr") or 0.0)
    is_trade = ("trade_id" in row) or ("entry_ts" in row)
    if tax_mode == "43_5":
        if is_trade:
            tax = 0.0
        else:
            tax = round(net_pre * 0.312, 2) if net_pre > 0.0 else 0.0
    else:
        if is_trade:
            tax = float(row.get("tax_estimate_inr") or 0.0)
            if tax <= 0.0 and net_pre > 0.0:
                tax = round(net_pre * 0.312, 2)
        else:
            tax = float(row.get("sum_115bbh_tax_inr") or row.get("tax_inr") or 0.0)
            if tax <= 0.0 and net_pre > 0.0:
                tax = round(net_pre * 0.312, 2)
    row["tax_inr"] = round(tax, 2)
    row["est_tax_inr"] = round(tax, 2)
    row["net_post_tax_inr"] = round(net_pre - tax, 2)
    row["net_in_pocket_inr"] = round(net_pre - tax, 2)
    return row


@app.route("/api/backtest/drilldown/<run_id>")
def api_backtest_drilldown(run_id):
    """Year -> Coin -> Month -> Paginated Day breakdown computed directly from backtest_trades."""
    run = _query_dicts("SELECT * FROM backtest_runs WHERE run_id=%s", (run_id,))
    run_row = run[0] if run else None
    tax_mode = _resolve_tax_mode(request.args.get("tax_mode", "auto"), run_row)
    year = request.args.get("year", "").strip()
    coin = request.args.get("coin", "").strip().upper()
    month = request.args.get("month", "").strip()
    day_page = max(1, int(request.args.get("day_page", "1")))
    day_size = min(200, max(5, int(request.args.get("day_size", "30"))))

    yearly = _query_dicts(
        f"SELECT YEAR(exit_dt) AS year, {_TRADE_AGG_COLS} FROM backtest_trades "
        "WHERE run_id=%s GROUP BY YEAR(exit_dt) ORDER BY year ASC",
        (run_id,),
    )
    start_cap = float((run_row or {}).get("initial_capital_inr") or 30000.0)
    ym_roi = {
        int(r["year"]): float(r.get("annual_roi_pct") or 0)
        for r in _query_dicts("SELECT year, annual_roi_pct FROM yearly_metrics WHERE run_id=%s", (run_id,))
    }
    eq = start_cap
    equity_curve = [round(eq, 2)]
    for y in yearly:
        yr_num = int(y["year"])
        y["year_window"] = f"{yr_num} ({yr_num}-{yr_num + 1})"
        _attach_post_tax(y, tax_mode=tax_mode)
        y["annual_roi_pct"] = round((y["net_post_tax_inr"] / start_cap) * 100.0, 2) if tax_mode == "115bbh" else ym_roi.get(yr_num, round((y["net_pnl_inr"] / start_cap) * 100.0, 2))
        eq += y["net_post_tax_inr"]
        equity_curve.append(round(eq, 2))

    if run_row is not None:
        run_row["effective_tax_mode"] = tax_mode
        run_row["effective_tax_inr"] = round(sum(y["tax_inr"] for y in yearly), 2)
        run_row["effective_net_pocket_inr"] = round(sum(y["net_post_tax_inr"] for y in yearly), 2)

    # Coin breakdown inside selected Year (or full run)
    c_where, c_params = ["run_id = %s"], [run_id]
    if year:
        c_where.append("YEAR(exit_dt) = %s")
        c_params.append(int(year))
    coins = _query_dicts(
        f"SELECT coin_symbol, {_TRADE_AGG_COLS} FROM backtest_trades "
        f"WHERE {' AND '.join(c_where)} GROUP BY coin_symbol ORDER BY net_pnl_inr DESC",
        tuple(c_params),
    )
    for c in coins:
        _attach_post_tax(c, tax_mode=tax_mode)

    # Month breakdown inside selected Year + Coin (Jan..Dec ascending inside a single year, else DESC)
    m_where, m_params = list(c_where), list(c_params)
    if coin:
        m_where.append("coin_symbol = %s")
        m_params.append(coin)
    m_order = "ASC" if year else "DESC"
    monthly = _query_dicts(
        f"SELECT DATE_FORMAT(exit_dt, '%%Y-%%m') AS month_key, {_TRADE_AGG_COLS} FROM backtest_trades "
        f"WHERE {' AND '.join(m_where)} GROUP BY DATE_FORMAT(exit_dt, '%%Y-%%m') ORDER BY month_key {m_order}",
        tuple(m_params),
    )
    for m in monthly:
        _attach_post_tax(m, tax_mode=tax_mode)
        m["monthly_roi_pct"] = round((m["net_post_tax_inr"] / start_cap) * 100.0, 1)

    # Paginated Day breakdown inside selected Year + Coin + Month
    d_where, d_params = list(m_where), list(m_params)
    if month:
        d_where.append("DATE_FORMAT(exit_dt, '%%Y-%%m') = %s")
        d_params.append(month)
    day_total = _query_dicts(
        f"SELECT COUNT(DISTINCT DATE(exit_dt)) AS cnt FROM backtest_trades WHERE {' AND '.join(d_where)}",
        tuple(d_params),
    )[0]["cnt"]
    day_total_pages = max(1, (int(day_total) + day_size - 1) // day_size)
    day_page = min(day_page, day_total_pages)
    day_offset = (day_page - 1) * day_size
    daily = _query_dicts(
        f"SELECT DATE(exit_dt) AS trade_date, {_TRADE_AGG_COLS} FROM backtest_trades "
        f"WHERE {' AND '.join(d_where)} GROUP BY DATE(exit_dt) ORDER BY trade_date DESC LIMIT %s OFFSET %s",
        tuple(d_params + [day_size, day_offset]),
    )
    for d in daily:
        _attach_post_tax(d, tax_mode=tax_mode)

    return jsonify({
        "run": run_row,
        "tax_mode": tax_mode,
        "filters": {"year": year, "coin": coin, "month": month},
        "equity_curve": equity_curve,
        "yearly": yearly,
        "coins": coins,
        "monthly": monthly,
        "daily": daily,
        "day_pagination": {
            "page": day_page,
            "page_size": day_size,
            "total_count": int(day_total),
            "total_pages": day_total_pages,
        },
    })


_POST_EXIT_CANDLE_CACHE = {}


def _get_post_exit_arrays(coin: str, timeframe: str):
    key = (str(coin or "").upper(), str(timeframe or "4h"))
    if key not in _POST_EXIT_CANDLE_CACHE:
        try:
            from superbot.backtester import load_candles
            import numpy as np
            df = load_candles(key[0], key[1], prefer_db=True)
            if df is not None and not df.empty:
                _POST_EXIT_CANDLE_CACHE[key] = (
                    df["timestamp"].to_numpy(dtype=np.int64),
                    df["high"].to_numpy(dtype=np.float64),
                    df["low"].to_numpy(dtype=np.float64),
                )
            else:
                _POST_EXIT_CANDLE_CACHE[key] = None
        except Exception:
            _POST_EXIT_CANDLE_CACHE[key] = None
    return _POST_EXIT_CANDLE_CACHE[key]


def _attach_post_exit_status(row: dict) -> dict:
    """Compute what happened in the 72h after trade exit (TP runner vs BEL protection vs SL comeback)."""
    import numpy as np
    arrs = _get_post_exit_arrays(row.get("coin_symbol"), row.get("timeframe"))
    if not arrs:
        row["post_exit"] = {"tag": "NO_DATA", "badge": "—", "tone": "gray", "detail": "No post-exit bars"}
        return row
    ts_a, hi_a, lo_a = arrs
    x_ts = int(row.get("exit_ts") or 0)
    i0 = int(np.searchsorted(ts_a, x_ts, side="right"))
    i1 = int(np.searchsorted(ts_a, x_ts + 72 * 3_600_000, side="right"))
    fut_h = hi_a[i0:i1]
    fut_l = lo_a[i0:i1]
    if len(fut_h) == 0:
        row["post_exit"] = {"tag": "NO_DATA", "badge": "OPEN/END", "tone": "gray", "detail": "At end of dataset"}
        return row

    ep = float(row.get("entry_price") or 0.0)
    xp = float(row.get("exit_price") or 0.0)
    sl = float(row.get("stop_loss") or 0.0)
    tp = float(row.get("take_profit") or 0.0)
    side = str(row.get("side") or "LONG").upper()
    reason = str(row.get("exit_reason") or "").upper()
    rd = abs(ep - sl)

    if "TP" in reason:
        extra = (float(fut_h.max()) - tp) if side == "LONG" else (tp - float(fut_l.min()))
        extra_pos = max(0.0, extra)
        extra_pct = (extra_pos / ep * 100.0) if ep > 0 else 0.0
        extra_r = (extra_pos / rd) if rd > 0 else 0.0
        if extra_r >= 1.0:
            pe = {"tag": "TP_BIG_RUNNER", "badge": f"🚀 +{extra_r:.1f}R LEFT", "tone": "purple", "detail": f"Ran +{extra_pct:.1f}% further past TP"}
        elif extra_r >= 0.35:
            pe = {"tag": "TP_GOOD", "badge": f"✅ +{extra_r:.1f}R EXTRA", "tone": "blue", "detail": f"Moved +{extra_pct:.1f}% more past TP"}
        else:
            pe = {"tag": "TP_OPTIMAL", "badge": "🎯 OPTIMAL TP", "tone": "green", "detail": f"Max +{extra_pct:.1f}% past TP (reversed)"}
    elif "BREAKEVEN" in reason or "BEL" in reason:
        pe = {"tag": "BEL_CHOPPY", "badge": "⚖️ BEL CHOPPY", "tone": "blue", "detail": "Stayed between Init SL & TP (72h)"}
        for h, l in zip(fut_h, fut_l):
            if (side == "LONG" and float(l) <= sl) or (side == "SHORT" and float(h) >= sl):
                pe = {"tag": "BEL_SAVED_US", "badge": "🛡️ BEL SAVED US", "tone": "green", "detail": "Hit Init SL later — BEL prevented loss"}
                break
            if (side == "LONG" and float(h) >= tp) or (side == "SHORT" and float(l) <= tp):
                pe = {"tag": "BEL_CUT_TP", "badge": "⚠️ CUT PROFIT→TP", "tone": "amber", "detail": "Never hit Init SL, later hit TP"}
                break
    else:
        worst = xp
        hit_tp, hit_entry = False, False
        for h, l in zip(fut_h, fut_l):
            hf, lf = float(h), float(l)
            worst = min(worst, lf) if side == "LONG" else max(worst, hf)
            if (side == "LONG" and hf >= tp) or (side == "SHORT" and lf <= tp):
                hit_tp = True
                break
            if (side == "LONG" and hf >= ep) or (side == "SHORT" and lf <= ep):
                hit_entry = True
        overshoot = (abs(worst - xp) / ep * 100.0) if ep > 0 else 0.0
        needed_sl = (abs(ep - worst) / ep * 100.0) if ep > 0 else 0.0
        if hit_tp:
            pe = {"tag": "SL_CAME_BACK_TP", "badge": "🔄 CAME BACK→TP", "tone": "amber", "detail": f"Overshot +{overshoot:.1f}% (needed {needed_sl:.1f}% SL)"}
        elif hit_entry:
            pe = {"tag": "SL_RECOVERED_ENTRY", "badge": "↩️ BACK TO ENTRY", "tone": "blue", "detail": f"Overshot +{overshoot:.1f}%, recovered entry"}
        else:
            pe = {"tag": "SL_SAVED_US", "badge": "🛡️ SL SAVED US", "tone": "green", "detail": f"Went -{overshoot:.1f}% worse past SL"}

    row["post_exit"] = pe
    return row


@app.route("/api/backtest/trades")
def api_backtest_trades():
    where_sql, params = _trade_where_from_args(request.args)
    run_id = request.args.get("run_id", "").strip()
    run_row = _query_dicts("SELECT tax_model FROM backtest_runs WHERE run_id=%s", (run_id,))[0] if run_id else None
    tax_mode = _resolve_tax_mode(request.args.get("tax_mode", "auto"), run_row)
    page = max(1, int(request.args.get("page", "1")))
    default_ps = request.args.get("limit", "25")
    page_size = min(200, max(1, int(request.args.get("page_size", default_ps))))

    total_count = int(
        _query_dicts(f"SELECT COUNT(*) AS cnt FROM backtest_trades WHERE {where_sql}", tuple(params))[0]["cnt"]
    )
    total_pages = max(1, (total_count + page_size - 1) // page_size)
    page = min(page, total_pages)
    offset = (page - 1) * page_size

    sql = (
        f"SELECT *, ROUND((exit_ts - entry_ts) / 3600000.0, 2) AS duration_hours "
        f"FROM backtest_trades WHERE {where_sql} ORDER BY entry_ts DESC LIMIT %s OFFSET %s"
    )
    rows = [_attach_post_exit_status(_attach_post_tax(r, tax_mode=tax_mode)) for r in _query_dicts(sql, tuple(params + [page_size, offset]))]
    return jsonify({
        "trades": rows,
        "tax_mode": tax_mode,
        "page": page,
        "page_size": page_size,
        "total_count": total_count,
        "total_pages": total_pages,
    })


@app.route("/api/backtest/export/<run_id>")
def api_backtest_export_csv(run_id):
    """Download complete chronological trade-by-trade CSV for a backtest run."""
    run_rows = _query_dicts("SELECT tax_model FROM backtest_runs WHERE run_id=%s", (run_id,))
    tax_mode = _resolve_tax_mode(request.args.get("tax_mode", "auto"), run_rows[0] if run_rows else None)
    sql = (
        "SELECT trade_id, run_id, entry_dt, exit_dt, "
        "ROUND((exit_ts - entry_ts) / 3600000.0, 2) AS duration_hours, "
        "coin_symbol, trading_pair, strategy_id, strategy_version, timeframe, side, "
        "margin_inr, leverage, position_size_inr, qty, entry_price, exit_price, "
        "stop_loss, take_profit, exit_reason, is_ambiguous, gross_pnl_inr, "
        "fee_inr, gst_inr, funding_inr, slippage_inr, "
        "ROUND(fee_inr + gst_inr + funding_inr + slippage_inr, 2) AS total_costs_inr, "
        "tds_withheld_inr, tax_estimate_inr, net_pnl_inr, mfe_pct, mae_pct, indicators_json "
        "FROM backtest_trades WHERE run_id = %s ORDER BY entry_ts ASC, trade_id ASC"
    )
    rows = _query_dicts(sql, (run_id,))
    output = io.StringIO()
    if rows:
        cum_pre, cum_pkt = 0.0, 0.0
        for idx, r in enumerate(rows, 1):
            r["trade_no"] = idx
            r["pre_tax_net_inr"] = round(float(r["net_pnl_inr"] or 0.0), 2)
            _attach_post_tax(r, tax_mode=tax_mode)
            cum_pre += r["pre_tax_net_inr"]
            cum_pkt += r["net_in_pocket_inr"]
            r["cum_pre_tax_net_inr"] = round(cum_pre, 2)
            r["cum_net_in_pocket_inr"] = round(cum_pkt, 2)
            r["wallet_after_tax_inr"] = round(30000.0 + cum_pkt, 2)
        cols = [
            "trade_no", "trade_id", "run_id", "entry_dt", "exit_dt", "duration_hours",
            "coin_symbol", "trading_pair", "strategy_id", "strategy_version", "timeframe", "side",
            "margin_inr", "leverage", "position_size_inr", "qty", "entry_price", "exit_price",
            "stop_loss", "take_profit", "exit_reason", "is_ambiguous",
            "gross_pnl_inr", "fee_inr", "gst_inr", "funding_inr", "slippage_inr", "total_costs_inr",
            "tds_withheld_inr", "pre_tax_net_inr", "est_tax_inr", "net_in_pocket_inr",
            "cum_pre_tax_net_inr", "cum_net_in_pocket_inr", "wallet_after_tax_inr", "mfe_pct", "mae_pct", "indicators_json",
        ]
        writer = csv.DictWriter(output, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={run_id}_full_trades.csv"},
    )


@app.route("/api/backtest/run", methods=["POST"])
def api_run_backtest():
    body = request.get_json(silent=True) or {}
    coin = body.get("coin", "BTCUSDT").upper()
    tf = body.get("timeframe", "1h")
    params = body.get("params") or {
        "family": "EMA_RSI_PULLBACK", "side_mode": "BOTH",
        "ema_fast": 9, "ema_mid": 21, "ema_slow": 50, "ema_trend": 200,
        "rsi_period": 14, "rsi_long_min": 42, "rsi_long_max": 62,
        "rsi_short_min": 38, "rsi_short_max": 58, "min_adx": 18.0,
        "min_vol_ratio": 1.1, "max_wick_ratio": 0.45, "use_ema200": True,
        "sl_mode": "ATR", "atr_sl_mult": 2.0, "rr_ratio": 2.0,
        "be_trigger_r": 1.0, "trail_atr_mult": 0.0, "margin_pct": 0.25, "leverage": 3.0,
    }
    df = load_candles(coin, tf, prefer_db=True)
    if len(df) < 250:
        return jsonify({"error": f"Insufficient candles for {coin} {tf}"}), 400
    ltf_df = load_candles(coin, "15m", prefer_db=True) if tf != "15m" else None
    res = simulate_strategy_on_df(df, coin, tf, params, strategy_id=f"MANUAL_{coin}_{tf}", ltf_df=ltf_df)
    run_id = persist_backtest_run(res, f"MANUAL_{coin}_{tf}", f"Manual Run {coin} {tf}", coin, tf)
    return jsonify({"run_id": run_id, "metrics": res["metrics"]})


@app.route("/api/research/start", methods=["POST"])
def api_research_start():
    body = request.get_json(silent=True) or {}
    coins = body.get("coins")
    if not coins:
        coins = [r["symbol"] for r in _query_dicts("SELECT symbol FROM coins WHERE is_eligible=1 ORDER BY avg_daily_vol_usdt DESC")]
    tfs = body.get("timeframes") or ["1h", "4h"]
    budget = min(100000, max(50, int(body.get("budget", 10000))))
    job_id = f"OPT_{int(time.time())}"

    def _bg():
        run_progressive_discovery(coins, tfs, total_budget=budget, job_id=job_id, bayesian_refine_per_pair=25)

    threading.Thread(target=_bg, daemon=True).start()
    return jsonify({"status": "STARTED", "job_id": job_id, "budget": budget, "coins": coins, "timeframes": tfs})


@app.route("/api/bot/autonomous/start", methods=["POST"])
def api_bot_autonomous_start():
    body = request.get_json(silent=True) or {}
    target_exps = int(body.get("target_experiments", 10000))
    superbot_app.start_background(interval_sec=30)
    disc = superbot_app.ensure_10k_strategy_discovery_async(target_experiments=target_exps)
    return jsonify({"status": "AUTONOMOUS_ACTIVE", "scanner_running": superbot_app.running, "discovery": disc})


@app.route("/api/research/rsi_0_100")
def api_rsi_0_100():
    coin = request.args.get("coin", "BTCUSDT").upper()
    tf = request.args.get("timeframe", "1h")
    vol = float(request.args.get("vol", "1.5"))
    bin_size = int(request.args.get("bin_size", "2"))
    horizon = int(request.args.get("horizon", "3"))
    return jsonify(analyze_coin_rsi_0_100(coin, timeframe=tf, vol_threshold=vol, bin_size=bin_size, horizon=horizon))


@app.route("/api/jobs/<job_id>/pause", methods=["POST"])
def api_pause_job(job_id):
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE background_jobs SET pause_requested=1 WHERE job_id=%s", (job_id,))
        conn.commit()
    finally:
        conn.close()
    return jsonify({"status": "PAUSE_REQUESTED", "job_id": job_id})


@app.route("/api/accounting/ledger")
def api_accounting_ledger():
    mode = request.args.get("mode", "BACKTEST").upper()
    run_id = request.args.get("run_id", "").strip()
    where = ["mode=%s"]
    params = [mode]
    if run_id:
        where.append("run_id=%s")
        params.append(run_id)
    summary = _query_dicts(
        f"SELECT fiscal_year, COUNT(*) AS trades, ROUND(SUM(gross_pnl_inr),2) AS gross_pnl, "
        f"ROUND(SUM(exchange_fee_inr),2) AS fees, ROUND(SUM(gst_inr),2) AS gst, "
        f"ROUND(SUM(funding_inr),2) AS funding, ROUND(SUM(slippage_inr),2) AS slippage, "
        f"ROUND(SUM(tds_credit_inr),2) AS tds_credit "
        f"FROM fees_and_taxes WHERE {' AND '.join(where)} GROUP BY fiscal_year ORDER BY fiscal_year DESC",
        tuple(params),
    )
    return jsonify({"tax_model": ACCOUNTING_CONFIG.tax_model, "fiscal_years": summary})


@app.route("/api/accounting/export_itr")
def api_export_itr():
    mode = request.args.get("mode", "BACKTEST").upper()
    run_id = request.args.get("run_id", "").strip()
    where = ["mode=%s"]
    params = [mode]
    if run_id:
        where.append("run_id=%s")
        params.append(run_id)
    rows = _query_dicts(f"SELECT * FROM fees_and_taxes WHERE {' AND '.join(where)} ORDER BY event_dt ASC LIMIT 5000", tuple(params))
    output = io.StringIO()
    if rows:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return Response(output.getvalue(), mimetype="text/csv", headers={"Content-Disposition": f"attachment; filename=itr_tax_ledger_{mode}.csv"})


@app.route("/api/evolution/logs")
def api_evolution_logs():
    versions = _query_dicts("SELECT * FROM strategy_versions ORDER BY created_at DESC LIMIT 100")
    events = _query_dicts("SELECT * FROM risk_events ORDER BY event_id DESC LIMIT 100")
    wick = _query_dicts("SELECT * FROM wick_forensics ORDER BY forensic_id DESC LIMIT 100")
    return jsonify({"versions": versions, "risk_events": events, "wick_forensics": wick})


@app.route("/api/learning/status")
def api_learning_status():
    return jsonify(superbot_app.get_learning_status())


@app.route("/api/learning/trigger", methods=["POST"])
def api_learning_trigger():
    res = superbot_app._maybe_schedule_evolution(force=True)
    return jsonify({"trigger": res, "state": superbot_app.get_learning_status()})


@app.route("/api/learning/tried_strategies")
def api_learning_tried_strategies():
    limit = max(10, min(200, int(request.args.get("limit", 80))))
    return jsonify(superbot_app.evolution.get_tried_strategies_report(limit=limit))


@app.route("/api/learning/portfolio_champions")
def api_learning_portfolio_champions():
    champions = _query_dicts(
        "SELECT run_id, strategy_id, run_label, timeframe, total_trades, wins, losses, breakevens, "
        "win_rate_pct, profit_factor, max_drawdown_pct, estimated_tax_inr, final_net_profit_inr, created_at "
        "FROM backtest_runs "
        "WHERE initial_capital_inr=30000.0 AND tax_model='VDA_115BBH' "
        "AND (strategy_id LIKE %s OR strategy_id LIKE %s OR strategy_id LIKE %s) "
        "ORDER BY final_net_profit_inr DESC LIMIT 20",
        ("PORTFOLIO_STRAT12%", "PORTFOLIO_STRAT13%", "PORTFOLIO_AUTO_CHAMPION%"),
    )
    return jsonify({"champions": champions})


@app.route("/api/learning/backtest_portfolio", methods=["POST"])
def api_learning_backtest_portfolio():
    """Trigger immediate portfolio mistake-diagnosis & <=₹25k CoinDCX-Real Champion evolution."""
    res = superbot_app.evolution.run_portfolio_mistake_evolution(n_candidates=3)
    return jsonify(res)


@app.route("/api/db/status")
def api_db_status():
    tables = _query_dicts(
        "SELECT table_name, table_rows, ROUND((data_length + index_length)/1024/1024, 2) AS size_mb "
        "FROM information_schema.tables WHERE table_schema = DATABASE() ORDER BY table_rows DESC"
    )
    jobs = _query_dicts("SELECT * FROM background_jobs ORDER BY updated_at DESC LIMIT 15")
    sys_info = {
        "cpu_pct": psutil.cpu_percent(interval=0.1),
        "ram_pct": psutil.virtual_memory().percent,
        "ram_used_gb": round(psutil.virtual_memory().used / (1024**3), 2),
    }
    return jsonify({"tables": tables, "jobs": jobs, "system": sys_info})


@app.route("/api/db/backup", methods=["POST"])
def api_db_backup():
    try:
        out_path = backup_database()
        return jsonify({"status": "SUCCESS", "backup_file": out_path})
    except Exception as e:
        return jsonify({"status": "ERROR", "message": str(e)}), 500


@app.route("/api/db/ingest_15m", methods=["POST"])
def api_ingest_15m():
    job_id = f"INGEST_15M_{int(time.time())}"
    threading.Thread(target=lambda: ingest_all_csvs(only_timeframes=["15m"], job_id=job_id), daemon=True).start()
    return jsonify({"status": "STARTED", "job_id": job_id})


if __name__ == "__main__":
    init_schema()
    superbot_app.start_background(interval_sec=30)
    disc_status = superbot_app.ensure_10k_strategy_discovery_async(target_experiments=10000)
    print(f"Super Bot Localhost Dashboard running at http://127.0.0.1:8500 (DRY_RUN=True | AUTONOMOUS LOOP ON | 10K Discovery: {disc_status})")
    app.run(host="127.0.0.1", port=8500, debug=False)
