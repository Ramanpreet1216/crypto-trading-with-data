"""Unified Super Bot Localhost Flask Server & REST APIs (Phase 11 & 12)."""
import os
import io
import csv
import hmac
import hashlib
import json
import threading
import time
import psutil
from decimal import Decimal
from datetime import datetime, date, timezone
from flask import Flask, jsonify, request, send_file, Response, redirect, make_response

from superbot.settings import BASE_DIR, WEB_DIR, HISTORICAL_DIR, ACCOUNTING_CONFIG, AccountingConfig, RISK_CONFIG, get_coindcx_safe_leverage, get_live_max_leverage_cap, get_live_tiered_leverage
from superbot.db import get_raw_connection, init_schema, backup_database
from superbot.csv_ingestor import ingest_all_csvs, register_coins_from_csvs
from superbot.optimizer import run_progressive_discovery
from superbot.portfolio_backtest import run_super_30k_115bbh_portfolio
from superbot.backtester import load_candles, simulate_strategy_on_df, persist_backtest_run
from superbot.accounting import compute_period_tax_liability
from superbot.orchestrator import superbot_app
from superbot.rsi_research import analyze_coin_rsi_0_100

app = Flask(__name__, static_folder=WEB_DIR, static_url_path="/static")

_DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", "").strip()
_AUTH_SECRET = os.getenv("DASHBOARD_AUTH_SECRET", "superbot_auth_salt_2026").strip()
_AUTH_COOKIE = "superbot_session_auth"


def _auth_token() -> str:
    return hashlib.sha256(f"{_DASHBOARD_PASSWORD}:{_AUTH_SECRET}".encode("utf-8")).hexdigest()


def _is_authenticated() -> bool:
    if not _DASHBOARD_PASSWORD:
        return True
    tok = request.cookies.get(_AUTH_COOKIE, "")
    expected = _auth_token()
    if tok and hmac.compare_digest(tok, expected):
        return True
    auth = request.authorization
    if auth and auth.password and hmac.compare_digest(str(auth.password), _DASHBOARD_PASSWORD):
        return True
    return False


@app.before_request
def _require_dashboard_auth():
    if not _DASHBOARD_PASSWORD:
        return None
    if request.path == "/login":
        return None
    if _is_authenticated():
        return None
    if request.path.startswith("/api/"):
        return jsonify({"status": "ERROR", "message": "Authentication required"}), 401
    return redirect("/login")


@app.route("/login", methods=["GET", "POST"])
def login_page():
    if not _DASHBOARD_PASSWORD or _is_authenticated():
        return redirect("/")
    err = ""
    if request.method == "POST":
        pwd = str(request.form.get("password", ""))
        if hmac.compare_digest(pwd, _DASHBOARD_PASSWORD):
            resp = make_response(redirect("/"))
            resp.set_cookie(_AUTH_COOKIE, _auth_token(), httponly=True, samesite="Lax", max_age=86400 * 30)
            return resp
        err = "Invalid password. Try again."
    return Response(
        f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SuperBot Login</title><style>
body{{margin:0;background:#0b1120;color:#e2e8f0;font-family:system-ui,sans-serif;display:flex;align-items:center;justify-content:center;min-height:100vh}}
.box{{background:#111827;border:1px solid #1e293b;border-radius:14px;padding:28px;width:320px;box-shadow:0 20px 50px rgba(0,0,0,.5)}}
h2{{margin:0 0 8px;font-size:20px;color:#fff}}p{{margin:0 0 18px;font-size:13px;color:#94a3b8}}
input{{width:100%;box-sizing:border-box;padding:10px 12px;border-radius:8px;border:1px solid #334155;background:#0f172a;color:#fff;font-size:14px;margin-bottom:12px}}
button{{width:100%;padding:10px;border:0;border-radius:8px;background:#10b981;color:#fff;font-weight:700;font-size:14px;cursor:pointer}}
.err{{color:#f87171;font-size:12px;margin-bottom:10px}}</style></head>
<body><form class="box" method="POST"><h2>SuperBot Live</h2><p>Enter dashboard password to continue</p>
{f'<div class="err">{err}</div>' if err else ''}
<input type="password" name="password" placeholder="Password" autofocus required>
<button type="submit">Unlock Dashboard</button></form></body></html>""",
        mimetype="text/html",
    )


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
    "SUM(CASE WHEN exit_reason != 'BREAKEVEN_LOCK' AND net_pnl_inr > 0 THEN 1 ELSE 0 END) AS wins, "
    "SUM(CASE WHEN exit_reason != 'BREAKEVEN_LOCK' AND net_pnl_inr <= 0 THEN 1 ELSE 0 END) AS losses, "
    "SUM(CASE WHEN side = 'LONG' THEN 1 ELSE 0 END) AS longs, "
    "SUM(CASE WHEN side = 'SHORT' THEN 1 ELSE 0 END) AS shorts, "
    "SUM(CASE WHEN exit_reason IN ('TP', 'TP_HIT') THEN 1 ELSE 0 END) AS tp_hits, "
    "SUM(CASE WHEN exit_reason IN ('SL', 'SL_HIT') THEN 1 ELSE 0 END) AS sl_hits, "
    "SUM(CASE WHEN exit_reason = 'BREAKEVEN_LOCK' THEN 1 ELSE 0 END) AS be_hits, "
    "SUM(CASE WHEN LEFT(exit_reason, 11) = 'PROFIT_LOCK' THEN 1 ELSE 0 END) AS lock_hits, "
    "ROUND(100.0 * SUM(CASE WHEN exit_reason != 'BREAKEVEN_LOCK' AND net_pnl_inr > 0 THEN 1 ELSE 0 END) / NULLIF(SUM(CASE WHEN exit_reason != 'BREAKEVEN_LOCK' THEN 1 ELSE 0 END), 0), 1) AS win_rate_pct, "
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
    "ROUND(COALESCE(SUM(net_pnl_inr), 0), 2) AS net_pnl_inr, "
    "ROUND(COALESCE(SUM(margin_inr), 0), 2) AS total_margin_inr, "
    "ROUND(COALESCE(AVG(margin_inr), 0), 2) AS avg_margin_inr, "
    "ROUND(COALESCE(MAX(margin_inr), 0), 2) AS max_margin_inr, "
    "ROUND(COALESCE(AVG(leverage), 0), 2) AS avg_leverage, "
    "ROUND(COALESCE(SUM(position_size_inr), 0), 2) AS total_pos_size_inr"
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
                "key": key, "trades": 0, "wins": 0, "losses": 0, "tp_hits": 0, "sl_hits": 0, "be_hits": 0, "lock_hits": 0,
                "tp_hrs": [], "sl_hrs": [], "gross_pnl_inr": 0.0, "expenses_inr": 0.0,
                "tds_inr": 0.0, "net_pnl_inr": 0.0, "coins": set(),
            })
            b["trades"] += 1
            er = (t_copy.get("exit_reason") or "").upper()
            if "BREAKEVEN" not in er:
                b["wins"] += 1 if t_copy["net_pnl_inr"] > 0 else 0
                b["losses"] += 1 if t_copy["net_pnl_inr"] <= 0 else 0
            if "TP" in er:
                b["tp_hits"] += 1
                b["tp_hrs"].append(t_copy["duration_hours"])
            elif "SL" in er:
                b["sl_hits"] += 1
                b["sl_hrs"].append(t_copy["duration_hours"])
            elif "PROFIT_LOCK" in er:
                b["lock_hits"] += 1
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
            b["win_rate_pct"] = round(b["wins"] / max(1, b["wins"] + b["losses"]) * 100.0, 1) if (b["wins"] + b["losses"]) > 0 else 0.0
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
        if er == "PROFIT_LOCK_40" and "PROFIT_LOCK" not in ter: continue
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
    if superbot_app.execution.mode == "LIVE":
        superbot_app.execution.sync_coindcx_positions()
    if superbot_app.execution.get_open_positions():
        superbot_app.refresh_open_positions_live(check_bars=True)
    wallet = superbot_app.execution.get_wallet_summary()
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
        "live_enabled": superbot_app.execution.mode == "LIVE",
        "coindcx_configured": superbot_app.execution.coindcx.is_configured,
        "live_start_date": RISK_CONFIG.live_start_date,
        "sizing_mode": RISK_CONFIG.sizing_mode,
        "risk_per_trade_pct": RISK_CONFIG.risk_per_trade_pct,
        "const_risk_margin_cap_pct": RISK_CONFIG.const_risk_margin_cap_pct,
        "compound_pct": RISK_CONFIG.compound_pct,
        "reserve_pct": RISK_CONFIG.reserve_pct,
        "be_min_profit_pct": RISK_CONFIG.be_min_profit_pct,
        "use_maker_tp": RISK_CONFIG.use_maker_tp,
        "enable_shield3_filter": RISK_CONFIG.enable_shield3_filter,
        "enforce_htf_ema21_veto": RISK_CONFIG.enforce_htf_ema21_veto,
        "auto_optimize_champion_dna": RISK_CONFIG.auto_optimize_champion_dna,
        "scanner_lookback_bars": RISK_CONFIG.scanner_lookback_bars,
        "live_max_leverage_cap": get_live_max_leverage_cap(),
        "sol_tao_live_leverage": get_live_tiered_leverage("SOLUSDT", 10000.0, get_live_max_leverage_cap()),
        "accounting": {
            "tax_model": ACCOUNTING_CONFIG.tax_model,
            "tds_rate_futures": ACCOUNTING_CONFIG.tds_rate_on_futures,
            "taker_fee": ACCOUNTING_CONFIG.taker_fee_rate,
            "gst_on_fee": ACCOUNTING_CONFIG.gst_on_fee_rate,
        },
        "wallet": wallet,
        "open_positions": open_pos,
        "max_slots": RISK_CONFIG.live_max_open_positions if superbot_app.execution.mode == "LIVE" else RISK_CONFIG.max_open_positions,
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
    trades = _query_dicts("SELECT * FROM paper_trades WHERE is_simulated=1 ORDER BY trade_id DESC LIMIT 200")
    risk_evts = _query_dicts("SELECT * FROM risk_events ORDER BY event_id DESC LIMIT 100")
    exec_logs = _query_dicts("SELECT * FROM execution_logs WHERE mode='PAPER' ORDER BY log_id DESC LIMIT 100")
    return jsonify({"trades": trades, "risk_events": risk_evts, "execution_logs": exec_logs})


@app.route("/api/live/trades")
def api_live_trades():
    trades = _query_dicts(
        "SELECT * FROM paper_trades WHERE is_simulated=0 AND exit_dt >= %s ORDER BY trade_id DESC LIMIT 200",
        (f"{RISK_CONFIG.live_start_date} 00:00:00",),
    )
    exec_logs = _query_dicts("SELECT * FROM execution_logs WHERE mode='LIVE' ORDER BY log_id DESC LIMIT 100")
    return jsonify({
        "mode": superbot_app.execution.mode,
        "coindcx_configured": superbot_app.execution.coindcx.is_configured,
        "live_start_date": RISK_CONFIG.live_start_date,
        "trades": trades,
        "execution_logs": exec_logs,
    })


@app.route("/api/live/sync", methods=["POST"])
def api_live_sync():
    res = superbot_app.execution.sync_coindcx_positions()
    return jsonify({"status": "OK", "mode": superbot_app.execution.mode, **res})


@app.route("/api/live/mode", methods=["POST"])
def api_live_mode():
    body = request.get_json(silent=True) or {}
    target = str(body.get("mode", "PAPER")).upper().strip()
    try:
        new_mode = superbot_app.execution.set_mode(target)
        return jsonify({"status": "OK", "mode": new_mode, "coindcx_configured": superbot_app.execution.coindcx.is_configured})
    except Exception as e:
        return jsonify({"status": "ERROR", "message": str(e)}), 400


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


def _parse_sim_margin(val: str) -> float:
    """Parse optional simulated per-trade INR margin (`0` means use strategy's original margin)."""
    try:
        v = float(str(val or "").strip() or 0.0)
        return v if 100.0 <= v <= 10_000_000.0 else 0.0
    except Exception:
        return 0.0


def _trade_agg_cols(sim_margin: float = 0.0) -> str:
    """Return aggregate SQL columns, optionally rescaled per-trade to `sim_margin` INR."""
    if sim_margin <= 0.0:
        return _TRADE_AGG_COLS
    f = f"({sim_margin:.6f} / NULLIF(margin_inr, 0))"
    return (
        "COUNT(*) AS trades, "
        "SUM(CASE WHEN exit_reason != 'BREAKEVEN_LOCK' AND net_pnl_inr > 0 THEN 1 ELSE 0 END) AS wins, "
        "SUM(CASE WHEN exit_reason != 'BREAKEVEN_LOCK' AND net_pnl_inr <= 0 THEN 1 ELSE 0 END) AS losses, "
        "SUM(CASE WHEN side = 'LONG' THEN 1 ELSE 0 END) AS longs, "
        "SUM(CASE WHEN side = 'SHORT' THEN 1 ELSE 0 END) AS shorts, "
        "SUM(CASE WHEN exit_reason IN ('TP', 'TP_HIT') THEN 1 ELSE 0 END) AS tp_hits, "
        "SUM(CASE WHEN exit_reason IN ('SL', 'SL_HIT') THEN 1 ELSE 0 END) AS sl_hits, "
        "SUM(CASE WHEN exit_reason = 'BREAKEVEN_LOCK' THEN 1 ELSE 0 END) AS be_hits, "
        "SUM(CASE WHEN LEFT(exit_reason, 11) = 'PROFIT_LOCK' THEN 1 ELSE 0 END) AS lock_hits, "
        "ROUND(100.0 * SUM(CASE WHEN exit_reason != 'BREAKEVEN_LOCK' AND net_pnl_inr > 0 THEN 1 ELSE 0 END) / NULLIF(SUM(CASE WHEN exit_reason != 'BREAKEVEN_LOCK' THEN 1 ELSE 0 END), 0), 1) AS win_rate_pct, "
        "GROUP_CONCAT(DISTINCT REPLACE(coin_symbol, 'USDT', '') ORDER BY coin_symbol SEPARATOR ', ') AS unique_coins, "
        "ROUND(AVG((exit_ts - entry_ts) / 3600000.0), 2) AS avg_duration_hours, "
        "ROUND(AVG(CASE WHEN exit_reason IN ('TP', 'TP_HIT') THEN (exit_ts - entry_ts) / 3600000.0 END), 2) AS avg_tp_hours, "
        "ROUND(AVG(CASE WHEN exit_reason IN ('SL', 'SL_HIT') THEN (exit_ts - entry_ts) / 3600000.0 END), 2) AS avg_sl_hours, "
        f"ROUND(COALESCE(SUM(gross_pnl_inr * {f}), 0), 2) AS gross_pnl_inr, "
        f"ROUND(COALESCE(SUM((CASE WHEN gross_pnl_inr > 0 THEN gross_pnl_inr ELSE 0 END) * {f}), 0), 2) AS gross_wins_inr, "
        f"ROUND(COALESCE(SUM((CASE WHEN gross_pnl_inr <= 0 THEN gross_pnl_inr ELSE 0 END) * {f}), 0), 2) AS gross_losses_inr, "
        f"ROUND(COALESCE(SUM((fee_inr + gst_inr + funding_inr + slippage_inr) * {f}), 0), 2) AS expenses_inr, "
        f"ROUND(COALESCE(SUM(tds_withheld_inr * {f}), 0), 2) AS tds_inr, "
        f"ROUND(COALESCE(SUM(tax_estimate_inr * {f}), 0), 2) AS tax_inr, "
        f"ROUND(COALESCE(SUM((CASE WHEN tax_estimate_inr > 0 THEN tax_estimate_inr WHEN net_pnl_inr > 0 THEN ROUND(net_pnl_inr * 0.312, 2) ELSE 0 END) * {f}), 0), 2) AS sum_115bbh_tax_inr, "
        f"ROUND(COALESCE(SUM(net_pnl_inr * {f}), 0), 2) AS net_pnl_inr, "
        f"ROUND(COALESCE(SUM(margin_inr * {f}), 0), 2) AS total_margin_inr, "
        f"ROUND(COALESCE(AVG(margin_inr * {f}), 0), 2) AS avg_margin_inr, "
        f"ROUND(COALESCE(MAX(margin_inr * {f}), 0), 2) AS max_margin_inr, "
        "ROUND(COALESCE(AVG(leverage), 0), 2) AS avg_leverage, "
        f"ROUND(COALESCE(SUM(position_size_inr * {f}), 0), 2) AS total_pos_size_inr"
    )


def _scale_trade_row(row: dict, sim_margin: float) -> dict:
    """Scale an individual trade row linearly to `sim_margin` INR per trade."""
    if sim_margin <= 0.0:
        return row
    orig_m = float(row.get("margin_inr") or 0.0)
    if orig_m <= 0.0:
        return row
    fac = sim_margin / orig_m
    for col in (
        "margin_inr", "position_size_inr", "qty", "gross_pnl_inr",
        "fee_inr", "gst_inr", "funding_inr", "slippage_inr",
        "total_costs_inr", "tds_withheld_inr", "tax_estimate_inr", "net_pnl_inr",
    ):
        if col in row and row[col] is not None:
            row[col] = round(float(row[col]) * fac, 4 if col == "qty" else 2)
    return row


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


def _simulate_compound_16_trades(run_id: str, start_cap: float, tax_mode: str = "115bbh") -> list:
    """Walk trades chronologically and apply exact 16% wallet compounding (20% reserve)."""
    rows = _query_dicts(
        "SELECT *, ROUND((exit_ts - entry_ts) / 3600000.0, 2) AS duration_hours "
        "FROM backtest_trades WHERE run_id=%s ORDER BY exit_ts ASC, entry_ts ASC",
        (run_id,),
    )
    wallet = float(start_cap or 50000.0)
    out = []
    for r in rows:
        t = dict(r)
        dyn_m = max(500.0, round((wallet * 0.16) / 100.0) * 100.0)
        _scale_trade_row(t, dyn_m)
        _attach_post_tax(t, tax_mode=tax_mode)
        wallet += float(t["net_post_tax_inr"])
        t["wallet_after"] = round(wallet, 2)
        out.append(t)
    return out


def _agg_compound_bucket(trades: list, extra: dict = None) -> dict:
    """Aggregate a list of compounded trade dicts into period summary fields."""
    n = len(trades)
    non_be = [t for t in trades if "BREAKEVEN" not in str(t.get("exit_reason") or "").upper()]
    wins = sum(1 for t in non_be if float(t.get("net_pnl_inr") or 0) > 0)
    losses = len(non_be) - wins
    tp_h = [float(t.get("duration_hours") or 0) for t in trades if str(t.get("exit_reason") or "") in ("TP", "TP_HIT")]
    sl_h = [float(t.get("duration_hours") or 0) for t in trades if str(t.get("exit_reason") or "") in ("SL", "SL_HIT")]
    d = {
        "trades": n,
        "wins": wins,
        "losses": losses,
        "longs": sum(1 for t in trades if t.get("side") == "LONG"),
        "shorts": sum(1 for t in trades if t.get("side") == "SHORT"),
        "tp_hits": len(tp_h),
        "sl_hits": len(sl_h),
        "be_hits": sum(1 for t in trades if t.get("exit_reason") == "BREAKEVEN_LOCK"),
        "lock_hits": sum(1 for t in trades if str(t.get("exit_reason") or "").startswith("PROFIT_LOCK")),
        "win_rate_pct": round(100.0 * wins / (wins + losses), 1) if (wins + losses) > 0 else 0.0,
        "unique_coins": ", ".join(sorted({str(t.get("coin_symbol") or "").replace("USDT", "") for t in trades if t.get("coin_symbol")})),
        "avg_duration_hours": round(sum(float(t.get("duration_hours") or 0) for t in trades) / n, 2) if n > 0 else 0.0,
        "avg_tp_hours": round(sum(tp_h) / len(tp_h), 2) if tp_h else None,
        "avg_sl_hours": round(sum(sl_h) / len(sl_h), 2) if sl_h else None,
        "gross_pnl_inr": round(sum(float(t.get("gross_pnl_inr") or 0) for t in trades), 2),
        "expenses_inr": round(sum(float(t.get("fee_inr") or 0) + float(t.get("gst_inr") or 0) + float(t.get("funding_inr") or 0) + float(t.get("slippage_inr") or 0) for t in trades), 2),
        "tds_inr": round(sum(float(t.get("tds_withheld_inr") or 0) for t in trades), 2),
        "net_pnl_inr": round(sum(float(t.get("net_pnl_inr") or 0) for t in trades), 2),
        "total_margin_inr": round(sum(float(t.get("margin_inr") or 0) for t in trades), 2),
        "avg_margin_inr": round(sum(float(t.get("margin_inr") or 0) for t in trades) / n, 2) if n > 0 else 0.0,
        "max_margin_inr": round(max((float(t.get("margin_inr") or 0) for t in trades), default=0.0), 2),
        "avg_leverage": round(sum(float(t.get("leverage") or 0) for t in trades) / n, 2) if n > 0 else 0.0,
        "total_pos_size_inr": round(sum(float(t.get("position_size_inr") or 0) for t in trades), 2),
        "sum_115bbh_tax_inr": round(sum(float(t.get("tax_inr") or 0) for t in trades), 2),
    }
    if extra:
        d.update(extra)
    _attach_post_tax(d, tax_mode="115bbh" if any(float(t.get("tax_inr") or 0) > 0 for t in trades) else "43_5")
    return d


def _compute_peak_concurrent_stats(run_id: str, coin: str = "", year: str = "", month: str = "", sim_margin: float = 0.0) -> dict:
    """Compute peak simultaneous open slots & INR margin across the whole run and per Year / Month / Day."""
    from datetime import datetime, timezone
    where = ["run_id = %s"]
    params: list = [run_id]
    if coin:
        where.append("coin_symbol = %s")
        params.append(coin)
    rows = _query_dicts(
        f"SELECT entry_ts, exit_ts, margin_inr, DATE(exit_dt) AS exit_date FROM backtest_trades WHERE {' AND '.join(where)} ORDER BY entry_ts ASC",
        tuple(params),
    )
    events = []
    for r in rows:
        ets = int(r.get("entry_ts") or 0)
        xts = max(int(r.get("exit_ts") or 0), ets + 1)
        m = sim_margin if sim_margin > 0.0 else float(r.get("margin_inr") or 0.0)
        xd = str(r.get("exit_date") or "")
        events.append((ets, 1, m, xd))
        events.append((xts, -1, -m, xd))
    events.sort(key=lambda x: (x[0], x[1]))

    cur_slots, cur_margin = 0, 0.0
    overall = {"peak_slots": 0, "peak_margin_inr": 0.0}
    filtered = {"peak_slots": 0, "peak_margin_inr": 0.0}
    by_year, by_month, by_date = {}, {}, {}

    def _bump(bucket: dict, k, sl: int, mg: float):
        prev = bucket.get(k)
        if not prev or mg > prev["peak_margin_inr"] or (mg == prev["peak_margin_inr"] and sl > prev["peak_slots"]):
            bucket[k] = {"peak_slots": sl, "peak_margin_inr": round(mg, 2)}

    for ts, delta, dm, xd in events:
        if delta > 0:
            cur_slots += 1
            cur_margin += dm
            dt = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc)
            yr_s, mo_s, dy_s = str(dt.year), dt.strftime("%Y-%m"), dt.strftime("%Y-%m-%d")
            _bump(overall, "all", cur_slots, cur_margin)
            _bump(by_year, dt.year, cur_slots, cur_margin)
            _bump(by_month, mo_s, cur_slots, cur_margin)
            _bump(by_date, dy_s, cur_slots, cur_margin)
            if (not year or yr_s == str(year)) and (not month or mo_s == str(month)):
                _bump(filtered, "all", cur_slots, cur_margin)
        else:
            if xd:
                try:
                    x_yr = int(xd[:4])
                    _bump(by_year, x_yr, max(1, cur_slots), max(abs(dm), cur_margin))
                    _bump(by_month, xd[:7], max(1, cur_slots), max(abs(dm), cur_margin))
                    _bump(by_date, xd, max(1, cur_slots), max(abs(dm), cur_margin))
                except Exception:
                    pass
            cur_slots = max(0, cur_slots - 1)
            cur_margin = max(0.0, cur_margin + dm)

    return {
        "overall": overall.get("all", {"peak_slots": 0, "peak_margin_inr": 0.0}),
        "filtered": filtered.get("all", {"peak_slots": 0, "peak_margin_inr": 0.0}),
        "by_year": by_year,
        "by_month": by_month,
        "by_date": by_date,
    }


def _build_period_totals(rows: list, agg_row: dict, start_cap: float, peak_info: dict, roi_key: str = "annual_roi_pct") -> dict:
    """Build exact Totals row matching the visible sub-rows' sums (including tax & true net pocket)."""
    tot = dict(agg_row or {})
    tot_trades = int(tot.get("trades") or 0)
    tot_wins = int(tot.get("wins") or 0)
    tot["wins"] = tot_wins
    tot["losses"] = int(tot.get("losses") or 0)
    tot["trades"] = tot_trades
    tot_decided = tot_wins + tot["losses"]
    tot["win_rate_pct"] = round(100.0 * tot_wins / tot_decided, 1) if tot_decided > 0 else 0.0
    tot["tax_inr"] = round(sum(float(r.get("tax_inr") or 0.0) for r in rows), 2)
    tot["est_tax_inr"] = tot["tax_inr"]
    tot["net_post_tax_inr"] = round(sum(float(r.get("net_post_tax_inr") or 0.0) for r in rows), 2)
    tot["net_in_pocket_inr"] = tot["net_post_tax_inr"]
    tot[roi_key] = round((tot["net_post_tax_inr"] / start_cap) * 100.0, 2) if start_cap > 0 else 0.0
    tot["peak_slots"] = int((peak_info or {}).get("peak_slots") or 0)
    tot["peak_margin_inr"] = round(float((peak_info or {}).get("peak_margin_inr") or 0.0), 2)
    return tot


@app.route("/api/backtest/drilldown/<run_id>")
def api_backtest_drilldown(run_id):
    """Year -> Coin -> Month -> Paginated Day breakdown computed directly from backtest_trades."""
    run = _query_dicts("SELECT * FROM backtest_runs WHERE run_id=%s", (run_id,))
    run_row = run[0] if run else None
    tax_mode = _resolve_tax_mode(request.args.get("tax_mode", "auto"), run_row)
    sim_margin_raw = request.args.get("sim_margin", "").strip().lower()
    is_compound_16 = (sim_margin_raw == "compound_16")
    sim_margin = 0.0 if is_compound_16 else _parse_sim_margin(sim_margin_raw)
    agg_cols = _trade_agg_cols(sim_margin)
    year = request.args.get("year", "").strip()
    coin = request.args.get("coin", "").strip().upper()
    month = request.args.get("month", "").strip()
    day_page = max(1, int(request.args.get("day_page", "1")))
    day_size = min(200, max(5, int(request.args.get("day_size", "30"))))

    if is_compound_16:
        start_cap = float((run_row or {}).get("initial_capital_inr") or 50000.0)
        all_comp = _simulate_compound_16_trades(run_id, start_cap, tax_mode=tax_mode)
        comp_y = [t for t in all_comp if (not coin or str(t.get("coin_symbol") or "").upper() == coin)]
        by_yr, by_coin, by_mo, by_day = {}, {}, {}, {}
        for t in comp_y:
            xd = str(t.get("exit_dt") or "")
            yr_k = int(xd[:4]) if len(xd) >= 4 else 2026
            by_yr.setdefault(yr_k, []).append(t)
        for t in all_comp:
            xd = str(t.get("exit_dt") or "")
            yr_k = xd[:4]
            if not year or yr_k == str(year):
                by_coin.setdefault(str(t.get("coin_symbol") or ""), []).append(t)
                if not coin or str(t.get("coin_symbol") or "").upper() == coin:
                    mo_k = xd[:7]
                    by_mo.setdefault(mo_k, []).append(t)
                    if not month or mo_k == month:
                        by_day.setdefault(xd[:10], []).append(t)
        eq = start_cap
        equity_curve = [round(eq, 2)]
        yearly = []
        for yr_num in sorted(by_yr.keys()):
            yb = _agg_compound_bucket(by_yr[yr_num], {"year": yr_num, "year_window": f"{yr_num} (Jan–Dec)"})
            _attach_post_tax(yb, tax_mode=tax_mode)
            yb["annual_roi_pct"] = round((yb["net_post_tax_inr"] / start_cap) * 100.0, 2) if start_cap > 0 else 0.0
            yb["peak_slots"] = 5
            yb["peak_margin_inr"] = yb["max_margin_inr"]
            eq += yb["net_post_tax_inr"]
            equity_curve.append(round(eq, 2))
            yearly.append(yb)
        y_agg = _agg_compound_bucket(comp_y) if comp_y else {}
        yearly_totals = _build_period_totals(yearly, y_agg, start_cap, {"peak_slots": 5, "peak_margin_inr": y_agg.get("max_margin_inr", 0.0)}, roi_key="annual_roi_pct")
        if run_row is not None:
            c_non_be = [t for t in comp_y if "BREAKEVEN" not in str(t.get("exit_reason") or "").upper()]
            c_tot = len(c_non_be)
            c_wins = sum(1 for t in c_non_be if float(t.get("net_post_tax_inr") or 0) > 0)
            gp = sum(float(t["net_post_tax_inr"]) for t in comp_y if float(t["net_post_tax_inr"]) > 0)
            gl = sum(abs(float(t["net_post_tax_inr"])) for t in comp_y if float(t["net_post_tax_inr"]) <= 0)
            ce, cp, cdd = start_cap, start_cap, 0.0
            for t in comp_y:
                ce += float(t["net_post_tax_inr"])
                cp = max(cp, ce)
                if cp > 0:
                    cdd = max(cdd, ((cp - ce) / cp) * 100.0)
            run_row["effective_tax_mode"] = tax_mode
            run_row["effective_sim_margin_inr"] = 0.0
            run_row["effective_coin"] = coin
            run_row["effective_start_capital_inr"] = start_cap
            run_row["effective_tax_inr"] = round(sum(y["tax_inr"] for y in yearly), 2)
            run_row["effective_net_pocket_inr"] = round(sum(y["net_post_tax_inr"] for y in yearly), 2)
            run_row["total_trades"] = c_tot
            run_row["win_rate_pct"] = round(100.0 * c_wins / c_tot, 2) if c_tot > 0 else 0.0
            run_row["profit_factor"] = round(gp / gl, 3) if gl > 0 else (99.0 if gp > 0 else 0.0)
            run_row["max_drawdown_pct"] = round(cdd, 2)
        coins = sorted((_agg_compound_bucket(v, {"coin_symbol": k}) for k, v in by_coin.items()), key=lambda x: x["net_pnl_inr"], reverse=True)
        mo_keys = sorted(by_mo.keys()) if year else sorted(by_mo.keys(), reverse=True)
        monthly = []
        for mk in mo_keys:
            mb = _agg_compound_bucket(by_mo[mk], {"month_key": mk})
            _attach_post_tax(mb, tax_mode=tax_mode)
            mb["monthly_roi_pct"] = round((mb["net_post_tax_inr"] / start_cap) * 100.0, 1) if start_cap > 0 else 0.0
            mb["peak_slots"] = 5
            mb["peak_margin_inr"] = mb["max_margin_inr"]
            monthly.append(mb)
        m_flat = [t for mk in mo_keys for t in by_mo[mk]]
        m_agg = _agg_compound_bucket(m_flat) if m_flat else {}
        monthly_totals = _build_period_totals(monthly, m_agg, start_cap, {"peak_slots": 5, "peak_margin_inr": m_agg.get("max_margin_inr", 0.0)}, roi_key="monthly_roi_pct")
        day_keys = sorted(by_day.keys(), reverse=True)
        all_days = [_agg_compound_bucket(by_day[dk], {"trade_date": dk, "peak_slots": 5, "peak_margin_inr": max((float(t.get("margin_inr") or 0) for t in by_day[dk]), default=0.0)}) for dk in day_keys]
        d_flat = [t for dk in day_keys for t in by_day[dk]]
        d_agg = _agg_compound_bucket(d_flat) if d_flat else {}
        daily_totals = _build_period_totals(all_days, d_agg, start_cap, {"peak_slots": 5, "peak_margin_inr": d_agg.get("max_margin_inr", 0.0)}, roi_key="daily_roi_pct")
        daily_totals["days_count"] = len(all_days)
        day_total = len(all_days)
        day_total_pages = max(1, (int(day_total) + day_size - 1) // day_size)
        day_page = min(day_page, day_total_pages)
        daily = all_days[(day_page - 1) * day_size : day_page * day_size]
        return jsonify({
            "run": run_row, "tax_mode": tax_mode, "sim_margin_inr": "compound_16",
            "filters": {"year": year, "coin": coin, "month": month},
            "equity_curve": equity_curve, "yearly": yearly, "yearly_totals": yearly_totals,
            "coins": coins, "monthly": monthly, "monthly_totals": monthly_totals,
            "daily": daily, "daily_totals": daily_totals,
            "day_pagination": {"page": day_page, "page_size": day_size, "total_count": int(day_total), "total_pages": day_total_pages},
        })

    y_where = ["run_id=%s"]
    y_params: list = [run_id]
    if coin:
        y_where.append("coin_symbol=%s")
        y_params.append(coin)
    y_where_sql = " AND ".join(y_where)

    yearly = _query_dicts(
        f"SELECT YEAR(exit_dt) AS year, {agg_cols} FROM backtest_trades "
        f"WHERE {y_where_sql} GROUP BY YEAR(exit_dt) ORDER BY year ASC",
        tuple(y_params),
    )
    orig_start_cap = float((run_row or {}).get("initial_capital_inr") or 30000.0)
    orig_avg_row = _query_dicts("SELECT AVG(margin_inr) AS avg_m FROM backtest_trades WHERE run_id=%s", (run_id,))
    orig_avg_m = float((orig_avg_row[0].get("avg_m") if orig_avg_row else 0.0) or 0.0)
    start_cap = round(orig_start_cap * (sim_margin / orig_avg_m), 2) if (sim_margin > 0.0 and orig_avg_m > 0.0) else orig_start_cap

    ym_roi = {
        int(r["year"]): float(r.get("annual_roi_pct") or 0)
        for r in _query_dicts("SELECT year, annual_roi_pct FROM yearly_metrics WHERE run_id=%s", (run_id,))
    }
    eq = start_cap
    equity_curve = [round(eq, 2)]
    conc_all = _compute_peak_concurrent_stats(run_id, coin=coin, year=year, month=month, sim_margin=sim_margin)
    for y in yearly:
        yr_num = int(y["year"])
        y["year_window"] = f"{yr_num} (Jan–Dec)"
        _attach_post_tax(y, tax_mode=tax_mode)
        y["annual_roi_pct"] = round((y["net_post_tax_inr"] / start_cap) * 100.0, 2) if (tax_mode == "115bbh" or sim_margin > 0.0 or coin) else ym_roi.get(yr_num, round((y["net_pnl_inr"] / start_cap) * 100.0, 2))
        pk = conc_all["by_year"].get(yr_num, {"peak_slots": 1, "peak_margin_inr": float(y.get("max_margin_inr") or 0)})
        y["peak_slots"] = pk["peak_slots"]
        y["peak_margin_inr"] = pk["peak_margin_inr"]
        eq += y["net_post_tax_inr"]
        equity_curve.append(round(eq, 2))

    yearly_agg = _query_dicts(f"SELECT {agg_cols} FROM backtest_trades WHERE {y_where_sql}", tuple(y_params))[0] if yearly else {}
    yearly_totals = _build_period_totals(yearly, yearly_agg, start_cap, conc_all["overall"], roi_key="annual_roi_pct")

    if run_row is not None:
        run_row["effective_tax_mode"] = tax_mode
        run_row["effective_sim_margin_inr"] = sim_margin
        run_row["effective_coin"] = coin
        run_row["effective_start_capital_inr"] = start_cap
        run_row["effective_tax_inr"] = round(sum(y["tax_inr"] for y in yearly), 2)
        run_row["effective_net_pocket_inr"] = round(sum(y["net_post_tax_inr"] for y in yearly), 2)
        if coin:
            coin_trades = _query_dicts(
                f"SELECT net_pnl_inr, tax_estimate_inr, exit_reason FROM backtest_trades WHERE {y_where_sql} ORDER BY exit_ts ASC",
                tuple(y_params),
            )
            f_mult = (sim_margin / orig_avg_m) if (sim_margin > 0.0 and orig_avg_m > 0.0) else 1.0
            c_tot = len(coin_trades)
            c_wins = sum(1 for t in coin_trades if str(t.get("exit_reason") or "") in ("TP_HIT", "PROFIT_LOCK_40", "BREAKEVEN_LOCK") or float(t.get("net_pnl_inr") or 0) > 0)
            gp, gl = 0.0, 0.0
            c_eq, c_peak, c_dd = start_cap, start_cap, 0.0
            for t in coin_trades:
                n_pre = float(t.get("net_pnl_inr") or 0.0) * f_mult
                tx = (float(t.get("tax_estimate_inr") or 0.0) * f_mult) if tax_mode == "115bbh" else 0.0
                if tax_mode == "115bbh" and tx <= 0 and n_pre > 0:
                    tx = round(n_pre * 0.312, 2)
                n_post = n_pre - tx
                if n_post > 0:
                    gp += n_post
                else:
                    gl += abs(n_post)
                c_eq += n_post
                if c_eq > c_peak:
                    c_peak = c_eq
                dd_p = ((c_peak - c_eq) / c_peak) * 100.0 if c_peak > 0 else 0.0
                if dd_p > c_dd:
                    c_dd = dd_p
            run_row["total_trades"] = c_tot
            run_row["win_rate_pct"] = round(100.0 * c_wins / c_tot, 2) if c_tot > 0 else 0.0
            run_row["profit_factor"] = round(gp / gl, 3) if gl > 0 else (99.0 if gp > 0 else 0.0)
            run_row["max_drawdown_pct"] = round(c_dd, 2)

    # Coin breakdown inside selected Year (or full run)
    c_where, c_params = ["run_id = %s"], [run_id]
    if year:
        c_where.append("YEAR(exit_dt) = %s")
        c_params.append(int(year))
    coins = _query_dicts(
        f"SELECT coin_symbol, {agg_cols} FROM backtest_trades "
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
        f"SELECT DATE_FORMAT(exit_dt, '%%Y-%%m') AS month_key, {agg_cols} FROM backtest_trades "
        f"WHERE {' AND '.join(m_where)} GROUP BY DATE_FORMAT(exit_dt, '%%Y-%%m') ORDER BY month_key {m_order}",
        tuple(m_params),
    )
    for m in monthly:
        _attach_post_tax(m, tax_mode=tax_mode)
        m["monthly_roi_pct"] = round((m["net_post_tax_inr"] / start_cap) * 100.0, 1)
        pk_m = conc_all["by_month"].get(str(m["month_key"]), {"peak_slots": 1, "peak_margin_inr": float(m.get("max_margin_inr") or 0)})
        m["peak_slots"] = pk_m["peak_slots"]
        m["peak_margin_inr"] = pk_m["peak_margin_inr"]
    m_agg = _query_dicts(f"SELECT {agg_cols} FROM backtest_trades WHERE {' AND '.join(m_where)}", tuple(m_params))[0] if monthly else {}
    monthly_totals = _build_period_totals(monthly, m_agg, start_cap, conc_all["filtered"], roi_key="monthly_roi_pct")

    # Paginated Day breakdown inside selected Year + Coin + Month
    d_where, d_params = list(m_where), list(m_params)
    if month:
        d_where.append("DATE_FORMAT(exit_dt, '%%Y-%%m') = %s")
        d_params.append(month)
    all_days_for_tot = _query_dicts(
        f"SELECT DATE(exit_dt) AS trade_date, {agg_cols} FROM backtest_trades "
        f"WHERE {' AND '.join(d_where)} GROUP BY DATE(exit_dt)",
        tuple(d_params),
    )
    for d in all_days_for_tot:
        _attach_post_tax(d, tax_mode=tax_mode)
    d_agg = _query_dicts(f"SELECT {agg_cols} FROM backtest_trades WHERE {' AND '.join(d_where)}", tuple(d_params))[0] if all_days_for_tot else {}
    daily_totals = _build_period_totals(all_days_for_tot, d_agg, start_cap, conc_all["filtered"], roi_key="daily_roi_pct")
    daily_totals["days_count"] = len(all_days_for_tot)

    day_total = len(all_days_for_tot)
    day_total_pages = max(1, (int(day_total) + day_size - 1) // day_size)
    day_page = min(day_page, day_total_pages)
    day_offset = (day_page - 1) * day_size
    daily = _query_dicts(
        f"SELECT DATE(exit_dt) AS trade_date, {agg_cols} FROM backtest_trades "
        f"WHERE {' AND '.join(d_where)} GROUP BY DATE(exit_dt) ORDER BY trade_date DESC LIMIT %s OFFSET %s",
        tuple(d_params + [day_size, day_offset]),
    )
    for d in daily:
        _attach_post_tax(d, tax_mode=tax_mode)
        pk_d = conc_all["by_date"].get(str(d["trade_date"]), {"peak_slots": 1, "peak_margin_inr": float(d.get("max_margin_inr") or 0)})
        d["peak_slots"] = pk_d["peak_slots"]
        d["peak_margin_inr"] = pk_d["peak_margin_inr"]

    return jsonify({
        "run": run_row,
        "tax_mode": tax_mode,
        "sim_margin_inr": sim_margin,
        "filters": {"year": year, "coin": coin, "month": month},
        "equity_curve": equity_curve,
        "yearly": yearly,
        "yearly_totals": yearly_totals,
        "coins": coins,
        "monthly": monthly,
        "monthly_totals": monthly_totals,
        "daily": daily,
        "daily_totals": daily_totals,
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
    elif "BREAKEVEN" in reason or "BEL" in reason or "PROFIT_LOCK" in reason:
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
    run_row = _query_dicts("SELECT tax_model, initial_capital_inr FROM backtest_runs WHERE run_id=%s", (run_id,))[0] if run_id else None
    tax_mode = _resolve_tax_mode(request.args.get("tax_mode", "auto"), run_row)
    sim_margin_raw = request.args.get("sim_margin", "").strip().lower()
    if sim_margin_raw == "compound_16" and run_id:
        start_cap = float((run_row or {}).get("initial_capital_inr") or 50000.0)
        comp_all = _simulate_compound_16_trades(run_id, start_cap, tax_mode=tax_mode)
        f_coin = request.args.get("coin", "").strip().upper()
        f_year = request.args.get("year", "").strip()
        f_month = request.args.get("month", "").strip()
        f_date = request.args.get("date", "").strip()
        f_side = request.args.get("side", "").strip().upper()
        f_out = request.args.get("outcome", "").strip().upper()
        filtered = []
        for t in comp_all:
            xd = str(t.get("exit_dt") or "")
            if f_coin and str(t.get("coin_symbol") or "").upper() != f_coin:
                continue
            if f_year and xd[:4] != f_year:
                continue
            if f_month and xd[:7] != f_month:
                continue
            if f_date and xd[:10] != f_date:
                continue
            if f_side and str(t.get("side") or "").upper() != f_side:
                continue
            if f_out and str(t.get("exit_reason") or "").upper() != f_out:
                continue
            filtered.append(t)
        filtered.sort(key=lambda x: int(x.get("entry_ts") or 0), reverse=True)
        page = max(1, int(request.args.get("page", "1")))
        default_ps = request.args.get("limit", "25")
        page_size = min(200, max(1, int(request.args.get("page_size", default_ps))))
        total_count = len(filtered)
        total_pages = max(1, (total_count + page_size - 1) // page_size)
        page = min(page, total_pages)
        rows = [_attach_post_exit_status(r) for r in filtered[(page - 1) * page_size : page * page_size]]
        agg = _agg_compound_bucket(filtered) if filtered else {}
        return jsonify({
            "trades": rows, "summary": agg, "tax_mode": tax_mode,
            "sim_margin_inr": "compound_16", "page": page, "page_size": page_size,
            "total_count": total_count, "total_pages": total_pages,
        })
    sim_margin = _parse_sim_margin(sim_margin_raw)
    agg_cols = _trade_agg_cols(sim_margin)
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
    rows = [_attach_post_exit_status(_attach_post_tax(_scale_trade_row(r, sim_margin), tax_mode=tax_mode)) for r in _query_dicts(sql, tuple(params + [page_size, offset]))]
    agg = _query_dicts(f"SELECT {agg_cols} FROM backtest_trades WHERE {where_sql}", tuple(params))[0] if total_count > 0 else {}
    if agg:
        if tax_mode == "115bbh":
            agg["tax_inr"] = float(agg.get("sum_115bbh_tax_inr") or 0.0)
        else:
            net_p = float(agg.get("net_pnl_inr") or 0.0)
            agg["tax_inr"] = round(net_p * 0.312, 2) if net_p > 0 else 0.0
        agg["est_tax_inr"] = agg["tax_inr"]
        agg["net_in_pocket_inr"] = round(float(agg.get("net_pnl_inr") or 0.0) - agg["tax_inr"], 2)
    return jsonify({
        "trades": rows,
        "summary": agg,
        "tax_mode": tax_mode,
        "sim_margin_inr": sim_margin,
        "page": page,
        "page_size": page_size,
        "total_count": total_count,
        "total_pages": total_pages,
    })


@app.route("/api/backtest/export/<run_id>")
def api_backtest_export_csv(run_id):
    """Download complete chronological trade-by-trade CSV for a backtest run."""
    run_rows = _query_dicts("SELECT tax_model, initial_capital_inr FROM backtest_runs WHERE run_id=%s", (run_id,))
    tax_mode = _resolve_tax_mode(request.args.get("tax_mode", "auto"), run_rows[0] if run_rows else None)
    sim_margin = _parse_sim_margin(request.args.get("sim_margin", ""))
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
        orig_avg_m = sum(float(r.get("margin_inr") or 0.0) for r in rows) / max(1, len(rows))
        orig_cap = float((run_rows[0].get("initial_capital_inr") if run_rows else 30000.0) or 30000.0)
        eff_cap = round(orig_cap * (sim_margin / orig_avg_m), 2) if (sim_margin > 0.0 and orig_avg_m > 0.0) else orig_cap
        cum_pre, cum_pkt = 0.0, 0.0
        for idx, r in enumerate(rows, 1):
            _scale_trade_row(r, sim_margin)
            r["trade_no"] = idx
            r["pre_tax_net_inr"] = round(float(r["net_pnl_inr"] or 0.0), 2)
            _attach_post_tax(r, tax_mode=tax_mode)
            cum_pre += r["pre_tax_net_inr"]
            cum_pkt += r["net_in_pocket_inr"]
            r["cum_pre_tax_net_inr"] = round(cum_pre, 2)
            r["cum_net_in_pocket_inr"] = round(cum_pkt, 2)
            r["wallet_after_tax_inr"] = round(eff_cap + cum_pkt, 2)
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


@app.route("/api/simulator/examples")
def api_simulator_examples():
    """Return latest PROFIT_LOCK_40, BREAKEVEN_LOCK, TP_HIT, and SL_HIT example trades for visual replay."""
    run_id = request.args.get("run_id", "RUN_5210B9415243").strip()
    examples = []
    for reason in ("PROFIT_LOCK_40", "BREAKEVEN_LOCK", "TP_HIT", "SL_HIT"):
        rows = _query_dicts(
            "SELECT trade_id, coin_symbol, side, timeframe, entry_dt, exit_dt, entry_price, exit_price, "
            "stop_loss, take_profit, margin_inr, leverage, exit_reason, net_pnl_inr, tax_estimate_inr, strategy_id "
            "FROM backtest_trades WHERE run_id=%s AND exit_reason=%s ORDER BY entry_ts DESC LIMIT 2",
            (run_id, reason),
        )
        examples.extend(rows)
    return jsonify({"run_id": run_id, "examples": examples})


@app.route("/api/simulator/replay_trade")
def api_simulator_replay_trade():
    """Return chronological DB candles & exact strategy BE parameters for a historical trade."""
    trade_id = int(request.args.get("trade_id", 25264))
    rows = _query_dicts("SELECT * FROM backtest_trades WHERE trade_id=%s LIMIT 1", (trade_id,))
    if not rows:
        return jsonify({"error": "Trade not found"}), 404
    t = rows[0]
    p_rows = _query_dicts("SELECT params_json FROM strategy_parameters WHERE strategy_id=%s LIMIT 1", (t["strategy_id"],))
    params = json.loads(p_rows[0]["params_json"]) if (p_rows and p_rows[0].get("params_json")) else {}
    tf = t.get("timeframe") or "4h"
    step_ms = 3_600_000 if tf == "1h" else (900_000 if tf == "15m" else 14_400_000)
    from_ts = int(t["entry_ts"]) - step_ms * 3
    to_ts = int(t["exit_ts"]) + step_ms * 4
    bars = _query_dicts(
        "SELECT hc.timestamp_ms AS ts, hc.open, hc.high, hc.low, hc.close, hc.volume "
        "FROM historical_candles hc JOIN coins c ON hc.coin_id = c.coin_id "
        "WHERE c.symbol=%s AND hc.timeframe=%s AND hc.timestamp_ms BETWEEN %s AND %s ORDER BY hc.timestamp_ms ASC",
        (t["coin_symbol"], tf, from_ts, to_ts),
    )
    return jsonify({
        "trade": t,
        "be_trigger_r": float(params.get("be_trigger_r", 1.0)),
        "trail_atr_mult": float(params.get("trail_atr_mult", 0.0)),
        "bars": bars,
    })


@app.route("/api/simulator/live_1m")
def api_simulator_live_1m():
    """Fetch recent live 1-minute Binance candles for real-time 1-minute micro-replay or live watch."""
    coin = request.args.get("coin", "ADAUSDT").strip().upper()
    limit = max(15, min(120, int(request.args.get("limit", 60))))
    since_ms = int(time.time() * 1000) - limit * 60_000
    bars = superbot_app.scanner.fetch_bars_since(coin, since_ms=since_ms, interval="1m")
    return jsonify({"coin": coin, "interval": "1m", "bars": bars[-limit:]})


@app.route("/api/footprint/live")
def api_footprint_live():
    """Live 15-coin Binance inner-candle Buy/Sell Delta & Absorption scanner (completely isolated)."""
    from superbot.footprint_lab import scan_live_footprint
    return jsonify(scan_live_footprint())


@app.route("/api/footprint/backtest_1y")
def api_footprint_backtest_1y():
    """Real 1-year (365d) 1-trade-daily Footprint Delta backtest with exact 31.2% per-win tax."""
    from superbot.footprint_lab import run_1y_footprint_backtest
    margin = max(500.0, min(500_000.0, float(request.args.get("margin", "25000") or 25000)))
    lev = max(1.0, min(20.0, float(request.args.get("leverage", "5") or 5)))
    refresh = request.args.get("refresh", "0") == "1"
    return jsonify(run_1y_footprint_backtest(margin_inr=margin, leverage=lev, force_refresh=refresh))


@app.route("/api/footprint/trade_chart")
def api_footprint_trade_chart():
    """Return 1h candles around a Footprint Lab trade for visual Entry/SL/BE/TP SVG replay."""
    from superbot.footprint_lab import get_trade_chart_bars
    coin = request.args.get("coin", "BTCUSDT").strip().upper()
    entry_ts = int(request.args.get("entry_ts", "0"))
    exit_ts = int(request.args.get("exit_ts", "0"))
    return jsonify({"coin": coin, "bars": get_trade_chart_bars(coin, entry_ts, exit_ts)})


@app.route("/api/readiness")
def api_readiness():
    """Real-time 0-100% Trade Readiness Meter across all bot gates (caps at 99% until actual OPEN trigger)."""
    offline = request.args.get("offline", "0") == "1"
    refresh = request.args.get("refresh", "0") == "1"
    want_coin = request.args.get("coin", "").strip().upper()
    signals = superbot_app.scanner.scan_market(prefer_offline=offline) if (refresh or not superbot_app.scanner.last_scan_results) else superbot_app.scanner.last_scan_results
    open_pos = superbot_app.execution.get_open_positions()
    open_coins = {p["coin_symbol"] for p in open_pos}
    slots_free = len(open_pos) < RISK_CONFIG.max_open_positions
    btc_reg = superbot_app.scanner.last_btc_regime or {}
    btc_reg_lbl = str(btc_reg.get("regime", "NEUTRAL")).upper()

    items = []
    for s in (signals or []):
        sym = s["coin_symbol"]
        sig_raw = s.get("signal")
        has_bot_sig = sig_raw in ("LONG", "SHORT")
        bias = s.get("bias_side") or (sig_raw if has_bot_sig else "SHORT")
        is_long = (bias == "LONG")
        p = s.get("params") or {}
        adx = float(s.get("adx") or 0.0)
        rsi = float(s.get("rsi") or 50.0)
        vol_r = float(s.get("vol_ratio") or 1.0)
        px = float(s.get("price") or 0.0)
        sl = float(s.get("initial_stop_loss") or px)
        tp = float(s.get("take_profit") or px)
        rd = abs(px - sl)
        tp_dist = abs(tp - px)
        be_trig = (px + rd) if is_long else (px - rd)
        be_lock = (px + rd * 0.10) if is_long else (px - rd * 0.10)
        l40_trig = (px + tp_dist * 0.70) if is_long else (px - tp_dist * 0.70)
        l40_px = (px + tp_dist * 0.40) if is_long else (px - tp_dist * 0.40)

        # 7 Real Bot Gates -> exact 1..99% (100% ONLY when signal fires & slot free)
        g1_slot = 10 if (slots_free and sym not in open_coins) else 0
        mtf_aligned = int(s.get("mtf_up", 0) if is_long else s.get("mtf_down", 0))
        g2_ema = 20 if mtf_aligned >= 4 else (14 if mtf_aligned == 3 else (8 if mtf_aligned == 2 else 3))

        adx_lo = float(p.get("adx_min", 20.0))
        adx_hi = float(p.get("adx_max", 32.5))
        if adx_lo <= adx <= adx_hi:
            g3_adx = 15
        else:
            dist_a = (adx_lo - adx) if adx < adx_lo else (adx - adx_hi)
            g3_adx = max(1, int(round(15.0 - dist_a * 1.1)))

        min_v = max(1.0, float(p.get("min_vol_ratio", 1.2)))
        vol_deadzone = (1.2 < vol_r <= 1.5)
        if vol_r >= min_v and not vol_deadzone:
            g4_vol = 15
        elif vol_deadzone:
            g4_vol = 11
        else:
            g4_vol = max(1, min(13, int(round((vol_r / max(0.5, min_v)) * 12.0))))

        r_lo = float(p.get("rsi_long_min", 42) if is_long else p.get("rsi_short_min", 31))
        r_hi = float(p.get("rsi_long_max", 64) if is_long else p.get("rsi_short_max", 58))
        if r_lo <= rsi <= r_hi:
            g5_rsi = 15
        else:
            dist_r = (r_lo - rsi) if rsi < r_lo else (rsi - r_hi)
            g5_rsi = max(1, int(round(15.0 - dist_r * 0.8)))

        if (is_long and btc_reg_lbl == "BULLISH") or ((not is_long) and btc_reg_lbl == "BEARISH"):
            g6_btc4 = 15
        elif btc_reg_lbl == "NEUTRAL":
            g6_btc4 = 10
        else:
            g6_btc4 = 3

        btc_rsi = float(btc_reg.get("rsi") or 50.0)
        g7_btc1 = 10 if ((is_long and btc_rsi >= 48.0) or ((not is_long) and btc_rsi <= 52.0)) else 3

        is_wick_veto = bool(s.get("wick_trap", False) or s.get("market_condition") == "LIQUIDITY_TRAP")
        raw_pct = g1_slot + g2_ema + g3_adx + g4_vol + g5_rsi + g6_btc4 + g7_btc1
        is_open_sig = has_bot_sig and (not is_wick_veto) and (sym not in open_coins) and slots_free
        if is_open_sig:
            g1_slot, g2_ema, g3_adx, g4_vol, g5_rsi, g6_btc4, g7_btc1 = 10, 20, 15, 15, 15, 15, 10
        pct = 100 if is_open_sig else min(99, max(1, raw_pct))

        missing = []
        if sym in open_coins:
            missing.append("Already OPEN in Bot")
        elif not slots_free:
            missing.append(f"All {RISK_CONFIG.max_open_positions} slots occupied")
        if is_wick_veto and has_bot_sig:
            uw_v = float(s.get("upper_wick_pct") or 0.0)
            lw_v = float(s.get("lower_wick_pct") or 0.0)
            missing.append(f"VETO_WICK_TRAP (lw {lw_v:.1f}% / uw {uw_v:.1f}% — bot will NOT open!)")
        if not has_bot_sig:
            if g2_ema < 20:
                missing.append(f"MTF {mtf_aligned}/5 (need >=4/5)")
            if g3_adx < 15:
                missing.append(f"ADX {adx:.1f} (need {adx_lo:.1f}–{adx_hi:.1f})")
            if g4_vol < 15:
                missing.append(f"Vol {vol_r:.2f}x (need >={min_v:.1f}x)")
            if g5_rsi < 15:
                missing.append(f"RSI {rsi:.1f} (need {r_lo:.0f}–{r_hi:.0f})")
            if g6_btc4 < 15:
                missing.append(f"BTC Regime {btc_reg_lbl}")
            if g7_btc1 < 10:
                missing.append(f"BTC RSI {btc_rsi:.1f} ({'need >=48' if is_long else 'need <=52'})")
            if not missing:
                missing.append("Waiting for candle close / breakout trigger (99% = Still Blocked)")

        if is_wick_veto and has_bot_sig:
            status = "BLOCKED: WICK TRAP (99%)"
        else:
            status = "OPEN_NOW (100%)" if pct == 100 else ("ALMOST_READY (85–99%)" if pct >= 85 else ("WARMING_UP (70–84%)" if pct >= 70 else "WAITING"))
        items.append({
            "symbol": sym,
            "side": bias,
            "readiness_pct": pct,
            "status": status,
            "is_open_now": is_open_sig,
            "already_open": sym in open_coins,
            "live_price": px,
            "entry": px,
            "initial_sl": round(sl, 6),
            "be_trigger": round(be_trig, 6),
            "be_lock": round(be_lock, 6),
            "lock40_trigger": round(l40_trig, 6),
            "lock40_price": round(l40_px, 6),
            "take_profit": round(tp, 6),
            "adx": round(adx, 2),
            "rsi": round(rsi, 2),
            "vol_ratio": round(vol_r, 2),
            "mtf": f"{mtf_aligned}/5",
            "gates": {
                "slot": g1_slot, "ema": g2_ema, "adx": g3_adx,
                "vol": g4_vol, "rsi": g5_rsi, "btc4h": g6_btc4, "btc1h": g7_btc1,
            },
            "missing": missing,
        })

    items.sort(key=lambda x: (-x["readiness_pct"], x["symbol"]))
    chart_coin = want_coin or (items[0]["symbol"] if items else "SOLUSDT")
    df_bars = (load_candles(chart_coin, "4h", prefer_db=True).tail(32) if offline else superbot_app.scanner.fetch_live_candles(chart_coin, "4h", 35).tail(32))
    bars = []
    for _, r in df_bars.iterrows():
        bars.append({
            "ts": int(r["timestamp"]),
            "open": float(r["open"]), "high": float(r["high"]),
            "low": float(r["low"]), "close": float(r["close"]),
        })
    return jsonify({
        "scanned_at": superbot_app.scanner.last_scan_at,
        "btc_regime": btc_reg,
        "open_slots": len(open_pos),
        "max_slots": RISK_CONFIG.max_open_positions,
        "coins": items,
        "chart_coin": chart_coin,
        "bars": bars,
    })


@app.route("/api/readiness/prices")
def api_readiness_prices():
    """Fast live mark-price poll for Tab 11 (updates Now: $... without page reload)."""
    syms = [s["coin_symbol"] for s in (superbot_app.scanner.last_scan_results or []) if s.get("coin_symbol")]
    if not syms:
        syms = ["AAVEUSDT", "ADAUSDT", "DOGEUSDT", "ETHUSDT", "FETUSDT", "LTCUSDT", "SOLUSDT", "TAOUSDT"]
    return jsonify({"prices": superbot_app.scanner.fetch_live_ticker_prices(syms)})


if __name__ == "__main__":
    import os
    init_schema()
    superbot_app.start_background(interval_sec=30)
    disc_status = superbot_app.ensure_10k_strategy_discovery_async(target_experiments=10000)
    bind_host = os.getenv("HOST", "127.0.0.1")
    bind_port = int(os.getenv("PORT", "8500"))
    print(
        f"Super Bot Dashboard running at http://{bind_host}:{bind_port} "
        f"(MODE={superbot_app.execution.mode} | DRY_RUN={RISK_CONFIG.dry_run} | "
        f"SIZING={RISK_CONFIG.sizing_mode} {RISK_CONFIG.risk_per_trade_pct:.2%}/"
        f"{RISK_CONFIG.const_risk_margin_cap_pct:.0%}c/{RISK_CONFIG.reserve_pct:.0%}r "
        f"BE+{RISK_CONFIG.be_min_profit_pct:.2%} MAKER_TP={RISK_CONFIG.use_maker_tp} | "
        f"AUTONOMOUS LOOP ON | 10K Discovery: {disc_status})"
    )
    app.run(host=bind_host, port=bind_port, debug=False)
