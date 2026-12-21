"""End-to-end verification test suite for Super Bot inside data/historical/super_bot."""
import json
from superbot.db import init_schema, get_raw_connection
from superbot.accounting import compute_trade_costs, compute_period_tax_liability
from superbot.settings import AccountingConfig
from superbot.backtester import load_candles, simulate_strategy_on_df
from superbot.orchestrator import superbot_app
from app import app


def main():
    print("1. Verifying MariaDB Schema...")
    schema_info = init_schema()
    assert len(schema_info["tables"]) >= 21, f"Expected >=21 tables, got {len(schema_info['tables'])}"
    print(f"   OK: {len(schema_info['tables'])} tables in {schema_info['database']}")

    print("2. Verifying Indian Tax & Fee Accounting Engine...")
    c_win = compute_trade_costs("LONG", 100.0, 105.0, 10000.0, 3.0, 16.0)
    assert c_win["notional_inr"] == 30000.0
    assert c_win["fee_inr"] == 30.0
    assert c_win["gst_inr"] == 5.4
    assert c_win["funding_inr"] == 6.0
    assert c_win["tds_withheld_inr"] == 0.0
    print(f"   OK: Fee={c_win['fee_inr']}, GST={c_win['gst_inr']}, Funding={c_win['funding_inr']}, CashNet={c_win['cash_pnl_before_tax_inr']}")

    print("3. Verifying Backtester + LTF 15m Ambiguity Check on BTCUSDT 4h...")
    df_4h = load_candles("BTCUSDT", "4h", prefer_db=True)
    df_15m = load_candles("BTCUSDT", "15m", prefer_db=True)
    assert len(df_4h) > 1000 and len(df_15m) > 10000
    res = simulate_strategy_on_df(
        df_4h, "BTCUSDT", "4h",
        {"family": "EMA_RSI_PULLBACK", "rsi_long_min": 42, "rsi_long_max": 62, "atr_sl_mult": 2.0, "rr_ratio": 2.0},
        ltf_df=df_15m,
    )
    print(f"   OK: BTCUSDT 4h trades={res['metrics']['total_trades']}, WR={res['metrics']['win_rate_pct']}%, Net=₹{res['metrics']['final_net_profit_inr']}")

    print("4. Verifying 4-Engine Unified Cycle (Offline Paper Mode)...")
    cycle = superbot_app.run_single_cycle(prefer_offline=True)
    assert cycle["mode"] == "PAPER"
    print(f"   OK: Mode={cycle['mode']}, Scanned={cycle['scanned_pairs']}, Approved={len(cycle['approved'])}, Vetoed={len(cycle['vetoed'])}")

    print("5. Verifying Flask Dashboard & API Endpoints...")
    client = app.test_client()
    for ep in ["/", "/api/overview", "/api/coins", "/api/scanner?offline=1", "/api/strategies/leaderboard", "/api/backtest/runs", "/api/accounting/ledger", "/api/db/status", "/api/learning/status", "/api/learning/tried_strategies", "/api/learning/portfolio_champions", "/api/footprint/backtest_1y?margin=25000", "/api/readiness?offline=1"]:
        resp = client.get(ep)
        assert resp.status_code == 200, f"Endpoint {ep} returned {resp.status_code}"
    rd_resp = client.get("/api/readiness?offline=1").get_json()
    assert len(rd_resp.get("coins", [])) >= 1
    for c in rd_resp["coins"]:
        pct = int(c["readiness_pct"])
        assert 1 <= pct <= 100, f"Invalid readiness_pct {pct} for {c.get('symbol')}"
        assert not (pct == 100 and not c["is_open_now"]), f"100% readiness without open signal for {c.get('symbol')}"
    assert len(rd_resp.get("bars", [])) >= 10
    pc_resp = client.get("/api/learning/portfolio_champions").get_json()
    assert len(pc_resp.get("champions", [])) >= 1
    tried_resp = client.get("/api/learning/tried_strategies?limit=25").get_json()
    assert "summary" in tried_resp and len(tried_resp.get("strategies", [])) >= 1
    lr_st = client.get("/api/learning/status").get_json()
    hc = lr_st["learn_state"]["hard_constraints"]
    assert float(hc["max_margin_inr"]) == 25000.0 and float(hc["max_leverage"]) <= 12.0 and hc["coindcx_per_coin_clamped"] is True
    ov = client.get("/api/overview").get_json()
    assert ov["dry_run"] is True and ov["live_enabled"] is False

    print("6. Verifying Drilldown & Paginated Trade Audit APIs...")
    runs_resp = client.get("/api/backtest/runs").get_json()["runs"]
    target_run = next((r["run_id"] for r in runs_resp if r["run_id"] == "RUN_5B1C8EF621B6"), runs_resp[0]["run_id"])
    dd = client.get(f"/api/backtest/drilldown/{target_run}?day_page=1&day_size=10").get_json()
    assert len(dd["yearly"]) >= 1 and len(dd["coins"]) >= 1 and len(dd["monthly"]) >= 1 and len(dd["daily"]) >= 1
    assert "yearly_totals" in dd and "monthly_totals" in dd and "daily_totals" in dd
    assert float(dd["yearly_totals"]["total_margin_inr"]) > 0 and float(dd["yearly_totals"]["peak_margin_inr"]) > 0
    assert float(dd["yearly"][0]["total_margin_inr"]) > 0 and int(dd["yearly"][0]["peak_slots"]) >= 1
    assert len(dd.get("equity_curve", [])) == len(dd["yearly"]) + 1
    dd_btc = client.get("/api/backtest/drilldown/RUN_CAC6C541DD74?coin=BTCUSDT&tax_mode=115bbh").get_json()
    assert int(dd_btc["run"]["total_trades"]) == 45 and int(dd_btc["yearly_totals"]["trades"]) == 45
    dd_c16 = client.get("/api/backtest/drilldown/RUN_CAC6C541DD74?sim_margin=compound_16&tax_mode=115bbh").get_json()
    assert float(dd_c16["run"]["effective_net_pocket_inr"]) > 1_000_000.0
    assert dd["yearly"][-1]["avg_tp_hours"] is not None and dd["yearly"][-1]["avg_sl_hours"] is not None
    assert dd["yearly"][-1]["tp_hits"] > 0 and dd["yearly"][-1]["sl_hits"] > 0
    assert dd["day_pagination"]["page"] == 1 and dd["day_pagination"]["total_pages"] >= 1

    tr = client.get(f"/api/backtest/trades?run_id={target_run}&page=1&page_size=25").get_json()
    assert tr["page"] == 1 and tr["page_size"] == 25 and tr["total_count"] >= 1 and len(tr["trades"]) <= 25
    assert "summary" in tr and float(tr["summary"]["total_margin_inr"]) > 0
    dd_2k = client.get(f"/api/backtest/drilldown/RUN_5210B9415243?sim_margin=2000").get_json()
    dd_100k = client.get(f"/api/backtest/drilldown/RUN_5210B9415243?sim_margin=100000").get_json()
    assert abs(float(dd_2k["yearly_totals"]["avg_margin_inr"]) - 2000.0) < 1.0
    assert abs(float(dd_100k["yearly_totals"]["avg_margin_inr"]) - 100000.0) < 1.0
    assert abs(float(dd_100k["yearly_totals"]["net_post_tax_inr"]) - float(dd_2k["yearly_totals"]["net_post_tax_inr"]) * 50.0) < 50.0
    assert "duration_hours" in tr["trades"][0] and "net_in_pocket_inr" in tr["trades"][0] and "est_tax_inr" in tr["trades"][0]
    assert "net_post_tax_inr" in dd["yearly"][0] and "net_post_tax_inr" in dd["daily"][0]
    s2_id = next((r["run_id"] for r in runs_resp if "FIXED_7500" in (r.get("strategy_id") or "") and "SHIELD3" not in (r.get("strategy_id") or "")), None)
    s3_id = next((r["run_id"] for r in runs_resp if "SHIELD3_FIXED_7500" in (r.get("strategy_id") or "")), None)
    s4_id = next((r["run_id"] for r in runs_resp if "STRICT7500_10X_SWITCH_10L" in (r.get("strategy_id") or "")), None)
    s5_id = next((r["run_id"] for r in runs_resp if "INDIVIDUAL_115BBH" in (r.get("strategy_id") or "")), None)
    s6_id = next((r["run_id"] for r in runs_resp if "LOSS_CUT_SHIELD4" in (r.get("strategy_id") or "")), None)
    s6b_id = next((r["run_id"] for r in runs_resp if "LOSS_CUT_STRICT7500_10X" in (r.get("strategy_id") or "")), None)
    s7_id = next((r["run_id"] for r in runs_resp if "SUPER_30K_115BBH_V1" in (r.get("strategy_id") or "")), None)
    s8_id = next((r["run_id"] for r in runs_resp if "MAX_POCKET_30K_V1" in (r.get("strategy_id") or "")), None)
    s9_id = next((r["run_id"] for r in runs_resp if "PROFIT_SCALE_30K_V1" in (r.get("strategy_id") or "")), None)
    s10_id = next((r["run_id"] for r in runs_resp if "STRAT10_TIGHTSL_4SLOTS_V1" in (r.get("strategy_id") or "")), None)
    s10v2_id = next((r["run_id"] for r in runs_resp if "STRAT10_MAXPROFIT_4SLOTS_V2" in (r.get("strategy_id") or "")), None)
    s11_id = next((r["run_id"] for r in runs_resp if "STRAT11_COINDCX_MAXPROFIT_V1" in (r.get("strategy_id") or "")), None)
    s11b_id = next((r["run_id"] for r in runs_resp if "STRAT11B_NOTIONALEQ_V1" in (r.get("strategy_id") or "")), None)
    s12_id = next((r["run_id"] for r in runs_resp if "STRAT12_STRICT25K_COINDCX_V1" in (r.get("strategy_id") or "")), None)
    s13_id = next((r["run_id"] for r in runs_resp if "STRAT13_ADX32_COINDCX_V1" in (r.get("strategy_id") or "")), None)
    for rid in (s2_id, s3_id, s4_id, s6b_id, s7_id):
        if rid:
            r_tr = client.get(f"/api/backtest/trades?run_id={rid}&page=1&page_size=25").get_json()
            assert all(float(t["margin_inr"]) <= 7500.0 for t in r_tr["trades"])
    if s8_id:
        s8_row = next(r for r in runs_resp if r["run_id"] == s8_id)
        s8_tr = client.get(f"/api/backtest/trades?run_id={s8_id}&page=1&page_size=25").get_json()
        assert all(float(t["margin_inr"]) == 10000.0 and float(t["leverage"]) == 12.0 for t in s8_tr["trades"])
        assert s8_row["tax_model"] == "VDA_115BBH" and float(s8_row["win_rate_pct"]) >= 65.0 and float(s8_row["profit_factor"]) >= 2.3
        assert float(s8_row["initial_capital_inr"]) == 30_000.0 and float(s8_row["final_net_profit_inr"]) >= 160_000.0
    if s9_id:
        s9_row = next(r for r in runs_resp if r["run_id"] == s9_id)
        s9_tr = client.get(f"/api/backtest/trades?run_id={s9_id}&page=1&page_size=25").get_json()
        assert all(10000.0 <= float(t["margin_inr"]) <= 25000.0 and float(t["leverage"]) == 12.0 for t in s9_tr["trades"])
        assert s9_row["tax_model"] == "VDA_115BBH" and float(s9_row["win_rate_pct"]) >= 61.0 and float(s9_row["profit_factor"]) >= 1.95
        assert float(s9_row["initial_capital_inr"]) == 30_000.0 and float(s9_row["final_net_profit_inr"]) >= 390_000.0
    if s10_id:
        s10_row = next(r for r in runs_resp if r["run_id"] == s10_id)
        s10_tr = client.get(f"/api/backtest/trades?run_id={s10_id}&page=1&page_size=25").get_json()
        assert all(10000.0 <= float(t["margin_inr"]) <= 25000.0 and float(t["leverage"]) == 12.0 for t in s10_tr["trades"])
        assert s10_row["tax_model"] == "VDA_115BBH" and float(s10_row["win_rate_pct"]) >= 61.0 and float(s10_row["profit_factor"]) >= 2.30
        assert float(s10_row["initial_capital_inr"]) == 30_000.0 and float(s10_row["final_net_profit_inr"]) >= 380_000.0
    if s10v2_id:
        s10v2_row = next(r for r in runs_resp if r["run_id"] == s10v2_id)
        s10v2_tr = client.get(f"/api/backtest/trades?run_id={s10v2_id}&page=1&page_size=25").get_json()
        assert all(10000.0 <= float(t["margin_inr"]) <= 25000.0 and float(t["leverage"]) == 12.0 for t in s10v2_tr["trades"])
        assert s10v2_row["tax_model"] == "VDA_115BBH" and float(s10v2_row["win_rate_pct"]) >= 62.0 and float(s10v2_row["profit_factor"]) >= 2.30
        assert float(s10v2_row["initial_capital_inr"]) == 30_000.0 and float(s10v2_row["final_net_profit_inr"]) >= 520_000.0
    if s11_id:
        s11_row = next(r for r in runs_resp if r["run_id"] == s11_id)
        s11_tr = client.get(f"/api/backtest/trades?run_id={s11_id}&page=1&page_size=25").get_json()
        assert all(10000.0 <= float(t["margin_inr"]) <= 45000.0 and 5.0 <= float(t["leverage"]) <= 12.0 for t in s11_tr["trades"])
        assert s11_row["tax_model"] == "VDA_115BBH" and float(s11_row["win_rate_pct"]) >= 63.0 and float(s11_row["profit_factor"]) >= 2.40
        assert float(s11_row["initial_capital_inr"]) == 30_000.0 and float(s11_row["final_net_profit_inr"]) >= 600_000.0
    if s11b_id:
        s11b_row = next(r for r in runs_resp if r["run_id"] == s11b_id)
        s11b_tr = client.get(f"/api/backtest/trades?run_id={s11b_id}&page=1&page_size=25").get_json()
        assert all(10000.0 <= float(t["margin_inr"]) <= 100000.0 and 5.0 <= float(t["leverage"]) <= 12.0 for t in s11b_tr["trades"])
        assert s11b_row["tax_model"] == "VDA_115BBH" and float(s11b_row["win_rate_pct"]) >= 63.0 and float(s11b_row["profit_factor"]) >= 2.25
        assert float(s11b_row["initial_capital_inr"]) == 30_000.0 and float(s11b_row["final_net_profit_inr"]) >= 750_000.0
    if s12_id:
        s12_row = next(r for r in runs_resp if r["run_id"] == s12_id)
        s12_tr = client.get(f"/api/backtest/trades?run_id={s12_id}&page=1&page_size=25").get_json()
        assert all(10000.0 <= float(t["margin_inr"]) <= 25000.0 and 5.0 <= float(t["leverage"]) <= 12.0 for t in s12_tr["trades"])
        assert s12_row["tax_model"] == "VDA_115BBH" and float(s12_row["win_rate_pct"]) >= 63.0 and float(s12_row["profit_factor"]) >= 2.50
        assert float(s12_row["initial_capital_inr"]) == 30_000.0 and float(s12_row["final_net_profit_inr"]) >= 425_000.0
    if s13_id:
        s13_row = next(r for r in runs_resp if r["run_id"] == s13_id)
        s13_tr = client.get(f"/api/backtest/trades?run_id={s13_id}&page=1&page_size=25").get_json()
        assert all(10000.0 <= float(t["margin_inr"]) <= 25000.0 and 5.0 <= float(t["leverage"]) <= 12.0 for t in s13_tr["trades"])
        assert s13_row["tax_model"] == "VDA_115BBH" and float(s13_row["win_rate_pct"]) >= 65.0 and float(s13_row["profit_factor"]) >= 2.85
        assert float(s13_row["initial_capital_inr"]) == 30_000.0 and float(s13_row["final_net_profit_inr"]) >= 460_000.0
    if s7_id:
        s7_row = next(r for r in runs_resp if r["run_id"] == s7_id)
        s7_tr = client.get(f"/api/backtest/trades?run_id={s7_id}&page=1&page_size=25").get_json()
        assert all(float(t["margin_inr"]) == 7500.0 and float(t["leverage"]) == 10.0 for t in s7_tr["trades"])
        assert s7_row["tax_model"] == "VDA_115BBH" and float(s7_row["win_rate_pct"]) >= 58.0
        assert float(s7_row["initial_capital_inr"]) == 30_000.0 and float(s7_row["final_net_profit_inr"]) > 100_000.0
    if s6_id:
        s6_row = next(r for r in runs_resp if r["run_id"] == s6_id)
        assert float(s6_row["final_net_profit_inr"]) >= 1_400_000.0 and float(s6_row["profit_factor"]) >= 1.50
    if s5_id:
        s5_row = next(r for r in runs_resp if r["run_id"] == s5_id)
        s5_tr = client.get(f"/api/backtest/trades?run_id={s5_id}&page=1&page_size=25").get_json()
        assert all(float(t["margin_inr"]) <= 5000.0 and float(t["leverage"]) == 4.0 for t in s5_tr["trades"])
        assert s5_row["tax_model"] == "VDA_115BBH" and float(s5_row["win_rate_pct"]) >= 55.0
        assert float(s5_row["final_net_profit_inr"]) > 30_000.0, f"Expected >30k 115BBH pocket for {s5_id}"
    if s4_id:
        s4_row = next(r for r in runs_resp if r["run_id"] == s4_id)
        assert float(s4_row["final_net_profit_inr"]) >= 700_000.0, f"Expected >=7L audited pocket for {s4_id}, got {s4_row['final_net_profit_inr']}"

    # Verify /bot4.html 1-to-10,000+ explorer and dedicated /strategy/<id> URLs
    assert client.get("/bot4.html").status_code == 200
    b4_st = client.get("/api/bot4/status").get_json()
    b4_list = client.get("/api/bot4/strategies?page=1&limit=10").get_json()
    assert b4_st["total_strategies_evaluated"] >= 10000 and len(b4_list["strategies"]) == 10
    sample_sid = b4_list["strategies"][0]["strategy_id"]
    assert client.get(f"/strategy/{sample_sid}").status_code == 200
    assert client.get(f"/api/bot4/strategy_detail/{sample_sid}").status_code == 200
    print(f"   OK: Run={target_run} | Strat4_Strict7500={s4_id} | Bot4Total={b4_st['total_strategies_evaluated']} | TotalPages={tr['total_pages']}")
    print(f"   OK: All HTTP endpoints returned 200 | Experiments={ov['experiments_count']}, Validated={ov['validated_strategies']}")

    print("ALL SUPERBOT VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
