"""Comprehensive End-to-End Lifecycle & Pre-Live Verification Suite for Super Bot.

Tests every live/paper execution state transition, intra-bar replay boundary, concurrency
race guard, strategy parameter parity, supervisor vetoes, DRY_RUN safety interlock, and API
endpoints — while cleaning up every synthetic test record from MariaDB in `finally`.
"""
import json
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

from superbot.db import get_raw_connection, init_schema
from superbot.engine_execution import ExecutionManager
from superbot.engine_scanner import IntelligentScanner
from superbot.engine_supervisor import IndependentSupervisor
from superbot.orchestrator import superbot_app
from superbot.settings import RISK_CONFIG, get_coindcx_safe_leverage
from app import app


CREATED_POS_IDS = []
TEST_TAG = f"TEST_SUITE_{uuid.uuid4().hex[:6].upper()}"


def _make_proposal(
    coin="SOLUSDT",
    side="LONG",
    price=100.0,
    sl=96.0,
    tp=108.0,
    be_trigger_r=1.0,
    timeframe="4h",
):
    return {
        "coin_symbol": coin,
        "trading_pair": f"B-{coin.replace('USDT', '')}_USDT",
        "strategy_id": TEST_TAG,
        "strategy_version": 1,
        "timeframe": timeframe,
        "signal": side,
        "price": float(price),
        "stop_loss": float(sl),
        "initial_stop_loss": float(sl),
        "take_profit": float(tp),
        "be_trigger_r": float(be_trigger_r),
        "oos_pf": 2.5,
        "oos_wr": 65.0,
        "oos_expectancy": 250.0,
        "htf_trend": "BULLISH" if side == "LONG" else "BEARISH",
        "btc_regime": "BULLISH" if side == "LONG" else "BEARISH",
        "btc_correlation": 0.75,
        "wick_trap": False,
        "market_condition": "BULLISH" if side == "LONG" else "BEARISH",
    }


def _make_sizing(margin=10000.0, lev=5.0, price=100.0):
    return {
        "margin_inr": float(margin),
        "leverage": float(lev),
        "qty": round((margin * lev) / price, 6),
    }


def _set_opened_at(pos_id: str, opened_dt: datetime, updated_dt: datetime = None):
    upd = updated_dt or opened_dt
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE active_positions SET opened_at=%s, updated_at=%s WHERE position_id=%s",
                (opened_dt.strftime("%Y-%m-%d %H:%M:%S"), upd.strftime("%Y-%m-%d %H:%M:%S"), pos_id),
            )
        conn.commit()
    finally:
        conn.close()


def _ms(dt_obj: datetime) -> int:
    return int(dt_obj.replace(tzinfo=timezone.utc).timestamp() * 1000)


def _cleanup_test_rows():
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM active_positions WHERE strategy_id=%s", (TEST_TAG,))
            cur.execute("DELETE FROM paper_trades WHERE strategy_id=%s", (TEST_TAG,))
            cur.execute("DELETE FROM risk_events WHERE message LIKE %s OR details_json LIKE %s", (f"%{TEST_TAG}%", f"%{TEST_TAG}%"))
            if CREATED_POS_IDS:
                placeholders = ",".join(["%s"] * len(CREATED_POS_IDS))
                cur.execute(f"DELETE FROM fees_and_taxes WHERE ref_trade_id IN ({placeholders})", tuple(CREATED_POS_IDS))
                cur.execute(f"DELETE FROM execution_logs WHERE order_id IN ({placeholders})", tuple(CREATED_POS_IDS))
            cur.execute("DELETE FROM execution_logs WHERE details_json LIKE %s", (f"%{TEST_TAG}%",))
        conn.commit()
    finally:
        conn.close()


def _open_clean(exe: ExecutionManager, prop: dict, sizing: dict, opened_dt: datetime) -> str:
    # Ensure no lingering position for same coin from previous test step
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM active_positions WHERE coin_symbol=%s AND strategy_id=%s", (prop["coin_symbol"], TEST_TAG))
        conn.commit()
    finally:
        conn.close()
    pid = exe.open_position(prop, sizing)
    assert pid is not None, f"Failed to open {prop['coin_symbol']}"
    CREATED_POS_IDS.append(pid)
    _set_opened_at(pid, opened_dt)
    return pid


def test_1_schema_and_dry_run_guard():
    print("[1/10] Testing schema & DRY_RUN=True LIVE-mode safety interlock...")
    info = init_schema()
    assert len(info["tables"]) >= 21
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SHOW COLUMNS FROM active_positions")
            cols = {r[0] for r in cur.fetchall()}
            for req in ("initial_stop_loss", "be_trigger_r", "be_locked_at", "stage3_locked", "stage3_locked_at"):
                assert req in cols, f"Missing column {req} on active_positions"
    finally:
        conn.close()

    exe_live_blocked = ExecutionManager()
    exe_live_blocked.mode = "LIVE"
    raised = False
    try:
        exe_live_blocked.open_position(_make_proposal(), _make_sizing())
    except RuntimeError:
        raised = True
    assert raised, "LIVE execution MUST raise RuntimeError while DRY_RUN=True / no explicit approval!"
    print("   OK: Schema complete & LIVE safety lock verified.")


def test_2_initial_sl_hit_long_and_short(exe: ExecutionManager):
    print("[2/10] Testing proper Initial SL_HIT (LONG & SHORT, no false BE)...")
    t0 = datetime(2026, 12, 10, 10, 0, 0)
    # LONG: entry 100, init_sl 96 (-4R=4), tp 108
    pid_l = _open_clean(exe, _make_proposal("TEST2USDT", "LONG", 100.0, 96.0, 108.0, 1.0), _make_sizing(), t0)
    # Move to +0.75R (103.0 < 104.0): BE must stay OFF
    bars1 = [{"ts": _ms(t0 + timedelta(minutes=1)), "open": 100.0, "high": 103.0, "low": 99.5, "close": 102.5}]
    closed = exe.update_and_manage_positions({"TEST2USDT": 102.5}, {"TEST2USDT": bars1}, now_dt=t0 + timedelta(minutes=2))
    assert closed == []
    pos = next(p for p in exe.get_open_positions() if p["position_id"] == pid_l)
    assert not pos["breakeven_locked"] and float(pos["stop_loss"]) == 96.0 and float(pos["initial_stop_loss"]) == 96.0

    # Spike down through SL (low=95.7 <= 96.0)
    bars2 = [{"ts": _ms(t0 + timedelta(minutes=2)), "open": 102.5, "high": 102.6, "low": 95.7, "close": 96.2}]
    closed = exe.update_and_manage_positions({"TEST2USDT": 96.2}, {"TEST2USDT": bars2}, now_dt=t0 + timedelta(minutes=3))
    assert len(closed) == 1 and closed[0]["exit_reason"] == "SL_HIT" and abs(closed[0]["exit_price"] - 96.0) < 1e-6
    assert closed[0]["net_pnl_inr"] < 0

    # SHORT: entry 100, init_sl 104, tp 92
    pid_s = _open_clean(exe, _make_proposal("TEST2USDT", "SHORT", 100.0, 104.0, 92.0, 1.0), _make_sizing(), t0)
    bars_s1 = [{"ts": _ms(t0 + timedelta(minutes=1)), "open": 100.0, "high": 100.5, "low": 97.2, "close": 97.5}]  # +0.70R
    assert exe.update_and_manage_positions({"TEST2USDT": 97.5}, {"TEST2USDT": bars_s1}, now_dt=t0 + timedelta(minutes=2)) == []
    pos_s = next(p for p in exe.get_open_positions() if p["position_id"] == pid_s)
    assert not pos_s["breakeven_locked"] and float(pos_s["stop_loss"]) == 104.0

    bars_s2 = [{"ts": _ms(t0 + timedelta(minutes=2)), "open": 97.5, "high": 104.3, "low": 97.4, "close": 103.9}]
    closed_s = exe.update_and_manage_positions({"TEST2USDT": 103.9}, {"TEST2USDT": bars_s2}, now_dt=t0 + timedelta(minutes=3))
    assert len(closed_s) == 1 and closed_s[0]["exit_reason"] == "SL_HIT" and abs(closed_s[0]["exit_price"] - 104.0) < 1e-6
    print("   OK: Initial SL_HIT verified for both LONG & SHORT.")


def test_3_opening_candle_and_lock_boundary_bug(exe: ExecutionManager):
    print("[3/10] Testing opening-candle pre-entry wick guard & post-lock boundary (1m anti-replay)...")
    # Opening-candle mid-minute (16:00:23) pre-entry wick guard using isolated TEST3USDT
    t_open = datetime(2026, 12, 10, 16, 0, 23)
    pid = _open_clean(exe, _make_proposal("TEST3USDT", "SHORT", 59.12, 61.78, 53.35, 1.0), _make_sizing(25000.0, 5.0, 59.12), t_open)

    # The 16:00:00 bar had a huge pre-entry wick low=55.50 BEFORE 16:00:23!
    # The 16:01:00 bar post-entry stays harmless [59.05 .. 59.25].
    bars = [
        {"ts": _ms(datetime(2026, 12, 10, 16, 0, 0)), "open": 59.0, "high": 59.3, "low": 55.50, "close": 59.12},
        {"ts": _ms(datetime(2026, 12, 10, 16, 1, 0)), "open": 59.12, "high": 59.25, "low": 59.05, "close": 59.15},
    ]
    closed = exe.update_and_manage_positions({"TEST3USDT": 59.15}, {"TEST3USDT": bars}, now_dt=datetime(2026, 12, 10, 16, 1, 30))
    assert closed == []
    pos = next(p for p in exe.get_open_positions() if p["position_id"] == pid)
    assert not pos["breakeven_locked"], "BUG: pre-entry 16:00:00 candle falsely triggered BE lock!"
    assert float(pos["stop_loss"]) == 61.78

    # Now 16:02:00 bar drops to 56.40 (+1.02R -> BE locks @ 58.854), AND its high was 59.10 (above 58.854!)
    # Causal check MUST lock BE at end of 16:02:00 bar (= 16:03:00), NOT stop out on 16:02:00's own 59.10!
    bars_trigger = bars + [
        {"ts": _ms(datetime(2026, 12, 10, 16, 2, 0)), "open": 59.10, "high": 59.10, "low": 56.40, "close": 56.60},
    ]
    closed2 = exe.update_and_manage_positions({"TEST3USDT": 56.60}, {"TEST3USDT": bars_trigger}, now_dt=datetime(2026, 12, 10, 16, 2, 45))
    assert closed2 == []
    pos = next(p for p in exe.get_open_positions() if p["position_id"] == pid)
    assert pos["breakeven_locked"] and abs(float(pos["stop_loss"]) - 58.854) < 1e-4

    # Now re-run update with SAME bars_trigger (simulating restart / next cycle BEFORE 16:03:00 bar exists):
    # MUST NOT replay 16:02:00 high=59.10 against newly locked BE SL 58.854!
    closed3 = exe.update_and_manage_positions({"TEST3USDT": 56.70}, {"TEST3USDT": bars_trigger}, now_dt=datetime(2026, 12, 10, 16, 2, 55))
    assert closed3 == [], "BUG: Re-replayed lock bar's high against tightened BE stop!"

    # Clean up via manual close so TEST3USDT slot is free
    exe.close_position_manual(pid)
    print("   OK: Pre-entry candle & lock boundary replay strictly guarded.")


def test_4_be_lock_and_breakeven_exit(exe: ExecutionManager):
    print("[4/10] Testing +1.0R BE_LOCK -> BREAKEVEN_LOCK exit & immutable initial_stop_loss (LONG & SHORT)...")
    t0 = datetime(2026, 12, 10, 12, 0, 0)
    # LONG: entry 100, sl 95 (R=5), tp 115 (15pt), BE +0.10R = 100.50, S3 @ 70% = 110.5
    pid = _open_clean(exe, _make_proposal("TEST4USDT", "LONG", 100.0, 95.0, 115.0, 1.0), _make_sizing(), t0)
    # Touch +1.10R = 105.50 (< 110.5 Stage-3)
    b1 = [{"ts": _ms(t0 + timedelta(minutes=1)), "open": 100.0, "high": 105.50, "low": 99.8, "close": 104.0}]
    assert exe.update_and_manage_positions({"TEST4USDT": 104.0}, {"TEST4USDT": b1}, now_dt=t0 + timedelta(minutes=2)) == []
    pos = next(p for p in exe.get_open_positions() if p["position_id"] == pid)
    assert pos["breakeven_locked"] and not pos["stage3_locked"]
    assert abs(float(pos["stop_loss"]) - 100.50) < 1e-6
    assert abs(float(pos["initial_stop_loss"]) - 95.0) < 1e-6

    # Verify next cycle before any exit doesn't shrink R-dist or reset SL when cur_px=103
    assert exe.update_and_manage_positions({"TEST4USDT": 103.0}, None, now_dt=t0 + timedelta(minutes=2, seconds=30)) == []
    pos = next(p for p in exe.get_open_positions() if p["position_id"] == pid)
    assert abs(float(pos["stop_loss"]) - 100.50) < 1e-6 and abs(float(pos["initial_stop_loss"]) - 95.0) < 1e-6

    # Reversal hits 100.30 <= 100.50 on post-lock bar (12:03:00 >= 12:02:00) -> BREAKEVEN_LOCK
    b2 = [{"ts": _ms(t0 + timedelta(minutes=3)), "open": 103.0, "high": 103.2, "low": 100.2, "close": 100.6}]
    closed = exe.update_and_manage_positions({"TEST4USDT": 100.6}, {"TEST4USDT": b2}, now_dt=t0 + timedelta(minutes=4))
    assert len(closed) == 1 and closed[0]["exit_reason"] == "BREAKEVEN_LOCK" and abs(closed[0]["exit_price"] - 100.50) < 1e-6

    # Verify paper_trades saved INITIAL stop_loss (95.0), NOT 100.50!
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT stop_loss, exit_price, exit_reason FROM paper_trades WHERE strategy_id=%s ORDER BY trade_id DESC LIMIT 1", (TEST_TAG,))
            r = cur.fetchone()
            assert r and abs(float(r[0]) - 95.0) < 1e-6 and abs(float(r[1]) - 100.50) < 1e-6 and r[2] == "BREAKEVEN_LOCK"
    finally:
        conn.close()

    # SHORT BREAKEVEN_LOCK: entry 200, sl 210 (R=10), tp 170 (30pt), BE @ 190 -> 199.0
    pid_s = _open_clean(exe, _make_proposal("TEST4USDT", "SHORT", 200.0, 210.0, 170.0, 1.0), _make_sizing(price=200.0), t0)
    bs1 = [{"ts": _ms(t0 + timedelta(minutes=1)), "open": 200.0, "high": 201.0, "low": 188.0, "close": 191.0}]
    assert exe.update_and_manage_positions({"TEST4USDT": 191.0}, {"TEST4USDT": bs1}, now_dt=t0 + timedelta(minutes=2)) == []
    pos_s = next(p for p in exe.get_open_positions() if p["position_id"] == pid_s)
    assert pos_s["breakeven_locked"] and abs(float(pos_s["stop_loss"]) - 199.0) < 1e-6

    bs2 = [{"ts": _ms(t0 + timedelta(minutes=3)), "open": 191.0, "high": 199.4, "low": 190.5, "close": 198.5}]
    closed_s = exe.update_and_manage_positions({"TEST4USDT": 198.5}, {"TEST4USDT": bs2}, now_dt=t0 + timedelta(minutes=4))
    assert len(closed_s) == 1 and closed_s[0]["exit_reason"] == "BREAKEVEN_LOCK" and abs(closed_s[0]["exit_price"] - 199.0) < 1e-6
    print("   OK: BE_LOCK -> BREAKEVEN_LOCK & initial_stop_loss persistence verified.")


def test_5_be_trigger_r_variants(exe: ExecutionManager):
    print("[5/10] Testing be_trigger_r=0.0 and be_trigger_r=1.5 fidelity...")
    t0 = datetime(2026, 12, 10, 13, 0, 0)
    # be_trigger_r = 0.0 -> NEVER triggers +0.10R BE lock even at +1.5R
    pid0 = _open_clean(exe, _make_proposal("TEST5USDT", "LONG", 100.0, 96.0, 120.0, be_trigger_r=0.0), _make_sizing(), t0)
    assert exe.update_and_manage_positions({"TEST5USDT": 106.0}, None, now_dt=t0 + timedelta(minutes=1)) == []  # +1.5R, 30% TP
    pos0 = next(p for p in exe.get_open_positions() if p["position_id"] == pid0)
    assert not pos0["breakeven_locked"] and float(pos0["stop_loss"]) == 96.0
    # Pulling back to 100.1 does NOT exit BE!
    assert exe.update_and_manage_positions({"TEST5USDT": 100.1}, None, now_dt=t0 + timedelta(minutes=2)) == []
    exe.close_position_manual(pid0)

    # be_trigger_r = 1.5 -> stays unlocked at +1.2R (104.8), locks at +1.6R (106.4)
    pid15 = _open_clean(exe, _make_proposal("TEST5USDT", "LONG", 100.0, 96.0, 120.0, be_trigger_r=1.5), _make_sizing(), t0)
    assert exe.update_and_manage_positions({"TEST5USDT": 104.8}, None, now_dt=t0 + timedelta(minutes=1)) == []
    pos15 = next(p for p in exe.get_open_positions() if p["position_id"] == pid15)
    assert not pos15["breakeven_locked"]
    assert exe.update_and_manage_positions({"TEST5USDT": 106.4}, None, now_dt=t0 + timedelta(minutes=2)) == []
    pos15 = next(p for p in exe.get_open_positions() if p["position_id"] == pid15)
    assert pos15["breakeven_locked"] and abs(float(pos15["stop_loss"]) - 100.40) < 1e-6
    exe.close_position_manual(pid15)
    print("   OK: Custom be_trigger_r (0.0 & 1.5) verified.")


def test_6_stage3_profit_lock_40_long_and_short(exe: ExecutionManager):
    print("[6/10] Testing Stage-3 (70% -> 40% TP) STAGE3_LOCK -> PROFIT_LOCK_40 & audit logs...")
    t0 = datetime(2026, 12, 10, 14, 0, 0)
    # LONG: entry 100, sl 96 (R=4), tp 110 (tp_dist=10) -> BE @ 104 -> 100.40, S3 @ 107 -> 104.00
    pid = _open_clean(exe, _make_proposal("TEST6USDT", "LONG", 100.0, 96.0, 110.0, 1.0), _make_sizing(), t0)
    # Step 1: BE lock @ 104.5
    assert exe.update_and_manage_positions({"TEST6USDT": 104.5}, None, now_dt=t0 + timedelta(minutes=1)) == []
    pos = next(p for p in exe.get_open_positions() if p["position_id"] == pid)
    assert pos["breakeven_locked"] and not pos["stage3_locked"] and abs(float(pos["stop_loss"]) - 100.40) < 1e-6

    # Step 2: Stage-3 trigger @ 107.2 (72% TP) -> locks 40% TP = 104.00
    assert exe.update_and_manage_positions({"TEST6USDT": 107.2}, None, now_dt=t0 + timedelta(minutes=2)) == []
    pos = next(p for p in exe.get_open_positions() if p["position_id"] == pid)
    assert pos["breakeven_locked"] and pos["stage3_locked"] and abs(float(pos["stop_loss"]) - 104.00) < 1e-6

    # Step 3: Pullback to 105.0 (still > 104.00) -> remains OPEN
    assert exe.update_and_manage_positions({"TEST6USDT": 105.0}, None, now_dt=t0 + timedelta(minutes=3)) == []
    assert any(p["position_id"] == pid for p in exe.get_open_positions())

    # Step 4: Pullback hits 103.8 <= 104.00 on post-S3 bar -> exits PROFIT_LOCK_40 @ 104.00!
    b_exit = [{"ts": _ms(t0 + timedelta(minutes=4)), "open": 105.0, "high": 105.1, "low": 103.8, "close": 104.1}]
    closed = exe.update_and_manage_positions({"TEST6USDT": 104.1}, {"TEST6USDT": b_exit}, now_dt=t0 + timedelta(minutes=5))
    assert len(closed) == 1 and closed[0]["exit_reason"] == "PROFIT_LOCK_40" and abs(closed[0]["exit_price"] - 104.00) < 1e-6
    assert closed[0]["net_pnl_inr"] > 0

    # SHORT direct jump past BE & Stage-3 in one jump + log verification:
    # entry 100, sl 104, tp 90 -> 70% TP = 93.0, 40% TP = 96.0
    pid_s = _open_clean(exe, _make_proposal("TEST6USDT", "SHORT", 100.0, 104.0, 90.0, 1.0), _make_sizing(), t0)
    assert exe.update_and_manage_positions({"TEST6USDT": 92.5}, None, now_dt=t0 + timedelta(minutes=1)) == []
    pos_s = next(p for p in exe.get_open_positions() if p["position_id"] == pid_s)
    assert pos_s["breakeven_locked"] and pos_s["stage3_locked"] and abs(float(pos_s["stop_loss"]) - 96.0) < 1e-6

    # Check BOTH BE_LOCK and STAGE3_LOCK were logged in execution_logs (never swallowed!)
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT order_status FROM execution_logs WHERE order_id=%s", (pid_s,))
            statuses = {r[0] for r in cur.fetchall()}
            assert {"FILLED_PAPER", "BE_LOCK", "STAGE3_LOCK"}.issubset(statuses), f"Missing logs: {statuses}"
    finally:
        conn.close()

    closed_s = exe.update_and_manage_positions({"TEST6USDT": 96.2}, None, now_dt=t0 + timedelta(minutes=2))
    assert len(closed_s) == 1 and closed_s[0]["exit_reason"] == "PROFIT_LOCK_40" and abs(closed_s[0]["exit_price"] - 96.0) < 1e-6
    print("   OK: Stage-3 Lock -> PROFIT_LOCK_40 & full audit logging verified.")


def test_7_full_tp_hit_long_and_short(exe: ExecutionManager):
    print("[7/10] Testing full TP_HIT progression (Entry -> BE -> Stage-3 -> Pullback -> TP_HIT)...")
    t0 = datetime(2026, 12, 10, 15, 0, 0)
    # LONG: entry 100, sl 96, tp 110
    pid = _open_clean(exe, _make_proposal("TEST7USDT", "LONG", 100.0, 96.0, 110.0, 1.0), _make_sizing(), t0)
    assert exe.update_and_manage_positions({"TEST7USDT": 104.5}, None, now_dt=t0 + timedelta(minutes=1)) == []
    assert exe.update_and_manage_positions({"TEST7USDT": 107.5}, None, now_dt=t0 + timedelta(minutes=2)) == []
    assert exe.update_and_manage_positions({"TEST7USDT": 104.8}, None, now_dt=t0 + timedelta(minutes=3)) == []  # > 104.0
    b_tp = [{"ts": _ms(t0 + timedelta(minutes=4)), "open": 105.0, "high": 110.5, "low": 104.9, "close": 109.8}]
    closed = exe.update_and_manage_positions({"TEST7USDT": 109.8}, {"TEST7USDT": b_tp}, now_dt=t0 + timedelta(minutes=5))
    assert len(closed) == 1 and closed[0]["exit_reason"] == "TP_HIT" and abs(closed[0]["exit_price"] - 110.0) < 1e-6

    # SHORT: entry 100, sl 104, tp 90
    pid_s = _open_clean(exe, _make_proposal("TEST7USDT", "SHORT", 100.0, 104.0, 90.0, 1.0), _make_sizing(), t0)
    assert exe.update_and_manage_positions({"TEST7USDT": 95.5}, None, now_dt=t0 + timedelta(minutes=1)) == []
    assert exe.update_and_manage_positions({"TEST7USDT": 92.5}, None, now_dt=t0 + timedelta(minutes=2)) == []
    assert exe.update_and_manage_positions({"TEST7USDT": 95.2}, None, now_dt=t0 + timedelta(minutes=3)) == []  # < 96.0
    bs_tp = [{"ts": _ms(t0 + timedelta(minutes=4)), "open": 95.0, "high": 95.1, "low": 89.6, "close": 90.2}]
    closed_s = exe.update_and_manage_positions({"TEST7USDT": 90.2}, {"TEST7USDT": bs_tp}, now_dt=t0 + timedelta(minutes=5))
    assert len(closed_s) == 1 and closed_s[0]["exit_reason"] == "TP_HIT" and abs(closed_s[0]["exit_price"] - 90.0) < 1e-6
    print("   OK: Full TP_HIT progression verified for LONG & SHORT.")


def test_8_intraday_ambiguity_sl_first_and_concurrency(exe: ExecutionManager):
    print("[8/10] Testing intra-bar ambiguity (SL-first) & 5-thread concurrent double-close guard...")
    t0 = datetime(2026, 12, 10, 17, 0, 0)
    # 1. Ambiguous bar hitting BOTH SL (96) and TP (108) -> conservative SL_HIT!
    pid = _open_clean(exe, _make_proposal("TEST8USDT", "LONG", 100.0, 96.0, 108.0, 1.0), _make_sizing(), t0)
    b_amb = [{"ts": _ms(t0 + timedelta(minutes=1)), "open": 100.0, "high": 109.0, "low": 95.5, "close": 106.0}]
    closed = exe.update_and_manage_positions({"TEST8USDT": 106.0}, {"TEST8USDT": b_amb}, now_dt=t0 + timedelta(minutes=2))
    assert len(closed) == 1 and closed[0]["exit_reason"] == "SL_HIT", f"Expected SL_HIT on ambiguous bar, got {closed}"

    # 2. Manual close check
    pid_m = _open_clean(exe, _make_proposal("TEST8USDT", "LONG", 100.0, 96.0, 108.0, 1.0), _make_sizing(), t0)
    exe.update_and_manage_positions({"TEST8USDT": 101.2}, None, now_dt=t0 + timedelta(minutes=1))
    closed_m = exe.close_position_manual(pid_m)
    assert closed_m and closed_m["exit_reason"] == "MANUAL_CLOSE" and abs(closed_m["exit_price"] - 101.2) < 1e-6

    # 3. 5 concurrent threads racing on TP_HIT -> MUST close EXACTLY ONCE!
    pid_r = _open_clean(exe, _make_proposal("TEST8USDT", "LONG", 100.0, 96.0, 108.0, 1.0), _make_sizing(), t0)
    results = []
    barrier = threading.Barrier(5)

    def _racer():
        barrier.wait()
        res = exe.update_and_manage_positions({"TEST8USDT": 108.5}, None, now_dt=t0 + timedelta(minutes=2))
        if res:
            results.extend(res)

    threads = [threading.Thread(target=_racer) for _ in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(results) == 1, f"Race condition! Expected 1 closed event, got {len(results)}"
    assert all(p["position_id"] != pid_r for p in exe.get_open_positions())
    print("   OK: SL-first intra-bar safety, MANUAL_CLOSE, & concurrency guard passed.")


def test_9_supervisor_and_scanner_parity():
    print("[9/10] Testing Supervisor vetoes, CoinDCX leverage clamping, & Scanner offline parity...")
    sup = IndependentSupervisor()
    # Blacklisted / excluded coin vetoes (BNBUSDT portfolio-excluded + NEARUSDT is_eligible=0)
    ok, msg, _ = sup.validate_trade(_make_proposal("BNBUSDT", "LONG", 500.0, 480.0, 540.0), [], 50000.0, 0.0, 80000.0)
    assert not ok and "blacklisted" in msg.lower()
    ok_n, msg_n, _ = sup.validate_trade(_make_proposal("NEARUSDT", "LONG", 5.0, 4.8, 5.4), [], 50000.0, 0.0, 80000.0)
    assert not ok_n and "blacklisted" in msg_n.lower()

    # SOLUSDT leverage clamp (5x max on CoinDCX) & <= 25,000 margin cap
    sol_prop = _make_proposal("SOLUSDT", "SHORT", 60.0, 62.7, 52.0)  # 4.5% SL
    ok, msg, sizing = sup.validate_trade(sol_prop, [], 80000.0, 0.0, 80000.0)
    assert ok, f"Valid SOLUSDT trade vetoed unexpectedly: {msg}"
    assert sizing["leverage"] == get_coindcx_safe_leverage("SOLUSDT", 12.0) == 5.0
    assert sizing["margin_inr"] <= 25000.0

    # Duplicate symbol veto
    ok_dup, _, _ = sup.validate_trade(sol_prop, [{"coin_symbol": "SOLUSDT", "side": "SHORT", "margin_inr": 20000.0}], 60000.0, 0.0, 80000.0)
    assert not ok_dup

    # Max concurrent slots veto (when RISK_CONFIG.max_open_positions are occupied -> 5th vetoed)
    open_full = [
        {"coin_symbol": sym, "side": ("LONG" if i == 0 else "SHORT"), "margin_inr": 10000.0}
        for i, sym in enumerate(("ADAUSDT", "AVAXUSDT", "DOGEUSDT", "FETUSDT")[:RISK_CONFIG.max_open_positions])
    ]
    ok_slots, msg_slots, _ = sup.validate_trade(sol_prop, open_full, 50000.0, 0.0, 80000.0)
    assert not ok_slots and ("slots" in msg_slots.lower() or "correlated" in msg_slots.lower()), f"Unexpected: {ok_slots} {msg_slots}"

    # Daily loss limit veto
    breach_loss = -(80000.0 * RISK_CONFIG.max_daily_loss_pct + 500.0)
    ok_dl, msg_dl, _ = sup.validate_trade(sol_prop, [], 50000.0, breach_loss, 80000.0)
    assert not ok_dl and "daily loss" in msg_dl.lower()

    # Scanner offline scan produces initial_stop_loss & be_trigger_r
    scanner = IntelligentScanner()
    res = scanner.scan_market(prefer_offline=True, max_coins=15)
    assert len(res) > 0
    assert all("initial_stop_loss" in r and "be_trigger_r" in r for r in res)

    # Verify offline cycle never closes an open position with stale historical DB prices
    exe = ExecutionManager()
    t_off = datetime(2026, 12, 10, 18, 0, 0)
    pid_off = _open_clean(exe, _make_proposal("TEST9USDT", "SHORT", 50.0, 52.0, 45.0, 1.0), _make_sizing(price=50.0), t_off)
    cyc = superbot_app.run_single_cycle(prefer_offline=True)
    assert cyc["closed_events"] == []
    assert any(p["position_id"] == pid_off for p in exe.get_open_positions())
    exe.close_position_manual(pid_off)
    print(f"   OK: Supervisor vetoes, offline safety, & Scanner parity verified ({len(res)} coins scanned cleanly).")


def test_10_flask_apis_clean():
    print("[10/10] Testing live Flask REST endpoints & simulator replay APIs...")
    client = app.test_client()
    for ep in ("/", "/api/overview", "/api/paper/trades", "/api/learning/status", "/api/simulator/examples", "/api/simulator/replay_trade?trade_id=25264"):
        resp = client.get(ep)
        assert resp.status_code == 200, f"GET {ep} returned {resp.status_code}"
    ov = client.get("/api/overview").get_json()
    assert ov["dry_run"] is True and ov["live_enabled"] is False
    assert ov["sizing_mode"] == "CONST_RISK" and ov["risk_per_trade_pct"] == 0.07
    assert ov["const_risk_margin_cap_pct"] == 0.35 and ov["reserve_pct"] == 0.30
    assert ov["be_min_profit_pct"] == 0.0040 and ov["use_maker_tp"] is False
    assert ov["enable_shield3_filter"] is False and ov["enforce_htf_ema21_veto"] is False
    assert ov["auto_optimize_champion_dna"] is False and ov["scanner_lookback_bars"] >= 600
    assert ov["sol_tao_live_leverage"] == 5.0
    print("   OK: All Flask dashboard endpoints returned 200 OK cleanly.")


def test_11_diamond_const_risk_and_be_floor(exe: ExecutionManager):
    print("[11/12] Testing Diamond Core: monotonic 5x SOL/TAO, CONST_RISK 7% (35c/30r), & E5 (+0.40%) BE floor...")
    from superbot.settings import get_live_tiered_leverage, get_coindcx_safe_leverage

    # 1. Monotonic leverage / notional check across Rs 3K -> Rs 5L (zero ₹50K/₹1L cliff!) + lowercase safety
    assert get_coindcx_safe_leverage("solusdt", 10.0) == 5.0
    assert get_coindcx_safe_leverage("taousdt", 10.0) == 5.0
    prev_notional = 0.0
    for m in (3000.0, 20000.0, 49900.0, 50000.0, 99900.0, 100000.0, 250000.0, 500000.0):
        lev_sol = get_live_tiered_leverage("SOLUSDT", m, 10.0)
        lev_tao = get_live_tiered_leverage("TAOUSDT", m, 10.0)
        assert lev_sol == 5.0 and lev_tao == 5.0, f"Expected flat 5x SOL/TAO under CONST_RISK, got {lev_sol}/{lev_tao}"
        assert m * lev_sol >= prev_notional, f"Notional dropped at margin={m}!"
        prev_notional = m * lev_sol

    # 2. CONST_RISK 7% sizing checks (35% cap / 30% reserve) on supervisor only — no real order!
    sup = IndependentSupervisor()
    # ETH 2% SL @ 10x -> raw = 3500 / (0.02*10) = 17,500 (== 35% cap 17,500 on 50K)
    eth_p = _make_proposal("ETHUSDT", "LONG", 2000.0, 1960.0, 2120.0, 1.0)
    ok_e, msg_e, sz_e = sup.validate_trade(eth_p, [], 50000.0, 0.0, 50000.0, mode="LIVE")
    assert ok_e and sz_e["leverage"] == 10.0 and sz_e["margin_inr"] == 17500.0 and sz_e["sizing_mode"] == "CONST_RISK", f"ETH fail: {ok_e} {msg_e} {sz_e}"

    # SOL 4.5% SL @ 5x -> raw = 3500 / (0.045*5) = 15,555 -> floored to 15,500
    sol_p = _make_proposal("SOLUSDT", "SHORT", 100.0, 104.5, 86.0, 1.0)
    ok_s, msg_s, sz_s = sup.validate_trade(sol_p, [], 50000.0, 0.0, 50000.0, mode="LIVE")
    assert ok_s and sz_s["leverage"] == 5.0 and sz_s["margin_inr"] == 15500.0, f"SOL fail: {ok_s} {msg_s} {sz_s}"

    # AAVE 6% SL @ 10x -> raw = 3500 / (0.06*10) = 5,833 -> floored to 5,800
    aave_p = _make_proposal("AAVEUSDT", "SHORT", 100.0, 106.0, 82.0, 1.0)
    ok_a, msg_a, sz_a = sup.validate_trade(aave_p, [], 50000.0, 0.0, 50000.0, mode="LIVE")
    assert ok_a and sz_a["leverage"] == 10.0 and sz_a["margin_inr"] == 5800.0, f"AAVE fail: {ok_a} {msg_a} {sz_a}"

    # Partial-margin clamp at 30% reserve: 50K wallet => 35K usable; if 25K already deployed, only 10K left!
    open_25k = [{"coin_symbol": "AAVEUSDT", "side": "LONG", "margin_inr": 25000.0}]
    ok_c, msg_c, sz_c = sup.validate_trade(eth_p, open_25k, 25000.0, 0.0, 50000.0, mode="LIVE")
    assert ok_c and sz_c["margin_inr"] == 10000.0, f"Clamp fail: {ok_c} {msg_c} {sz_c}"

    # ₹3,000 minimum margin veto (low live wallet & partial-margin boundary below ₹3,000)
    ok_low, msg_low, _ = sup.validate_trade(eth_p, [], 277.22, 0.0, 277.22, mode="LIVE")
    assert not ok_low and "3,000" in msg_low, f"Low wallet veto fail: {ok_low} {msg_low}"
    open_32100 = [{"coin_symbol": "AAVEUSDT", "side": "LONG", "margin_inr": 32100.0}]
    ok_bnd, msg_bnd, _ = sup.validate_trade(eth_p, open_32100, 17900.0, 0.0, 50000.0, mode="LIVE")
    assert not ok_bnd and "3,000" in msg_bnd, f"Boundary veto fail: {ok_bnd} {msg_bnd}"

    # 3. E5 (+0.40%) BE floor on SL=2% (LONG & SHORT) vs SL=6% (unchanged at +0.10R = +0.60%)
    t0 = datetime(2026, 12, 10, 19, 0, 0)
    pid_el = _open_clean(exe, _make_proposal("TEST11USDT", "LONG", 100.0, 98.0, 106.0, 1.0), _make_sizing(10000.0, 10.0, 100.0), t0)
    exe.update_and_manage_positions({"TEST11USDT": 102.2}, None, now_dt=t0 + timedelta(minutes=1))
    pos_el = next(p for p in exe.get_open_positions() if p["position_id"] == pid_el)
    assert pos_el["breakeven_locked"] and abs(float(pos_el["stop_loss"]) - 100.40) < 1e-6, f"Expected 100.40, got {pos_el['stop_loss']}"
    exe.close_position_manual(pid_el)

    pid_es = _open_clean(exe, _make_proposal("TEST11USDT", "SHORT", 100.0, 102.0, 94.0, 1.0), _make_sizing(10000.0, 10.0, 100.0), t0)
    exe.update_and_manage_positions({"TEST11USDT": 97.8}, None, now_dt=t0 + timedelta(minutes=1))
    pos_es = next(p for p in exe.get_open_positions() if p["position_id"] == pid_es)
    assert pos_es["breakeven_locked"] and abs(float(pos_es["stop_loss"]) - 99.60) < 1e-6, f"Expected 99.60, got {pos_es['stop_loss']}"
    exe.close_position_manual(pid_es)

    pid_a = _open_clean(exe, _make_proposal("TEST11USDT", "LONG", 100.0, 94.0, 118.0, 1.0), _make_sizing(10000.0, 10.0, 100.0), t0)
    exe.update_and_manage_positions({"TEST11USDT": 106.5}, None, now_dt=t0 + timedelta(minutes=1))
    pos_a = next(p for p in exe.get_open_positions() if p["position_id"] == pid_a)
    assert pos_a["breakeven_locked"] and abs(float(pos_a["stop_loss"]) - 100.60) < 1e-6, f"Expected 100.60 (+0.10R), got {pos_a['stop_loss']}"
    exe.close_position_manual(pid_a)
    print("   OK: Monotonic 5x, CONST_RISK 7% sizing/clamp, and E5 (+0.40%) BE floor verified.")


def test_12_parity_fixes_and_auto_tuner_freeze():
    print("[12/12] Testing parity fixes (HTF veto off, auto-tuner frozen, 4h TAO funding, DB param_hash non-unique)...")
    from superbot.accounting import compute_trade_costs
    from superbot.engine_evolution import StrategyEvolutionEngine
    from superbot.settings import get_funding_interval_hours, RISK_CONFIG

    # 1. HTF 1d EMA21 veto disabled by default -> supervisor must NOT veto SHORT on BULLISH htf_trend!
    assert RISK_CONFIG.enforce_htf_ema21_veto is False
    assert RISK_CONFIG.enable_shield3_filter is False
    sup = IndependentSupervisor()
    p_short = _make_proposal("ETHUSDT", "SHORT", 2000.0, 2060.0, 1820.0, 1.0)
    p_short["htf_trend"] = "BULLISH"
    ok_htf, msg_htf, _ = sup.validate_trade(p_short, [], 50000.0, 0.0, 50000.0, mode="LIVE")
    assert ok_htf, f"HTF EMA21 veto wrongly blocked trade: {msg_htf}"

    # 2. Auto-optimizer 24/7 champion_dna mutation MUST stay frozen
    assert RISK_CONFIG.auto_optimize_champion_dna is False
    evo_res = StrategyEvolutionEngine().run_portfolio_mistake_evolution()
    assert evo_res.get("status") == "FROZEN" and evo_res.get("promoted_run_id") is None, f"Auto-tuner not frozen: {evo_res}"

    # 3. Per-coin funding intervals: TAO = 4h (2x more settlements, half rate each = same total at 8h), ETH = 8h
    assert get_funding_interval_hours("TAOUSDT") == 4.0
    assert get_funding_interval_hours("ETHUSDT") == 8.0
    c_tao_4h = compute_trade_costs("LONG", 100.0, 100.0, 10000.0, 5.0, 4.0, coin_symbol="TAOUSDT")
    c_eth_4h = compute_trade_costs("LONG", 100.0, 100.0, 10000.0, 5.0, 4.0, coin_symbol="ETHUSDT")
    assert c_tao_4h["funding_inr"] > 0.0 and c_eth_4h["funding_inr"] == 0.0, f"4h funding mismatch: tao={c_tao_4h} eth={c_eth_4h}"

    # 4. Verify TAO 408B2917 is permanently excluded (while TAO coin stays active with its 2 good strategies!)
    dna_live = IntelligentScanner()._get_live_champion_dna()
    assert "STRAT_TAOUSDT_4H_408B2917" in dna_live.get("excluded_strategy_ids", []), f"TAO 408B2917 not excluded: {dna_live}"
    assert "STRAT_TAOUSDT_4H_A79FD658" not in dna_live.get("excluded_strategy_ids", [])
    assert "STRAT_TAOUSDT_4H_CD03B27E" not in dna_live.get("excluded_strategy_ids", [])

    # 5. DB strategy_parameters param_hash MUST NOT be UNIQUE (prevents silent orphaned strategies!)
    init_schema()
    conn = get_raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SHOW INDEX FROM strategy_parameters")
            idx_rows = cur.fetchall()
            uniq_ph = [r for r in idx_rows if r[4] == "param_hash" and int(r[1]) == 0]
            assert not uniq_ph, f"strategy_parameters.param_hash is still UNIQUE: {uniq_ph}"
            uniq_sid = [r for r in idx_rows if r[4] == "strategy_id" and int(r[1]) == 0]
            assert uniq_sid, "strategy_parameters.strategy_id must be UNIQUE!"
    finally:
        conn.close()
    print("   OK: All parity guards, auto-tuner freeze, 4h TAO funding, and DB index migration verified.")


def test_13_shadow_ou_vr_and_causal_atr_parity():
    print("[13/13] Testing passive OU120/VR8 shadow logging & causal atr[k]/BTC clause in portfolio_backtest...")
    import math
    import os
    import tempfile
    import numpy as np
    import pandas as pd
    import superbot.engine_scanner as es
    import superbot.portfolio_backtest as pb
    from superbot.engine_scanner import compute_shadow_ou120_vr8

    # 1. Edge cases, corrupt-bar suffix handling & strict JSON safety (no crash, no NaN/Inf)
    assert compute_shadow_ou120_vr8([]) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8(None) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8(100.0) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8([[100.0] * 200]) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8(["bad"] * 200) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8([100.0] * 250) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8([100.0 + i * 0.1 for i in range(121)]) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8([100.0] * 100 + [float("nan")] + [100.0] * 120) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8([100.0] * 100 + [0.0] + [100.0] * 120) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8([100.0] * 100 + [-5.0] + [100.0] * 120) == {"ou_hl_120": None, "vr_8": None}
    assert compute_shadow_ou120_vr8([100.0] * 100 + [float("inf")] + [100.0] * 120) == {"ou_hl_120": None, "vr_8": None}

    osc_150 = [100.0 * math.exp(0.02 * math.sin(i / 4.0)) for i in range(150)]
    st_150 = compute_shadow_ou120_vr8(osc_150)
    assert isinstance(st_150["ou_hl_120"], float) and math.isfinite(st_150["ou_hl_120"]) and st_150["vr_8"] is None
    osc_188 = [100.0 * math.exp(0.02 * math.sin(i / 4.0)) for i in range(188)]
    st_188 = compute_shadow_ou120_vr8(osc_188)
    assert isinstance(st_188["ou_hl_120"], float) and st_188["vr_8"] is None
    osc_240 = [100.0 * math.exp(0.02 * math.sin(i / 4.0)) for i in range(240)]
    st_240 = compute_shadow_ou120_vr8(osc_240)
    assert isinstance(st_240["ou_hl_120"], float) and 0.0 < st_240["ou_hl_120"] < 50.0
    assert isinstance(st_240["vr_8"], float) and math.isfinite(st_240["vr_8"]) and st_240["vr_8"] >= 0.0
    # Ancient corrupt bar before clean 240-bar suffix recovers cleanly; bad bar 150 bars back keeps vr_8=None
    assert compute_shadow_ou120_vr8([float("nan")] + osc_240) == st_240
    assert compute_shadow_ou120_vr8([0.0] + osc_240) == st_240
    st_partial = compute_shadow_ou120_vr8([100.0] * 10 + [float("nan")] + osc_150)
    assert st_partial["ou_hl_120"] == st_150["ou_hl_120"] and st_partial["vr_8"] is None
    # Non-default pandas index & nullable Float64
    assert compute_shadow_ou120_vr8(pd.Series(osc_240, index=range(500, 740))) == st_240
    assert compute_shadow_ou120_vr8(pd.Series(osc_240, dtype="Float64")) == st_240
    json.dumps([st_150, st_188, st_240, st_partial], allow_nan=False)

    # 2. Live/offline scan attaches finite-or-None OU120/VR8, uses closed bars only, and NEVER gates trades
    scanner = IntelligentScanner()
    base_res = scanner.scan_market(prefer_offline=True, max_coins=15)
    assert len(base_res) > 0
    json.dumps(base_res, allow_nan=False)
    for r in base_res:
        assert "ou_hl_120" in r and "vr_8" in r
        for k in ("ou_hl_120", "vr_8"):
            v = r[k]
            assert v is None or (isinstance(v, (int, float)) and math.isfinite(v)), f"Non-finite {k}={v} on {r['coin_symbol']}"
    assert any(r["ou_hl_120"] is not None and r["vr_8"] is not None for r in base_res), "Expected finite OU120 & VR8 on >=1 4h coin"

    # Closed-bar check: mutating ONLY unclosed iloc[-1]["close"] must not change ou_hl_120 or vr_8
    orig_load = es.load_candles
    target_coin = next(r["coin_symbol"] for r in base_res if r["timeframe"] == "4h" and r["ou_hl_120"] is not None)
    base_row = next(r for r in base_res if r["coin_symbol"] == target_coin)

    def _mut_unclosed(sym, tf, prefer_db=True):
        df = orig_load(sym, tf, prefer_db=prefer_db).copy()
        if sym == target_coin and tf == "4h" and len(df) > 10:
            df.iloc[-1, df.columns.get_loc("close")] = float(df.iloc[-1]["close"]) * 10.0
        return df

    es.load_candles = _mut_unclosed
    try:
        mut_res = scanner.scan_market(prefer_offline=True, max_coins=15)
    finally:
        es.load_candles = orig_load
    mut_row = next(r for r in mut_res if r["coin_symbol"] == target_coin)
    assert mut_row["ou_hl_120"] == base_row["ou_hl_120"] and mut_row["vr_8"] == base_row["vr_8"], "Unclosed bar leaked into OU120/VR8!"

    # Non-blocking check: extreme OU120/VR8 values vs None must leave signal, SL, TP, BE, confidence identical
    orig_shadow = es.compute_shadow_ou120_vr8
    cmp_keys = ("signal", "stop_loss", "initial_stop_loss", "take_profit", "be_trigger_r", "confidence_pct", "market_condition", "wick_trap")
    try:
        es.compute_shadow_ou120_vr8 = lambda *a, **kw: {"ou_hl_120": 999.0, "vr_8": 9.99}
        res_hi = scanner.scan_market(prefer_offline=True, max_coins=15)
        es.compute_shadow_ou120_vr8 = lambda *a, **kw: {"ou_hl_120": None, "vr_8": None}
        res_none = scanner.scan_market(prefer_offline=True, max_coins=15)
    finally:
        es.compute_shadow_ou120_vr8 = orig_shadow
    assert len(res_hi) == len(res_none) == len(base_res)
    for r0, r1, r2 in zip(base_res, res_hi, res_none):
        for k in cmp_keys:
            assert r0[k] == r1[k] == r2[k], f"Shadow telemetry altered {k} on {r0['coin_symbol']}: {r0[k]} vs {r1[k]} vs {r2[k]}"

    # Durable JSONL shadow-log check: offline never writes or blocks live; live writes once per candle; bad path never crashes
    orig_log_path = es.SHADOW_LOG_PATH
    with tempfile.TemporaryDirectory() as td:
        tmp_jsonl = os.path.join(td, "shadow_test.jsonl")
        es.SHADOW_LOG_PATH = tmp_jsonl
        sc_log = IntelligentScanner()
        orig_fetch = sc_log.fetch_live_candles
        orig_get_strats = sc_log._get_validated_coin_strategies
        orig_get_dna = sc_log._get_live_champion_dna
        n_s = 240
        t0_s = 1_700_000_000_000 - (1_700_000_000_000 % 14_400_000)
        ts_s4 = [t0_s + i * 14_400_000 for i in range(n_s)]
        cl_s4 = [100.0 + i * 0.25 + 0.4 * math.sin(i / 3.0) for i in range(n_s)]
        df_s4 = pd.DataFrame({"timestamp": ts_s4, "open": cl_s4, "high": [x + 0.8 for x in cl_s4], "low": [x - 0.5 for x in cl_s4], "close": cl_s4, "volume": [1000.0] * n_s})
        ts_s1 = [t0_s + i * 3_600_000 for i in range(n_s * 4)]
        cl_s1 = [100.0 + i * 0.06 for i in range(n_s * 4)]
        df_s1 = pd.DataFrame({"timestamp": ts_s1, "open": cl_s1, "high": [x + 0.5 for x in cl_s1], "low": [x - 0.3 for x in cl_s1], "close": cl_s1, "volume": [1000.0] * len(ts_s1)})
        fake_strat = {
            "strategy_id": "STRAT_SHADOW_TEST", "coin_symbol": "SYNSHADUSDT", "timeframe": "4h",
            "family": "EMA_RSI_PULLBACK", "version": 1,
            "params": {
                "family": "EMA_RSI_PULLBACK", "side_mode": "BOTH",
                "ema_fast": 9, "ema_mid": 21, "ema_slow": 50, "ema_trend": 200, "rsi_period": 14,
                "rsi_long_min": 0.0, "rsi_long_max": 100.0, "rsi_short_min": 0.0, "rsi_short_max": 100.0,
                "min_adx": 10.0, "min_vol_ratio": 0.0, "max_wick_ratio": 1.0,
                "use_ema200": False, "use_macd_confirm": False,
                "sl_mode": "ATR", "atr_sl_mult": 2.0, "rr_ratio": 2.0, "be_trigger_r": 1.0,
            },
            "oos_score": 100.0, "oos_pf": 2.5, "oos_expectancy": 200.0, "oos_wr": 65.0,
        }
        fake_strat["candidates"] = [dict(fake_strat)]
        try:
            sc_log._get_live_champion_dna = lambda: {"adx_max": 100.0, "rr_boost": 1.0, "sl_cap": 0.06, "min_pf": 1.5, "min_vol": 0.0, "rsi_s": 0.0, "rsi_l": 100.0, "full_tp": False, "sort_cand": False, "excluded_strategy_ids": []}
            sc_log._get_validated_coin_strategies = lambda **kw: [fake_strat]
            sc_log.fetch_live_candles = lambda sym, tf, lim=220: df_s1.tail(lim).copy() if tf == "1h" else df_s4.tail(lim).copy()
            sc_log._get_shadow_fng_prev = lambda prefer_offline=False: None if prefer_offline else 12
            es.load_candles = lambda sym, tf, prefer_db=True: df_s1.copy() if tf == "1h" else df_s4.copy()
            # Offline scan first: must NOT write JSONL and must NOT suppress subsequent live log
            off_r = sc_log.scan_market(prefer_offline=True, max_coins=1)
            assert off_r and off_r[0]["signal"] == "LONG" and off_r[0]["fng_prev"] is None, f"Expected synthetic LONG signal: {off_r}"
            assert not os.path.exists(tmp_jsonl), "Offline scan must not pollute live shadow_ou_vr.jsonl!"
            # Two live scans on same candle: must write EXACTLY 1 valid JSONL entry (deduped)
            live_r1 = sc_log.scan_market(prefer_offline=False, max_coins=1)
            live_r2 = sc_log.scan_market(prefer_offline=False, max_coins=1)
            assert live_r1[0]["signal"] == "LONG" and live_r2[0]["signal"] == "LONG"
            assert os.path.exists(tmp_jsonl), "Live scan failed to write durable shadow_ou_vr.jsonl!"
            with open(tmp_jsonl, "r", encoding="utf-8") as fp:
                lines = [ln.strip() for ln in fp if ln.strip()]
            assert len(lines) == 1, f"Expected 1 deduped JSONL shadow entry, got {len(lines)}: {lines}"
            rec = json.loads(lines[0])
            assert rec["coin_symbol"] == "SYNSHADUSDT" and rec["signal_candle_ts"] == ts_s4[-2]
            assert rec["ou_hl_120"] == live_r1[0]["ou_hl_120"] and rec["vr_8"] == live_r1[0]["vr_8"]
            assert rec["ou_hl_120"] is not None and rec["vr_8"] is not None
            assert rec["fng_prev"] == 12 and live_r1[0]["fng_prev"] == 12, f"Missing fng_prev shadow field: {rec}"
            # Unwritable path (directory path) must never crash or alter signal
            es.SHADOW_LOG_PATH = td
            sc_bad = IntelligentScanner()
            sc_bad._get_live_champion_dna = sc_log._get_live_champion_dna
            sc_bad._get_validated_coin_strategies = sc_log._get_validated_coin_strategies
            sc_bad.fetch_live_candles = sc_log.fetch_live_candles
            sc_bad._get_shadow_fng_prev = lambda prefer_offline=False: None
            bad_r = sc_bad.scan_market(prefer_offline=False, max_coins=1)
            assert bad_r[0]["signal"] == "LONG" and bad_r[0]["stop_loss"] == live_r1[0]["stop_loss"]
        finally:
            es.SHADOW_LOG_PATH = orig_log_path
            es.load_candles = orig_load
            sc_log.fetch_live_candles = orig_fetch
            sc_log._get_validated_coin_strategies = orig_get_strats
            sc_log._get_live_champion_dna = orig_get_dna

    # 3. portfolio_backtest.py: strict_15m_sl=True passes chosen candidate's prior-closed 4h atr[k]
    #    (NOT closing bar atr[idx] and NOT candidate 0's atr), logs chosen candidate's ca["vol_ratio"][k],
    #    and mirrors BTCUSDT PF>=1.30 SQL clause.
    orig_pb_try = pb._try_bar_exit
    orig_pb_load = pb.load_candles
    orig_pb_conn = pb.get_raw_connection
    orig_pb_ind = pb.compute_full_indicators
    captured_sql = []
    captured_atr = []

    class _FakeCur:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None):
            captured_sql.append((sql, params))
        def fetchall(self):
            p0 = json.dumps({
                "family": "EMA_RSI_PULLBACK", "side_mode": "BOTH",
                "ema_fast": 9, "ema_mid": 21, "ema_slow": 50, "ema_trend": 200, "rsi_period": 14,
                "rsi_long_min": 0.0, "rsi_long_max": 100.0, "rsi_short_min": 0.0, "rsi_short_max": 100.0,
                "min_adx": 101.0, "min_vol_ratio": 0.0, "max_wick_ratio": 1.0,
                "use_ema200": False, "use_macd_confirm": False,
                "sl_mode": "ATR", "atr_sl_mult": 2.0, "rr_ratio": 5.0,
                "be_trigger_r": 0.0, "trail_atr_mult": 2.0,
            })
            p1 = json.dumps({
                "family": "EMA_RSI_PULLBACK", "side_mode": "BOTH",
                "ema_fast": 12, "ema_mid": 26, "ema_slow": 50, "ema_trend": 200, "rsi_period": 21,
                "rsi_long_min": 0.0, "rsi_long_max": 100.0, "rsi_short_min": 0.0, "rsi_short_max": 100.0,
                "min_adx": 10.0, "min_vol_ratio": 0.0, "max_wick_ratio": 1.0,
                "use_ema200": False, "use_macd_confirm": False,
                "sl_mode": "ATR", "atr_sl_mult": 2.0, "rr_ratio": 5.0,
                "be_trigger_r": 0.0, "trail_atr_mult": 2.0,
            })
            return [
                ("STRAT_TEST_SKIP0", "SYNUSDT", "4h", 1, "EMA_RSI_PULLBACK", p0, 70.0, 2.6),
                ("STRAT_TEST_TRAIL1", "SYNUSDT", "4h", 1, "EMA_RSI_PULLBACK", p1, 65.0, 2.5),
            ]

    class _FakeConn:
        def cursor(self): return _FakeCur()
        def close(self): pass

    n_bars = 240
    t0_ms = 1_700_000_000_000 - (1_700_000_000_000 % 14_400_000)
    ts_4h = [t0_ms + i * 14_400_000 for i in range(n_bars)]
    closes = [100.0 + i * 0.2 for i in range(n_bars)]
    highs = [c + (25.0 if i == 220 else 1.0) for i, c in enumerate(closes)]
    lows = [c - (0.5 if i == 220 else 0.5) for i, c in enumerate(closes)]
    df_4h = pd.DataFrame({"timestamp": ts_4h, "open": closes, "high": highs, "low": lows, "close": closes, "volume": [1000.0] * n_bars})
    ts_1h = [t0_ms + i * 3_600_000 for i in range(n_bars * 4)]
    c_1h = [100.0 + i * 0.05 for i in range(n_bars * 4)]
    df_1h = pd.DataFrame({"timestamp": ts_1h, "open": c_1h, "high": [x + 1.0 for x in c_1h], "low": [x - 0.5 for x in c_1h], "close": c_1h, "volume": [1000.0] * len(ts_1h)})
    # Keep trade open across bar 220-221 (ATR jump), then trigger SL on bar 225 so trade closes unconditionally
    ts_15 = [ts_4h[i] + j * 900_000 for i in range(205, n_bars) for j in range(16)]
    h_15, l_15, c_15 = [], [], []
    for i in range(205, n_bars):
        for j in range(16):
            px = closes[i]
            c_15.append(px)
            h_15.append(px + 0.1)
            l_15.append(px - 20.0 if (i == 225 and j == 8) else px - 0.1)
    df_15 = pd.DataFrame({"timestamp": ts_15, "open": c_15, "high": h_15, "low": l_15, "close": c_15, "volume": [100.0] * len(ts_15)})

    # Differentiate candidate 1 (ema_fast=12) from candidate 0 (ema_fast=9) on BOTH vol_ratio and atr
    def _tag_ind(df_in, *args, **kwargs):
        out = orig_pb_ind(df_in, *args, **kwargs)
        if kwargs.get("ema_fast") == 12:
            out["vol_ratio"] = 7.77
            out["atr"] = out["atr"] + 0.50
        elif kwargs.get("ema_fast") == 9:
            out["vol_ratio"] = 1.23
        return out

    ind_c1 = _tag_ind(df_4h, ema_fast=12, ema_mid=26, ema_slow=50, ema_trend=200, rsi_period=21).iloc[205:].reset_index(drop=True)
    atr_c1_by_ts = dict(zip(ind_c1["timestamp"].to_numpy(dtype=np.int64).tolist(), ind_c1["atr"].to_numpy(dtype=np.float64).tolist()))
    ind_c0 = _tag_ind(df_4h, ema_fast=9, ema_mid=21, ema_slow=50, ema_trend=200, rsi_period=14).iloc[205:].reset_index(drop=True)
    atr_c0_by_ts = dict(zip(ind_c0["timestamp"].to_numpy(dtype=np.int64).tolist(), ind_c0["atr"].to_numpy(dtype=np.float64).tolist()))

    def _spy_try(sym, hi, lo, ts, *args, **kwargs):
        captured_atr.append((
            int(ts),
            float(kwargs["atr_v"]),
            float(atr_c1_by_ts[ts]),
            float(atr_c1_by_ts.get(ts - 14_400_000, float("nan"))),
            float(atr_c0_by_ts.get(ts - 14_400_000, float("nan"))),
        ))
        return orig_pb_try(sym, hi, lo, ts, *args, **kwargs)

    def _fake_load(sym, tf, prefer_db=True):
        if tf == "15m":
            return df_15
        if tf == "1h":
            return df_1h
        return df_4h

    pb.get_raw_connection = lambda: _FakeConn()
    pb.load_candles = _fake_load
    pb.compute_full_indicators = _tag_ind
    pb._try_bar_exit = _spy_try
    try:
        res_syn = pb.run_super_30k_115bbh_portfolio(
            base_timeframe="4h", starting_wallet=50000.0, fixed_margin_inr=10000.0,
            min_cand_wr=52.0, min_cand_pf=1.50, exclude_coins=(), adx_max=100.0,
            strict_15m_sl=True, sizing_mode="CONST_RISK", risk_per_trade_pct=0.05,
            const_risk_margin_cap_pct=0.30, persist_run=False,
        )
    finally:
        pb.get_raw_connection = orig_pb_conn
        pb.load_candles = orig_pb_load
        pb.compute_full_indicators = orig_pb_ind
        pb._try_bar_exit = orig_pb_try

    assert captured_sql and "BTCUSDT" in captured_sql[0][0] and "1.30" in captured_sql[0][0], f"Missing BTC PF>=1.30 SQL clause: {captured_sql}"
    assert captured_atr, "Expected synthetic trailing-ATR trade to invoke _try_bar_exit"
    spike_checks = [row for row in captured_atr if math.isfinite(row[3]) and abs(row[2] - row[3]) > 1e-6]
    assert spike_checks, f"Synthetic ATR jump bar did not trigger check: {captured_atr[:5]}"
    for b_ts, got_atr, bar_atr, prev_c1_atr, prev_c0_atr in spike_checks:
        assert abs(got_atr - prev_c1_atr) < 1e-9 and abs(got_atr - bar_atr) > 1e-6 and abs(got_atr - prev_c0_atr) > 1e-3, (
            f"ATR mismatch on bar {b_ts}: got={got_atr}, c1_prev={prev_c1_atr}, c1_close={bar_atr}, c0_prev={prev_c0_atr}"
        )
    assert res_syn.get("trades"), "Expected synthetic trade to close so vol_ratio logging is unconditionally verified!"
    t0_meta = json.loads(res_syn["trades"][0]["indicators_json"])
    assert res_syn["trades"][0]["strategy_id"] == "STRAT_TEST_TRAIL1"
    assert abs(float(t0_meta["vol_ratio"]) - 7.77) < 1e-6, f"Logged candidate 0 vol_ratio instead of ca['vol_ratio'][k]: {t0_meta}"
    print(f"   OK: OU120/VR8 JSON-safe, deduped live JSONL & non-blocking, closed-bar pure, causal ca['atr'][k] ({len(spike_checks)} checks), ca['vol_ratio'][k] & BTC clause verified.")


def main():
    exe = ExecutionManager()
    try:
        test_1_schema_and_dry_run_guard()
        test_2_initial_sl_hit_long_and_short(exe)
        test_3_opening_candle_and_lock_boundary_bug(exe)
        test_4_be_lock_and_breakeven_exit(exe)
        test_5_be_trigger_r_variants(exe)
        test_6_stage3_profit_lock_40_long_and_short(exe)
        test_7_full_tp_hit_long_and_short(exe)
        test_8_intraday_ambiguity_sl_first_and_concurrency(exe)
        test_9_supervisor_and_scanner_parity()
        test_10_flask_apis_clean()
        test_11_diamond_const_risk_and_be_floor(exe)
        test_12_parity_fixes_and_auto_tuner_freeze()
        test_13_shadow_ou_vr_and_causal_atr_parity()
        print("\nALL 13 LIFECYCLE & PARITY TEST SUITES PASSED 100%!")
    finally:
        _cleanup_test_rows()


if __name__ == "__main__":
    main()
