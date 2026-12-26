"""
Telegram Notifier for SuperBot Live/Paper Alerts:
1. 4th-Slot Setup Alert: When all 3 bot slots are occupied and a 4th valid setup matches,
   sends a Telegram alert so the user can open it manually if desired.
2. 12x Macro-Trend Reminder: When BTC enters a strong clear macro trend (ADX >= 25, ATR% >= 1.0)
   while MAX_LEVERAGE_CAP < 12x, sends a reminder (max once per 7 days).
"""
import os
import time
from typing import Dict, Any
import requests

DEFAULT_TG_TOKEN = "8921375735:AAECpOFMgGSdRweEHwMY4MpHxcBNGhr0m3k"
DEFAULT_TG_CHAT_ID = "928958576"

_SENT_CACHE: Dict[str, float] = {}


def send_telegram_message(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", DEFAULT_TG_TOKEN).strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", DEFAULT_TG_CHAT_ID).strip()
    if not token or not chat_id:
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=4.0,
        )
        return r.status_code == 200
    except Exception:
        return False


def alert_4th_slot_setup(proposal: Dict[str, Any], max_slots: int = 3) -> bool:
    """Alert user when 3 bot slots are full and a 4th valid setup matches."""
    coin = str(proposal.get("coin_symbol", "")).upper()
    side = str(proposal.get("signal", "")).upper()
    candle_ts = int(proposal.get("candle_ts") or (time.time() // 14400))
    dedup_key = f"4TH:{coin}:{side}:{candle_ts}"
    now = time.time()
    if now - _SENT_CACHE.get(dedup_key, 0.0) < 14000:
        return False

    px = float(proposal.get("price") or 0.0)
    sl = float(proposal.get("stop_loss") or 0.0)
    tp = float(proposal.get("take_profit") or 0.0)
    sl_pct = abs(px - sl) / max(1e-12, px) * 100.0
    tp_pct = abs(tp - px) / max(1e-12, px) * 100.0
    rr = tp_pct / max(1e-12, sl_pct)
    msg = (
        f"🚨 <b>4th Setup Alert (All {max_slots} Bot Slots Full)</b>\n"
        f"• <b>Coin:</b> {coin} | <b>Side:</b> {side}\n"
        f"• <b>Entry:</b> ${px:.6g}\n"
        f"• <b>SL:</b> ${sl:.6g} ({sl_pct:.2f}%)\n"
        f"• <b>TP:</b> ${tp:.6g} ({tp_pct:.2f}% | <b>1:{rr:.2f} R:R</b>)\n"
        f"• <b>Strategy:</b> {proposal.get('strategy_id', '-')}\n"
        f"<i>46% cash reserve is free if you want to open this manually.</i>"
    )
    ok = send_telegram_message(msg)
    if ok:
        _SENT_CACHE[dedup_key] = now
    return ok


def check_and_send_12x_trend_reminder(btc_regime: Dict[str, Any], current_max_lev: float) -> bool:
    """Remind user to consider raising leverage from 8x-10x to 12x when a clear BTC macro trend appears."""
    if float(current_max_lev) >= 12.0 or not isinstance(btc_regime, dict):
        return False
    reg = str(btc_regime.get("regime", "")).upper()
    adx = float(btc_regime.get("adx") or 0.0)
    atr_pct = float(btc_regime.get("atr_pct") or 0.0)
    close = float(btc_regime.get("close") or 0.0)
    if reg not in ("BULLISH", "BEARISH") or adx < 25.0 or atr_pct < 1.0:
        return False

    dedup_key = f"TREND12X:{reg}"
    now = time.time()
    if now - _SENT_CACHE.get(dedup_key, 0.0) < 7 * 86400:
        return False

    msg = (
        f"📈 <b>Clear Macro Trend Detected — Auto-Switched to 12x Leverage</b>\n"
        f"• <b>BTC Regime:</b> {reg} @ ${close:,.2f}\n"
        f"• <b>ADX:</b> {adx:.2f} (>= 25) | <b>ATR%:</b> {atr_pct:.2f}% (>= 1.0%)\n"
        f"• <b>Action:</b> Automatically raised live max leverage from <b>{current_max_lev:.0f}x → 12x</b>.\n"
        f"<i>You can change LIVE_MAX_LEVERAGE_CAP in .env anytime to override.</i>"
    )
    os.environ["LIVE_MAX_LEVERAGE_CAP"] = "12.0"
    ok = send_telegram_message(msg)
    if ok:
        _SENT_CACHE[dedup_key] = now
    return ok
