"""
CoinDCX INR Futures REST API Client (HMAC-SHA256).
Supports:
- Reading real Futures INR wallet balance
- Listing active Futures positions (for 2-way App <-> Website sync)
- Fetching instrument step/tick sizes & leverage limits
- Placing market orders with SL/TP
- Updating exchange SL/TP (for BE Lock & Stage-3 TP40)
- Closing positions & fetching recent closed-position exit details
"""
import hashlib
import hmac
import json
import math
import os
import time
from typing import Any, Dict, List, Optional
import requests


def symbol_to_coindcx_pair(symbol: str) -> str:
    """Convert 'SOLUSDT' -> 'B-SOL_USDT'."""
    s = str(symbol or "").upper().strip()
    if s.startswith("B-") and "_" in s:
        return s
    if s.endswith("USDT") and len(s) > 4:
        return f"B-{s[:-4]}_USDT"
    return f"B-{s}_USDT"


def coindcx_pair_to_symbol(pair: str) -> str:
    """Convert 'B-SOL_USDT' -> 'SOLUSDT'."""
    p = str(pair or "").upper().strip()
    if p.startswith("B-"):
        p = p[2:]
    return p.replace("_", "")


class CoinDCXFuturesClient:
    """Thread-safe CoinDCX Derivatives (Futures INR) API v1 client."""

    BASE_URL = "https://api.coindcx.com"

    def __init__(self, api_key: str = "", api_secret: str = "", timeout: float = 10.0):
        self.api_key = (api_key or os.getenv("COINDCX_API_KEY", "")).strip()
        self.api_secret = (api_secret or os.getenv("COINDCX_API_SECRET", "")).strip()
        self.timeout = timeout
        self._http = requests.Session()
        self._instrument_cache: Dict[str, Dict[str, Any]] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_secret and "your_coindcx" not in self.api_key.lower())

    def _signed_request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Any:
        if not self.is_configured:
            raise RuntimeError("CoinDCX API key/secret not configured in .env")
        payload = dict(body or {})
        payload["timestamp"] = int(round(time.time() * 1000))
        json_body = json.dumps(payload, separators=(",", ":"))
        sig = hmac.new(
            self.api_secret.encode("utf-8"),
            json_body.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        headers = {
            "Content-Type": "application/json",
            "X-AUTH-APIKEY": self.api_key,
            "X-AUTH-SIGNATURE": sig,
        }
        r = self._http.request(method.upper(), f"{self.BASE_URL}{path}", data=json_body, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def _signed_get(self, path: str, body: Optional[Dict[str, Any]] = None) -> Any:
        return self._signed_request("GET", path, body)

    def _signed_post(self, path: str, body: Dict[str, Any]) -> Any:
        return self._signed_request("POST", path, body)

    def get_instrument_details(self, pair: str) -> Dict[str, Any]:
        """Fetch and cache Futures instrument step/tick/leverage specs."""
        pair = symbol_to_coindcx_pair(pair)
        if pair in self._instrument_cache:
            return self._instrument_cache[pair]
        try:
            r = self._http.get(
                f"{self.BASE_URL}/exchange/v1/derivatives/futures/data/instrument",
                params={"pair": pair, "margin_currency_short_name": "INR"},
                timeout=self.timeout,
            )
            if r.status_code == 200:
                data = r.json()
                inst = data.get("instrument", data) if isinstance(data, dict) else {}
                if isinstance(inst, dict) and inst:
                    self._instrument_cache[pair] = inst
                    return inst
        except Exception:
            pass
        return {}

    @staticmethod
    def round_step(val: float, step: float, mode: str = "down") -> float:
        if step <= 0:
            return float(val)
        precision = max(0, int(round(-math.log10(step)))) if step < 1 else 0
        factor = val / step
        if mode == "down":
            rounded = math.floor(factor + 1e-9) * step
        elif mode == "up":
            rounded = math.ceil(factor - 1e-9) * step
        else:
            rounded = round(factor) * step
        return round(rounded, precision)

    def format_qty_price(self, pair: str, qty: float, price: Optional[float] = None) -> Dict[str, float]:
        inst = self.get_instrument_details(pair)
        q_step = float(inst.get("quantity_increment") or 0.001)
        p_step = float(inst.get("price_increment") or 0.0001)
        min_q = float(inst.get("min_quantity") or q_step)
        q_fmt = max(min_q, self.round_step(qty, q_step, mode="down"))
        res = {"qty": q_fmt}
        if price is not None:
            res["price"] = self.round_step(price, p_step, mode="nearest")
        return res

    def get_futures_wallet_inr(self) -> Dict[str, float]:
        """Return real INR Futures wallet summary: balance, locked_balance, available_balance."""
        data = self._signed_get("/exchange/v1/derivatives/futures/wallets", {})
        wallets = data if isinstance(data, list) else data.get("wallets", []) if isinstance(data, dict) else []
        for w in wallets:
            cur = str(w.get("currency_short_name") or w.get("currency") or "").upper()
            if cur == "INR":
                bal = float(w.get("balance") or 0.0)
                locked = float(w.get("locked_balance") or 0.0)
                if w.get("available_balance") is not None:
                    avail = float(w["available_balance"])
                    total = round(avail + locked, 2)
                else:
                    # CoinDCX Futures /wallets returns `balance` as free available INR and `locked_balance` as margin in open positions
                    avail = bal
                    total = round(bal + locked, 2)
                return {
                    "total_wallet_inr": total,
                    "available_margin_inr": round(avail, 2),
                    "locked_margin_inr": round(locked, 2),
                }
        return {"total_wallet_inr": 0.0, "available_margin_inr": 0.0, "locked_margin_inr": 0.0}

    def get_active_positions(self, margin_currency: str = "INR") -> List[Dict[str, Any]]:
        """Fetch all open Futures positions from CoinDCX."""
        data = self._signed_post(
            "/exchange/v1/derivatives/futures/positions",
            {"page": "1", "size": "50", "margin_currency_short_name": [margin_currency]},
        )
        rows = data if isinstance(data, list) else data.get("positions", []) if isinstance(data, dict) else []
        active = []
        for p in rows:
            active_pos = float(p.get("active_pos") or 0.0)
            if abs(active_pos) > 0:
                active.append(p)
        return active

    def place_market_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        leverage: float,
        sl_price: Optional[float] = None,
        tp_price: Optional[float] = None,
        margin_currency: str = "INR",
    ) -> Dict[str, Any]:
        """Place a CoinDCX Futures market order with optional SL/TP."""
        pair = symbol_to_coindcx_pair(symbol)
        fmt_q = self.format_qty_price(pair, qty)["qty"]
        order: Dict[str, Any] = {
            "side": "buy" if side.upper() in ("LONG", "BUY") else "sell",
            "pair": pair,
            "order_type": "market_order",
            "total_quantity": fmt_q,
            "leverage": int(round(float(leverage))),
            "notification": "no_notification",
            "time_in_force": "good_till_cancel",
            "hidden": False,
            "post_only": False,
            "margin_currency_short_name": margin_currency,
        }
        if sl_price and sl_price > 0:
            order["stop_loss_price"] = self.format_qty_price(pair, fmt_q, sl_price)["price"]
        if tp_price and tp_price > 0:
            order["take_profit_price"] = self.format_qty_price(pair, fmt_q, tp_price)["price"]
        return self._signed_post("/exchange/v1/derivatives/futures/orders/create", {"order": order})

    def update_position_sl_tp(
        self,
        exchange_position_id: str,
        pair: str,
        sl_price: Optional[float] = None,
        tp_price: Optional[float] = None,
    ) -> Any:
        """Update SL/TP on an open CoinDCX Futures position (e.g. BE Lock / TP40)."""
        body: Dict[str, Any] = {"id": str(exchange_position_id)}
        if sl_price and sl_price > 0:
            fmt_sl = self.format_qty_price(pair, 1.0, sl_price)["price"]
            body["stop_loss"] = {"stop_price": str(fmt_sl), "order_type": "stop_market"}
        if tp_price and tp_price > 0:
            fmt_tp = self.format_qty_price(pair, 1.0, tp_price)["price"]
            body["take_profit"] = {"stop_price": str(fmt_tp), "order_type": "take_profit_market"}
        return self._signed_post("/exchange/v1/derivatives/futures/positions/create_tpsl", body)

    def exit_position(self, exchange_position_id: str) -> Any:
        """Immediately market-close an open CoinDCX Futures position."""
        return self._signed_post(
            "/exchange/v1/derivatives/futures/positions/exit",
            {"id": str(exchange_position_id)},
        )

    def get_position_transactions(self, pair: str, limit: int = 20, exit_side: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetch recent filled Futures orders for a pair to resolve exact CoinDCX close price & order_type."""
        pair_norm = symbol_to_coindcx_pair(pair)
        sides = [exit_side.lower()] if exit_side else ["buy", "sell"]
        matched: List[Dict[str, Any]] = []
        for s in sides:
            try:
                data = self._signed_post(
                    "/exchange/v1/derivatives/futures/orders",
                    {"status": "filled", "side": s, "page": "1", "size": str(limit), "margin_currency_short_name": ["INR"]},
                )
                rows = data if isinstance(data, list) else data.get("orders", []) if isinstance(data, dict) else []
                for o in rows:
                    if str(o.get("pair", "")).upper() == pair_norm:
                        matched.append(o)
            except Exception:
                pass
        matched.sort(key=lambda x: int(x.get("updated_at") or x.get("created_at") or 0), reverse=True)
        return matched[:limit]
