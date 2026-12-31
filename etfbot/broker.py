"""Brokers: PaperBroker (pretend trades, no money moves) and GrowwBroker (real orders through the Groww Trade API)."""
from __future__ import annotations

from . import env
from .config import Config
from .state import State
from .strategy import Intent


class PaperBroker:
    """Simulates fills at the limit price, charging Groww's real delivery charges (see charges.py)."""

    mode = "paper"

    def __init__(self, cfg: Config, state: State):
        from .trader import tax_classes
        self.cfg = cfg
        self.state = state
        self.classes = tax_classes(cfg)
        if state.paper_cash is None:
            state.paper_cash = float(cfg.paper.starting_cash)

    def holdings(self) -> dict[str, int]:
        return {s: int(h["qty"]) for s, h in self.state.paper_holdings.items() if h["qty"] > 0}

    def avg_prices(self) -> dict[str, float]:
        return {s: float(h["avg"]) for s, h in self.state.paper_holdings.items() if h["qty"] > 0}

    def cash(self) -> float:
        return float(self.state.paper_cash)

    def place(self, it: Intent) -> dict:
        from .charges import order_charges
        h = self.state.paper_holdings.setdefault(it.symbol, {"qty": 0, "avg": 0.0})
        if it.side == "SELL":
            it.qty = min(it.qty, h["qty"])
            if it.qty <= 0:
                return {"status": "REJECTED", "order_id": "", "note": "nothing to sell", "charges": None}
        ch = order_charges(it.side, it.value, self.classes.get(it.symbol, "equity"), self.cfg.charges)
        if it.side == "BUY":
            if it.value + ch["total"] > self.state.paper_cash + 1e-6:
                return {"status": "REJECTED", "order_id": "", "note": "not enough paper cash", "charges": None}
            new_qty = h["qty"] + it.qty
            h["avg"] = round((h["qty"] * h["avg"] + it.value) / new_qty, 4)
            h["qty"] = new_qty
            self.state.paper_cash = round(self.state.paper_cash - it.value - ch["total"], 2)
        else:
            h["qty"] -= it.qty
            self.state.paper_cash = round(self.state.paper_cash + it.value - ch["total"], 2)
        return {"status": "FILLED (paper)", "order_id": "", "note": "", "charges": ch}

    def order_status(self, order_id: str) -> dict:
        return {"status": "FILLED (paper)", "filled_qty": None, "note": ""}


class GrowwBroker:
    """Real orders: NSE, cash segment, delivery (CNC), limit orders valid for the day."""

    mode = "live"

    def __init__(self):
        try:
            import pyotp
            from growwapi import GrowwAPI
        except ImportError as exc:
            raise RuntimeError("Install the requirements first: pip install -r requirements.txt") from exc
        api_key = env.get("GROWW_API_KEY")
        totp_secret = env.get("GROWW_TOTP_SECRET")
        token = GrowwAPI.get_access_token(api_key=api_key, totp=pyotp.TOTP(totp_secret).now())
        self.g = GrowwAPI(token)

    def profile(self) -> dict:
        return self.g.get_user_profile(timeout=15)

    def _holdings_raw(self) -> list[dict]:
        resp = self.g.get_holdings_for_user(timeout=15)
        return resp.get("holdings", []) if isinstance(resp, dict) else list(resp or [])

    def holdings(self) -> dict[str, int]:
        out = {}
        for h in self._holdings_raw():
            qty = int(float(h.get("quantity") or 0))
            if qty > 0:
                out[str(h.get("trading_symbol", "")).upper()] = qty
        return out

    def avg_prices(self) -> dict[str, float]:
        return {str(h.get("trading_symbol", "")).upper(): float(h.get("average_price") or 0) for h in self._holdings_raw()}

    def cash(self) -> float:
        m = self.g.get_available_margin_details(timeout=15)
        return float(m["equity_margin_details"]["cnc_balance_available"])

    def place(self, it: Intent) -> dict:
        g = self.g
        resp = g.place_order(
            trading_symbol=it.symbol,
            quantity=int(it.qty),
            validity=g.VALIDITY_DAY,
            exchange=g.EXCHANGE_NSE,
            segment=g.SEGMENT_CASH,
            product=g.PRODUCT_CNC,
            order_type=g.ORDER_TYPE_LIMIT,
            transaction_type=g.TRANSACTION_TYPE_BUY if it.side == "BUY" else g.TRANSACTION_TYPE_SELL,
            price=float(it.limit_price),
            timeout=15,
        )
        return {"status": resp.get("order_status", "SENT"), "order_id": resp.get("groww_order_id", ""),
                "note": resp.get("remark", "")}

    def order_status(self, order_id: str) -> dict:
        r = self.g.get_order_status(segment=self.g.SEGMENT_CASH, groww_order_id=order_id, timeout=15)
        return {"status": r.get("order_status", ""), "filled_qty": r.get("filled_quantity"), "note": r.get("remark", "")}
