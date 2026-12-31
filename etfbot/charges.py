"""Every rupee a trade costs: Groww charges, government charges and the tax on the profit.

Rates (Groww, NSE, delivery/CNC; checked Dec 2026; change them in config.yaml if Groww changes):
- Brokerage: lower of Rs 20 or 0.1% of the order value, minimum Rs 5 (never more than 2.5%).
- STT: 0.001% on the SELL side for equity ETFs. None for gold, silver, international and liquid ETFs.
- Stamp duty: 0.015% on BUY.
- NSE transaction charge 0.00297%, SEBI fee 0.0001%, IPFT 0.0001% on both sides.
- DP charge on each SELL: Rs 16.5 (Groww) + Rs 3.5 (depository) per ETF per day; Rs 0 if under Rs 100.
- GST 18% on brokerage, exchange, SEBI, IPFT and DP charges (not on STT or stamp duty).

Tax on the gain (estimate; your actual tax depends on your whole income):
- Equity ETFs: 20% if held 12 months or less, 12.5% after that on gains above Rs 1.25 lakh a year.
- Gold, silver and international ETFs: your slab rate if held 12 months or less, 12.5% after that.
- Liquid/debt ETFs: your slab rate.
- Plus 4% health and education cess. Losses pay no tax here (they could reduce other tax).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

TAX_CLASSES = ("equity", "gold", "international", "debt")


def tax_class_for(role: str | None = None, category: str | None = None) -> str:
    c = (category or "").lower()
    if c in ("gold", "silver"):
        return "gold"
    if c == "international":
        return "international"
    if c in ("liquid", "debt"):
        return "debt"
    if c:
        return "equity"
    return {"gold": "gold", "safe": "debt"}.get((role or "").lower(), "equity")


def order_charges(side: str, value: float, tax_class: str, c) -> dict:
    """Charges for one order. `c` is the config's Charges section."""
    value = max(0.0, float(value))
    if value <= 0:
        return {k: 0.0 for k in ("brokerage", "stt", "stamp", "exchange", "sebi", "ipft", "dp", "gst", "total")}
    brokerage = min(c.brokerage_max, value * c.brokerage_pct / 100)
    brokerage = max(brokerage, min(c.brokerage_min, value * 2.5 / 100))
    stt = value * c.stt_sell_equity_etf_pct / 100 if (side == "SELL" and tax_class == "equity") else 0.0
    stamp = value * c.stamp_buy_pct / 100 if side == "BUY" else 0.0
    exchange = value * c.exchange_pct / 100
    sebi = value * c.sebi_pct / 100
    ipft = value * c.ipft_pct / 100
    dp = c.dp_per_sell if (side == "SELL" and value >= 100) else 0.0
    gst = (brokerage + exchange + sebi + ipft + dp) * c.gst_pct / 100
    out = {"brokerage": brokerage, "stt": stt, "stamp": stamp, "exchange": exchange, "sebi": sebi,
           "ipft": ipft, "dp": dp, "gst": gst}
    out = {k: round(v, 2) for k, v in out.items()}
    out["total"] = round(sum(out.values()), 2)
    return out


@dataclass
class Lot:
    bought: date
    qty: int
    unit_cost: float     # price + buy charges per unit


def lots_from_trades(rows: list[dict], symbol: str) -> list[Lot]:
    """FIFO lots still held, built from the bot's own filled trades."""
    lots: list[Lot] = []
    for r in rows:
        if r.get("symbol") != symbol or not _filled(r):
            continue
        qty = int(float(r.get("qty") or 0))
        if qty <= 0:
            continue
        price = float(r.get("limit_price") or 0)
        if r.get("side") == "BUY":
            ch = float(r.get("charges") or 0)
            lots.append(Lot(date.fromisoformat(r["date"]), qty, price + ch / qty))
        else:
            left = qty
            while left > 0 and lots:
                take = min(left, lots[0].qty)
                lots[0].qty -= take
                left -= take
                if lots[0].qty == 0:
                    lots.pop(0)
    return lots


def _filled(r: dict) -> bool:
    st = str(r.get("status", "")).upper()
    return not st.startswith("UPDATE") and not any(x in st for x in ("REJECT", "FAIL", "CANCEL", "ERROR", "NOT SENT", "EXPIRED"))


def fy_of(d: date) -> str:
    start = d.year if d.month >= 4 else d.year - 1
    return f"FY{start}-{str(start + 1)[-2:]}"


def sell_estimate(qty: int, price: float, lots: list[Lot], today: date, tax_class: str, c, t,
                  ltcg_used: float = 0.0, fallback_unit_cost: float | None = None) -> dict:
    """What selling `qty` units at `price` leaves you after every charge and the tax.
    `c` = Charges config, `t` = Tax config. Units not covered by known lots use fallback_unit_cost (treated as short-term)."""
    qty = int(qty)
    proceeds = qty * price
    ch = order_charges("SELL", proceeds, tax_class, c)
    sell_cost_per_unit = (ch["total"] - ch["stt"]) / qty if qty else 0.0   # STT is not a deductible expense
    left, used = qty, []
    for lot in lots:
        if left <= 0:
            break
        take = min(left, lot.qty)
        used.append((lot.bought, take, lot.unit_cost))
        left -= take
    if left > 0:
        used.append((today, left, fallback_unit_cost if fallback_unit_cost is not None else price))
    cost = sum(q * u for _, q, u in used)
    st_gain = lt_gain = 0.0
    for bought, q, u in used:
        g = q * (price - u - sell_cost_per_unit)
        if (today - bought).days > 365 and tax_class != "debt":
            lt_gain += g
        else:
            st_gain += g
    slab = t.slab_rate_pct / 100
    st_rate = (t.stcg_equity_pct / 100) if tax_class == "equity" else slab
    lt_rate = (t.ltcg_pct / 100)
    taxable_lt = lt_gain
    exempt_used = 0.0
    if tax_class == "equity" and lt_gain > 0:
        room = max(0.0, t.ltcg_exemption - ltcg_used)
        exempt_used = min(room, lt_gain)
        taxable_lt = lt_gain - exempt_used
    gain = st_gain + lt_gain
    tax = (max(0.0, st_gain) * st_rate + max(0.0, taxable_lt) * lt_rate) * (1 + t.cess_pct / 100) if gain > 0 else 0.0
    net = proceeds - ch["total"] - tax - cost
    return {"qty": qty, "price": round(price, 4), "proceeds": round(proceeds, 2), "charges": ch, "cost": round(cost, 2),
            "gain": round(gain, 2), "st_gain": round(st_gain, 2), "lt_gain": round(lt_gain, 2), "exempt_used": round(exempt_used, 2),
            "tax": round(tax, 2), "net_profit": round(net, 2), "net_pct": round(net / cost * 100, 3) if cost else 0.0}


def price_for_net_profit(target_pct: float, qty: int, lots: list[Lot], today: date, tax_class: str, c, t,
                         ltcg_used: float = 0.0, fallback_unit_cost: float | None = None, guess: float = 100.0) -> float | None:
    """Lowest price at which selling all `qty` units leaves at least target_pct net profit after charges and tax."""
    if qty <= 0:
        return None
    f = lambda p: sell_estimate(qty, p, lots, today, tax_class, c, t, ltcg_used, fallback_unit_cost)["net_pct"]
    lo, hi = max(0.01, guess * 0.2), max(guess * 2, 1.0)
    while f(hi) < target_pct and hi < guess * 100:
        hi *= 2
    if f(hi) < target_pct:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) >= target_pct:
            hi = mid
        else:
            lo = mid
    return round(hi + 0.005, 2)
