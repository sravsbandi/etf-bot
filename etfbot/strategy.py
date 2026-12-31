"""The investing rules. Pure logic: takes prices and holdings, returns what to buy or sell.

Rules (each can be switched off in config.yaml):
1. Monthly SIP     - on the first run on/after sip.day_of_month, invest sip.amount.
                     The money goes to the ETFs that are furthest below their target weight,
                     so buying alone slowly rebalances the portfolio (no selling, no tax).
2. Trend filter    - an equity ETF trading below its long moving average (default 200 days) gets
                     no new SIP money; its share goes to the 'safe' ETF(s) instead, or stays as cash.
3. Dip top-up      - if an equity ETF falls dip_pct below its short moving average (default 50 days)
                     while still above the long average, buy an extra dip_topup.amount
                     (limited per month, with a gap between top-ups).
4. Rebalance sells - only if rebalance.allow_sell is true: on SIP day, sell ETFs that are more than
                     band_pct above target weight. Off by default because selling creates tax.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from .config import Config
from .state import State

CASH = "__CASH__"


@dataclass
class Intent:
    symbol: str
    side: str            # BUY or SELL
    amount: float        # rupees
    reason: str
    qty: int = 0
    limit_price: float = 0.0
    ref_price: float = 0.0
    bucket: str = "core"     # core (your ETFs) or pick (chosen by the ranking model)
    trigger: float = 0.0     # SELL only if the price reaches this (take-profit); 0 = no condition
    kind: str = ""           # sip, dip, pick, takeprofit, rebuy, carry, rebalance

    @property
    def value(self) -> float:
        return round(self.qty * self.limit_price, 2)


@dataclass
class Plan:
    intents: list[Intent] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    sip_due: bool = False
    dip_symbol: str | None = None


def sma(series: pd.Series, days: int) -> float | None:
    if len(series) < days:
        return None
    return float(series.iloc[-days:].mean())


def allocate(money: float, values: dict[str, float], weights: dict[str, float]) -> dict[str, float]:
    """Split new money so holdings move toward target weights (buy-only)."""
    if money <= 0:
        return {}
    total = sum(values.get(s, 0.0) for s in weights) + money
    gaps = {s: max(0.0, total * w - values.get(s, 0.0)) for s, w in weights.items()}
    gap_sum = sum(gaps.values())
    if gap_sum <= 0:
        wsum = sum(weights.values()) or 1
        return {s: money * w / wsum for s, w in weights.items() if w > 0}
    return {s: money * g / gap_sum for s, g in gaps.items() if g > 0}


def _month(d: date) -> str:
    return d.strftime("%Y-%m")


def decide(cfg: Config, today: date, closes: dict[str, pd.Series], holdings: dict[str, int], state: State,
           sip_amount: float | None = None, allow_dip: bool = True) -> Plan:
    plan = Plan()
    price = {s: float(c.iloc[-1]) for s, c in closes.items()}
    values = {e.symbol: holdings.get(e.symbol, 0) * price[e.symbol] for e in cfg.etfs}
    weights = {e.symbol: e.weight for e in cfg.etfs}

    # --- trend filter: which equity ETFs are in a downtrend
    downtrend = set()
    long_ma = {}
    for e in cfg.etfs:
        long_ma[e.symbol] = sma(closes[e.symbol], cfg.trend_filter.ma_days)
        if cfg.trend_filter.enabled and e.role == "equity":
            if long_ma[e.symbol] is None:
                plan.notes.append(f"{e.symbol}: not enough price history for the {cfg.trend_filter.ma_days}-day average; trend filter skipped.")
            elif price[e.symbol] < long_ma[e.symbol]:
                downtrend.add(e.symbol)

    eff = dict(weights)
    if downtrend:
        moved = sum(eff[s] for s in downtrend)
        for s in downtrend:
            eff[s] = 0.0
        safe = {e.symbol: e.weight for e in cfg.etfs if e.role == "safe" and e.weight > 0}
        if safe:
            ssum = sum(safe.values())
            for s, w in safe.items():
                eff[s] += moved * w / ssum
            target_txt = ", ".join(safe)
        else:
            eff[CASH] = moved
            target_txt = "cash (no 'safe' ETF set)"
        plan.notes.append(f"Below {cfg.trend_filter.ma_days}-day average: {', '.join(sorted(downtrend))}. Their SIP share goes to {target_txt}.")

    sells: dict[str, float] = {}
    plan.sip_due = (cfg.sip.enabled and today.day >= cfg.sip.day_of_month and state.last_sip_month != _month(today))

    # --- rebalance sells (optional, SIP day only)
    if plan.sip_due and cfg.rebalance.allow_sell:
        total = sum(values.values())
        if total > 0:
            for s, v in values.items():
                drift = (v / total - eff.get(s, 0.0)) * 100
                if drift > cfg.rebalance.band_pct:
                    sells[s] = v - total * eff.get(s, 0.0)
                    plan.notes.append(f"{s} is {drift:.1f}% above target weight: selling about ₹{sells[s]:,.0f}.")

    buf = cfg.risk.limit_buffer_pct / 100
    buy_lp = {s: round(price[s] * (1 + buf), 2) for s in price}
    buys: dict[str, dict] = {}   # symbol -> {"amount", "qty", "why"}

    def add(sym: str, amount: float, qty: int, why: str) -> None:
        b = buys.setdefault(sym, {"amount": 0.0, "qty": 0, "why": []})
        b["amount"] += amount
        b["qty"] += qty
        b["why"].append(why)

    # --- monthly SIP (whole units; leftover rupees buy extra units where they fit)
    if plan.sip_due:
        after_sell = {s: values[s] - sells.get(s, 0.0) for s in values}
        after_sell[CASH] = 0.0
        sip_total = cfg.sip.amount if sip_amount is None else sip_amount
        alloc = allocate(sip_total, after_sell, eff)
        kept = alloc.pop(CASH, 0.0)
        if kept:
            plan.notes.append(f"₹{kept:,.0f} of the SIP is kept as cash (trend filter).")
        qty = {s: math.floor(a / buy_lp[s]) for s, a in alloc.items()}
        left = sip_total - kept - sum(qty[s] * buy_lp[s] for s in qty)
        pools = [list(alloc), [s for s, w in eff.items() if w > 0 and s != CASH]]
        for pool in pools:
            while True:
                fits = [s for s in pool if buy_lp[s] <= left + 1e-9]
                if not fits:
                    break
                pick = max(fits, key=lambda s: alloc.get(s, 0.0) - qty.get(s, 0) * buy_lp[s])
                qty[pick] = qty.get(pick, 0) + 1
                left -= buy_lp[pick]
        for s, q in qty.items():
            if q > 0:
                add(s, alloc.get(s, 0.0), q, "SIP")
            else:
                plan.notes.append(f"{s}: its SIP share is less than one unit (₹{buy_lp[s]:,.2f}); skipped this month.")
        if left >= 1:
            plan.notes.append(f"₹{left:,.0f} of the SIP stays as cash (too small for another unit).")

    # --- dip top-up
    d = cfg.dip_topup
    if d.enabled and not allow_dip:
        plan.notes.append("Dip top-ups paused today by the news brake.")
    if d.enabled and allow_dip:
        count = state.dip_count if state.dip_month == _month(today) else 0
        best, best_drop = None, 0.0
        for e in cfg.etfs:
            if e.role != "equity" or e.symbol in downtrend:
                continue
            short = sma(closes[e.symbol], d.ma_days)
            if short is None or (cfg.trend_filter.enabled and long_ma[e.symbol] is None):
                continue
            drop = (1 - price[e.symbol] / short) * 100
            last = state.dip_last.get(e.symbol)
            gap_ok = last is None or (today - date.fromisoformat(last)).days >= d.min_gap_days
            if drop >= d.dip_pct and gap_ok and drop > best_drop:
                best, best_drop = e.symbol, drop
        if best:
            if count >= d.max_per_month:
                plan.notes.append(f"{best} is {best_drop:.1f}% below its {d.ma_days}-day average, but this month's dip top-ups ({d.max_per_month}) are used up.")
            else:
                q = math.floor(d.amount / buy_lp[best])
                if q > 0:
                    add(best, d.amount, q, f"dip {best_drop:.1f}%")
                    plan.dip_symbol = best
                else:
                    plan.notes.append(f"{best}: dip top-up ₹{d.amount:,.0f} is less than one unit; skipped.")

    for s, amt in sells.items():
        lp = round(price[s] * (1 - buf), 2)
        q = min(holdings.get(s, 0), math.floor(amt / lp)) if lp > 0 else 0
        if q > 0:
            plan.intents.append(Intent(s, "SELL", amt, "rebalance", q, lp, price[s]))
    for s, b in buys.items():
        plan.intents.append(Intent(s, "BUY", b["amount"], " + ".join(b["why"]), b["qty"], buy_lp[s], price[s]))
    return plan
