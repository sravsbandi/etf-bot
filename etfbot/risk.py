"""Safety limits applied to every plan before any order goes out."""
from __future__ import annotations

import math
from datetime import date

import pandas as pd

from .config import Config
from .strategy import Intent


def week_spent(rows: list[dict], today: date) -> float:
    """Money already invested this week (Monday to today) by filled buys."""
    monday = today.toordinal() - today.weekday()
    total = 0.0
    for row in rows:
        st = str(row.get("status", "")).upper()
        if row.get("side") != "BUY" or st.startswith("UPDATE") or any(x in st for x in ("REJECT", "FAIL", "CANCEL", "ERROR", "NOT SENT")):
            continue
        try:
            d = date.fromisoformat(row["date"])
        except Exception:
            continue
        if monday <= d.toordinal() <= today.toordinal():
            total += float(row.get("value") or 0)
    return total


def check(cfg: Config, intents: list[Intent], closes: dict[str, pd.Series], cash: float,
          holdings: dict[str, int], spent_this_week: float = 0.0) -> tuple[list[Intent], list[str]]:
    r = cfg.risk
    notes: list[str] = []
    ok: list[Intent] = []

    # Sells first (they never spend cash), then buys.
    ordered = [i for i in intents if i.side == "SELL"] + [i for i in intents if i.side == "BUY"]
    week_left = max(0.0, r.max_weekly_spend - spent_this_week)
    spend_left = min(r.max_daily_spend, week_left, max(0.0, cash - r.min_cash_reserve))
    if any(i.side == "BUY" for i in intents) and week_left < r.max_daily_spend:
        notes.append(f"Weekly limit: ₹{spent_this_week:,.0f} of ₹{r.max_weekly_spend:,.0f} already invested this week; "
                     f"up to ₹{week_left:,.0f} more can be bought.")

    for it in ordered:
        if len(ok) >= r.max_orders_per_run:
            notes.append(f"Order limit ({r.max_orders_per_run} per run) reached; {it.symbol} {it.side} skipped.")
            continue
        c = closes.get(it.symbol)
        if c is not None and len(c) >= 2:
            jump = abs(c.iloc[-1] / c.iloc[-2] - 1) * 100
            if jump > r.max_price_jump_pct:
                notes.append(f"{it.symbol} moved {jump:.1f}% since the last close (limit {r.max_price_jump_pct}%); skipped as a possible data error.")
                continue
        if it.side == "SELL":
            it.qty = min(it.qty, holdings.get(it.symbol, 0))
            if it.qty <= 0:
                notes.append(f"{it.symbol}: nothing to sell.")
                continue
            ok.append(it)
            continue
        cap_qty = math.floor(min(r.max_order_value, spend_left) / it.limit_price)
        if cap_qty < it.qty:
            if cap_qty <= 0:
                notes.append(f"{it.symbol}: no budget left (cash ₹{cash:,.0f}, daily limit ₹{r.max_daily_spend:,.0f}, "
                             f"weekly limit ₹{r.max_weekly_spend:,.0f}); skipped.")
                continue
            notes.append(f"{it.symbol}: reduced from {it.qty} to {cap_qty} units to stay within limits.")
            it.qty = cap_qty
        spend_left -= it.value
        ok.append(it)
    return ok, notes


def market_open_check(today: date, closes: dict[str, pd.Series]) -> str | None:
    """Return a reason to skip today, or None if prices for today are present."""
    if today.weekday() >= 5:
        return "Weekend: market closed."
    stale = [s for s, c in closes.items() if len(c) == 0 or c.index[-1] != today]
    if stale:
        return f"No price for today for {', '.join(stale)} (market holiday, or prices not updated yet)."
    return None
