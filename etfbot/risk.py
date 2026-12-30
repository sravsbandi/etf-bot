"""Safety limits applied to every plan before any order goes out."""
from __future__ import annotations

import math
from datetime import date

import pandas as pd

from .config import Config
from .strategy import Intent


def check(cfg: Config, intents: list[Intent], closes: dict[str, pd.Series], cash: float,
          holdings: dict[str, int]) -> tuple[list[Intent], list[str]]:
    r = cfg.risk
    notes: list[str] = []
    ok: list[Intent] = []

    # Sells first (they never spend cash), then buys.
    ordered = [i for i in intents if i.side == "SELL"] + [i for i in intents if i.side == "BUY"]
    spend_left = min(r.max_daily_spend, max(0.0, cash - r.min_cash_reserve))

    for it in ordered:
        if len(ok) >= r.max_orders_per_run:
            notes.append(f"Order limit ({r.max_orders_per_run} per run) reached; {it.symbol} {it.side} skipped.")
            continue
        c = closes[it.symbol]
        if len(c) >= 2:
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
                notes.append(f"{it.symbol}: no budget left today (cash ₹{cash:,.0f}, daily limit ₹{r.max_daily_spend:,.0f}); skipped.")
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
