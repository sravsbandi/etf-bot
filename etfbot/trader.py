"""Profit-aware trading decisions on top of the investing rules.

- Take profit: sell a holding once selling it would leave at least `take_profit_pct` net profit,
  after every charge and the tax on the gain.
- Buy back: money from a profit sale waits to buy the same ETF back after it falls `rebuy_dip_pct`
  below the sale price; after `rebuy_max_days` it joins the next SIP instead.
- Carry over: buys the risk checks postponed are tried again on the next trading day.
- Charges check: a buy whose charges would be more than `max_buy_charge_pct` of it is skipped
  (the money waits and the next SIP buys a bigger, cheaper lot).
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import yaml

from .charges import fy_of, lots_from_trades, order_charges, price_for_net_profit, sell_estimate, tax_class_for
from .config import Config
from .strategy import Intent


def effective_target(cfg: Config) -> float | None:
    """The take-profit target in use: your setting, or with take_profit_auto the one that did best in the
    10-year test (None = holding did best, so don't sell for profit)."""
    tr = cfg.trading
    if not tr.take_profit:
        return None
    if not tr.take_profit_auto:
        return tr.take_profit_pct
    try:
        import json
        t = json.loads((cfg.state_path / "timing.json").read_text(encoding="utf-8")).get("take_profit", {})
        grid = {float(k): v for k, v in (t.get("target_grid") or {}).items()}
        if not grid:
            return tr.take_profit_pct
        best = max(grid, key=grid.get)
        return None if t.get("hold_final", 0) >= grid[best] else best
    except Exception:
        return tr.take_profit_pct


def tax_classes(cfg: Config) -> dict[str, str]:
    out = {e.symbol: tax_class_for(role=e.role) for e in cfg.etfs}
    path = Path(cfg.picker.universe_file)
    path = path if path.is_absolute() else cfg.base_dir / path
    try:
        for it in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            sym = str(it["symbol"]).strip().upper()
            out.setdefault(sym, tax_class_for(category=it.get("category")))
    except Exception:
        pass
    return out


def roles(cfg: Config) -> dict[str, str]:
    return {e.symbol: e.role for e in cfg.etfs}


def position_check(cfg: Config, symbol: str, qty: int, price: float, rows: list[dict], today: date, state,
                   tclass: str, avg: float | None = None, target: float | None = -1) -> dict:
    """Net result of selling the whole position now, and the price that would reach the take-profit target."""
    lots = lots_from_trades(rows, symbol)
    used = state.ltcg_used.get(fy_of(today), 0.0)
    est = sell_estimate(qty, price, lots, today, tclass, cfg.charges, cfg.tax, used, avg)
    target = effective_target(cfg) if target == -1 else target
    trig = price_for_net_profit(target, qty, lots, today, tclass, cfg.charges, cfg.tax, used, avg, guess=price) if target else None
    est["trigger"] = trig
    est["to_trigger_pct"] = round((trig / price - 1) * 100, 2) if trig else None
    return est


def take_profit_intents(cfg: Config, today: date, holdings: dict[str, int], prices: dict[str, float], rows: list[dict],
                        state, avg: dict[str, float], conditional: bool, picks: set[str]) -> tuple[list[Intent], list[str]]:
    """conditional=True (watch mode): one SELL per holding with a trigger price; the watcher sells only if it is reached.
    conditional=False (one-shot run): SELL only holdings already past the target."""
    tr = cfg.trading
    out, notes = [], []
    target = effective_target(cfg)
    if tr.take_profit and tr.take_profit_auto and target is None:
        notes.append("Take profit (auto): over the last 10 years, holding beat every profit target after charges and tax, so nothing is sold for profit.")
    if not target and tr.stop_loss_pct <= 0:
        return out, notes
    rl, tc = roles(cfg), tax_classes(cfg)
    buf = cfg.risk.limit_buffer_pct / 100
    for sym, qty in sorted(holdings.items()):
        if qty <= 0 or sym not in prices or (sym not in rl and sym not in picks):
            continue
        if rl.get(sym) in tr.take_profit_skip_roles:
            continue
        p = prices[sym]
        chk = position_check(cfg, sym, qty, p, rows, today, state, tc.get(sym, "equity"), avg.get(sym), target)
        trig = chk["trigger"]
        bucket = "pick" if sym in picks else "core"
        why = f"take profit ≥{target:g}% after charges and tax" if target else ""
        if not trig:
            trig = None
        if trig is None:
            pass
        elif conditional:
            out.append(Intent(sym, "SELL", qty * trig, why, qty, round(trig, 2), p, bucket=bucket, trigger=trig, kind="takeprofit"))
        elif p >= trig:
            lp = round(p * (1 - buf), 2)
            if lp >= trig:
                out.append(Intent(sym, "SELL", qty * lp, why, qty, lp, p, bucket=bucket, trigger=trig, kind="takeprofit"))
                notes.append(f"{sym}: selling all {qty} units would leave ₹{chk['net_profit']:,.0f} "
                             f"({chk['net_pct']:+.1f}%) after ₹{chk['charges']['total']:,.0f} charges and ≈₹{chk['tax']:,.0f} tax.")
        if tr.stop_loss_pct > 0 and chk["net_pct"] <= -tr.stop_loss_pct and not any(i.symbol == sym for i in out):
            lp = round(p * (1 - buf), 2)
            out.append(Intent(sym, "SELL", qty * lp, f"stop loss: {chk['net_pct']:.1f}% after costs", qty, lp, p,
                              bucket=bucket, kind="stoploss"))
    return out, notes


def rebuy_intents(cfg: Config, today: date, prices: dict[str, float], state) -> tuple[list[Intent], list[str]]:
    tr = cfg.trading
    out, notes = [], []
    buf = cfg.risk.limit_buffer_pct / 100
    for sym, r in list(state.redeploy.items()):
        p = prices.get(sym)
        age = (today - date.fromisoformat(r["date"])).days
        if p and p <= r["sell_price"] * (1 - tr.rebuy_dip_pct / 100):
            lp = round(p * (1 + buf), 2)
            q = math.floor(r["amount"] / lp)
            if q > 0:
                out.append(Intent(sym, "BUY", r["amount"], f"buy back {(1 - p / r['sell_price']) * 100:.1f}% below the sale price",
                                  q, lp, p, kind="rebuy"))
                continue
        if age >= tr.rebuy_max_days:
            state.extra_sip = round(state.extra_sip + r["amount"], 2)
            notes.append(f"{sym}: no {tr.rebuy_dip_pct:g}% dip after the profit sale in {age} days; ₹{r['amount']:,.0f} joins the next SIP.")
            del state.redeploy[sym]
        elif p:
            notes.append(f"{sym}: ₹{r['amount']:,.0f} waits to buy back at ₹{r['sell_price'] * (1 - tr.rebuy_dip_pct / 100):,.2f} or lower.")
    return out, notes


CARRY_MAX_DAYS = 7


def carry_intents(cfg: Config, prices: dict[str, float], state, today: date | None = None) -> tuple[list[Intent], list[str]]:
    out, notes = [], []
    buf = cfg.risk.limit_buffer_pct / 100
    keep = []
    for c in state.carry:
        if today and (today - date.fromisoformat(c["since"])).days > CARRY_MAX_DAYS:
            notes.append(f"{c['symbol']}: postponed buy of ₹{c['amount']:,.0f} dropped after {CARRY_MAX_DAYS} days; the money stays as cash.")
            continue
        keep.append(c)
    state.carry = keep
    for c in state.carry:
        p = prices.get(c["symbol"])
        if not p:
            continue
        lp = round(p * (1 + buf), 2)
        q = math.floor(c["amount"] / lp)
        if q == 0 and c["amount"] >= 0.97 * lp:
            q = 1                      # within 3% of one unit: buy it rather than wait forever
        if q > 0:
            out.append(Intent(c["symbol"], "BUY", c["amount"], f"{c['reason']} (postponed on {c['since']})", q, lp, p,
                              bucket=c.get("bucket", "core"), kind="carry"))
    return out, notes


def charge_filter(cfg: Config, intents: list[Intent]) -> tuple[list[Intent], list[str]]:
    tc = tax_classes(cfg)
    keep, notes = [], []
    for it in intents:
        if it.side == "BUY" and it.kind not in ("carry", "rebuy"):
            ch = order_charges("BUY", it.qty * it.limit_price, tc.get(it.symbol, "equity"), cfg.charges)
            pct = ch["total"] / max(1.0, it.qty * it.limit_price) * 100
            if pct > cfg.trading.max_buy_charge_pct:
                notes.append(f"{it.symbol}: a ₹{it.qty * it.limit_price:,.0f} buy would cost ₹{ch['total']:,.2f} in charges ({pct:.2f}%), "
                             f"more than {cfg.trading.max_buy_charge_pct:g}%; the money waits for a bigger order.")
                continue
        keep.append(it)
    return keep, notes
