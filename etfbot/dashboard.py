"""Builds docs/data/dashboard.json: everything the dashboard page shows (metrics, holdings, analysis, history)."""
from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import asdict
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from .config import Config
from .data import PriceError, make_source
from .state import Store
from .strategy import CASH, allocate, sma

RUN_TIME = time(10, 30)


def _r(x, n=2):
    return None if x is None else round(float(x), n)


def _ret(c: pd.Series, days: int):
    if len(c) <= days:
        return None
    return (c.iloc[-1] / c.iloc[-1 - days] - 1) * 100


def _next_weekday(d: date) -> date:
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def next_run(now: datetime, at: time = RUN_TIME, until: time | None = None) -> datetime:
    """Next start of a run. With `until` (market watch), a watch in progress counts as now."""
    d = now.date()
    if d.weekday() < 5 and until and at <= now.time() < until:
        return now.replace(second=0, microsecond=0)
    if d.weekday() >= 5 or now.time() >= (until or at):
        d += timedelta(days=1)
    d = _next_weekday(d)
    return datetime.combine(d, at, tzinfo=now.tzinfo)


def next_sip(cfg: Config, today: date, last_sip_month: str | None) -> tuple[str | None, str]:
    if not cfg.sip.enabled:
        return None, "SIP is switched off"
    month = today.strftime("%Y-%m")
    if last_sip_month == month:
        y, m = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
        d = _next_weekday(date(y, m, cfg.sip.day_of_month))
        return d.isoformat(), f"Done for {today:%b %Y}"
    if today.day < cfg.sip.day_of_month:
        d = _next_weekday(date(today.year, today.month, cfg.sip.day_of_month))
        return d.isoformat(), f"Due on {d:%d %b}"
    return _next_weekday(today).isoformat(), "Due at the next run"


def read_trades(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_runs(path: Path, limit: int = 30) -> list[dict]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"^--- (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) ---$", text, flags=re.M)
    runs = []
    for i in range(1, len(parts) - 1, 2):
        body = parts[i + 1].strip()
        runs.append({"time": parts[i], "text": body,
                     "orders": body.count("✅"), "failed": body.count("❌"),
                     "mode": "live" if "· LIVE" in body else "paper", "dry_run": "DRY RUN" in body})
    return runs[-limit:][::-1]


def _filled(row: dict) -> bool:
    st = str(row.get("status", "")).upper()
    return not st.startswith("UPDATE") and not any(x in st for x in ("REJECT", "FAIL", "CANCEL", "ERROR"))


def value_series(trades: list[dict], closes: dict[str, pd.Series], start_cash: float, cost_pct: float) -> dict:
    rows = [t for t in trades if _filled(t)]
    if not rows:
        return {"dates": [], "value": [], "invested": [], "total": []}
    first = min(date.fromisoformat(t["date"]) for t in rows)
    all_dates = sorted({d for c in closes.values() for d in c.index if d >= first})
    frame = pd.DataFrame(closes).reindex(all_dates).ffill()
    qty: dict[str, int] = {}
    invested = 0.0
    cash = start_cash
    by_date: dict[date, list[dict]] = {}
    for t in rows:
        by_date.setdefault(date.fromisoformat(t["date"]), []).append(t)
    out = {"dates": [], "value": [], "invested": [], "total": []}
    for d in all_dates:
        for t in by_date.get(d, []):
            q, v = int(float(t["qty"])), float(t["value"])
            cost = float(t["charges"]) if t.get("charges") not in (None, "") else v * cost_pct / 100
            if t["side"] == "BUY":
                qty[t["symbol"]] = qty.get(t["symbol"], 0) + q
                invested += v
                cash -= v + cost
            else:
                qty[t["symbol"]] = qty.get(t["symbol"], 0) - q
                invested -= v
                cash += v - cost
        val = sum(q * float(frame.at[d, s]) for s, q in qty.items() if s in frame.columns and pd.notna(frame.at[d, s]))
        out["dates"].append(d.isoformat())
        out["value"].append(round(val, 2))
        out["invested"].append(round(invested, 2))
        out["total"].append(round(val + cash, 2))
    return out


def settings_snapshot(cfg: Config) -> dict:
    d = {k: asdict(getattr(cfg, k)) for k in ("sip", "trend_filter", "dip_topup", "rebalance", "risk", "paper", "alerts", "picker",
                                              "news", "charges", "tax", "trading")}
    d["etfs"] = [asdict(e) for e in cfg.etfs]
    d["live_trading_enabled"] = cfg.live_trading_enabled
    d["price_source"] = cfg.price_source
    return d


def _hhmm(s: str) -> time:
    h, m = str(s).split(":")
    return time(int(h), int(m))


def _load_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


def profit_view(cfg: Config, rows: list, trades: list, state, today: date) -> dict:
    """For each holding: what selling it now would leave after charges and tax, and the take-profit price."""
    from .trader import effective_target, position_check, roles, tax_classes
    rl, tc = roles(cfg), tax_classes(cfg)
    target = effective_target(cfg)
    tot = {"net": 0.0, "charges": 0.0, "tax": 0.0}
    for r in rows:
        if not r["units"] or not r["price"]:
            continue
        chk = position_check(cfg, r["symbol"], int(r["units"]), float(r["price"]), trades, today, state,
                             tc.get(r["symbol"], "equity"), r.get("avg_price") or None, target)
        applies = bool(target) and rl.get(r["symbol"]) not in cfg.trading.take_profit_skip_roles
        # "worth selling" reference: your take-profit % (even in Auto, to show when a sale would pay off), and break-even
        from .charges import fy_of, lots_from_trades, price_for_net_profit
        lots = lots_from_trades(trades, r["symbol"])
        used = state.ltcg_used.get(fy_of(today), 0.0)
        ref = cfg.trading.take_profit_pct
        args = (int(r["units"]), lots, today, tc.get(r["symbol"], "equity"), cfg.charges, cfg.tax, used, r.get("avg_price") or None)
        worth = price_for_net_profit(ref, *args, guess=float(r["price"]))
        even = price_for_net_profit(0.0, *args, guess=float(r["price"]))
        p_now = float(r["price"])
        r.update({"worth_pct": ref, "worth_price": worth, "worth_to_pct": round((worth / p_now - 1) * 100, 2) if worth else None,
                  "breakeven_price": even, "breakeven_to_pct": round((even / p_now - 1) * 100, 2) if even else None,
                  "worth_now": chk["net_pct"] >= ref})
        r.update({"if_sold_net": chk["net_profit"], "if_sold_net_pct": chk["net_pct"], "if_sold_charges": chk["charges"]["total"],
                  "if_sold_tax": chk["tax"], "tp_trigger": chk["trigger"] if applies else None,
                  "tp_to_pct": chk["to_trigger_pct"] if applies else None, "tp_applies": applies,
                  "tax_class": tc.get(r["symbol"], "equity")})
        tot["net"] += chk["net_profit"]
        tot["charges"] += chk["charges"]["total"]
        tot["tax"] += chk["tax"]
    from .charges import order_charges
    realised = sum(float(t["net_profit"]) for t in trades if t.get("net_profit") not in (None, "") and _filled(t))
    paid = 0.0
    for t in trades:
        if not _filled(t):
            continue
        if t.get("charges") not in (None, ""):
            paid += float(t["charges"])
        elif t.get("value"):       # trades from before charges were recorded: estimate them
            paid += order_charges(t.get("side", "BUY"), float(t["value"]), tc.get(t.get("symbol"), "equity"), cfg.charges)["total"]
    return {"if_sold_net": round(tot["net"], 2), "if_sold_charges": round(tot["charges"], 2), "if_sold_tax": round(tot["tax"], 2),
            "charges_paid": round(paid, 2), "tax_booked": round(state.tax_est, 2), "realised_net": round(realised, 2),
            "redeploy": state.redeploy, "extra_sip": state.extra_sip, "carry": state.carry, "target": target,
            "auto": cfg.trading.take_profit_auto}


ROLE_LABEL = {"equity": "Equity", "gold": "Gold", "safe": "Safe (liquid)"}


def investing(cfg: Config, snap: dict, rows: list, analysis: list, sat: dict, sip_date: str | None) -> dict:
    """The exact ETFs the bot puts money into: core ETFs, current picks, and the picks it will buy next."""
    p = cfg.picker
    picks_on = bool(snap) and p.enabled
    guard = (snap.get("guard") or {}) if picks_on else {}
    guarded = bool(guard.get("active"))
    sat_pct = p.satellite_pct if picks_on and not guarded else 0.0
    sip = cfg.sip.amount if cfg.sip.enabled else 0.0
    funds = snap.get("funds", {}) or {}
    uni = snap.get("universe", {}) or {}
    rank_rows = {r["symbol"]: r for r in snap.get("ranking", [])}
    held = {r["symbol"]: r for r in rows}
    an = {a["symbol"]: a for a in analysis}
    safe = [e.symbol for e in cfg.etfs if e.role == "safe" and e.weight > 0]

    def base(sym):
        u = uni.get(sym, {})
        r = held.get(sym, {})
        return {"symbol": sym, "fund": funds.get(sym), "tracks": u.get("name") if u.get("name") and u.get("name") != sym else None,
                "category": u.get("category") or rank_rows.get(sym, {}).get("category"),
                "units": r.get("units", 0), "value": r.get("value", 0.0), "gain": r.get("gain"), "gain_pct": r.get("gain_pct"),
                "price": r.get("price") or (snap.get("prices", {}) or {}).get(sym)}

    items = []
    for e in cfg.etfs:
        share = e.weight * (100 - sat_pct)
        a = an.get(e.symbol, {})
        if e.role == "equity" and cfg.trend_filter.enabled and a.get("trend") == "Downtrend":
            status, tone = (f"Paused this month: below its {cfg.trend_filter.ma_days}-day average, so its SIP share goes to "
                            f"{' and '.join(safe) if safe else 'cash'}"), "warn"
        elif e.weight <= 0:
            status, tone = "Target weight is 0: gets no new money", "muted"
        elif e.role == "safe":
            status, tone = "Gets its SIP share, plus any share the trend filter holds back", "ok"
        elif e.role == "gold":
            status, tone = "Gets its full SIP share every month", "ok"
        else:
            status, tone = "In an uptrend: gets its full SIP share", "ok"
        items.append({**base(e.symbol), "kind": "core", "role": ROLE_LABEL.get(e.role, e.role),
                      "share_pct": _r(share), "sip_amount": _r(sip * share / 100), "status": status, "tone": tone})

    next_up = []
    if picks_on:
        per = sat_pct / max(1, p.top_n)    # 0 while the safety rule is on
        regime = (snap.get("regime") or {}).get("label")
        brake = (snap.get("news") or {}).get("brake")
        kept = []
        for sym in sorted(sat, key=lambda s: rank_rows.get(s, {}).get("rank") or 999):
            r = rank_rows.get(sym, {})
            rk = r.get("rank")
            if rk is None:
                status, tone = f"Will be sold at the next review: {str(r.get('reason') or 'no longer eligible').lower()}", "warn"
            elif rk > p.keep_rank:
                status, tone = f"Will be sold at the next review: now ranked #{rk}, outside the top {p.keep_rank}", "warn"
            elif guarded:
                status, tone = f"Ranked #{rk} today: kept, but gets no new money while the safety rule is on", "warn"
                kept.append(sym)
            else:
                status, tone = f"Ranked #{rk} today: kept while it stays in the top {p.keep_rank}", "ok"
                kept.append(sym)
            items.append({**base(sym), "kind": "pick", "role": "Bot pick", "rank": rk, "share_pct": _r(per),
                          "sip_amount": _r(sip * per / 100), "status": status, "tone": tone,
                          "score": r.get("score"), "m12": r.get("m12"), "trend": r.get("trend")})
        order = [r["symbol"] for r in snap.get("ranking", []) if r.get("rank") and r["symbol"] not in kept]
        when = f"on {date.fromisoformat(sip_date).day} {date.fromisoformat(sip_date):%b}" if sip_date else "at the next SIP"
        for sym in order[: max(0, p.top_n - len(kept))]:
            if sym in sat:
                continue
            r = rank_rows[sym]
            if guarded:
                status, tone = "Paused by the safety rule: bought only once the picks beat the Nifty 50 on the unseen test years", "warn"
            elif regime == "Risk-off":
                status, tone = "On hold: market is Risk-off, so no new picks are bought", "warn"
            elif brake:
                status, tone = "On hold today: the news brake is on", "warn"
            else:
                status, tone = f"Ranked #{r['rank']} today: next pick to buy {when}", "next"
            next_up.append({**base(sym), "kind": "next", "role": "Next pick", "rank": r["rank"], "share_pct": _r(per),
                            "sip_amount": _r(sip * per / 100), "status": status, "tone": tone, "paused": guarded,
                            "would_get": _r(sip * p.satellite_pct / max(1, p.top_n) / 100),
                            "score": r.get("score"), "m12": r.get("m12"), "trend": r.get("trend")})
    core_pct = 100 - sat_pct
    return {"items": items, "next": next_up, "sip_amount": _r(sip), "sip_day": cfg.sip.day_of_month,
            "core_pct": _r(core_pct), "picks_pct": _r(sat_pct), "top_n": p.top_n if picks_on else 0,
            "guard": guard or None, "picks_setting_pct": _r(p.satellite_pct) if picks_on else 0,
            "core_count": len([e for e in cfg.etfs if e.weight > 0])}


def build(cfg: Config, mode: str, now: datetime, holdings: dict[str, int], avg: dict[str, float], cash: float,
          closes: dict[str, pd.Series], preview_text: str | None = None, snapshot: dict | None = None) -> dict:
    store = Store(cfg.state_path, mode)
    state = store.load()
    today = now.date()
    snap = snapshot or {}
    picks_on = cfg.picker.enabled and bool(snap)
    guard = (snap.get("guard") or {}) if picks_on else {}
    sat_pct = cfg.picker.satellite_pct if picks_on and not guard.get("active") else 0.0
    extra = {sym: pd.Series(v["values"], index=[date.fromisoformat(x) for x in v["dates"]]) for sym, v in snap.get("closes", {}).items()}
    sat = {sym: int(q) for sym, q in state.satellite_holdings.items() if int(q) > 0} if picks_on else {}
    for sym in sat:
        if sym not in extra and sym in snap.get("prices", {}):
            extra[sym] = pd.Series([snap["prices"][sym]], index=[today])
    prices_as_of = max(c.index[-1] for c in closes.values() if len(c)).isoformat()
    closes = {**{k: v for k, v in extra.items() if k not in closes}, **closes}
    price = {s: float(c.iloc[-1]) for s, c in closes.items() if len(c)}
    prev = {s: float(c.iloc[-2]) for s, c in closes.items() if len(c) >= 2}

    # --- holdings vs target
    core_q = {e.symbol: holdings.get(e.symbol, 0) - sat.get(e.symbol, 0) for e in cfg.etfs}
    total_val = sum(core_q[e.symbol] * price[e.symbol] for e in cfg.etfs) + sum(q * price.get(s, 0) for s, q in sat.items())
    rows, invested, day_change, day_base = [], 0.0, 0.0, 0.0
    # units bought on the latest price day count their 1-day return from the buy price, not yesterday's close
    bought = {}
    for t in read_trades(store.ledger_file):
        if _filled(t) and t.get("side") == "BUY" and t.get("date") == prices_as_of:
            bq, bv = bought.get(t["symbol"], (0, 0.0))
            bought[t["symbol"]] = (bq + int(float(t["qty"] or 0)), bv + float(t["value"] or 0))
    entries = [(e.symbol, e.role, core_q[e.symbol], e.weight * (100 - sat_pct)) for e in cfg.etfs]
    entries += [(s, "pick", q, sat_pct / max(1, cfg.picker.top_n)) for s, q in sorted(sat.items())]
    for sym, role, q, tgt in entries:
        p = price.get(sym, 0.0)
        val = q * p
        inv = q * avg.get(sym, 0.0)
        invested += inv
        pc = prev.get(sym)
        bq, bv = bought.get(sym, (0, 0.0))
        nq = min(bq, q)
        nv = bv * nq / bq if bq else 0.0
        dchg = (q - nq) * (p - (pc or p)) + (nq * p - nv)
        dbase = (q - nq) * (pc or p) + nv
        day_change += dchg
        day_base += dbase
        w = val / total_val * 100 if total_val else 0.0
        rows.append({"symbol": sym, "role": role, "units": q, "price": _r(p), "value": _r(val),
                     "avg_price": _r(avg.get(sym, 0.0)), "invested": _r(inv), "gain": _r(val - inv),
                     "gain_pct": _r((val / inv - 1) * 100) if inv else None,
                     "prev_close": _r(pc), "day_change": _r(dchg),
                     "day_pct": _r(dchg / dbase * 100) if dbase else None, "price_day_pct": _r((p / pc - 1) * 100) if pc else None,
                     "fund": (snap.get("funds") or {}).get(sym),
                     "weight": _r(w), "target": _r(tgt), "drift": _r(w - tgt)})

    # --- per-ETF analysis
    t, d = cfg.trend_filter, cfg.dip_topup
    analysis = []
    for e in cfg.etfs:
        c = closes[e.symbol]
        p = price[e.symbol]
        ms, ml = sma(c, d.ma_days), sma(c, t.ma_days)
        vs_s = (p / ms - 1) * 100 if ms else None
        vs_l = (p / ml - 1) * 100 if ml else None
        trend = "n/a" if ml is None else ("Uptrend" if p >= ml else "Downtrend")
        dip_price = ms * (1 - d.dip_pct / 100) if ms else None
        to_dip = (p / dip_price - 1) * 100 if dip_price else None
        if e.role != "equity":
            signal = "Rules for equity ETFs don't apply" if e.role == "gold" else "Receives money the trend filter holds back"
        elif ml is None:
            signal = "Not enough history yet for the trend filter"
        elif t.enabled and p < ml:
            signal = "Below long average: no new SIP money this month"
        elif d.enabled and to_dip is not None and to_dip <= 0:
            signal = "Dip trigger hit: eligible for a top-up"
        elif d.enabled and to_dip is not None:
            signal = f"{to_dip:.1f}% above the dip trigger"
        else:
            signal = "In an uptrend"
        analysis.append({"symbol": e.symbol, "role": e.role, "price": _r(p),
                         "day_pct": _r((p / prev[e.symbol] - 1) * 100) if e.symbol in prev else None,
                         "ret_1m": _r(_ret(c, 21)), "ret_3m": _r(_ret(c, 63)), "ret_1y": _r(_ret(c, 252)),
                         "ma_short": _r(ms), "ma_long": _r(ml), "vs_short_pct": _r(vs_s), "vs_long_pct": _r(vs_l),
                         "trend": trend, "dip_trigger_price": _r(dip_price), "to_dip_pct": _r(to_dip), "signal": signal,
                         "spark": [_r(x) for x in c.iloc[-120:].tolist()],
                         "spark_dates": [x.isoformat() for x in c.index[-120:]]})

    trades = store.rows()
    series = value_series(trades, closes, float(cfg.paper.starting_cash), cfg.paper.cost_pct) if mode == "paper" else {"dates": [], "value": [], "invested": [], "total": []}
    runs = read_runs(store.log_file)
    sip_date, sip_status = next_sip(cfg, today, state.last_sip_month)
    gain = total_val - invested

    # --- plain-language insights
    insights = []
    if picks_on and snap.get("regime"):
        rg = snap["regime"]
        tops = [r["symbol"] for r in snap.get("ranking", []) if r.get("rank") and r["rank"] <= cfg.picker.top_n]
        if guard.get("active"):
            insights.append("Safety rule is on: " + guard.get("reason", ""))
        insights.append(f"Market situation: {rg['label']}. {rg['meaning']}")
        if tops:
            insights.append(f"The ranking model's top picks today: {', '.join(tops)}.")
        nw = snap.get("news") or {}
        if nw.get("usable"):
            insights.append(f"News mood {nw['score']:+.2f} ({nw['label'].lower()}) from {nw['count']} headlines"
                            + ("; the news brake is on, so new pick buys and dip top-ups wait." if nw.get("brake") else "."))
    if total_val:
        insights.append(f"Your ETF holdings are worth ₹{total_val:,.0f}, {'up' if gain >= 0 else 'down'} ₹{abs(gain):,.0f} "
                        f"({gain / invested * 100:+.2f}%) on ₹{invested:,.0f} invested." if invested else f"Your ETF holdings are worth ₹{total_val:,.0f}.")
        over = max(rows, key=lambda r: r["drift"] or 0)
        under = min(rows, key=lambda r: r["drift"] or 0)
        if over["role"] == "pick" or under["role"] == "pick":
            over = under = {"drift": 0}
        if abs(over["drift"] or 0) >= 1:
            insights.append(f"Most overweight: {over['symbol']} ({over['weight']:.1f}% vs target {over['target']:.0f}%). "
                            f"Most underweight: {under['symbol']} ({under['weight']:.1f}% vs {under['target']:.0f}%).")
    else:
        insights.append("No holdings yet: the first SIP will build the portfolio.")
    if cfg.sip.enabled and sip_date:
        vals = {r["symbol"]: r["value"] for r in rows}
        down = {a["symbol"] for a in analysis if a["role"] == "equity" and a["trend"] == "Downtrend" and t.enabled}
        eff = {e.symbol: (0.0 if e.symbol in down else e.weight) for e in cfg.etfs}
        moved = sum(e.weight for e in cfg.etfs if e.symbol in down)
        safe = [e for e in cfg.etfs if e.role == "safe" and e.weight > 0]
        if moved:
            if safe:
                ssum = sum(e.weight for e in safe)
                for e in safe:
                    eff[e.symbol] += moved * e.weight / ssum
            else:
                eff[CASH] = moved
        alloc = allocate(cfg.sip.amount, {**vals, CASH: 0.0}, eff)
        top = sorted(((s, a) for s, a in alloc.items() if s != CASH), key=lambda x: -x[1])[:2]
        if top:
            txt = " and ".join(f"{s} (≈₹{a:,.0f})" for s, a in top)
            insights.append(f"Next SIP of ₹{cfg.sip.amount:,.0f} on {date.fromisoformat(sip_date).day} {date.fromisoformat(sip_date):%b}: at today's prices most of it would go to {txt}.")
    downs = [a["symbol"] for a in analysis if a["trend"] == "Downtrend" and a["role"] == "equity"]
    if downs and t.enabled:
        insights.append(f"Below their {t.ma_days}-day average: {', '.join(downs)}. The trend filter sends their SIP share to the safe ETF.")
    eq = [a for a in analysis if a["role"] == "equity" and a["to_dip_pct"] is not None and a["trend"] != "Downtrend"]
    if d.enabled and eq:
        near = min(eq, key=lambda a: a["to_dip_pct"])
        if near["to_dip_pct"] <= 0:
            insights.append(f"{near['symbol']} has hit its dip trigger (₹{near['dip_trigger_price']:,.2f}): a ₹{d.amount:,.0f} top-up is possible at the next run.")
        else:
            insights.append(f"Closest to a dip top-up: {near['symbol']}, which would need to fall {near['to_dip_pct']:.1f}% to ₹{near['dip_trigger_price']:,.2f}.")
    best = max((a for a in analysis if a["ret_3m"] is not None), key=lambda a: a["ret_3m"], default=None)
    worst = min((a for a in analysis if a["ret_3m"] is not None), key=lambda a: a["ret_3m"], default=None)
    if best and worst and best is not worst:
        insights.append(f"Last 3 months: best {best['symbol']} ({best['ret_3m']:+.1f}%), weakest {worst['symbol']} ({worst['ret_3m']:+.1f}%).")

    buys = sum(float(r["value"]) for r in trades if _filled(r) and r["side"] == "BUY")
    invest = investing(cfg, snap if picks_on else {}, rows, analysis, sat, sip_date)
    from .risk import week_spent
    profits = profit_view(cfg, rows, trades, state, today)
    profits["week_spent"] = round(week_spent(trades, today), 2)
    profits["week_limit"] = cfg.risk.max_weekly_spend
    watch = _load_json(cfg.state_path / f"watch_{mode}.json")
    timing_info = _load_json(cfg.state_path / "timing.json")
    return {
        "generated_at": now.isoformat(timespec="minutes"),
        "mode": mode,
        "paused": (cfg.base_dir / "STOP").exists(),
        "prices_as_of": prices_as_of,
        "summary": {"value": _r(total_val), "invested": _r(invested), "gain": _r(gain),
                    "gain_pct": _r(gain / invested * 100) if invested else None, "cash": _r(cash),
                    "total": _r(total_val + cash), "day_change": _r(day_change),
                    "day_change_pct": _r(day_change / day_base * 100) if day_base else None,
                    "starting_cash": _r(cfg.paper.starting_cash) if mode == "paper" else None,
                    "trades": len([r for r in trades if _filled(r)]), "total_bought": _r(buys)},
        "schedule": {"next_run": (next_run(now, _hhmm(cfg.trading.start), _hhmm(cfg.trading.end)) if cfg.trading.intraday
                                  else next_run(now)).isoformat(timespec="minutes"),
                     "watch": cfg.trading.intraday, "watch_window": f"{cfg.trading.start}–{cfg.trading.end}",
                     "next_sip": sip_date, "sip_status": sip_status,
                     "last_run": state.last_run_date, "last_sip_month": state.last_sip_month,
                     "dip_count_this_month": state.dip_count if state.dip_month == today.strftime("%Y-%m") else 0},
        "holdings": rows,
        "investing": invest,
        "profits": profits,
        "watch": watch,
        "timing": timing_info,
        "analysis": analysis,
        "series": series,
        "trades": trades[-300:][::-1],
        "runs": runs,
        "preview": {"time": now.isoformat(timespec="minutes"), "text": preview_text} if preview_text else None,
        "insights": insights,
        "settings": settings_snapshot(cfg),
        "price_error": None,
        "market": ({**snap.get("regime", {}), "news": snap.get("news")} if picks_on else None),
        "ranking": (snap.get("ranking", [])[:30] if picks_on else []),
        "model": (snap.get("model") if picks_on else None),
        "missing": (snap.get("missing", []) if picks_on else []),
        "picks": ({"holdings": [r for r in rows if r["role"] == "pick"], "waiting": _r(state.satellite_cash),
                   "satellite_pct": sat_pct, "top_n": cfg.picker.top_n, "keep_rank": cfg.picker.keep_rank,
                   "next_review": sip_date, "last_review": state.last_rotation_month, "guard": guard or None,
                   "analysed_at": snap.get("generated_at")} if picks_on else None),
    }


def write(cfg: Config, out: Path, mode: str = "paper", now: datetime | None = None, preview_text: str | None = None,
          source=None, broker=None) -> dict:
    from .broker import GrowwBroker, PaperBroker
    from .runner import now_ist

    now = now or now_ist()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        closes = (source or make_source(cfg)).closes(now.date())
        if broker is None:
            broker = GrowwBroker() if mode == "live" else PaperBroker(cfg, Store(cfg.state_path, mode).load())
        snap = None
        if cfg.picker.enabled:
            from . import picker
            snap = picker.load_snapshot(cfg)
        data = build(cfg, mode, now, broker.holdings(), broker.avg_prices(), broker.cash(), closes, preview_text, snap)
    except PriceError as exc:
        data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        data.update({"generated_at": now.isoformat(timespec="minutes"), "price_error": str(exc),
                     "paused": (cfg.base_dir / "STOP").exists(), "settings": settings_snapshot(cfg)})
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    return data
