"""One daily run: check prices, apply the rules and limits, place orders (or pretend to), save and report."""
from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from . import alerts, risk
from .broker import GrowwBroker, PaperBroker
from .config import Config
from .data import PriceError, make_source
from .state import Store
from .strategy import decide

IST = ZoneInfo("Asia/Kolkata")
LIVE_START, LIVE_END = time(9, 20), time(15, 0)
FAILED = {"REJECTED", "FAILED", "CANCELLED", "ERROR"}


def now_ist() -> datetime:
    return datetime.now(IST)


def _money(x: float) -> str:
    return f"₹{x:,.0f}"


def run(cfg: Config, live: bool = False, today: date | None = None, now: datetime | None = None,
        dry_run: bool = False, force: bool = False, source=None, broker=None, send_alert: bool = True) -> str:
    mode = "live" if live else "paper"
    now = now or now_ist()
    today = today or now.date()
    store = Store(cfg.state_path, mode)
    lines = [f"ETF bot · {mode.upper()}{' · DRY RUN' if dry_run else ''} · {today:%d %b %Y}"]

    def finish(extra: list[str], alert: bool = True) -> str:
        text = "\n".join(lines + extra)
        store.log(f"--- {now:%Y-%m-%d %H:%M} ---\n{text}")
        if alert and send_alert and not dry_run:
            err = alerts.send(text, cfg.alerts.telegram)
            if err:
                text += f"\n({err})"
        return text

    if live and not cfg.live_trading_enabled:
        return finish(["Live trading is switched off. Set live_trading_enabled: true in config.yaml to allow real orders."], alert=False)
    if (cfg.base_dir / "STOP").exists():
        return finish(["STOP file found in the bot folder: no orders placed. Delete the STOP file to resume."])

    state = store.load()
    if state.last_run_date == today.isoformat() and not force and not dry_run:
        return finish(["Already ran today; nothing done. Use --force to run again."], alert=False)
    if live and not (LIVE_START <= now.time() <= LIVE_END):
        return finish([f"Outside order hours ({LIVE_START:%H:%M}-{LIVE_END:%H:%M} IST); nothing done."], alert=False)

    try:
        closes = (source or make_source(cfg)).closes(today)
    except PriceError as exc:
        return finish([f"Price problem: {exc}", "No orders placed."])
    reason = risk.market_open_check(today, closes)
    if reason:
        return finish([reason, "No orders placed."], alert=False)

    try:
        broker = broker or (GrowwBroker() if live else PaperBroker(cfg, state))
    except Exception as exc:
        return finish([f"Could not log in to Groww: {exc}", "No orders placed."])

    # Check on live orders sent in earlier runs.
    if state.pending_orders and not dry_run:
        for p in state.pending_orders:
            try:
                st = broker.order_status(p["order_id"])
            except Exception as exc:
                st = {"status": "UNKNOWN", "filled_qty": None, "note": str(exc)}
            store.record({**p, "date": today.isoformat(), "mode": mode, "status": f"update: {st['status']}",
                          "note": f"filled {st.get('filled_qty')} · {st.get('note', '')}"})
            lines.append(f"Earlier order {p['symbol']} {p['side']} {p['qty']}: {st['status']} (filled {st.get('filled_qty')})")
        state.pending_orders = []

    try:
        holdings = broker.holdings()
        cash = broker.cash()
    except Exception as exc:
        return finish([f"Could not read holdings/cash: {exc}", "No orders placed."])

    month = today.strftime("%Y-%m")
    an, pplan, rotation_due = None, None, False
    if cfg.picker.enabled:
        try:
            from . import picker
            an = picker.analyze(cfg, today, now)
            picker.save_snapshot(cfg, an, now, state.satellite_holdings)
        except Exception as exc:
            an = None
            lines.append(f"ETF picker skipped today: {exc}")
    brake = bool(an and an.news.get("brake"))
    sip_due_now = cfg.sip.enabled and today.day >= cfg.sip.day_of_month and state.last_sip_month != month
    guarded = bool(an and an.guard.get("active"))
    core_sip = (cfg.sip.amount if guarded else cfg.sip.amount * (1 - cfg.picker.satellite_pct / 100)) if an is not None else None
    plan = decide(cfg, today, closes, holdings, state, sip_amount=core_sip, allow_dip=not brake)
    if an is not None:
        from . import picker
        rotation_due = sip_due_now and state.last_rotation_month != month
        pplan = picker.plan(cfg, an, state, holdings, sip_due=sip_due_now, rotation_due=rotation_due)
        plan.intents += pplan.intents
        plan.notes += pplan.notes
        for sym, c in an.closes.items():
            closes.setdefault(sym, c)
        lines.append(f"Market: {an.regime['label']} · news {an.news.get('label', '-')} · top picks: "
                     + (", ".join(r["symbol"] for r in an.ranking if r["rank"] and r["rank"] <= cfg.picker.top_n) or "none eligible")
                     + (" · picks paused by the safety rule" if guarded else ""))
    intents, risk_notes = risk.check(cfg, plan.intents, closes, cash, holdings)

    price = {s: float(c.iloc[-1]) for s, c in closes.items() if len(c)}
    etf_value = sum(holdings.get(e.symbol, 0) * price[e.symbol] for e in cfg.etfs)
    etf_value += sum(int(q) * price.get(sym, 0) for sym, q in state.satellite_holdings.items())
    lines.append(f"ETF holdings {_money(etf_value)} · cash available {_money(cash)}")

    placed = []
    if not intents:
        lines.append("No orders today.")
    for it in intents:
        if dry_run:
            res = {"status": "NOT SENT (dry run)", "order_id": "", "note": ""}
        else:
            try:
                res = broker.place(it)
            except Exception as exc:
                res = {"status": "ERROR", "order_id": "", "note": str(exc)}
        ok = str(res["status"]).upper() not in FAILED
        lines.append(f"{'✅' if ok else '❌'} {it.side} {it.qty} {it.symbol} @ ₹{it.limit_price:,.2f} "
                     f"(≈{_money(it.value)}) · {it.reason} · {res['status']}{' · ' + res['note'] if res['note'] else ''}")
        if dry_run:
            continue
        row = {"date": today.isoformat(), "mode": mode, "symbol": it.symbol, "side": it.side, "qty": it.qty,
               "limit_price": it.limit_price, "value": it.value, "reason": it.reason,
               "status": res["status"], "order_id": res["order_id"], "note": res["note"]}
        store.record(row)
        if ok:
            placed.append(it)
            if live and res["order_id"]:
                state.pending_orders.append({k: row[k] for k in ("symbol", "side", "qty", "limit_price", "value", "reason", "order_id")})

    notes = plan.notes + risk_notes
    if notes:
        lines.append("Notes:")
        lines += [f"• {n}" for n in notes]

    if not dry_run:
        if sip_due_now and (any("SIP" in i.reason for i in placed) or any(i.bucket == "pick" and i.side == "BUY" for i in placed)):
            state.last_sip_month = month
        if pplan is not None:
            earmark = state.satellite_cash + pplan.initial + (pplan.sip_share if state.last_sip_month == month and sip_due_now else 0)
            for i in placed:
                if i.bucket != "pick":
                    continue
                held = int(state.satellite_holdings.get(i.symbol, 0))
                if i.side == "BUY":
                    state.satellite_holdings[i.symbol] = held + i.qty
                    earmark -= i.value
                else:
                    state.satellite_holdings[i.symbol] = max(0, held - i.qty)
                    earmark += i.value
            state.satellite_holdings = {k: v for k, v in state.satellite_holdings.items() if v > 0}
            state.satellite_cash = round(max(0.0, earmark), 2)
            if pplan.initial:
                state.satellite_started = True
            if rotation_due:
                state.last_rotation_month = month
        if plan.dip_symbol and any(i.symbol == plan.dip_symbol and "dip" in i.reason for i in placed):
            if state.dip_month != month:
                state.dip_month, state.dip_count = month, 0
            state.dip_count += 1
            state.dip_last[plan.dip_symbol] = today.isoformat()
        state.last_run_date = today.isoformat()
        store.save(state)
    return finish([])


def status(cfg: Config, live: bool = False, today: date | None = None, source=None, broker=None) -> str:
    mode = "live" if live else "paper"
    today = today or now_ist().date()
    store = Store(cfg.state_path, mode)
    state = store.load()
    broker = broker or (GrowwBroker() if live else PaperBroker(cfg, state))
    closes = (source or make_source(cfg)).closes(today)
    holdings, avg, cash = broker.holdings(), broker.avg_prices(), broker.cash()
    rows, total, invested = [], 0.0, 0.0
    for e in cfg.etfs:
        p = float(closes[e.symbol].iloc[-1])
        q = holdings.get(e.symbol, 0)
        total += q * p
        invested += q * avg.get(e.symbol, 0)
        rows.append((e, q, p))
    out = [f"{mode.upper()} portfolio · prices as of {max(c.index[-1] for c in closes.values()):%d %b %Y}",
           f"{'ETF':<12}{'Units':>7}{'Price':>11}{'Value':>12}{'Weight':>8}{'Target':>8}"]
    for e, q, p in rows:
        w = (q * p / total * 100) if total else 0
        out.append(f"{e.symbol:<12}{q:>7}{p:>11,.2f}{q * p:>12,.0f}{w:>7.1f}%{e.weight * 100:>7.1f}%")
    pnl = total - invested
    out.append(f"Total {_money(total)} · invested {_money(invested)} · gain {_money(pnl)}"
               f"{f' ({pnl / invested * 100:+.1f}%)' if invested else ''} · cash {_money(cash)}")
    if state.last_run_date:
        out.append(f"Last run {state.last_run_date} · last SIP month {state.last_sip_month or '-'}")
    return "\n".join(out)
