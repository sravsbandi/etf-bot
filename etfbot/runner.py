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
        dry_run: bool = False, force: bool = False, source=None, broker=None, send_alert: bool = True,
        executor=None) -> str:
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
    rows = store.rows()
    try:
        avg = broker.avg_prices()
    except Exception:
        avg = {}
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
    if sip_due_now and state.extra_sip > 0:
        core_sip = (core_sip if core_sip is not None else cfg.sip.amount) + state.extra_sip
    plan = decide(cfg, today, closes, holdings, state, sip_amount=core_sip, allow_dip=not brake)
    if sip_due_now and state.extra_sip > 0:
        plan.notes.append(f"This SIP includes ₹{state.extra_sip:,.0f} from earlier profit sales that were not bought back.")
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
    for i in plan.intents:
        if not i.kind:
            i.kind = ("sip" if "SIP" in i.reason else "dip" if i.reason.startswith("dip") else
                      "pick" if i.bucket == "pick" else "rebalance")

    price = {s: float(c.iloc[-1]) for s, c in closes.items() if len(c)}
    from . import trader
    from .charges import fy_of, lots_from_trades, order_charges, sell_estimate
    planned_sells = {i.symbol for i in plan.intents if i.side == "SELL"}
    tp, tp_notes = trader.take_profit_intents(cfg, today, holdings, price, rows, state, avg,
                                              conditional=executor is not None and not dry_run, picks=set(state.satellite_holdings))
    tp = [i for i in tp if i.symbol not in planned_sells]
    rb, rb_notes = trader.rebuy_intents(cfg, today, price, state)
    carried, carry_notes = trader.carry_intents(cfg, price, state, today)
    wanted, ch_notes = trader.charge_filter(cfg, plan.intents + tp + rb + carried)
    intents, risk_notes = risk.check(cfg, wanted, closes, cash, holdings, risk.week_spent(rows, today))

    etf_value = sum(holdings.get(e.symbol, 0) * price[e.symbol] for e in cfg.etfs)
    etf_value += sum(int(q) * price.get(sym, 0) for sym, q in state.satellite_holdings.items())
    lines.append(f"ETF holdings {_money(etf_value)} · cash available {_money(cash)}")

    tclass = trader.tax_classes(cfg)
    placed, postponed = [], []

    def on_fill(it, res, when: str | None = None) -> None:
        ok = str(res["status"]).upper() not in FAILED and not str(res["status"]).upper().startswith("NOT SENT")
        tc = tclass.get(it.symbol, "equity")
        ch = res.get("charges") or order_charges(it.side, it.value, tc, cfg.charges)
        tax = net = ""
        if ok and it.side == "SELL" and not dry_run:
            fy = fy_of(today)
            used = state.ltcg_used.get(fy, 0.0)
            est = sell_estimate(it.qty, it.limit_price, lots_from_trades(store.rows(), it.symbol), today, tc,
                                cfg.charges, cfg.tax, used, avg.get(it.symbol))
            tax, net = est["tax"], est["net_profit"]
            state.tax_est = round(state.tax_est + tax, 2)
            if tc == "equity" and est["lt_gain"] > 0:
                state.ltcg_used[fy] = round(used + est["lt_gain"], 2)
        extra = f" · charges ₹{ch['total']:,.2f}" + (f" · tax ≈₹{tax:,.0f} · net profit ₹{net:,.0f}" if net != "" else "")
        lines.append(f"{'✅' if ok else '❌'} {it.side} {it.qty} {it.symbol} @ ₹{it.limit_price:,.2f} "
                     f"(≈{_money(it.value)}) · {it.reason} · {res['status']}{' · ' + res['note'] if res.get('note') else ''}"
                     + (extra if ok and not dry_run else ""))
        if dry_run:
            return
        row = {"date": today.isoformat(), "mode": mode, "symbol": it.symbol, "side": it.side, "qty": it.qty,
               "limit_price": it.limit_price, "value": it.value, "reason": it.reason,
               "status": res["status"], "order_id": res.get("order_id", ""), "note": res.get("note", ""),
               "time": when or now.strftime("%H:%M"), "charges": ch["total"] if ok else "", "tax": tax, "net_profit": net}
        store.record(row)
        if not ok:
            return
        state.charges_paid = round(state.charges_paid + ch["total"], 2)
        placed.append(it)
        if it.kind == "sip" and sip_due_now:
            state.last_sip_month = month
        if it.bucket == "pick":
            held = int(state.satellite_holdings.get(it.symbol, 0))
            state.satellite_holdings[it.symbol] = held + it.qty if it.side == "BUY" else max(0, held - it.qty)
            state.satellite_holdings = {k: v for k, v in state.satellite_holdings.items() if v > 0}
        if it.kind in ("takeprofit", "stoploss") and it.bucket == "core":
            prev = state.redeploy.get(it.symbol)
            state.redeploy[it.symbol] = {"amount": round(it.value - ch["total"] + (prev["amount"] if prev else 0.0), 2),
                                         "sell_price": it.limit_price, "date": today.isoformat()}
        if it.kind == "rebuy":
            left = state.redeploy.pop(it.symbol, {}).get("amount", 0.0) - it.value - ch["total"]
            if left > 1:
                state.extra_sip = round(state.extra_sip + left, 2)     # leftover joins the next SIP
        if it.kind == "carry":
            state.carry = [c for c in state.carry if c["symbol"] != it.symbol]
        if live and res.get("order_id"):
            state.pending_orders.append({k: row[k] for k in ("symbol", "side", "qty", "limit_price", "value", "reason", "order_id")})
        store.save(state)

    def on_postpone(it, why: str) -> None:
        postponed.append(it)
        lines.append(f"⏸ {it.side} {it.symbol} postponed: {why}")
        if dry_run or it.side != "BUY":
            return
        if it.kind != "carry":
            state.carry = [c for c in state.carry if c["symbol"] != it.symbol] + [
                {"symbol": it.symbol, "amount": round(max(it.amount, it.qty * it.limit_price), 2), "reason": it.reason,
                 "since": today.isoformat(), "bucket": it.bucket}]
        if it.kind == "sip" and sip_due_now:
            state.last_sip_month = month
        store.save(state)

    if not intents:
        lines.append("No orders today.")
    if executor is not None and not dry_run and intents:
        ctx = {"cfg": cfg, "today": today, "now": now, "closes": closes, "broker": broker, "state": state, "store": store,
               "analysis": an, "rows": rows, "avg": avg, "classes": tclass, "live": live}
        lines += executor.execute(intents, ctx, on_fill, on_postpone)
    else:
        for it in intents:
            if dry_run:
                res = {"status": "NOT SENT (dry run)", "order_id": "", "note": ""}
            else:
                try:
                    res = broker.place(it)
                except Exception as exc:
                    res = {"status": "ERROR", "order_id": "", "note": str(exc)}
            on_fill(it, res)

    notes = plan.notes + tp_notes + rb_notes + carry_notes + ch_notes + risk_notes
    if notes:
        lines.append("Notes:")
        lines += [f"• {n}" for n in notes]

    if not dry_run:
        if sip_due_now and (any(i.kind == "sip" for i in placed + postponed) or any(i.bucket == "pick" and i.side == "BUY" for i in placed)):
            state.last_sip_month = month
        if state.last_sip_month == month and sip_due_now:
            state.extra_sip = 0.0
        if pplan is not None:
            earmark = state.satellite_cash + pplan.initial + (pplan.sip_share if state.last_sip_month == month and sip_due_now else 0)
            for i in placed:
                if i.bucket == "pick":
                    earmark += -i.value if i.side == "BUY" else i.value
            state.satellite_cash = round(max(0.0, earmark), 2)
            if pplan.initial:
                state.satellite_started = True
            if rotation_due:
                state.last_rotation_month = month
        if plan.dip_symbol and any(i.symbol == plan.dip_symbol and i.kind == "dip" for i in placed):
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
