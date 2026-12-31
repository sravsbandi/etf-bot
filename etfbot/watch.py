"""Market-hours watcher: carries out the day's orders at good moments instead of all at once.

Every `poll_seconds` during market hours it reads minute prices and, for each order:
- BUY: waits for the price to fall and then bounce `rebound_pct` off the lowest price seen today,
  which is usually close to the day's low. Anything still waiting at `buy_deadline` is bought then,
  unless the risk checks say the ETF is falling unusually fast: then it is postponed to the next day.
- Take-profit SELL: arms when the price reaches the target (profit >= take_profit_pct after all charges
  and tax), then sells when the price slips `pullback_pct` from the highest price since, which is usually
  close to the day's high. If it falls back below the target it waits again. At the close it sells if
  still above the target.
- Other SELLs (picks review, rebalancing): sold on a `pullback_pct` slip from the day's high, or at the end.

Risk checks run on every pass, for each ETF and for the market:
- falling much more than its usual daily move (2x = high risk: no buying today; 1x = medium: wait for a
  bigger bounce), sharp Nifty fall, India VIX jump, Risk-off market or news brake from the morning
  analysis, downtrend (below the 200-day average), overbought (RSI above 75).
- With medium or high risk, a take-profit sell protects the profit sooner (half the pullback, or at once).

Nothing here can know the day's true low or high in advance; these rules aim to get close on average.
"""
from __future__ import annotations

import json
import math
import time as _time
from datetime import datetime, time, timedelta
from pathlib import Path

import pandas as pd

from .config import Config

LEVELS = {0: "Low", 1: "Medium", 2: "High"}


def hhmm(s: str) -> time:
    h, m = str(s).split(":")
    return time(int(h), int(m))


def usual_move_pct(closes: pd.Series, days: int = 20, floor: float = 0.5) -> float:
    """Typical daily move (standard deviation of daily % changes), never below `floor` so calm spells don't
    make ordinary wiggles look like a crash."""
    r = closes.pct_change().dropna().iloc[-days:]
    return max(floor, float(r.std() * 100)) if len(r) >= 5 else 1.0


def rsi(closes: pd.Series, days: int = 14) -> float | None:
    d = closes.diff().dropna()
    if len(d) < days + 1:
        return None
    up = d.clip(lower=0).ewm(alpha=1 / days, adjust=False).mean().iloc[-1]
    dn = (-d.clip(upper=0)).ewm(alpha=1 / days, adjust=False).mean().iloc[-1]
    if dn == 0:
        return 100.0
    return float(100 - 100 / (1 + up / dn))


class YahooIntraday:
    """Today's one-minute bars from Yahoo Finance (free; can lag the exchange by a minute or more)."""

    def bars(self, tickers: list[str]) -> dict[str, pd.DataFrame]:
        import yfinance as yf
        df = yf.download(tickers=" ".join(tickers), period="1d", interval="1m", group_by="ticker",
                         progress=False, auto_adjust=False, threads=True)
        out = {}
        for t in tickers:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                sub = sub.dropna(subset=["Close"])
                if sub.empty:
                    continue
                idx = sub.index.tz_convert("Asia/Kolkata") if getattr(sub.index, "tz", None) is not None else sub.index
                sub = sub.copy()
                sub.index = idx
                out[t] = sub[["Open", "High", "Low", "Close"]]
            except Exception:
                continue
        return out

    def prev_closes(self, tickers: list[str]) -> dict[str, float]:
        import yfinance as yf
        out = {}
        df = yf.download(tickers=" ".join(tickers), period="10d", interval="1d", group_by="ticker",
                         progress=False, auto_adjust=False, threads=True)
        today = datetime.now().date()
        for t in tickers:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                sub = sub.dropna(subset=["Close"])
                sub = sub[[d.date() < today for d in sub.index]]
                out[t] = float(sub["Close"].iloc[-1])
            except Exception:
                continue
        return out


class Watcher:
    def __init__(self, cfg: Config, quotes=None, clock=None, sleep=None, timing: dict | None = None, checkpoint=None,
                 snapshot_path: Path | None = None, stop_check=None):
        self.stop_check = stop_check
        self.cfg = cfg
        self.quotes = quotes or YahooIntraday()
        self.clock = clock
        self.sleep = sleep or _time.sleep
        self.timing = timing or {}
        self.checkpoint = checkpoint
        self.snapshot_path = snapshot_path
        self.events: list[dict] = []
        self.snap: dict = {}

    # ------------------------------------------------------------------ helpers
    def _now(self) -> datetime:
        if self.clock:
            return self.clock()
        from .runner import now_ist
        return now_ist()

    def _event(self, now: datetime, text: str) -> None:
        self.events.append({"time": now.strftime("%H:%M"), "text": text})

    def _save(self, status: str) -> None:
        if not self.snapshot_path:
            return
        self.snap["status"] = status
        self.snap["events"] = self.events[-200:]
        try:
            self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.snapshot_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.snap, ensure_ascii=False, default=str), encoding="utf-8")
            tmp.replace(self.snapshot_path)
        except Exception:
            pass

    def params(self) -> tuple[float, float, bool]:
        tr = self.cfg.trading
        t = self.timing or {}
        if tr.use_trained and t.get("status") == "trained":
            return float(t.get("rebound_pct", tr.rebound_pct)), float(t.get("pullback_pct", tr.pullback_pct)), True
        return tr.rebound_pct, tr.pullback_pct, False

    # ------------------------------------------------------------------ risk
    def assess(self, sym: str, role: str, price: float, prev: float | None, move: float, market: dict, morning: dict,
               daily: pd.Series | None) -> dict:
        lvl, why = 0, []
        if prev:
            chg = (price / prev - 1) * 100
            if chg <= -2 * move:
                lvl = 2
                why.append(f"down {chg:.1f}% today, over twice its usual daily move ({move:.1f}%)")
            elif chg <= -move:
                lvl = max(lvl, 1)
                why.append(f"down {chg:.1f}% today, more than its usual daily move ({move:.1f}%)")
        equity = role in ("equity", "pick")
        if equity:
            if market.get("level", 0) == 2:
                lvl = 2
                why += market["reasons"]
            elif market.get("level", 0) == 1:
                lvl = max(lvl, 1)
                why += market["reasons"]
            if morning.get("regime") == "Risk-off":
                lvl = max(lvl, 1)
                why.append("market situation is Risk-off")
            if morning.get("news_brake"):
                lvl = 2
                why.append("news brake is on (very negative headlines)")
        if daily is not None and len(daily) >= 200 and equity:
            ma = float(daily.iloc[-200:].mean())
            if price < ma:
                lvl = max(lvl, 1)
                why.append("in a downtrend (below its 200-day average)")
        r = rsi(daily) if daily is not None else None
        overbought = r is not None and r >= 75
        if overbought:
            why.append(f"overbought (RSI {r:.0f})")
        return {"level": lvl, "label": LEVELS[lvl], "reasons": why, "rsi": round(r, 1) if r is not None else None,
                "overbought": overbought}

    def market_risk(self, nifty: float | None, nifty_prev: float | None, vix: float | None, vix_prev: float | None) -> dict:
        lvl, why = 0, []
        out = {"nifty_chg": None, "vix_chg": None}
        if nifty and nifty_prev:
            c = (nifty / nifty_prev - 1) * 100
            out["nifty_chg"] = round(c, 2)
            if c <= -2.5:
                lvl, _ = 2, why.append(f"sharp market fall: Nifty {c:.1f}% today")
            elif c <= -1.5:
                lvl = max(lvl, 1)
                why.append(f"market falling: Nifty {c:.1f}% today")
        if vix and vix_prev:
            c = (vix / vix_prev - 1) * 100
            out["vix_chg"] = round(c, 1)
            if c >= 15:
                lvl = max(lvl, 1)
                why.append(f"fear gauge (India VIX) up {c:.0f}% today")
        out.update({"level": lvl, "label": LEVELS[lvl], "reasons": why})
        return out

    # ------------------------------------------------------------------ main loop
    def execute(self, intents: list, ctx: dict, on_fill, on_postpone) -> list[str]:
        cfg, tr = self.cfg, self.cfg.trading
        today = ctx["today"]
        closes = ctx["closes"]
        broker, live = ctx["broker"], ctx.get("live", False)
        rebound, pullback, trained = self.params()
        roles = {e.symbol: e.role for e in cfg.etfs}
        yahoo = {e.symbol: e.yahoo for e in cfg.etfs}
        for it in intents:
            yahoo.setdefault(it.symbol, f"{it.symbol}.NS")
            if it.bucket == "pick":
                roles.setdefault(it.symbol, "pick")
        syms = sorted({it.symbol for it in intents})
        idx = {"nifty": cfg.picker.regime_index, "vix": cfg.picker.vix_index}
        tickers = [yahoo[s] for s in syms] + list(idx.values())

        def daily_hist(sym):
            c = closes.get(sym)
            if c is None or not len(c):
                return None
            return c[[d < today for d in c.index]] if c.index[-1] == today else c

        hist = {s: daily_hist(s) for s in syms}
        prev = {s: (float(hist[s].iloc[-1]) if hist[s] is not None and len(hist[s]) else None) for s in syms}
        move = {s: (usual_move_pct(hist[s]) if hist[s] is not None else 1.0) for s in syms}
        try:
            ip = self.quotes.prev_closes(list(idx.values()))
        except Exception:
            ip = {}
        an = ctx.get("analysis")
        morning = {"regime": (an.regime.get("label") if an else None), "news_brake": bool(an and an.news.get("brake"))}

        start_dt = datetime.combine(today, hhmm(tr.start), tzinfo=self._now().tzinfo)
        deadline_dt = datetime.combine(today, hhmm(tr.buy_deadline), tzinfo=start_dt.tzinfo)
        end_dt = datetime.combine(today, hhmm(tr.end), tzinfo=start_dt.tzinfo)
        orders = [{"it": it, "status": "waiting", "note": "", "armed_at": None, "high": None,
                   "budget": it.qty * it.limit_price} for it in intents]
        self.snap = {"date": today.isoformat(), "mode": "live" if live else "paper", "started": self._now().isoformat(timespec="minutes"),
                     "params": {"rebound_pct": rebound, "pullback_pct": pullback, "trained": trained,
                                "poll_seconds": tr.poll_seconds, "start": tr.start, "buy_deadline": tr.buy_deadline, "end": tr.end,
                                "take_profit_pct": tr.take_profit_pct},
                     "symbols": {}, "orders": [], "market": {}}
        self._event(self._now(), f"Watching {len(intents)} order(s): buy on a {rebound:g}% bounce off the day's low, "
                                 f"sell on a {pullback:g}% slip from the day's high{' (learned from recent prices)' if trained else ''}.")
        while self._now() < start_dt:
            self._save("waiting for the market")
            self.sleep(min(60, max(1, (start_dt - self._now()).total_seconds())))
        self.snap["started"] = self._now().isoformat(timespec="minutes")

        failures, last_ck = 0, self._now()
        lines: list[str] = []
        last = {}

        def fill(o, price, now, why):
            it = o["it"]
            px = round(price * ((1.0005 if it.side == "BUY" else 0.9995) if live else 1.0), 2)
            if it.side == "BUY":
                q = math.floor(o["budget"] / px)
                if q <= 0:
                    o["status"], o["note"] = "skipped", "price above the budget for one unit"
                    return
                it.qty = q
            it.limit_price = px
            try:
                res = broker.place(it)
            except Exception as exc:
                res = {"status": "ERROR", "order_id": "", "note": str(exc)}
            on_fill(it, res, now.strftime("%H:%M"))
            ok = str(res["status"]).upper() not in ("REJECTED", "FAILED", "CANCELLED", "ERROR")
            o["status"] = "filled" if ok else "failed"
            o["note"] = why if ok else res.get("note", "")
            o["filled_price"], o["filled_time"] = px, now.strftime("%H:%M")
            self._event(now, f"{'Bought' if it.side == 'BUY' else 'Sold'} {it.qty} {it.symbol} at ₹{px:,.2f}: {why}" if ok
                        else f"{it.symbol} {it.side} failed: {res.get('note', '')}")
            if self.checkpoint:
                self._save("watching")
                try:
                    self.checkpoint()
                except Exception:
                    pass

        paused = False
        while True:
            now = self._now()
            if now >= end_dt:
                break
            if self.stop_check:
                try:
                    if self.stop_check():
                        paused = True
                        self._event(now, "Paused from the dashboard: no more orders today.")
                        break
                except Exception:
                    pass
            try:
                bars = self.quotes.bars(tickers)
                failures = 0
            except Exception as exc:
                failures += 1
                self._event(now, f"Price check failed ({exc}); trying again.")
                bars = {}
            if not bars and failures == 0 and now > start_dt + timedelta(minutes=30) and not last:
                self._event(now, "No prices today after 30 minutes: market holiday or data problem. Stopping.")
                break
            snap_syms = {}
            nifty = vix = None
            for key, t in idx.items():
                b = bars.get(t)
                if b is not None and len(b):
                    if key == "nifty":
                        nifty = float(b["Close"].iloc[-1])
                    else:
                        vix = float(b["Close"].iloc[-1])
            mk = self.market_risk(nifty, ip.get(idx["nifty"]), vix, ip.get(idx["vix"]))
            info = {}
            for s in syms:
                b = bars.get(yahoo[s])
                if b is None or not len(b):
                    if s in last:
                        info[s] = last[s]
                    continue
                since = b[b.index >= start_dt] if len(b[b.index >= start_dt]) else b
                price = float(b["Close"].iloc[-1])
                rk = self.assess(s, roles.get(s, "equity"), price, prev[s], move[s], mk, morning, hist[s])
                info[s] = {"price": price, "low": float(since["Low"].min()), "high": float(since["High"].max()),
                           "bars": since, "risk": rk}
                last[s] = info[s]
                snap_syms[s] = {"price": round(price, 2), "prev_close": round(prev[s], 2) if prev[s] else None,
                                "chg_pct": round((price / prev[s] - 1) * 100, 2) if prev[s] else None,
                                "low": round(info[s]["low"], 2), "high": round(info[s]["high"], 2),
                                "usual_move_pct": round(move[s], 2), "risk": rk}
            for o in orders:
                if o["status"] not in ("waiting", "armed"):
                    continue
                it = o["it"]
                d = info.get(it.symbol)
                if not d:
                    continue
                price, rk = d["price"], d["risk"]
                if it.side == "BUY":
                    need = rebound * (2 if rk["level"] == 1 else 1)
                    if rk["level"] == 2:
                        o["note"] = "waiting: " + "; ".join(rk["reasons"][:2])
                        if now >= deadline_dt:
                            o["status"] = "postponed"
                            on_postpone(it, "risk is high at the deadline: " + "; ".join(rk["reasons"][:2]))
                            self._event(now, f"{it.symbol}: buy postponed to the next trading day ({rk['reasons'][0] if rk['reasons'] else 'high risk'}).")
                        continue
                    if now >= start_dt + timedelta(minutes=5) and price >= d["low"] * (1 + need / 100):
                        fill(o, price, now, f"bounced {(price / d['low'] - 1) * 100:.2f}% off today's low ₹{d['low']:,.2f}")
                    elif now >= deadline_dt:
                        fill(o, price, now, f"buy deadline {tr.buy_deadline} (today's low so far ₹{d['low']:,.2f})")
                    else:
                        o["note"] = f"waiting for a {need:g}% bounce off ₹{d['low']:,.2f} (now ₹{price:,.2f})"
                    continue
                # SELL
                trig = it.trigger or 0.0
                if trig and price < trig and o["status"] == "waiting":
                    o["note"] = f"sells once ₹{trig:,.2f} is reached (now ₹{price:,.2f}, {(trig / price - 1) * 100:+.1f}% away)"
                    continue
                if o["status"] == "waiting":
                    o["status"], o["armed_at"], o["high"] = "armed", now, price
                    self._event(now, f"{it.symbol}: {'take-profit target ₹' + format(trig, ',.2f') + ' reached' if trig else 'sell order active'}; "
                                     f"waiting for a {pullback:g}% slip from the high to sell.")
                o["high"] = max(o["high"] or price, float(d["bars"][d["bars"].index >= o["armed_at"]]["High"].max())
                                if len(d["bars"][d["bars"].index >= o["armed_at"]]) else price, price)
                if trig and price < trig:
                    o["status"], o["armed_at"], o["high"] = "waiting", None, None
                    self._event(now, f"{it.symbol}: fell back below the take-profit target; waiting again.")
                    continue
                pb = pullback / 2 if (rk["level"] >= 1 or rk["overbought"]) else pullback
                if rk["level"] == 2 and trig:
                    fill(o, price, now, "protecting the profit: risk turned high (" + "; ".join(rk["reasons"][:1]) + ")")
                elif price <= o["high"] * (1 - pb / 100):
                    fill(o, price, now, f"slipped {(1 - price / o['high']) * 100:.2f}% from the high ₹{o['high']:,.2f}"
                                        + (f" (target ₹{trig:,.2f})" if trig else ""))
                elif now + timedelta(seconds=tr.poll_seconds) >= end_dt:
                    fill(o, price, now, "end of the day, still above the target" if trig else "end of the day")
                else:
                    o["note"] = f"high ₹{o['high']:,.2f}; sells on a {pb:g}% slip (₹{o['high'] * (1 - pb / 100):,.2f})"
            self.snap["symbols"] = {**self.snap.get("symbols", {}), **snap_syms}
            self.snap["market"] = mk
            self.snap["updated"] = now.isoformat(timespec="minutes")
            self.snap["orders"] = [{"symbol": o["it"].symbol, "side": o["it"].side, "kind": o["it"].kind, "reason": o["it"].reason,
                                    "qty": o["it"].qty, "status": o["status"], "trigger": o["it"].trigger or None, "note": o["note"],
                                    "filled_price": o.get("filled_price"), "filled_time": o.get("filled_time")} for o in orders]
            self._save("watching")
            if self.checkpoint and (now - last_ck) >= timedelta(minutes=30):
                last_ck = now
                try:
                    self.checkpoint()
                except Exception:
                    pass
            pending_buys = [o for o in orders if o["it"].side == "BUY" and o["status"] == "waiting"]
            pending_sells = [o for o in orders if o["it"].side == "SELL" and o["status"] in ("waiting", "armed")]
            if not pending_buys and not pending_sells:
                break
            self.sleep(tr.poll_seconds)

        now = self._now()
        for o in orders:
            if o["it"].side == "BUY" and o["status"] == "waiting" and not paused:
                o["status"] = "postponed"
                on_postpone(o["it"], "no price data before the close")
            elif paused and o["status"] in ("waiting", "armed"):
                o["status"] = "paused"
        done = [o for o in orders if o["status"] == "filled"]
        lines.append(f"Watched the market {self.snap['started'][11:16]}–{now:%H:%M}: {len(done)} of {len(orders)} order(s) done.")
        self.snap["orders"] = [{"symbol": o["it"].symbol, "side": o["it"].side, "kind": o["it"].kind, "reason": o["it"].reason,
                                "qty": o["it"].qty, "status": ("not reached" if o["status"] == "waiting" and o["it"].side == "SELL" else o["status"]),
                                "trigger": o["it"].trigger or None, "note": o["note"],
                                "filled_price": o.get("filled_price"), "filled_time": o.get("filled_time")} for o in orders]
        self._event(now, "Finished for the day.")
        self._save("finished")
        return lines
