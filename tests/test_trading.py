"""Charges, take-profit, weekly limit, the market-hours watcher and the timing training."""
from __future__ import annotations

import csv
import json
import unittest
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from etfbot import risk, runner, timing
from etfbot.broker import PaperBroker
from etfbot.charges import Lot, order_charges, price_for_net_profit, sell_estimate
from etfbot.config import Charges, Tax
from etfbot.state import LEDGER_FIELDS, State, Store
from etfbot.strategy import Intent
from etfbot.watch import Watcher

from test_bot import IST, PriceFiles, Tmp, bdays, series, write_prices


class TestCharges(unittest.TestCase):
    c, t = Charges(), Tax()

    def test_buy_and_sell_charges(self):
        b = order_charges("BUY", 10000, "equity", self.c)
        self.assertEqual(b["brokerage"], 10.0)
        self.assertEqual(b["stamp"], 1.5)
        self.assertEqual(b["stt"], 0.0)
        self.assertAlmostEqual(b["total"], 13.68, places=2)
        s = order_charges("SELL", 10000, "equity", self.c)
        self.assertEqual(s["dp"], 20)
        self.assertEqual(s["stt"], 0.1)
        self.assertAlmostEqual(s["total"], 35.88, places=2)
        self.assertEqual(order_charges("SELL", 10000, "gold", self.c)["stt"], 0.0)       # no STT on gold ETFs
        self.assertEqual(order_charges("SELL", 90, "equity", self.c)["dp"], 0.0)         # no DP under Rs 100
        self.assertEqual(order_charges("BUY", 1000, "equity", self.c)["brokerage"], 5)   # Rs 5 minimum
        self.assertEqual(order_charges("BUY", 50000, "equity", self.c)["brokerage"], 20)  # Rs 20 cap

    def test_tax_short_and_long_term(self):
        lots = [Lot(date(2026, 6, 1), 100, 100.0)]
        st = sell_estimate(100, 110, lots, date(2026, 12, 31), "equity", self.c, self.t)
        self.assertGreater(st["tax"], 0)
        self.assertAlmostEqual(st["tax"], st["st_gain"] * 0.20 * 1.04, places=1)
        lt = sell_estimate(100, 110, [Lot(date(2025, 6, 1), 100, 100.0)], date(2026, 12, 31), "equity", self.c, self.t)
        self.assertEqual(lt["tax"], 0.0)                                                  # within the Rs 1.25 lakh exemption
        lt2 = sell_estimate(100, 110, [Lot(date(2025, 6, 1), 100, 100.0)], date(2026, 12, 31), "equity", self.c, self.t,
                            ltcg_used=125000)
        self.assertAlmostEqual(lt2["tax"], lt2["lt_gain"] * 0.125 * 1.04, places=1)
        loss = sell_estimate(100, 90, lots, date(2026, 12, 31), "equity", self.c, self.t)
        self.assertEqual(loss["tax"], 0.0)
        self.assertLess(loss["net_profit"], 0)

    def test_trigger_price_reaches_target(self):
        lots = [Lot(date(2026, 6, 1), 100, 100.14)]
        p = price_for_net_profit(5, 100, lots, date(2026, 12, 31), "equity", self.c, self.t, guess=100)
        self.assertGreaterEqual(sell_estimate(100, p, lots, date(2026, 12, 31), "equity", self.c, self.t)["net_pct"], 5)
        self.assertLess(sell_estimate(100, p - 0.05, lots, date(2026, 12, 31), "equity", self.c, self.t)["net_pct"], 5)
        self.assertGreater(p, 105)                                                        # 5% net needs more than 5% gross
        gold = price_for_net_profit(5, 100, lots, date(2026, 12, 31), "gold", self.c, self.t, guess=100)
        self.assertGreater(gold, p)                                                       # slab-rate tax needs a bigger rise


class TestLedger(Tmp):
    def test_old_trade_file_gets_new_columns(self):
        st = Store(self.dir / "state", "paper")
        with st.ledger_file.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "mode", "symbol", "side", "qty", "limit_price", "value", "reason", "status", "order_id", "note"])
            w.writerow(["2026-12-31", "paper", "NIFTYBEES", "BUY", "1", "100", "100", "SIP", "FILLED (paper)", "", ""])
        st.record({"date": "2027-01-01", "mode": "paper", "symbol": "GOLDBEES", "side": "BUY", "qty": 1, "charges": 5.9})
        rows = st.rows()
        self.assertEqual(list(rows[0].keys()), LEDGER_FIELDS)
        self.assertEqual(rows[1]["charges"], "5.9")


def rising(days, start=100.0, from_day=None, to=120.0):
    vals = []
    n_after = len([d for d in days if d >= from_day])
    k = 0
    for d in days:
        if d < from_day:
            vals.append(start)
        else:
            k += 1
            vals.append(start + (to - start) * k / n_after)
    return pd.Series(vals, index=days)


class TestTakeProfit(Tmp):
    def setUp(self):
        super().setUp()
        self.days = bdays(date(2026, 12, 31), 300)
        write_prices(self.dir / "prices", {
            "NIFTYBEES": rising(self.days, 100, date(2026, 12, 8), 112),
            "JUNIORBEES": pd.Series(600.0, index=self.days),
            "GOLDBEES": pd.Series(60.0, index=self.days),
            "LIQUIDBEES": pd.Series(1000.0, index=self.days),
        })

    def test_sells_after_costs_reach_target_then_buys_back_on_dip(self):
        cfg = self.cfg(extra="trend_filter: {enabled: false}\ndip_topup: {enabled: false}\n")
        sim = [d for d in self.days if d >= date(2026, 12, 7)]
        sold_on = None
        for d in sim:
            runner.run(cfg, today=d, now=datetime.combine(d, time(11, 0), IST), send_alert=False)
            rows = Store(cfg.state_path, "paper").rows()
            if any(r["side"] == "SELL" for r in rows):
                sold_on = d
                break
        self.assertIsNotNone(sold_on)
        rows = Store(cfg.state_path, "paper").rows()
        sell = [r for r in rows if r["side"] == "SELL"][0]
        buy = [r for r in rows if r["side"] == "BUY" and r["symbol"] == "NIFTYBEES"][0]
        self.assertEqual(sell["symbol"], "NIFTYBEES")
        self.assertIn("take profit", sell["reason"])
        self.assertGreater(float(sell["charges"]), 20)                  # includes the DP charge
        cost = float(buy["value"]) + float(buy["charges"])
        self.assertGreaterEqual(float(sell["net_profit"]) / cost * 100, 5 - 0.05)
        st = Store(cfg.state_path, "paper").load()
        self.assertIn("NIFTYBEES", st.redeploy)
        self.assertGreater(st.tax_est, 0)
        self.assertGreater(st.charges_paid, 0)
        # LIQUIDBEES (safe) is never sold for profit
        self.assertFalse([r for r in rows if r["side"] == "SELL" and r["symbol"] == "LIQUIDBEES"])

    def test_buy_back_after_dip(self):
        cfg = self.cfg(extra="trend_filter: {enabled: false}\ndip_topup: {enabled: false}\n")
        st = Store(cfg.state_path, "paper")
        s = State(paper_cash=50000, redeploy={"NIFTYBEES": {"amount": 5000, "sell_price": 115.0, "date": "2026-12-20"}},
                  last_sip_month="2026-12")
        st.save(s)
        runner.run(cfg, today=date(2026, 12, 21), now=datetime(2026, 12, 21, 11, 0, tzinfo=IST), send_alert=False)
        rows = st.rows()
        self.assertTrue(any(r["side"] == "BUY" and "buy back" in r["reason"] for r in rows))
        self.assertNotIn("NIFTYBEES", st.load().redeploy)


class TestSplitRepair(unittest.TestCase):
    def test_missed_split_is_repaired_but_a_crash_is_not(self):
        from etfbot.data import repair_splits
        s = pd.Series([3000, 3010, 2990, 30.1, 30.3], index=pd.date_range("2019-01-01", periods=5))
        r, f = repair_splits(s, "GOLDBEES")
        self.assertAlmostEqual(r.iloc[0], 30.0)
        self.assertEqual(f[0]["ratio"], "1:100")
        crash = pd.Series([100, 98, 45, 46.0], index=pd.date_range("2020-03-01", periods=4))
        r2, f2 = repair_splits(crash)
        self.assertEqual(f2, [])
        self.assertEqual(r2.iloc[0], 100)


class TestAutoTarget(Tmp):
    def test_auto_uses_best_tested_target_or_holds(self):
        from etfbot.trader import effective_target
        cfg = self.cfg(extra="trading: {take_profit_auto: true}\n")
        self.assertEqual(effective_target(cfg), 5)                              # nothing tested yet: your setting
        cfg.state_path.mkdir(parents=True, exist_ok=True)
        (cfg.state_path / "timing.json").write_text(json.dumps({"take_profit": {"target_grid": {"5": 900, "15": 1100}, "hold_final": 1000}}))
        self.assertEqual(effective_target(cfg), 15.0)
        (cfg.state_path / "timing.json").write_text(json.dumps({"take_profit": {"target_grid": {"5": 900, "15": 950}, "hold_final": 1000}}))
        self.assertIsNone(effective_target(cfg))                                # holding did best: no profit sales
        cfg.trading.take_profit_auto = False
        self.assertEqual(effective_target(cfg), 5)


class TestWeeklyLimit(PriceFiles):
    def test_week_cap(self):
        cfg = self.cfg(extra="risk: {max_weekly_spend: 3000}\ntrend_filter: {enabled: false}\n")
        runner.run(cfg, today=date(2026, 12, 7), now=datetime(2026, 12, 7, 11, 0, tzinfo=IST), send_alert=False)
        rows = Store(cfg.state_path, "paper").rows()
        spent = sum(float(r["value"]) for r in rows if r["side"] == "BUY")
        self.assertLessEqual(spent, 3000 + 1)
        self.assertGreater(spent, 0)
        self.assertAlmostEqual(risk.week_spent(rows, date(2026, 12, 8)), spent, places=2)
        self.assertEqual(risk.week_spent(rows, date(2026, 12, 14)), 0.0)                 # new week


# ---------------------------------------------------------------- watcher with a fake market
class FakeClock:
    def __init__(self, start: datetime):
        self.t = start

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += timedelta(seconds=s)


class FakeQuotes:
    """paths: yahoo ticker -> function(minutes since 09:15) -> price."""

    def __init__(self, clock, paths, prev):
        self.clock, self.paths, self.prev = clock, paths, prev

    def bars(self, tickers):
        out = {}
        now = self.clock.now()
        open_ = now.replace(hour=9, minute=15, second=0, microsecond=0)
        n = int((now - open_).total_seconds() // 60) + 1
        if n <= 0:
            return {}
        idx = [open_ + timedelta(minutes=i) for i in range(n)]
        for t in tickers:
            f = self.paths.get(t)
            if not f:
                continue
            v = [f(i) for i in range(n)]
            out[t] = pd.DataFrame({"Open": v, "High": v, "Low": v, "Close": v}, index=idx)
        return out

    def prev_closes(self, tickers):
        return {t: self.prev.get(t, 100.0) for t in tickers}


class TestWatcher(Tmp):
    day = date(2026, 12, 31)

    def setUp(self):
        super().setUp()
        self.c = self.cfg(extra="trading: {use_trained: false, rebound_pct: 0.3, pullback_pct: 0.3, poll_seconds: 60}\n")
        self.state = State(paper_cash=100000, paper_holdings={"GOLDBEES": {"qty": 100, "avg": 60.0}})
        self.broker = PaperBroker(self.c, self.state)
        hist = bdays(self.day - timedelta(days=1), 260)
        level = {"NIFTYBEES": 100.0, "JUNIORBEES": 600.0, "GOLDBEES": 60.0, "LIQUIDBEES": 1000.0}
        rng = np.random.default_rng(3)
        self.closes = {}
        for k, (s, v) in enumerate(level.items()):
            walk = np.cumsum(rng.normal(0.0004, 0.008, len(hist)))
            ser = v * np.exp(walk - walk[-1])                       # ends exactly at today's starting level
            self.closes[s] = pd.Series(ser, index=hist)
        self.filled, self.postponed = [], []

    def watch(self, intents, paths, prev=None):
        clock = FakeClock(datetime(2026, 12, 31, 9, 0, tzinfo=IST))
        q = FakeQuotes(clock, paths, prev or {"^NSEI": 100.0, "^INDIAVIX": 13.0})
        w = Watcher(self.c, quotes=q, clock=clock.now, sleep=clock.sleep, snapshot_path=self.dir / "state" / "watch.json")
        ctx = {"cfg": self.c, "today": self.day, "now": clock.now(), "closes": self.closes, "broker": self.broker,
               "state": self.state, "analysis": None, "live": False}
        lines = w.execute(intents, ctx, lambda it, res, when=None: self.filled.append((it, res, when)),
                          lambda it, why: self.postponed.append((it, why)))
        return w, lines

    def test_buys_on_bounce_near_low(self):
        # an ordinary dip: falls from 100 to 99 by 10:15, then climbs back
        path = lambda i: 100 - 1 / 60 * i if i <= 60 else 99 + 0.02 * (i - 60)
        it = Intent("NIFTYBEES", "BUY", 5000, "SIP", 50, 100.3, 100.0, kind="sip")
        w, _ = self.watch([it], {"NIFTYBEES.NS": path, "^NSEI": lambda i: 100.0, "^INDIAVIX": lambda i: 13.0})
        self.assertEqual(len(self.filled), 1)
        bought = self.filled[0][0]
        self.assertLess(bought.limit_price, 99.5)                    # close to the low of 99
        self.assertGreaterEqual(bought.limit_price, 99 * 1.003 - 0.01)
        self.assertLessEqual(bought.qty * bought.limit_price, 5016)  # stays within the planned budget
        snap = json.loads((self.dir / "state" / "watch.json").read_text())
        self.assertEqual(snap["status"], "finished")
        self.assertEqual(snap["orders"][0]["status"], "filled")

    def test_deadline_buy_when_no_bounce(self):
        path = lambda i: 100 - 0.001 * i                             # gentle steady fall all day, never a 0.3% bounce
        it = Intent("NIFTYBEES", "BUY", 5000, "SIP", 50, 100.3, 100.0, kind="sip")
        self.watch([it], {"NIFTYBEES.NS": path, "^NSEI": lambda i: 100.0, "^INDIAVIX": lambda i: 13.0})
        self.assertEqual(len(self.filled), 1)
        self.assertEqual(self.filled[0][2], "15:10")

    def test_high_risk_postpones_buy(self):
        path = lambda i: 100 - 0.03 * i                              # falls ~10% by the deadline: far beyond its usual move
        it = Intent("NIFTYBEES", "BUY", 5000, "SIP", 50, 100.3, 100.0, kind="sip")
        w, _ = self.watch([it], {"NIFTYBEES.NS": path, "^NSEI": lambda i: 100.0, "^INDIAVIX": lambda i: 13.0})
        self.assertFalse(self.filled)
        self.assertEqual(len(self.postponed), 1)
        self.assertIn("usual daily move", self.postponed[0][1])

    def test_sharp_fall_waits_for_calmer_prices(self):
        # a 3% fall within an hour is far beyond NIFTYBEES' usual move: it waits until the fall eases, then buys
        path = lambda i: 100 - 0.05 * i if i <= 60 else 97 + 0.02 * (i - 60)
        it = Intent("NIFTYBEES", "BUY", 5000, "SIP", 50, 100.3, 100.0, kind="sip")
        self.watch([it], {"NIFTYBEES.NS": path, "^NSEI": lambda i: 100.0, "^INDIAVIX": lambda i: 13.0})
        bought = self.filled[0][0]
        self.assertGreater(bought.limit_price, 97.6)                 # not during the steep fall
        self.assertLess(bought.limit_price, 100.0)                   # but still below the morning price

    def test_market_crash_postpones_equity_buy(self):
        path = lambda i: 100.0
        it = Intent("NIFTYBEES", "BUY", 5000, "SIP", 50, 100.3, 100.0, kind="sip")
        self.watch([it], {"NIFTYBEES.NS": path, "^NSEI": lambda i: 100 - 0.02 * i, "^INDIAVIX": lambda i: 13.0})
        self.assertFalse(self.filled)
        self.assertIn("market", self.postponed[0][1])

    def test_take_profit_sells_near_high(self):
        # GOLDBEES climbs from 60 to 66 by 12:15 then eases off; target 64
        path = lambda i: 60 + 0.033 * i if i <= 180 else 66 - 0.01 * (i - 180)
        it = Intent("GOLDBEES", "SELL", 6400, "take profit", 100, 64.0, 60.0, trigger=64.0, kind="takeprofit")
        self.watch([it], {"GOLDBEES.NS": path, "^NSEI": lambda i: 100.0, "^INDIAVIX": lambda i: 13.0})
        self.assertEqual(len(self.filled), 1)
        sold = self.filled[0][0]
        self.assertGreater(sold.limit_price, 65.5)                   # close to the high of ~66
        self.assertGreaterEqual(sold.limit_price, 64.0)

    def test_take_profit_not_reached_keeps_holding(self):
        path = lambda i: 60 + 0.002 * i
        it = Intent("GOLDBEES", "SELL", 6400, "take profit", 100, 64.0, 60.0, trigger=64.0, kind="takeprofit")
        w, _ = self.watch([it], {"GOLDBEES.NS": path, "^NSEI": lambda i: 100.0, "^INDIAVIX": lambda i: 13.0})
        self.assertFalse(self.filled)
        snap = json.loads((self.dir / "state" / "watch.json").read_text())
        self.assertEqual(snap["orders"][0]["status"], "not reached")


class TestWatchRunAndCarry(PriceFiles):
    def test_postponed_buy_is_retried_next_day(self):
        cfg = self.cfg(extra="trend_filter: {enabled: false}\ndip_topup: {enabled: false}\n")

        class Postpone:
            def execute(self, intents, ctx, on_fill, on_postpone):
                for it in intents:
                    on_postpone(it, "risk is high")
                return ["postponed all"]

        d1, d2 = date(2026, 12, 7), date(2026, 12, 8)
        runner.run(cfg, today=d1, now=datetime(2026, 12, 7, 11, 0, tzinfo=IST), send_alert=False, executor=Postpone())
        st = Store(cfg.state_path, "paper").load()
        self.assertEqual(st.last_sip_month, "2026-12")                       # SIP is not repeated...
        self.assertTrue(st.carry)                                            # ...its buys wait instead
        out = runner.run(cfg, today=d2, now=datetime(2026, 12, 8, 11, 0, tzinfo=IST), send_alert=False)
        rows = Store(cfg.state_path, "paper").rows()
        self.assertTrue(any("postponed on 2026-12-07" in r["reason"] for r in rows))
        self.assertFalse(Store(cfg.state_path, "paper").load().carry)


# ---------------------------------------------------------------- timing training
def fake_5m(days=40, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for t in ("NIFTYBEES.NS", "GOLDBEES.NS"):
        rows, idx = [], []
        d = date(2026, 10, 1)
        price = 100.0
        made = 0
        while made < days:
            if d.weekday() < 5:
                made += 1
                dip = rng.uniform(0.3, 1.5)
                at = rng.integers(10, 60)
                for k in range(75):
                    ts = datetime.combine(d, time(9, 15)) + timedelta(minutes=5 * k)
                    shape = -dip * min(k, at) / at + dip * max(0, k - at) / (75 - at) * 0.8
                    p = price * (1 + shape / 100 + rng.normal(0, 0.0005))
                    rows.append((p, p * 1.0005, p * 0.9995, p, 1000))
                    idx.append(ts)
            d += timedelta(days=1)
        out[t] = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex(idx))
    return out


class TestTiming(PriceFiles):
    def test_intraday_training_beats_buying_at_1030(self):
        cfg = self.cfg()
        m = timing.train_intraday(cfg, fake_5m())
        self.assertIn(m["status"], ("trained", "trained, not better"))
        self.assertIn(m["rebound_pct"], timing.REBOUNDS)
        self.assertGreater(m["buy"]["saving_vs_1030_pct"], 0)        # these made-up days dip after the open
        self.assertIn("buy rule", m["note"])

    def test_backtest_keeps_every_rupee(self):
        cfg = self.cfg()
        px = pd.DataFrame(timing.fetch_daily(cfg, date(2026, 12, 31))).sort_index().ffill().dropna()
        hold = timing.simulate(cfg, px, False)
        never = timing.simulate(cfg, px, True, tp_pct=10000)        # a target never reached = just holding
        self.assertEqual(never["sells"], 0)
        self.assertAlmostEqual(never["final_after_tax"], hold["final_after_tax"], delta=1)
        # a flat market: selling never pays, so nothing is sold and nothing is lost
        flat = pd.DataFrame({c: 100.0 for c in px.columns}, index=px.index)
        f = timing.simulate(cfg, flat, True)
        self.assertEqual(f["sells"], 0)
        self.assertLessEqual(f["final_after_tax"], f["invested"])    # only charges are lost
        self.assertGreater(f["final_after_tax"], f["invested"] * 0.99)
        # a market that rises then falls back: sales happen, and no money goes missing (the gap to holding
        # is at most what the sales cost in charges and tax, plus a little cash waiting between rebuys)
        n = len(px.index)
        up_down = pd.DataFrame({c: [100 + 30 * min(i, n - i) / (n / 2) for i in range(n)] for c in px.columns}, index=px.index)
        tp = timing.simulate(cfg, up_down, True)
        hold2 = timing.simulate(cfg, up_down, False)
        self.assertGreater(tp["sells"], 0)
        self.assertLess(abs(tp["final_after_tax"] - hold2["final_after_tax"]),
                        (tp["charges"] - hold2["charges"]) + tp["tax"] + 0.05 * tp["invested"])

    def test_take_profit_backtest_and_ensure(self):
        cfg = self.cfg()
        out = timing.ensure(cfg, date(2026, 12, 31), fetch_bars=lambda t: fake_5m(30), force=True)
        self.assertEqual(out["take_profit"]["status"], "tested")
        w = list(out["take_profit"]["windows"].values())[0]
        self.assertGreater(w["sip_only"]["invested"], 0)
        self.assertEqual(w["sip_only"]["invested"], w["take_profit"]["invested"])
        self.assertIn(out["take_profit"]["best_target"], (3, 5, 8, 10, 15, 20, 30))
        self.assertTrue((cfg.state_path / "timing.json").exists())
        self.assertIn(out["status"], ("trained", "trained, not better"))
