"""Tests with made-up prices. Run: python -m unittest discover -s tests -v"""
from __future__ import annotations

import csv
import math
import shutil
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from etfbot import risk, runner
from etfbot.config import ConfigError, load_config
from etfbot.state import State
from etfbot.strategy import CASH, allocate, decide

IST = runner.IST

BASE_CFG = """
live_trading_enabled: {live}
price_source: csv
csv_folder: prices
state_folder: state
etfs:
  - {{symbol: NIFTYBEES, weight: 0.5, role: equity}}
  - {{symbol: JUNIORBEES, weight: 0.2, role: equity}}
  - {{symbol: GOLDBEES, weight: 0.2, role: gold}}
  - {{symbol: LIQUIDBEES, weight: 0.1, role: safe}}
sip: {{amount: 10000, day_of_month: 5}}
dip_topup: {{amount: 5000, dip_pct: 5, max_per_month: 2, min_gap_days: 7}}
paper: {{starting_cash: 100000, cost_pct: 0.1}}
"""


def bdays(end: date, n: int) -> list[date]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


def series(days, start, drift, vol, seed):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, len(days))
    return pd.Series(start * np.exp(np.cumsum(r)), index=days)


def write_prices(folder: Path, data: dict[str, pd.Series]):
    folder.mkdir(parents=True, exist_ok=True)
    for s, ser in data.items():
        with (folder / f"{s}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "close"])
            for d, v in ser.items():
                w.writerow([d.isoformat(), round(float(v), 2)])


class Tmp(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def cfg(self, live=False, extra=""):
        p = self.dir / "config.yaml"
        p.write_text(BASE_CFG.format(live=str(live).lower()) + extra)
        return load_config(p)


class TestAllocate(unittest.TestCase):
    def test_buy_only_moves_toward_target(self):
        a = allocate(10000, {"A": 60000, "B": 30000}, {"A": 0.5, "B": 0.5})
        self.assertAlmostEqual(sum(a.values()), 10000)
        self.assertGreater(a["B"], a["A"] if "A" in a else 0)
        self.assertNotIn("A", a)  # A is already above its 50%

    def test_empty_portfolio_follows_weights(self):
        a = allocate(10000, {}, {"A": 0.7, "B": 0.3})
        self.assertAlmostEqual(a["A"], 7000)
        self.assertAlmostEqual(a["B"], 3000)


class TestConfig(Tmp):
    def test_weights_must_add_to_one(self):
        p = self.dir / "c.yaml"
        p.write_text("etfs:\n  - {symbol: A, weight: 0.5}\n  - {symbol: B, weight: 0.4}\n")
        with self.assertRaises(ConfigError):
            load_config(p)

    def test_unknown_setting_rejected(self):
        p = self.dir / "c.yaml"
        p.write_text("etfs:\n  - {symbol: A, weight: 1}\nsip: {amout: 5}\n")
        with self.assertRaises(ConfigError):
            load_config(p)


class TestRules(Tmp):
    def closes(self, today, nifty_drift=0.0005, nifty_last_drop=0.0):
        days = bdays(today, 260)
        c = {
            "NIFTYBEES": series(days, 250, nifty_drift, 0.008, 1),
            "JUNIORBEES": series(days, 600, 0.0004, 0.01, 2),
            "GOLDBEES": series(days, 60, 0.0003, 0.007, 3),
            "LIQUIDBEES": pd.Series(1000.0, index=days),
        }
        if nifty_last_drop:
            c["NIFTYBEES"].iloc[-1] = c["NIFTYBEES"].iloc[-30:-1].mean() * (1 - nifty_last_drop)
        return c

    def test_sip_due_once_per_month(self):
        cfg = self.cfg()
        today = date(2026, 12, 7)
        plan = decide(cfg, today, self.closes(today), {}, State())
        self.assertTrue(plan.sip_due)
        self.assertTrue(any("SIP" in i.reason for i in plan.intents))
        plan2 = decide(cfg, today, self.closes(today), {}, State(last_sip_month="2026-12"))
        self.assertFalse(plan2.sip_due)

    def test_sip_not_before_day(self):
        cfg = self.cfg()
        today = date(2026, 12, 3)
        self.assertFalse(decide(cfg, today, self.closes(today), {}, State()).sip_due)

    def test_trend_filter_moves_money_to_safe(self):
        cfg = self.cfg()
        today = date(2026, 12, 7)
        c = self.closes(today, nifty_drift=-0.002)  # steady fall: below 200-day average
        plan = decide(cfg, today, c, {}, State())
        syms = {i.symbol for i in plan.intents}
        self.assertNotIn("NIFTYBEES", syms)
        liquid = [i for i in plan.intents if i.symbol == "LIQUIDBEES"][0]
        self.assertGreater(liquid.amount, 5000)  # its 10% plus Nifty's 50%
        self.assertTrue(any("200-day" in n for n in plan.notes))

    def test_trend_filter_without_safe_keeps_cash(self):
        p = self.dir / "c.yaml"
        p.write_text("price_source: csv\netfs:\n  - {symbol: NIFTYBEES, weight: 0.6, role: equity}\n  - {symbol: GOLDBEES, weight: 0.4, role: gold}\n")
        cfg = load_config(p)
        today = date(2026, 12, 7)
        c = self.closes(today, nifty_drift=-0.002)
        c = {k: c[k] for k in ("NIFTYBEES", "GOLDBEES")}
        plan = decide(cfg, today, c, {}, State())
        spent = sum(i.amount for i in plan.intents)
        self.assertLess(spent, 10000 * 0.5)
        self.assertTrue(any("kept as cash" in n for n in plan.notes))

    def test_dip_topup(self):
        cfg = self.cfg(extra="trend_filter: {enabled: false}\n")
        today = date(2026, 12, 3)  # before SIP day, so only the dip rule acts
        c = self.closes(today, nifty_last_drop=0.08)
        plan = decide(cfg, today, c, {}, State())
        self.assertEqual(plan.dip_symbol, "NIFTYBEES")
        self.assertEqual(len(plan.intents), 1)
        self.assertIn("dip", plan.intents[0].reason)
        used = State(dip_month="2026-12", dip_count=2)
        plan2 = decide(cfg, today, c, {}, used)
        self.assertIsNone(plan2.dip_symbol)
        recent = State(dip_last={"NIFTYBEES": "2026-11-30"})
        self.assertIsNone(decide(cfg, today, c, {}, recent).dip_symbol)

    def test_whole_units_and_limit_price(self):
        cfg = self.cfg()
        today = date(2026, 12, 7)
        c = self.closes(today)
        intents = decide(cfg, today, c, {}, State()).intents
        for i in intents:
            self.assertIsInstance(i.qty, int)
            self.assertAlmostEqual(i.limit_price, round(i.ref_price * 1.003, 2))
        spent = sum(i.value for i in intents)
        cheapest = min(i.limit_price for i in intents)
        self.assertLessEqual(spent, 10000)
        self.assertLess(10000 - spent, cheapest)  # leftover is smaller than one more unit

    def test_rebalance_sell_only_when_allowed(self):
        today = date(2026, 12, 7)
        c = self.closes(today)
        heavy = {"GOLDBEES": int(200000 / c["GOLDBEES"].iloc[-1])}
        cfg = self.cfg()
        self.assertFalse(any(i.side == "SELL" for i in decide(cfg, today, c, heavy, State()).intents))
        cfg2 = self.cfg(extra="rebalance: {allow_sell: true, band_pct: 5}\n")
        sells = [i for i in decide(cfg2, today, c, heavy, State()).intents if i.side == "SELL"]
        self.assertEqual([s.symbol for s in sells], ["GOLDBEES"])
        self.assertLessEqual(sells[0].qty, heavy["GOLDBEES"])


class TestRisk(Tmp):
    def test_limits(self):
        cfg = self.cfg(extra="risk: {max_order_value: 3000, max_daily_spend: 5000}\n")
        today = date(2026, 12, 7)
        c = TestRules.closes(self, today)
        plan = decide(cfg, today, c, {}, State())
        ok, notes = risk.check(cfg, plan.intents, c, cash=100000, holdings={})
        self.assertTrue(all(i.value <= 3000 for i in ok))
        self.assertLessEqual(sum(i.value for i in ok), 5000)

    def test_cash_limit_and_reserve(self):
        cfg = self.cfg(extra="risk: {min_cash_reserve: 2000}\n")
        today = date(2026, 12, 7)
        c = TestRules.closes(self, today)
        plan = decide(cfg, today, c, {}, State())
        ok, _ = risk.check(cfg, plan.intents, c, cash=4000, holdings={})
        self.assertLessEqual(sum(i.value for i in ok), 2000)

    def test_price_jump_skipped(self):
        cfg = self.cfg()
        today = date(2026, 12, 7)
        c = TestRules.closes(self, today)
        c["GOLDBEES"].iloc[-1] = c["GOLDBEES"].iloc[-2] * 1.2
        plan = decide(cfg, today, c, {}, State())
        ok, notes = risk.check(cfg, plan.intents, c, cash=100000, holdings={})
        self.assertNotIn("GOLDBEES", {i.symbol for i in ok})
        self.assertTrue(any("possible data error" in n for n in notes))

    def test_market_check(self):
        today = date(2026, 12, 7)
        c = TestRules.closes(self, today)
        self.assertIsNone(risk.market_open_check(today, c))
        self.assertIn("Weekend", risk.market_open_check(date(2026, 12, 5), c))
        self.assertIn("holiday", risk.market_open_check(date(2026, 12, 8), c))


class PriceFiles(Tmp):
    def setUp(self):
        super().setUp()
        end = date(2026, 12, 31)
        days = bdays(end, 420)
        self.days = days
        write_prices(self.dir / "prices", {
            "NIFTYBEES": series(days, 250, 0.0004, 0.009, 11),
            "JUNIORBEES": series(days, 600, 0.0003, 0.012, 12),
            "GOLDBEES": series(days, 60, 0.0003, 0.007, 13),
            "LIQUIDBEES": pd.Series(1000.0, index=days),
        })


class TestPaperRun(PriceFiles):
    def test_three_months_of_daily_runs(self):
        cfg = self.cfg()
        sim = [d for d in self.days if d >= date(2026, 10, 1)]
        for d in sim:
            runner.run(cfg, today=d, now=datetime.combine(d, datetime.min.time(), IST).replace(hour=11), send_alert=False)
        st = runner.Store(cfg.state_path, "paper").load()
        self.assertEqual(st.last_run_date, sim[-1].isoformat())
        self.assertEqual(st.last_sip_month, "2026-12")
        with (cfg.state_path / "trades_paper.csv").open() as f:
            rows = list(csv.DictReader(f))
        sip_months = {r["date"][:7] for r in rows if "SIP" in r["reason"]}
        self.assertEqual(sip_months, {"2026-10", "2026-11", "2026-12"})
        for m in sip_months:  # SIP orders happen on exactly one day each month
            self.assertEqual(len({r["date"] for r in rows if "SIP" in r["reason"] and r["date"][:7] == m}), 1)
        self.assertLess(st.paper_cash, 100000 - 3 * 9000)  # most of 3 x ₹10,000 SIPs got invested
        self.assertGreater(st.paper_cash, 0)
        dips = [r for r in rows if "dip" in r["reason"]]
        by_month = {}
        for r in dips:
            by_month[r["date"][:7]] = by_month.get(r["date"][:7], 0) + 1
        self.assertTrue(all(n <= 2 for n in by_month.values()))
        print(f"\n  simulated {len(sim)} days: {len(rows)} paper trades, {len(dips)} dip top-ups, cash left ₹{st.paper_cash:,.0f}")
        print(runner.status(cfg, today=sim[-1]))

    def test_duplicate_run_and_stop_file(self):
        cfg = self.cfg()
        d = date(2026, 12, 7)
        now = datetime(2026, 12, 7, 11, 0, tzinfo=IST)
        first = runner.run(cfg, today=d, now=now, send_alert=False)
        self.assertIn("SIP", first)
        again = runner.run(cfg, today=d, now=now, send_alert=False)
        self.assertIn("Already ran today", again)
        (self.dir / "STOP").write_text("")
        self.assertIn("STOP file", runner.run(cfg, today=date(2026, 12, 8), now=now, send_alert=False))

    def test_dry_run_saves_nothing(self):
        cfg = self.cfg()
        d = date(2026, 12, 7)
        out = runner.run(cfg, today=d, now=datetime(2026, 12, 7, 11, 0, tzinfo=IST), dry_run=True, send_alert=False)
        self.assertIn("NOT SENT", out)
        self.assertFalse((cfg.state_path / "state_paper.json").exists())
        self.assertFalse((cfg.state_path / "trades_paper.csv").exists())


class FakeGroww:
    """Stands in for GrowwBroker so live-mode logic can be tested without real orders."""
    mode = "live"

    def __init__(self, fail=False):
        self.orders, self.fail = [], fail

    def holdings(self):
        return {"NIFTYBEES": 10, "RELIANCE": 5}

    def avg_prices(self):
        return {}

    def cash(self):
        return 50000.0

    def place(self, it):
        if self.fail:
            raise RuntimeError("IP not whitelisted")
        self.orders.append(it)
        return {"status": "OPEN", "order_id": f"G{len(self.orders)}", "note": "Order placed successfully"}

    def order_status(self, oid):
        return {"status": "EXECUTED", "filled_qty": 1, "note": ""}


class TestLiveGuards(PriceFiles):
    def test_live_needs_switch(self):
        cfg = self.cfg(live=False)
        out = runner.run(cfg, live=True, today=date(2026, 12, 7), now=datetime(2026, 12, 7, 11, 0, tzinfo=IST),
                         broker=FakeGroww(), send_alert=False)
        self.assertIn("Live trading is switched off", out)

    def test_live_hours(self):
        cfg = self.cfg(live=True)
        out = runner.run(cfg, live=True, today=date(2026, 12, 7), now=datetime(2026, 12, 7, 8, 0, tzinfo=IST),
                         broker=FakeGroww(), send_alert=False)
        self.assertIn("Outside order hours", out)

    def test_live_orders_and_followup(self):
        cfg = self.cfg(live=True)
        fake = FakeGroww()
        out = runner.run(cfg, live=True, today=date(2026, 12, 7), now=datetime(2026, 12, 7, 11, 0, tzinfo=IST),
                         broker=fake, send_alert=False)
        self.assertTrue(fake.orders)
        self.assertNotIn("RELIANCE", {o.symbol for o in fake.orders})  # never touches non-config holdings
        st = runner.Store(cfg.state_path, "live").load()
        self.assertEqual(len(st.pending_orders), len(fake.orders))
        self.assertEqual(st.last_sip_month, "2026-12")
        out2 = runner.run(cfg, live=True, today=date(2026, 12, 8), now=datetime(2026, 12, 8, 11, 0, tzinfo=IST),
                          broker=fake, send_alert=False)
        self.assertIn("EXECUTED", out2)
        self.assertEqual(runner.Store(cfg.state_path, "live").load().pending_orders, [])

    def test_failed_orders_retry_sip_next_day(self):
        cfg = self.cfg(live=True)
        out = runner.run(cfg, live=True, today=date(2026, 12, 7), now=datetime(2026, 12, 7, 11, 0, tzinfo=IST),
                         broker=FakeGroww(fail=True), send_alert=False)
        self.assertIn("IP not whitelisted", out)
        st = runner.Store(cfg.state_path, "live").load()
        self.assertIsNone(st.last_sip_month)  # SIP will be tried again on the next run


if __name__ == "__main__":
    unittest.main()


class TestDashboard(PriceFiles):
    def test_dashboard_data(self):
        import json
        from etfbot import dashboard
        cfg = self.cfg()
        for d in [d for d in self.days if d >= date(2026, 11, 1)]:
            runner.run(cfg, today=d, now=datetime.combine(d, datetime.min.time(), IST).replace(hour=11), send_alert=False)
        out = self.dir / "docs" / "data" / "dashboard.json"
        data = dashboard.write(cfg, out, now=datetime(2026, 12, 31, 16, 0, tzinfo=IST), preview_text="ETF bot · PAPER · DRY RUN")
        saved = json.loads(out.read_text())
        self.assertEqual(saved["summary"]["value"], data["summary"]["value"])
        s = data["summary"]
        self.assertAlmostEqual(s["total"], s["value"] + s["cash"], places=0)
        self.assertEqual(len(data["holdings"]), 4)
        self.assertAlmostEqual(sum(h["weight"] for h in data["holdings"]), 100, places=0)
        self.assertEqual(data["schedule"]["next_sip"], "2027-01-05")
        self.assertEqual(data["schedule"]["next_run"][:10], "2027-01-01")
        self.assertTrue(data["series"]["dates"])
        self.assertAlmostEqual(data["series"]["value"][-1], s["value"], delta=1)
        self.assertTrue(all(a["trend"] in ("Uptrend", "Downtrend", "n/a") for a in data["analysis"]))
        self.assertTrue(data["insights"])
        self.assertTrue(data["runs"] and data["trades"])
        self.assertEqual(data["preview"]["text"], "ETF bot · PAPER · DRY RUN")
        self.assertFalse(data["paused"])
        (self.dir / "STOP").write_text("")
        self.assertTrue(dashboard.write(cfg, out, now=datetime(2026, 12, 31, 16, 5, tzinfo=IST))["paused"])

    def test_one_day_returns(self):
        """Units held from before count from yesterday's close; units bought on the price day count from the buy price."""
        from etfbot import dashboard
        cfg = self.cfg()
        days = [d for d in self.days if d >= date(2026, 11, 1)]
        for d in days:
            runner.run(cfg, today=d, now=datetime.combine(d, datetime.min.time(), IST).replace(hour=11), send_alert=False)
        data = dashboard.write(cfg, self.dir / "docs" / "data" / "dashboard.json", now=datetime(2026, 12, 31, 16, 0, tzinfo=IST))
        trades = [t for t in data["trades"] if t["side"] == "BUY" and t["date"] == data["prices_as_of"]]
        for h in data["holdings"]:
            if not h["units"]:
                continue
            bq = sum(int(t["qty"]) for t in trades if t["symbol"] == h["symbol"])
            bv = sum(float(t["value"]) for t in trades if t["symbol"] == h["symbol"])
            old = h["units"] - bq
            expect = old * (h["price"] - h["prev_close"]) + (bq * h["price"] - bv)
            self.assertAlmostEqual(h["day_change"], expect, delta=0.05 * max(1, h["units"]))
        self.assertAlmostEqual(data["summary"]["day_change"], sum(h["day_change"] for h in data["holdings"]), delta=1)

    def test_next_dates(self):
        from etfbot import dashboard
        cfg = self.cfg()
        self.assertEqual(dashboard.next_sip(cfg, date(2027, 1, 2), None)[0], "2027-01-05")
        self.assertEqual(dashboard.next_sip(cfg, date(2027, 1, 7), None), ("2027-01-07", "Due at the next run"))
        self.assertEqual(dashboard.next_sip(cfg, date(2027, 1, 7), "2027-01")[0], "2027-02-05")
        self.assertEqual(dashboard.next_run(datetime(2027, 1, 1, 9, 0, tzinfo=IST)).date(), date(2027, 1, 1))
        self.assertEqual(dashboard.next_run(datetime(2027, 1, 1, 11, 0, tzinfo=IST)).date(), date(2027, 1, 4))
