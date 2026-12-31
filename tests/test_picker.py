"""Tests for the ETF picker, market situation and news brake, using made-up prices."""
from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from etfbot import news as newsmod
from etfbot import picker, runner
from etfbot.config import load_config
from etfbot.state import State

IST = runner.IST
END = date(2026, 12, 31)

CFG = """
price_source: csv
csv_folder: prices
state_folder: state
etfs:
  - {symbol: NIFTYBEES, weight: 0.5, role: equity}
  - {symbol: JUNIORBEES, weight: 0.2, role: equity}
  - {symbol: GOLDBEES, weight: 0.2, role: gold}
  - {symbol: LIQUIDBEES, weight: 0.1, role: safe}
sip: {amount: 10000, day_of_month: 5}
picker: {satellite_pct: 30, top_n: 2, keep_rank: 3, min_daily_value: 1000000}
news: {brake_score: -0.35, min_headlines: 3}
"""
UNIVERSE = """
- {symbol: NIFTYBEES, category: broad}
- {symbol: JUNIORBEES, category: broad}
- {symbol: GOLDBEES, category: gold}
- {symbol: LIQUIDBEES, category: liquid}
- {symbol: FASTUP, category: sector, name: Strong riser}
- {symbol: STEADY, category: sector, name: Steady riser}
- {symbol: SLOWUP, category: theme, name: Slow riser}
- {symbol: FALLING, category: sector, name: Falling}
- {symbol: THIN, category: sector, name: Hardly traded}
- {symbol: NODATA, category: sector}
"""


def bdays(end: date, n: int) -> list[date]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


def walk(days, start, drift, vol, seed):
    rng = np.random.default_rng(seed)
    return pd.Series(start * np.exp(np.cumsum(rng.normal(drift, vol, len(days)))), index=days)


def trend_line(days, start, drift):
    t = np.arange(len(days))
    return pd.Series(start * np.exp(drift * t + 0.015 * np.sin(t / 25)), index=days)


def write(folder: Path, name: str, s: pd.Series, volume: float = 2e5):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "close", "volume"])
        for d, v in s.items():
            w.writerow([d.isoformat(), round(float(v), 4), volume])


def no_news(now, brake, minimum):
    return newsmod.mood([], now, brake, minimum)


def bad_news(now, brake, minimum):
    items = [{"title": t, "source": "x", "link": "", "time": now} for t in
             ["Sensex crashes 1,500 points as war fears trigger sell-off", "Nifty plunges, investors panic",
              "Markets tumble on recession fears", "Banks slump as outflows rise"]]
    return newsmod.mood(items, now, brake, minimum)


class Base(unittest.TestCase):
    nifty_drift = 0.0006
    vix_level = 13.0

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "config.yaml").write_text(CFG)
        (self.dir / "universe.yaml").write_text(UNIVERSE)
        days = bdays(END, 1500)
        self.days = days
        pf = self.dir / "prices"
        write(pf, "NIFTYBEES", trend_line(days, 250, self.nifty_drift), 4e6)
        write(pf, "JUNIORBEES", walk(days, 600, 0.0003, 0.011, 2), 1e6)
        write(pf, "GOLDBEES", walk(days, 50, 0.0003, 0.007, 3), 5e6)
        write(pf, "LIQUIDBEES", pd.Series(1000.0, index=days), 1e6)
        write(pf, "FASTUP", walk(days, 100, 0.0012, 0.010, 4))
        write(pf, "STEADY", walk(days, 100, 0.0007, 0.006, 5))
        write(pf, "SLOWUP", walk(days, 100, 0.0002, 0.008, 6))
        write(pf, "FALLING", walk(days, 100, -0.0012, 0.010, 7))
        write(pf, "THIN", walk(days, 100, 0.0015, 0.010, 8), volume=10)
        write(pf, "NSEI", trend_line(days, 20000, self.nifty_drift))
        write(pf, "INDIAVIX", pd.Series(self.vix_level, index=days) + pd.Series(np.linspace(0, 0.5, len(days)), index=days))
        self.cfg = load_config(self.dir / "config.yaml")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def analyze(self, fetcher=no_news):
        return picker.analyze(self.cfg, END, datetime(2026, 12, 31, 11, 0, tzinfo=IST), news_fetcher=fetcher)


class TestRanking(Base):
    def test_train_and_rank(self):
        an = self.analyze()
        m = an.model
        self.assertEqual(m["status"], "trained")
        self.assertEqual(m["test"]["months"], 24)
        self.assertTrue(m["train"]["months"] >= 24)
        self.assertGreater(m["grid_size"], 50)
        self.assertTrue((self.dir / "state" / "model.json").exists())
        ranked = [r["symbol"] for r in an.ranking if r["rank"]]
        self.assertEqual(ranked[0], "FASTUP")
        self.assertNotIn("NIFTYBEES", ranked)            # core ETFs are never picked
        by = {r["symbol"]: r for r in an.ranking}
        self.assertEqual(by["THIN"]["reason"], "Too little trading")
        self.assertEqual(by["FALLING"]["reason"], "Below its 200-day average")
        self.assertEqual(by["NIFTYBEES"]["reason"], "Your core ETF (not picked)")
        self.assertIn("NODATA", an.missing)
        self.assertGreater(m["test"]["cagr"], m["benchmark_test"]["cagr"])   # strong riser beats Nifty in this made-up data

    def test_model_reused_then_retrained(self):
        self.analyze()
        mp = self.dir / "state" / "model.json"
        m = json.loads(mp.read_text())
        m["weights"] = {"m12": 0, "m6": 0, "m3": 1, "trend": 0, "vol": 0, "dd": 0}
        mp.write_text(json.dumps(m))
        self.assertEqual(self.analyze().model["weights"]["m3"], 1)     # fresh model is reused
        m["trained_at"] = "2026-10-01"
        mp.write_text(json.dumps(m))
        self.assertNotEqual(self.analyze().model["trained_at"], "2026-10-01")   # old model is retrained

    def test_regime_risk_on(self):
        an = self.analyze()
        self.assertIn(an.regime["label"], ("Risk-on", "Neutral"))
        self.assertTrue(an.regime["parts"])


class TestRiskOff(Base):
    nifty_drift = -0.0015
    vix_level = 30.0

    def test_risk_off_blocks_new_picks(self):
        an = self.analyze()
        self.assertEqual(an.regime["label"], "Risk-off")
        st = State(satellite_cash=5000)
        pp = picker.plan(self.cfg, an, st, {}, sip_due=True, rotation_due=True)
        self.assertFalse([i for i in pp.intents if i.side == "BUY"])
        self.assertTrue(any("Risk-off" in n for n in pp.notes))


class TestPlan(Base):
    def test_buys_top_picks_with_sip_share(self):
        an = self.analyze()
        pp = picker.plan(self.cfg, an, State(), {}, sip_due=True, rotation_due=True)
        self.assertEqual(pp.sip_share, 3000)
        buys = [i for i in pp.intents if i.side == "BUY"]
        self.assertEqual({i.symbol for i in buys}, {r["symbol"] for r in an.ranking if r["rank"] in (1, 2)})
        self.assertLessEqual(sum(i.value for i in buys), 3000)
        self.assertTrue(all(i.bucket == "pick" for i in buys))

    def test_rotation_sells_dropped_pick_and_keeps_good_one(self):
        an = self.analyze()
        top = [r["symbol"] for r in an.ranking if r["rank"]][0]
        st = State(satellite_holdings={"FALLING": 10, top: 5}, satellite_cash=0)
        pp = picker.plan(self.cfg, an, st, {"FALLING": 10, top: 5}, sip_due=True, rotation_due=True)
        sells = [i for i in pp.intents if i.side == "SELL"]
        self.assertEqual([(i.symbol, i.qty) for i in sells], [("FALLING", 10)])
        self.assertIn("rotate out", sells[0].reason)
        self.assertNotIn(top, {i.symbol for i in sells})

    def test_no_rotation_outside_review_day(self):
        an = self.analyze()
        st = State(satellite_holdings={"FALLING": 10})
        pp = picker.plan(self.cfg, an, st, {"FALLING": 10}, sip_due=False, rotation_due=False)
        self.assertFalse([i for i in pp.intents if i.side == "SELL"])

    def test_news_brake(self):
        an = self.analyze(bad_news)
        self.assertTrue(an.news["brake"])
        pp = picker.plan(self.cfg, an, State(satellite_cash=5000), {}, sip_due=False, rotation_due=False)
        self.assertFalse(pp.intents)
        self.assertTrue(any("News brake" in n or "Risk-off" in n for n in pp.notes))


class TestSafetyRule(Base):
    def model(self, picks, nifty, months=24):
        return {"test": {"cagr": picks, "months": months, "from": "2024-12-31", "to": "2026-12-31"}, "benchmark_test": {"cagr": nifty}}

    def test_check(self):
        self.assertTrue(picker.safety_check(self.cfg, self.model(-11.5, 4.4))["active"])
        self.assertFalse(picker.safety_check(self.cfg, self.model(12.0, 4.4))["active"])
        self.assertFalse(picker.safety_check(self.cfg, self.model(-11.5, 4.4, months=6))["active"])
        self.cfg.picker.safety_rule = False
        g = picker.safety_check(self.cfg, self.model(-11.5, 4.4))
        self.assertFalse(g["active"])
        self.assertFalse(g["on"])

    def test_plan_buys_nothing_when_active(self):
        an = self.analyze()
        self.assertFalse(an.guard["active"])            # the synthetic model beats its benchmark
        an.guard = {"active": True}
        pp = picker.plan(self.cfg, an, State(satellite_cash=4000), {}, sip_due=True, rotation_due=True)
        self.assertEqual(pp.sip_share, 0)
        self.assertFalse([i for i in pp.intents if i.side == "BUY"])
        self.assertTrue(any("Safety rule" in n for n in pp.notes))

    def test_held_picks_still_reviewed_when_active(self):
        an = self.analyze()
        an.guard = {"active": True}
        st = State(satellite_holdings={"FALLING": 10})
        pp = picker.plan(self.cfg, an, st, {"FALLING": 10}, sip_due=True, rotation_due=True)
        self.assertEqual([(i.symbol, i.side) for i in pp.intents], [("FALLING", "SELL")])

    def test_run_sends_whole_sip_to_core_when_active(self):
        self.cfg.news.enabled = False
        orig = picker.safety_check
        picker.safety_check = lambda cfg, model: {**orig(cfg, model), "active": True, "reason": "test"}
        try:
            out = runner.run(self.cfg, today=date(2026, 12, 7), now=datetime(2026, 12, 7, 11, 0, tzinfo=IST), send_alert=False)
        finally:
            picker.safety_check = orig
        self.assertIn("safety rule", out)
        st = runner.Store(self.cfg.state_path, "paper").load()
        self.assertFalse(st.satellite_holdings)
        self.assertEqual(st.satellite_cash, 0)
        with (self.cfg.state_path / "trades_paper.csv").open() as f:
            rows = list(csv.DictReader(f))
        core_syms = {"NIFTYBEES", "JUNIORBEES", "GOLDBEES", "LIQUIDBEES"}
        self.assertTrue(rows and all(r["symbol"] in core_syms for r in rows))
        self.assertGreater(sum(float(r["value"]) for r in rows), 7000 + 1)
        self.assertLessEqual(sum(float(r["value"]) for r in rows), 10000 + 1)
        snap = json.loads((self.cfg.state_path / "picker_snapshot.json").read_text())
        self.assertTrue(snap["guard"]["active"])
        from etfbot import dashboard
        data = dashboard.write(self.cfg, self.dir / "docs" / "data" / "dashboard.json", now=datetime(2026, 12, 7, 15, 0, tzinfo=IST))
        inv = data["investing"]
        self.assertTrue(inv["guard"]["active"])
        self.assertEqual(inv["picks_pct"], 0)
        self.assertAlmostEqual(sum(i["sip_amount"] for i in inv["items"] if i["kind"] == "core"), 10000, places=0)


class TestRunnerWithPicker(Base):
    def test_sip_split_and_tracking(self):
        self.cfg.news.enabled = False
        d = date(2026, 12, 7)
        now = datetime(2026, 12, 7, 11, 0, tzinfo=IST)
        out = runner.run(self.cfg, today=d, now=now, send_alert=False)
        self.assertIn("Market:", out)
        st = runner.Store(self.cfg.state_path, "paper").load()
        self.assertEqual(st.last_sip_month, "2026-12")
        self.assertEqual(st.last_rotation_month, "2026-12")
        self.assertTrue(st.satellite_holdings)
        core_syms = {"NIFTYBEES", "JUNIORBEES", "GOLDBEES", "LIQUIDBEES"}
        self.assertFalse(set(st.satellite_holdings) & core_syms)
        with (self.cfg.state_path / "trades_paper.csv").open() as f:
            rows = list(csv.DictReader(f))
        core_spent = sum(float(r["value"]) for r in rows if r["symbol"] in core_syms)
        pick_spent = sum(float(r["value"]) for r in rows if r["symbol"] not in core_syms)
        self.assertLessEqual(core_spent, 7000 + 1)
        self.assertLessEqual(pick_spent, 3000 + 1)
        self.assertGreater(pick_spent, 1500)
        self.assertAlmostEqual(st.satellite_cash, 3000 - pick_spent, delta=1)
        self.assertTrue((self.cfg.state_path / "picker_snapshot.json").exists())
        # the dashboard includes picks, market and ranking
        from etfbot import dashboard
        data = dashboard.write(self.cfg, self.dir / "docs" / "data" / "dashboard.json", now=now)
        self.assertIn("market", data)
        self.assertTrue(data["ranking"])
        self.assertTrue(any(h["role"] == "pick" for h in data["holdings"]))
        self.assertAlmostEqual(sum(h["weight"] for h in data["holdings"]), 100, places=0)
        self.assertEqual(data["model"]["status"], "trained")
        # the exact ETFs it invests in: every core ETF, every held pick, SIP shares adding up to the SIP
        inv = data["investing"]
        core = [i for i in inv["items"] if i["kind"] == "core"]
        picks = [i for i in inv["items"] if i["kind"] == "pick"]
        self.assertEqual({i["symbol"] for i in core}, {e.symbol for e in self.cfg.etfs})
        self.assertTrue(picks)
        self.assertTrue(all(i["status"] for i in inv["items"] + inv["next"]))
        slots = len(picks) + len(inv["next"])
        self.assertLessEqual(slots, self.cfg.picker.top_n + len(picks))
        total = sum(i["sip_amount"] for i in core) + self.cfg.picker.top_n * (picks[0]["sip_amount"])
        self.assertAlmostEqual(total, self.cfg.sip.amount, places=0)


class TestNews(unittest.TestCase):
    def test_scores(self):
        self.assertGreater(newsmod.score_headline("Sensex rallies 800 points, Nifty hits record high"), 0.5)
        self.assertLess(newsmod.score_headline("Markets crash as war fears spark sell-off"), -0.5)
        self.assertEqual(newsmod.score_headline("RBI policy meeting today"), 0)
        self.assertIn("Banks", newsmod.tags_for("Bank stocks rise after RBI move"))

    def test_mood_and_parse(self):
        now = datetime(2026, 12, 31, 6, 0, tzinfo=timezone.utc)
        xml = """<rss><channel>
          <item><title>Nifty surges to record high - Mint</title><source url="x">Mint</source><pubDate>Thu, 31 Dec 2026 04:00:00 GMT</pubDate><link>a</link></item>
          <item><title>Nifty surges to record high - Mint</title><source url="x">Mint</source><pubDate>Thu, 31 Dec 2026 04:05:00 GMT</pubDate><link>b</link></item>
          <item><title>Old news: market crash</title><pubDate>Mon, 21 Dec 2026 04:00:00 GMT</pubDate><link>c</link></item>
        </channel></rss>"""
        items = newsmod.parse_feed(xml, "Test")
        self.assertEqual(items[0]["title"], "Nifty surges to record high")
        m = newsmod.mood(items, now, -0.35, 1)
        self.assertEqual(m["count"], 1)           # duplicate and old headline removed
        self.assertGreater(m["score"], 0)
        self.assertFalse(m["brake"])


if __name__ == "__main__":
    unittest.main()
