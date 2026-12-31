"""ETF picker: ranks a wider list of ETFs from their price history, reads the market situation, and plans
the 'picks' part of the portfolio.

How the ranking model is trained
- For every ETF, at every month end, six features are measured from its own price history:
  m12 (12-month return, skipping the last month), m6, m3 (6- and 3-month returns), trend (price vs its
  200-day average), vol (63-day volatility, lower is better), dd (fall from its 1-year high, lower is better).
- A score is a weighted sum of each feature's rank among the ETFs. Training tries every weight set in a
  small grid, simulates "hold the top N, review monthly" over the training years, and keeps the weights
  with the best risk-adjusted return (Sharpe ratio). The last 24 months are held back and only used to
  test the chosen weights, so you can see how it does on data it never saw.
- Only ETFs above their 200-day average (in an uptrend) can be picked.

Market situation (Risk-on / Neutral / Risk-off) combines Nifty's trend, India VIX, how many ETFs are in an
uptrend, and the news mood. In Risk-off no new picks are bought; the money waits.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import Config
from .data import PriceError, repair_splits

SPLIT_FIXES: list = []
from .strategy import Intent

CORE = ["m12", "m6", "m3", "trend", "vol", "dd"]
EXTRA = ["m1", "ma20", "cross", "rsi", "macd", "bb", "stoch", "low52", "volr"]
FEATURES = CORE + EXTRA
HIGHER_BETTER = {"m12": True, "m6": True, "m3": True, "trend": True, "vol": False, "dd": False}
# Weights are signed and apply to ascending ranks: +1 favours high values, -1 favours low values.
DEFAULT_WEIGHTS = {"m12": 1, "m6": 1, "trend": 1}
FEATURE_NAMES = {"m12": "12-month momentum", "m6": "6-month momentum", "m3": "3-month momentum",
                 "trend": "trend vs 200-day average", "vol": "volatility", "dd": "fall from 1-year high",
                 "m1": "1-month return", "ma20": "price vs 20-day average", "cross": "50-day vs 200-day average",
                 "rsi": "RSI (14 days)", "macd": "MACD histogram", "bb": "Bollinger %B (20 days)",
                 "stoch": "stochastic %K (14 days)", "low52": "rise from 1-year low", "volr": "volume trend (20 vs 120 days)"}
MODEL_VERSION = 2
TEST_MONTHS = 24
COST_PER_SWAP = 0.002      # brokerage + spread for replacing one pick, as a share of that pick


# ---------------------------------------------------------------- universe and prices
def load_universe(cfg: Config) -> list[dict]:
    path = Path(cfg.picker.universe_file)
    path = path if path.is_absolute() else cfg.base_dir / path
    if not path.exists():
        raise PriceError(f"ETF list not found: {path}")
    core = {e.symbol for e in cfg.etfs}
    out = []
    for it in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
        sym = str(it["symbol"]).strip().upper()
        out.append({"symbol": sym, "yahoo": str(it.get("yahoo") or f"{sym}.NS"), "category": str(it.get("category", "broad")),
                    "name": str(it.get("name", sym)), "core": sym in core, **({"fund": str(it["fund"])} if it.get("fund") else {})})
    listed = {u["symbol"] for u in out}
    for e in cfg.etfs:          # core ETFs missing from the list still get a name and history
        if e.symbol not in listed:
            out.append({"symbol": e.symbol, "yahoo": e.yahoo, "category": {"gold": "gold", "safe": "liquid"}.get(e.role, "broad"),
                        "name": e.symbol, "core": True})
    return out


def _csv_series(path: Path, today: date) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(path)
    idx = pd.DatetimeIndex(pd.to_datetime(df["date"]))
    close = pd.Series(df["close"].astype(float).values, index=idx)
    vol = pd.Series((df["volume"] if "volume" in df else pd.Series([1e9] * len(df))).astype(float).values, index=idx)
    keep = idx <= pd.Timestamp(today)
    return close[keep], vol[keep]


def load_history(cfg: Config, universe: list[dict], today: date, names: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.Series], list[str]]:
    """Returns (closes, volumes) as date x symbol tables, index series {'nifty', 'vix'}, and symbols with no data.
    If `names` is given, it is filled with each ETF's full fund name as the price source reports it."""
    closes, vols, missing, idx = {}, {}, [], {}
    names = names if names is not None else {}
    if cfg.price_source == "csv":
        for u in universe:
            f = cfg.csv_path / f"{u['symbol']}.csv"
            if f.exists():
                closes[u["symbol"]], vols[u["symbol"]] = _csv_series(f, today)
            else:
                missing.append(u["symbol"])
        for key, sym in (("nifty", cfg.picker.regime_index), ("vix", cfg.picker.vix_index)):
            f = cfg.csv_path / f"{sym.replace('^', '')}.csv"
            if f.exists():
                idx[key] = _csv_series(f, today)[0]
    else:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise PriceError("yfinance is not installed") from exc

        def hist(ticker, symbol=None):
            tk = yf.Ticker(ticker)
            h = tk.history(period="12y", interval="1d", auto_adjust=True)
            if symbol:
                try:
                    meta = tk.history_metadata or {}
                    nm = " ".join(str(meta.get("longName") or meta.get("shortName") or "").split())
                    nm = nm.split(" - ")[-1].strip()          # drop "AMC - Mutual Fund - " prefixes
                    if " " in nm and symbol not in names:      # a bare code like ICICIPHARM is no use; universe.yaml 'fund' wins
                        names[symbol] = nm
                except Exception:
                    pass
            if h is None or h.empty or "Close" not in h:
                return None
            ix = h.index.tz_convert("Asia/Kolkata").tz_localize(None).normalize() if getattr(h.index, "tz", None) is not None else h.index.normalize()
            h.index = ix
            h = h[~h.index.duplicated(keep="last")]
            h = h[h.index <= pd.Timestamp(today)]
            return h

        for u in universe:
            try:
                h = hist(u["yahoo"], u["symbol"])
            except Exception:
                h = None
            if h is None or h["Close"].dropna().empty:
                missing.append(u["symbol"])
                continue
            c, fx = repair_splits(h["Close"].astype(float).dropna(), u["symbol"])
            closes[u["symbol"]] = c
            vols[u["symbol"]] = h["Volume"].astype(float) if "Volume" in h else pd.Series(np.nan, index=h.index)
            SPLIT_FIXES.extend(fx)
        for key, sym in (("nifty", cfg.picker.regime_index), ("vix", cfg.picker.vix_index)):
            try:
                h = hist(sym)
                if h is not None:
                    idx[key] = h["Close"].astype(float)
            except Exception:
                pass
    if not closes:
        raise PriceError("No price data for any ETF in the list")
    px = pd.DataFrame(closes).sort_index()
    px = px[px.index.dayofweek < 5].ffill(limit=5)
    vv = pd.DataFrame(vols).reindex(px.index)
    for k in list(idx):
        s = idx[k].dropna()
        idx[k] = s[~s.index.duplicated(keep="last")].sort_index()
    return px, vv, idx, missing


def liquidity(px: pd.DataFrame, vv: pd.DataFrame, days: int = 60) -> pd.Series:
    """Average daily traded value (price x volume) over the last `days` sessions, in rupees."""
    return (px * vv).tail(days).mean(skipna=True)


# ---------------------------------------------------------------- features and scoring
def feature_panels(px: pd.DataFrame, vv: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Every indicator, as a date x ETF table. Only past prices are used at each date."""
    ret = px.pct_change(fill_method=None)
    ma200 = px.rolling(200, min_periods=200).mean()
    ma50 = px.rolling(50, min_periods=50).mean()
    ma20 = px.rolling(20, min_periods=20).mean()
    sd20 = px.rolling(20, min_periods=20).std()
    d = px.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    ema12 = px.ewm(span=12, adjust=False, min_periods=26).mean()
    ema26 = px.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    lo14, hi14 = px.rolling(14, min_periods=14).min(), px.rolling(14, min_periods=14).max()
    out = {
        "m12": px.shift(21) / px.shift(252) - 1,
        "m6": px / px.shift(126) - 1,
        "m3": px / px.shift(63) - 1,
        "trend": px / ma200 - 1,
        "vol": ret.rolling(63, min_periods=60).std() * math.sqrt(252),
        "dd": 1 - px / px.rolling(252, min_periods=200).max(),
        "m1": px / px.shift(21) - 1,
        "ma20": px / ma20 - 1,
        "cross": ma50 / ma200 - 1,
        "rsi": rsi,
        "macd": (macd - signal) / px,
        "bb": (px - (ma20 - 2 * sd20)) / (4 * sd20),
        "stoch": (px - lo14) / (hi14 - lo14),
        "low52": px / px.rolling(252, min_periods=200).min() - 1,
    }
    if vv is not None and len(vv.columns):
        v = vv.reindex(index=px.index, columns=px.columns).where(lambda x: x > 0)
        out["volr"] = v.rolling(20, min_periods=15).mean() / v.rolling(120, min_periods=60).mean() - 1
    else:
        out["volr"] = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    return {k: f.replace([np.inf, -np.inf], np.nan) for k, f in out.items()}


def eligible_at(feats: dict[str, pd.DataFrame], t) -> pd.Series:
    ok = None
    for f in CORE:
        v = feats[f].loc[t].notna()
        ok = v if ok is None else ok & v
    return ok & (feats["trend"].loc[t] > 0)


def score_at(feats: dict[str, pd.DataFrame], t, weights: dict, allowed: pd.Series | None = None) -> pd.Series:
    elig = eligible_at(feats, t)
    if allowed is not None:
        elig = elig & allowed.reindex(elig.index).fillna(False).astype(bool)
    syms = elig.index[elig]
    score = pd.Series(0.0, index=syms)
    if len(syms) == 0:
        return score
    for f, w in weights.items():
        if w and f in feats:
            score += w * feats[f].loc[t, syms].rank(pct=True, ascending=True).fillna(0.5)
    return score.sort_values(ascending=False, kind="mergesort")


def month_ends(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(index, index=index)
    return list(s.groupby([index.year, index.month]).max())


def metrics(rets: list[float]) -> dict:
    r = np.array(rets, dtype=float)
    if len(r) == 0:
        return {"months": 0}
    growth = np.cumprod(1 + r)
    vol = r.std(ddof=1) * math.sqrt(12) if len(r) > 1 else 0.0
    peak = np.maximum.accumulate(np.concatenate([[1.0], growth]))[1:]
    return {"months": int(len(r)), "cagr": round((growth[-1] ** (12 / len(r)) - 1) * 100, 2),
            "total": round((growth[-1] - 1) * 100, 2), "vol": round(vol * 100, 2),
            "sharpe": round((r.mean() * 12) / vol, 2) if vol > 0 else 0.0,
            "max_dd": round(float((growth / peak - 1).min()) * 100, 2),
            "hit_rate": round(float((r > 0).mean()) * 100, 1)}


class Panel:
    """Month-end ranks of every feature, precomputed once so each weight set is cheap to test."""

    def __init__(self, px: pd.DataFrame, feats: dict, ends: list, allowed=None):
        self.ends = ends
        at = {f: feats[f].loc[ends] for f in FEATURES}
        elig = None
        for f in CORE:
            elig = at[f].notna() if elig is None else elig & at[f].notna()
        elig &= at["trend"] > 0
        if allowed is not None:
            elig &= pd.DataFrame([allowed.reindex(px.columns).fillna(False).astype(bool).values] * len(ends), index=at["trend"].index, columns=px.columns)
        self.ranks = {}
        for f in FEATURES:
            r = at[f].where(elig).rank(axis=1, pct=True, ascending=True)
            self.ranks[f] = r.mask(elig & r.isna(), 0.5)       # missing indicator: neutral
        self.elig = elig
        p = px.loc[ends]
        self.fwd = (p.shift(-1) / p - 1)          # return from this month end to the next

    def run(self, weights: dict, top_n: int, keep_rank: int, start: int = 0, stop: int | None = None):
        stop = len(self.ends) - 1 if stop is None else stop
        score = None
        for f, w in weights.items():
            if w:
                part = self.ranks[f] * w
                score = part if score is None else score + part
        held: list[str] = []
        rets, swaps, log = [], 0, []
        for k in range(start, stop):
            row = score.iloc[k].dropna().sort_values(ascending=False, kind="mergesort") if score is not None else pd.Series(dtype=float)
            order = list(row.index)
            rank = {s: i + 1 for i, s in enumerate(order)}
            keep = [h for h in held if rank.get(h, 10 ** 6) <= keep_rank]
            picks = keep + [s for s in order if s not in keep][: max(0, top_n - len(keep))]
            changed = len(set(picks) ^ set(held))
            swaps += len(set(picks) - set(held))
            r = float(self.fwd.iloc[k][picks].fillna(0).mean()) if picks else 0.0
            rets.append(r - COST_PER_SWAP * changed / max(1, top_n))
            log.append((self.ends[k].date().isoformat(), picks))
            held = picks
        return rets, swaps, log


def bench_returns(px: pd.DataFrame, idx: dict, ends: list) -> list[float]:
    s = px["NIFTYBEES"] if "NIFTYBEES" in px else idx.get("nifty")
    if s is None:
        return []
    s = s.reindex(px.index).ffill()
    return [float(s.loc[t1] / s.loc[t] - 1) if pd.notna(s.loc[t]) and pd.notna(s.loc[t1]) else 0.0 for t, t1 in zip(ends[:-1], ends[1:])]


def weight_grid() -> list[dict]:
    grid = []
    for w in product([0, 1, 2], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]):
        if w[0] + w[1] + w[2] > 0:
            grid.append({f: (v if HIGHER_BETTER[f] else -v) for f, v in zip(CORE, w) if v})
    return grid


def indicator_strength(panel: "Panel", start: int, stop: int) -> dict:
    """How well each indicator's ranking predicted next month's ranking of returns (Spearman IC), on training months only."""
    out = {}
    for f in FEATURES:
        ics = []
        for k in range(start, stop):
            fwd = panel.fwd.iloc[k]
            ok = panel.elig.iloc[k] & fwd.notna()
            syms = ok.index[ok]
            if len(syms) < 5:
                continue
            r = panel.ranks[f].iloc[k][syms]
            if r.nunique() < 3:
                continue
            c = np.corrcoef(r.rank().values, fwd[syms].rank().values)[0, 1]
            if not np.isnan(c):
                ics.append(c)
        n = len(ics)
        mean = float(np.mean(ics)) if n else 0.0
        sd = float(np.std(ics, ddof=1)) if n > 1 else 0.0
        out[f] = {"ic": round(mean, 4), "t": round(mean / sd * math.sqrt(n), 2) if sd > 0 else 0.0, "months": n}
    return out


def ic_weights(strength: dict, min_t: float) -> dict:
    w = {f: s["ic"] for f, s in strength.items() if abs(s["t"]) >= min_t and s["months"] >= 12}
    top = max((abs(v) for v in w.values()), default=0)
    return {f: round(v / top * 2, 2) for f, v in w.items() if round(v / top * 2, 2) != 0} if top else {}


def train(cfg: Config, px: pd.DataFrame, idx: dict, allowed: pd.Series, today: date, vv: pd.DataFrame | None = None) -> dict:
    feats = feature_panels(px, vv)
    ends = month_ends(px.index)
    # start once at least 4 ETFs have a full set of features
    counts = [int(eligible_at(feats, t).sum() + (feats["trend"].loc[t] <= 0).sum()) for t in ends]
    start = next((i for i, c in enumerate(counts) if c >= 4), None)
    p = cfg.picker
    base = {"trained_at": today.isoformat(), "top_n": p.top_n, "keep_rank": p.keep_rank, "grid_size": 0,
            "universe": sorted(allowed.index[allowed]), "features": FEATURE_NAMES, "version": MODEL_VERSION}
    if start is None or len(ends) - start < TEST_MONTHS + 24:
        return {**base, "weights": DEFAULT_WEIGHTS, "status": "default",
                "note": "Not enough price history to train yet; using the default weights."}
    ends = ends[start:]
    split = len(ends) - TEST_MONTHS - 1
    train_ends, test_ends = ends[: split + 1], ends[split:]
    panel = Panel(px, feats, ends, allowed)
    strength = indicator_strength(panel, 0, split)
    candidates = [("grid", w) for w in weight_grid()]
    for min_t in (1.0, 1.5, 2.0):
        w_ic = ic_weights(strength, min_t)
        if w_ic:
            candidates.append((f"indicators (t ≥ {min_t:g})", w_ic))
    best, best_key, method = None, None, None
    for how, w in candidates:
        rets, swaps, _ = panel.run(w, p.top_n, p.keep_rank, 0, split)
        m = metrics(rets)
        key = (m.get("sharpe", -9), -swaps)
        if best_key is None or key > best_key:
            best, best_key, method = (w, m, swaps), key, how
    w, m_train, swaps_train = best
    grid = candidates
    test_rets, swaps_test, log = panel.run(w, p.top_n, p.keep_rank, split, len(ends) - 1)
    def_rets, _, _ = panel.run(DEFAULT_WEIGHTS, p.top_n, p.keep_rank, split, len(ends) - 1)
    full_rets, _, _ = panel.run(w, p.top_n, p.keep_rank, 0, len(ends) - 1)
    b_train, b_test, b_full = bench_returns(px, idx, train_ends), bench_returns(px, idx, test_ends), bench_returns(px, idx, ends)
    yrs = (len(train_ends) - 1) / 12
    curve_dates = [t.date().isoformat() for t in ends]
    return {**base, "weights": w, "status": "trained", "grid_size": len(grid), "method": method,
            "indicators": strength,
            "train": {**m_train, "from": train_ends[0].date().isoformat(), "to": train_ends[-1].date().isoformat(),
                      "picks_changed_per_year": round(swaps_train / yrs, 1) if yrs else None},
            "test": {**metrics(test_rets), "from": test_ends[0].date().isoformat(), "to": test_ends[-1].date().isoformat(),
                     "picks_changed_per_year": round(swaps_test / 2, 1)},
            "benchmark_train": metrics(b_train), "benchmark_test": metrics(b_test), "default_test": metrics(def_rets),
            "benchmark_name": "Nifty 50 (NIFTYBEES)" if "NIFTYBEES" in px else "Nifty 50 index",
            "curve": {"dates": curve_dates, "model": [round(float(x), 4) for x in np.concatenate([[1.0], np.cumprod(1 + np.array(full_rets))])],
                      "benchmark": [round(float(x), 4) for x in np.concatenate([[1.0], np.cumprod(1 + np.array(b_full))])] if b_full else [],
                      "test_from": test_ends[0].date().isoformat()},
            "recent_picks": log[-6:],
            "note": "Past results don't guarantee future returns. The test period was not used for training."}


# ---------------------------------------------------------------- market situation
def regime(px: pd.DataFrame, idx: dict, allowed: pd.Series, news: dict | None, brake_score: float) -> dict:
    parts, score = [], 0.0
    nifty = idx.get("nifty")
    if nifty is None or len(nifty) < 220:
        nifty = px["NIFTYBEES"].dropna() if "NIFTYBEES" in px else None
    if nifty is not None and len(nifty) >= 220:
        last, ma200 = float(nifty.iloc[-1]), float(nifty.iloc[-200:].mean())
        ma50 = nifty.rolling(50).mean()
        slope = float(ma50.iloc[-1] / ma50.iloc[-21] - 1) * 100
        up = last >= ma200
        score += 1 if up else -1
        parts.append({"name": "Nifty trend", "value": f"{(last / ma200 - 1) * 100:+.1f}% vs 200-day average",
                      "effect": 1 if up else -1, "text": "Above its 200-day average" if up else "Below its 200-day average"})
        score += 0.5 if slope > 0 else -0.5
        parts.append({"name": "Nifty direction", "value": f"50-day average {slope:+.1f}% in a month", "effect": 0.5 if slope > 0 else -0.5,
                      "text": "Rising" if slope > 0 else "Falling"})
    vix = idx.get("vix")
    if vix is not None and len(vix) > 60:
        v, med = float(vix.iloc[-1]), float(vix.iloc[-250:].median())
        eff = -1 if v > max(22, 1.3 * med) else 0.5 if v < med else 0
        score += eff
        parts.append({"name": "India VIX (fear gauge)", "value": f"{v:.1f} (1-year median {med:.1f})", "effect": eff,
                      "text": "High fear" if eff < 0 else "Calm" if eff > 0 else "Normal"})
    elig_universe = allowed.index[allowed]
    trend = feature_panels(px[elig_universe])["trend"].iloc[-1].dropna() if len(elig_universe) else pd.Series(dtype=float)
    if len(trend) >= 4:
        br = float((trend > 0).mean())
        eff = 0.5 if br > 0.6 else -0.5 if br < 0.4 else 0
        score += eff
        parts.append({"name": "ETFs in an uptrend", "value": f"{br * 100:.0f}% of {len(trend)}", "effect": eff,
                      "text": "Broad strength" if eff > 0 else "Broad weakness" if eff < 0 else "Mixed"})
    if news and news.get("usable"):
        eff = -1 if news["score"] <= brake_score else 0.25 if news["score"] > 0.2 else 0
        score += eff
        parts.append({"name": "News mood", "value": f"{news['score']:+.2f} from {news['count']} headlines", "effect": eff,
                      "text": news["label"]})
    label = "Risk-on" if score >= 1 else "Risk-off" if score <= -1 else "Neutral"
    meaning = {"Risk-on": "Conditions favour buying: picks are bought normally.",
               "Neutral": "Mixed signals: picks are bought, but only ETFs in an uptrend.",
               "Risk-off": "Conditions are weak: no new picks are bought; the money waits for a better day."}[label]
    return {"label": label, "score": round(score, 2), "parts": parts, "meaning": meaning}


# ---------------------------------------------------------------- daily analysis (saved as a snapshot)
@dataclass
class Analysis:
    universe: list
    ranking: list
    regime: dict
    news: dict
    model: dict
    prices: dict
    closes: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    funds: dict = field(default_factory=dict)
    guard: dict = field(default_factory=dict)


def safety_check(cfg: Config, model: dict) -> dict:
    """The safety rule: picks are paused while the trained model trails the Nifty 50 on the years it never trained on."""
    t, b = (model or {}).get("test") or {}, (model or {}).get("benchmark_test") or {}
    out = {"on": bool(cfg.picker.safety_rule), "active": False, "picks_cagr": t.get("cagr"), "nifty_cagr": b.get("cagr"),
           "months": t.get("months", 0), "from": t.get("from"), "to": t.get("to")}
    if not cfg.picker.safety_rule:
        out["reason"] = "Safety rule is off: picks are bought whatever the backtest shows."
    elif t.get("cagr") is None or b.get("cagr") is None or (t.get("months") or 0) < 12:
        out["reason"] = "Not enough unseen test data to judge the picks yet, so they are allowed."
    elif t["cagr"] < b["cagr"]:
        out["active"] = True
        out["reason"] = (f"On the last {t['months'] // 12 if t['months'] >= 24 else t['months']} {'years' if t['months'] >= 24 else 'months'} (not used for training) "
                         f"the picks returned {t['cagr']:+.1f}% a year against {b['cagr']:+.1f}% for the Nifty 50. "
                         "Until they beat it, the picks share of each SIP goes to your core ETFs and no new picks are bought.")
    else:
        out["reason"] = (f"The picks beat the Nifty 50 on the unseen test years ({t['cagr']:+.1f}% vs {b['cagr']:+.1f}% a year), so they are allowed.")
    return out


def model_path(cfg: Config) -> Path:
    return cfg.state_path / "model.json"


def analyze(cfg: Config, today: date, now: datetime, news_fetcher=None, retrain: bool = False) -> Analysis:
    universe = load_universe(cfg)
    funds = {u["symbol"]: u["fund"] for u in universe if u.get("fund")}
    px, vv, idx, missing = load_history(cfg, universe, today, funds)
    liq = liquidity(px, vv)
    hist_len = px.notna().sum()
    allowed = pd.Series({u["symbol"]: (u["symbol"] in px.columns and hist_len.get(u["symbol"], 0) >= 273
                                       and float(liq.get(u["symbol"], 0) or 0) >= cfg.picker.min_daily_value) for u in universe})
    # the model learns on the liquid list, core ETFs included (more data); core ETFs are never picked
    mp = model_path(cfg)
    model = None
    if mp.exists() and not retrain:
        try:
            model = json.loads(mp.read_text(encoding="utf-8"))
            age = (today - date.fromisoformat(model["trained_at"])).days
            if age >= cfg.picker.retrain_days or model.get("top_n") != cfg.picker.top_n or model.get("keep_rank") != cfg.picker.keep_rank \
                    or model.get("version") != MODEL_VERSION \
                    or sorted(model.get("universe", [])) != sorted(allowed.index[allowed]):
                model = None
        except Exception:
            model = None
    if model is None:
        model = train(cfg, px.loc[:, allowed[allowed].index] if allowed.any() else px, idx, allowed, today,
                      vv.loc[:, [c for c in allowed[allowed].index if c in vv.columns]] if allowed.any() else vv)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(model, indent=1), encoding="utf-8")

    news = {"usable": False, "score": 0.0, "label": "News check off", "count": 0, "headlines": [], "brake": False}
    if cfg.news.enabled:
        try:
            from . import news as newsmod
            news = (news_fetcher or newsmod.fetch)(now, cfg.news.brake_score, cfg.news.min_headlines)
        except Exception as exc:
            news = {**news, "label": "News unavailable", "errors": [str(exc)]}

    reg = regime(px, idx, allowed, news, cfg.news.brake_score)
    feats = feature_panels(px, vv)
    t = px.index[-1]
    pickable = allowed & pd.Series({u["symbol"]: not u["core"] for u in universe})
    if reg["label"] == "Risk-off":
        pass  # ranking still shown; buying is blocked in plan()
    sc = score_at(feats, t, model["weights"], pickable)
    rank = {s: i + 1 for i, s in enumerate(sc.index)}
    info = {u["symbol"]: u for u in universe}
    rows = []
    for u in universe:
        s = u["symbol"]
        if s not in px.columns:
            continue
        f = {k: feats[k].loc[t, s] for k in FEATURES}
        reason = ("Your core ETF (not picked)" if u["core"] else
                  "Too little trading" if float(liq.get(s, 0) or 0) < cfg.picker.min_daily_value else
                  "Less than a year of history" if hist_len.get(s, 0) < 273 else
                  "Below its 200-day average" if pd.notna(f["trend"]) and f["trend"] <= 0 else
                  "Eligible" if s in rank else "Missing data")
        rows.append({"symbol": s, "name": info[s]["name"], "category": info[s]["category"], "rank": rank.get(s),
                     "score": round(float(sc[s]), 3) if s in sc else None, "eligible": s in rank, "reason": reason,
                     "price": round(float(px[s].iloc[-1]), 2) if pd.notna(px[s].iloc[-1]) else None,
                     "m12": _pct(f["m12"]), "m6": _pct(f["m6"]), "m3": _pct(f["m3"]), "trend": _pct(f["trend"]),
                     "vol": _pct(f["vol"]), "dd": _pct(f["dd"]), "daily_value": round(float(liq.get(s, 0) or 0)),
                     "m1": _pct(f["m1"]), "cross": _pct(f["cross"]), "low52": _pct(f["low52"]), "volr": _pct(f["volr"]),
                     "rsi": round(float(f["rsi"]), 1) if pd.notna(f["rsi"]) else None,
                     "macd": round(float(f["macd"]) * 100, 3) if pd.notna(f["macd"]) else None,
                     "bb": round(float(f["bb"]), 2) if pd.notna(f["bb"]) else None,
                     "stoch": round(float(f["stoch"]) * 100, 1) if pd.notna(f["stoch"]) else None})
    rows.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0, r["symbol"]))
    prices = {s: float(px[s].dropna().iloc[-1]) for s in px.columns if px[s].notna().any()}
    closes = {s: pd.Series(px[s].dropna().values, index=[d.date() for d in px[s].dropna().index]) for s in px.columns}
    return Analysis(universe, rows, reg, news, model, prices, closes, missing, funds, safety_check(cfg, model))


def _pct(x):
    return None if x is None or pd.isna(x) else round(float(x) * 100, 2)


def save_snapshot(cfg: Config, an: Analysis, now: datetime, held: dict) -> None:
    keep = set(held) | {r["symbol"] for r in an.ranking if r["rank"] and r["rank"] <= 10}
    snap = {"generated_at": now.isoformat(timespec="minutes"), "regime": an.regime, "news": an.news, "model": an.model,
            "ranking": an.ranking, "missing": an.missing, "funds": an.funds, "guard": an.guard, "split_fixes": SPLIT_FIXES[-50:],
            "universe": {u["symbol"]: {"name": u.get("name", ""), "category": u.get("category", "")} for u in an.universe}, "prices": {k: round(v, 4) for k, v in an.prices.items()},
            "closes": {s: {"dates": [d.isoformat() for d in an.closes[s].index[-400:]], "values": [round(float(v), 4) for v in an.closes[s].values[-400:]]}
                       for s in keep if s in an.closes}}
    p = cfg.state_path / "picker_snapshot.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")


def load_snapshot(cfg: Config) -> dict | None:
    p = cfg.state_path / "picker_snapshot.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


# ---------------------------------------------------------------- what to buy or sell today
@dataclass
class PickPlan:
    intents: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    budget: float = 0.0          # earmarked money before today's trades
    sip_share: float = 0.0
    initial: float = 0.0


def plan(cfg: Config, an: Analysis, state, holdings: dict[str, int], sip_due: bool, rotation_due: bool) -> PickPlan:
    p = cfg.picker
    out = PickPlan()
    guarded = bool(an.guard.get("active"))
    out.sip_share = cfg.sip.amount * p.satellite_pct / 100 if (sip_due and cfg.sip.enabled and not guarded) else 0.0
    out.initial = p.initial_amount if not state.satellite_started and not guarded else 0.0
    budget = max(0.0, state.satellite_cash) + out.sip_share + out.initial
    out.budget = budget
    buf = cfg.risk.limit_buffer_pct / 100
    rank = {r["symbol"]: r["rank"] for r in an.ranking if r["rank"]}
    held = {s: min(int(q), holdings.get(s, int(q))) for s, q in state.satellite_holdings.items() if int(q) > 0}

    if rotation_due:
        for s, q in held.items():
            r = rank.get(s)
            if r is not None and r <= p.keep_rank:
                continue
            price = an.prices.get(s)
            if not price or q <= 0:
                continue
            lp = round(price * (1 - buf), 2)
            why = "rotate out: below 200-day average or not eligible" if r is None else f"rotate out: now ranked #{r}"
            out.intents.append(Intent(s, "SELL", q * lp, why, q, lp, price, bucket="pick"))
            budget += q * lp
        if not out.intents:
            out.notes.append("Monthly review of picks: all current picks are still highly ranked; nothing sold.")
    sold = {i.symbol for i in out.intents}
    kept = {s: q for s, q in held.items() if s not in sold}

    if guarded:
        out.notes.append("Safety rule: the picks trail the Nifty 50 on the unseen test years, so no new picks are bought"
                         + (f" and the picks share of the SIP (₹{cfg.sip.amount * p.satellite_pct / 100:,.0f}) goes to your core ETFs." if sip_due and cfg.sip.enabled else "."))
        return out
    if an.regime["label"] == "Risk-off":
        if budget >= p.min_buy:
            out.notes.append(f"Market situation is Risk-off: ₹{budget:,.0f} for picks waits until conditions improve.")
        return out
    if an.news.get("brake"):
        out.notes.append(f"News brake: the news mood is very negative ({an.news['score']:+.2f}); ₹{budget:,.0f} for picks waits for a calmer day.")
        return out
    if budget < p.min_buy:
        return out

    order = [r["symbol"] for r in an.ranking if r["rank"]]
    picks = list(kept) + [s for s in order if s not in kept][: max(0, p.top_n - len(kept))]
    if not picks:
        out.notes.append("No ETF is eligible to pick today (none in an uptrend with enough trading); the money waits.")
        return out
    value = {s: kept.get(s, 0) * an.prices.get(s, 0) for s in picks}
    target = (sum(value.values()) + budget) / len(picks)
    left = budget
    for s in sorted(picks, key=lambda x: value[x]):
        price = an.prices.get(s)
        if not price:
            continue
        lp = round(price * (1 + buf), 2)
        want = min(max(0.0, target - value[s]), left)
        q = math.floor(want / lp)
        if q <= 0:
            continue
        r = rank.get(s)
        out.intents.append(Intent(s, "BUY", q * lp, f"pick #{r}" if r else "pick", q, lp, price, bucket="pick"))
        left -= q * lp
    if left >= 1 and out.intents:
        out.notes.append(f"₹{left:,.0f} of the picks money waits (less than one more unit).")
    return out
