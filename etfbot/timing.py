"""Training and testing for the trading rules, always after every charge and tax.

1. Intraday timing (learned from the last ~60 days of 5-minute prices):
   - buy rule: buy when the price bounces r% off the lowest price seen so far today (deadline: buy anyway);
   - sell rule: sell when the price slips p% from the highest price seen so far today.
   Each r and p is tried on the older days; the best is then checked on the most recent days it never saw,
   against simply buying at 10:30 (what the bot did before). Result in state/timing.json.

2. Take-profit rule (tested on up to 10 years of daily prices): a monthly SIP into your ETFs, with and
   without "sell once profit after charges and tax reaches X%, buy back after a dip". Both are valued at the
   end as if everything were sold (charges and tax paid), so the comparison is fair.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .charges import Lot, fy_of, order_charges, sell_estimate
from .config import Config

REBOUNDS = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
PULLBACKS = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]
TEST_DAYS = 20


def path(cfg: Config) -> Path:
    return cfg.state_path / "timing.json"


def load(cfg: Config) -> dict:
    try:
        return json.loads(path(cfg).read_text(encoding="utf-8"))
    except Exception:
        return {}


# ---------------------------------------------------------------- intraday data
def fetch_5m(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    df = yf.download(tickers=" ".join(tickers), period="60d", interval="5m", group_by="ticker",
                     progress=False, auto_adjust=False, threads=True)
    out = {}
    for t in tickers:
        try:
            sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
            sub = sub.dropna(subset=["Close"])
            if sub.empty:
                continue
            sub = sub.copy()
            if getattr(sub.index, "tz", None) is not None:
                sub.index = sub.index.tz_convert("Asia/Kolkata").tz_localize(None)
            out[t] = sub[["Open", "High", "Low", "Close", "Volume"]]
        except Exception:
            continue
    return out


def _days(df: pd.DataFrame, start: time, deadline: time, end: time):
    for d, g in df.groupby(df.index.date):
        g = g[(g.index.time >= start) & (g.index.time <= end)]
        if len(g) < 20:
            continue
        vol = g["Volume"].fillna(0)
        tp = (g["High"] + g["Low"] + g["Close"]) / 3
        vwap = float((tp * vol).sum() / vol.sum()) if vol.sum() > 0 else float(tp.mean())
        yield d, g, vwap


def _buy_price(g: pd.DataFrame, r: float, deadline: time) -> float:
    low = math.inf
    for i, (ts, row) in enumerate(g.iterrows()):
        low = min(low, float(row["Low"]))
        c = float(row["Close"])
        if ts.time() >= deadline:
            return c
        if i >= 1 and c >= low * (1 + r / 100):
            return c
    return float(g["Close"].iloc[-1])


def _sell_price(g: pd.DataFrame, p: float) -> float:
    high = -math.inf
    for i, (ts, row) in enumerate(g.iterrows()):
        high = max(high, float(row["High"]))
        c = float(row["Close"])
        if i >= 1 and c <= high * (1 - p / 100):
            return c
    return float(g["Close"].iloc[-1])


def _at(g: pd.DataFrame, t: time) -> float:
    after = g[g.index.time >= t]
    return float((after if len(after) else g)["Close"].iloc[0])


def train_intraday(cfg: Config, bars: dict[str, pd.DataFrame]) -> dict:
    tr = cfg.trading
    start, deadline, end = (time(*map(int, s.split(":"))) for s in (tr.start, tr.buy_deadline, tr.end))
    days = []
    for t, df in bars.items():
        for d, g, vwap in _days(df, start, deadline, end):
            days.append((d, t, g, vwap, float(g["Low"].min()), float(g["High"].max())))
    if len(days) < 10:
        return {"status": "not enough data", "days": len(days)}
    dates = sorted({d for d, *_ in days})
    test_from = dates[-TEST_DAYS] if len(dates) > TEST_DAYS + 10 else dates[len(dates) * 2 // 3]
    train = [x for x in days if x[0] < test_from]
    test = [x for x in days if x[0] >= test_from]

    def buy_stats(rows, r):
        v = [(_buy_price(g, r, deadline) / vwap - 1) * 100 for _, _, g, vwap, _, _ in rows]
        lo = [(_buy_price(g, r, deadline) / low - 1) * 100 for _, _, g, _, low, _ in rows]
        return float(np.mean(v)), float(np.mean(lo))

    def sell_stats(rows, p):
        v = [(_sell_price(g, p) / vwap - 1) * 100 for _, _, g, vwap, _, _ in rows]
        hi = [(1 - _sell_price(g, p) / high) * 100 for _, _, g, _, _, high in rows]
        return float(np.mean(v)), float(np.mean(hi))

    buy_grid = {r: buy_stats(train, r) for r in REBOUNDS}
    sell_grid = {p: sell_stats(train, p) for p in PULLBACKS}
    r_best = min(buy_grid, key=lambda r: buy_grid[r][0])
    p_best = max(sell_grid, key=lambda p: sell_grid[p][0])
    base = lambda rows, t: float(np.mean([(_at(g, t) / vwap - 1) * 100 for _, _, g, vwap, _, _ in rows]))
    bt, blo = buy_stats(test, r_best)
    st, shi = sell_stats(test, p_best)
    out = {
        "status": "trained", "trained_at": date.today().isoformat(), "rebound_pct": r_best, "pullback_pct": p_best,
        "days": len(dates), "symbols": sorted(bars), "test_from": str(test_from),
        "buy": {"test_vs_vwap_pct": round(bt, 3), "test_above_low_pct": round(blo, 3),
                "test_1030_vs_vwap_pct": round(base(test, time(10, 30)), 3), "test_open_vs_vwap_pct": round(base(test, start), 3),
                "grid": {str(k): round(v[0], 3) for k, v in buy_grid.items()}},
        "sell": {"test_vs_vwap_pct": round(st, 3), "test_below_high_pct": round(shi, 3),
                 "test_close_vs_vwap_pct": round(base(test, end), 3),
                 "grid": {str(k): round(v[0], 3) for k, v in sell_grid.items()}},
    }
    saved = out["buy"]["test_1030_vs_vwap_pct"] - bt
    out["buy"]["saving_vs_1030_pct"] = round(saved, 3)
    out["note"] = (f"On the last {len({d for d, *_ in test})} trading days (not used for learning), the buy rule paid "
                   f"{abs(bt):.2f}% {'below' if bt < 0 else 'above'} the day's average price, "
                   f"{abs(saved):.2f}% {'less' if saved >= 0 else 'more'} than buying at 10:30, and {blo:.2f}% above the day's low.")
    if saved < 0:
        out["status"] = "trained, not better"
        out["note"] += " It did not beat buying at 10:30 on those days, so the default settings are used."
    return out


# ---------------------------------------------------------------- take-profit backtest (daily)
def fetch_daily(cfg: Config, today: date) -> dict[str, pd.Series]:
    out = {}
    if cfg.price_source == "csv":
        for e in cfg.etfs:
            f = cfg.csv_path / f"{e.symbol}.csv"
            if f.exists():
                df = pd.read_csv(f)
                s = pd.Series(df["close"].astype(float).values, index=pd.to_datetime(df["date"]).dt.date)
                out[e.symbol] = s[[d <= today for d in s.index]]
        return out
    import yfinance as yf
    from .data import repair_splits
    fixes = []
    for e in cfg.etfs:
        h = yf.Ticker(e.yahoo).history(period="11y", interval="1d", auto_adjust=True)
        if h is None or h.empty:
            continue
        idx = h.index.tz_convert("Asia/Kolkata") if getattr(h.index, "tz", None) is not None else h.index
        s = pd.Series(h["Close"].astype(float).values, index=[x.date() for x in idx])
        s, f = repair_splits(s[[d <= today for d in s.index]].dropna(), e.symbol)
        fixes += f
        out[e.symbol] = s
    fetch_daily.fixes = fixes
    return out


def _xirr(flows: list[tuple[date, float]]) -> float | None:
    if not flows or all(v >= 0 for _, v in flows) or all(v <= 0 for _, v in flows):
        return None
    t0 = flows[0][0]

    def npv(r):
        return sum(v / (1 + r) ** ((d - t0).days / 365.0) for d, v in flows)
    lo, hi = -0.99, 5.0
    if npv(lo) * npv(hi) > 0:
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2 * 100


def simulate(cfg: Config, px: pd.DataFrame, take_profit: bool, tp_pct: float | None = None) -> dict:
    """Monthly SIP (whole units, buy-only toward target weights) with optional take-profit and buy-back."""
    from .trader import tax_classes
    tr = cfg.trading
    tp_pct = tr.take_profit_pct if tp_pct is None else tp_pct
    tc = tax_classes(cfg)
    roles = {e.symbol: e.role for e in cfg.etfs}
    weights = {e.symbol: e.weight for e in cfg.etfs if e.symbol in px.columns}
    wsum = sum(weights.values()) or 1
    weights = {s: w / wsum for s, w in weights.items()}
    lots: dict[str, list[Lot]] = {s: [] for s in weights}
    cash = 0.0              # money from profit sales not yet re-invested
    redeploy: dict[str, dict] = {}
    extra = 0.0
    flows: list[tuple[date, float]] = []
    charges_paid = tax_paid = 0.0
    sells = 0
    ltcg: dict[str, float] = {}
    last_month = None
    dates = list(px.index)

    def qty(s):
        return sum(l.qty for l in lots[s])

    def buy(s, amount, p, d):
        nonlocal charges_paid
        q = math.floor(amount / p)
        if q <= 0:
            return 0.0
        ch = order_charges("BUY", q * p, tc.get(s, "equity"), cfg.charges)["total"]
        while q > 0 and q * p + ch > amount + 1e-9:
            q -= 1
            ch = order_charges("BUY", q * p, tc.get(s, "equity"), cfg.charges)["total"] if q else 0.0
        if q <= 0:
            return 0.0
        lots[s].append(Lot(d, q, p + ch / q))
        charges_paid += ch
        return q * p + ch

    for d in dates:
        row = px.loc[d]
        m = d.strftime("%Y-%m")
        if m != last_month and d.day >= cfg.sip.day_of_month:
            last_month = m
            money = cfg.sip.amount + extra
            flows.append((d, -cfg.sip.amount))
            extra = 0.0
            vals = {s: qty(s) * float(row[s]) for s in weights if not np.isnan(row[s])}
            total = sum(vals.values()) + money
            gaps = {s: max(0.0, total * w - vals.get(s, 0.0)) for s, w in weights.items() if s in vals}
            gsum = sum(gaps.values()) or 1
            spent = 0.0
            for s, g in gaps.items():
                spent += buy(s, money * g / gsum, float(row[s]), d)
            cash += money - spent
        if not take_profit:
            continue
        for s in list(weights):
            p = float(row[s])
            if np.isnan(p):
                continue
            if s in redeploy:
                r = redeploy[s]
                if p <= r["price"] * (1 - tr.rebuy_dip_pct / 100):
                    spent = buy(s, r["amount"], p, d)
                    cash -= spent + (r["amount"] - spent)
                    extra += r["amount"] - spent          # the few rupees left over join the next SIP
                    del redeploy[s]
                elif (d - r["date"]).days >= tr.rebuy_max_days:
                    extra += r["amount"]
                    cash -= r["amount"]
                    del redeploy[s]
            q = qty(s)
            if q <= 0 or roles.get(s) in tr.take_profit_skip_roles:
                continue
            fy = fy_of(d)
            est = sell_estimate(q, p, lots[s], d, tc.get(s, "equity"), cfg.charges, cfg.tax, ltcg.get(fy, 0.0))
            if est["net_pct"] >= tp_pct:
                net_cash = est["proceeds"] - est["charges"]["total"] - est["tax"]
                charges_paid += est["charges"]["total"]
                tax_paid += est["tax"]
                if tc.get(s) == "equity" and est["lt_gain"] > 0:
                    ltcg[fy] = ltcg.get(fy, 0.0) + est["lt_gain"]
                lots[s] = []
                cash += net_cash
                prev = redeploy.get(s)
                redeploy[s] = {"amount": net_cash + (prev["amount"] if prev else 0.0), "price": p, "date": d}
                sells += 1
    end = dates[-1]
    final = cash + extra          # money from profit sales waiting for the next SIP still belongs to you
    end_tax = end_charges = 0.0
    fy = fy_of(end)
    for s in weights:
        q = qty(s)
        if q <= 0:
            continue
        p = float(px[s].dropna().iloc[-1])
        est = sell_estimate(q, p, lots[s], end, tc.get(s, "equity"), cfg.charges, cfg.tax, ltcg.get(fy, 0.0))
        final += est["proceeds"] - est["charges"]["total"] - est["tax"]
        end_tax += est["tax"]
        end_charges += est["charges"]["total"]
    invested = -sum(v for _, v in flows)
    x = _xirr(flows + [(end, final)])
    return {"invested": round(invested, 0), "final_after_tax": round(final, 0), "profit": round(final - invested, 0),
            "profit_pct": round((final / invested - 1) * 100, 2) if invested else None,
            "xirr_pct": round(x, 2) if x is not None else None, "sells": sells,
            "charges": round(charges_paid + end_charges, 0), "tax": round(tax_paid + end_tax, 0)}


def backtest_take_profit(cfg: Config, daily: dict[str, pd.Series]) -> dict:
    if not daily:
        return {"status": "no data"}
    px = pd.DataFrame(daily).sort_index().ffill().dropna()
    if len(px) < 300:
        return {"status": "not enough data", "days": len(px)}
    windows = {}
    last = px.index[-1]
    for name, years in (("long", 10), ("recent", 2)):
        start = last - timedelta(days=int(365.25 * years))
        sub = px[[d >= start for d in px.index]]
        if len(sub) < 200:
            continue
        hold = simulate(cfg, sub, False)
        tp = simulate(cfg, sub, True)
        windows[name] = {"from": str(sub.index[0]), "to": str(sub.index[-1]), "years": round(len(sub) / 248, 1),
                         "sip_only": hold, "take_profit": tp,
                         "difference": round(tp["final_after_tax"] - hold["final_after_tax"], 0)}
    if not windows:
        return {"status": "not enough data"}
    # which profit target would have worked best over the long window (for information)
    best = None
    sub = px[[d >= last - timedelta(days=3652) for d in px.index]]
    grid = {}
    for t in (3, 5, 8, 10, 15, 20, 30):
        grid[t] = simulate(cfg, sub, True, t)["final_after_tax"]
    hold_final = windows.get("long", list(windows.values())[0])["sip_only"]["final_after_tax"]
    best = max(grid, key=grid.get)
    w = windows.get("long") or list(windows.values())[0]
    helps = w["difference"] > 0
    note = (f"Over {w['years']:g} years a ₹{cfg.sip.amount:,.0f} monthly SIP into your ETFs ended at ₹{w['sip_only']['final_after_tax']:,.0f} "
            f"after all charges and tax by just holding, and ₹{w['take_profit']['final_after_tax']:,.0f} with the "
            f"{cfg.trading.take_profit_pct:g}% take-profit rule ({w['take_profit']['sells']} sales). ")
    note += ("Taking profits helped." if helps else
             "Taking profits earned less: each sale pays charges and tax, and the money often has to be bought back higher.")
    return {"status": "tested", "windows": windows, "target_grid": {str(k): v for k, v in grid.items()},
            "data_fixes": getattr(fetch_daily, "fixes", []),
            "prices_from": {s: [str(daily[s].index[0]), round(float(daily[s].iloc[0]), 2), round(float(daily[s].iloc[-1]), 2)] for s in daily},
            "best_target": best, "hold_final": hold_final, "helps": helps, "note": note,
            "take_profit_pct": cfg.trading.take_profit_pct}


# ---------------------------------------------------------------- keep it fresh
def ensure(cfg: Config, today: date, fetch_bars=None, fetch_days=None, force: bool = False) -> dict:
    cur = load(cfg)
    tr = cfg.trading
    out = dict(cur)
    try:
        age = (today - date.fromisoformat(cur.get("intraday", {}).get("trained_at", "2000-01-01"))).days
    except Exception:
        age = 999
    if force or age >= 7:
        try:
            tickers = [e.yahoo for e in cfg.etfs if e.role != "safe"]
            bars = (fetch_bars or fetch_5m)(tickers)
            out["intraday"] = train_intraday(cfg, bars)
            out["intraday"]["trained_at"] = today.isoformat()
        except Exception as exc:
            out.setdefault("intraday", {})["error"] = str(exc)
    tp = cur.get("take_profit", {})
    try:
        tage = (today - date.fromisoformat(tp.get("tested_at", "2000-01-01"))).days
    except Exception:
        tage = 999
    if force or tage >= 30 or tp.get("take_profit_pct") != tr.take_profit_pct:
        try:
            out["take_profit"] = backtest_take_profit(cfg, (fetch_days or (lambda: fetch_daily(cfg, today)))())
            out["take_profit"]["tested_at"] = today.isoformat()
        except Exception as exc:
            out.setdefault("take_profit", {})["error"] = str(exc)
    it = out.get("intraday", {})
    out["status"] = "trained" if it.get("status") == "trained" else it.get("status", "untrained")
    out["rebound_pct"] = it.get("rebound_pct", tr.rebound_pct)
    out["pullback_pct"] = it.get("pullback_pct", tr.pullback_pct)
    path(cfg).parent.mkdir(parents=True, exist_ok=True)
    path(cfg).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out
