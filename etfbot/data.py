"""Daily closing prices.

- yahoo: free daily prices from Yahoo Finance (via the yfinance package). During market hours the
  last row is today's price so far (may be delayed by about 15 minutes).
- csv:   your own files, one per ETF (SYMBOL.csv with columns date,close). Used for testing offline.
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pandas as pd

from .config import Config


class PriceError(Exception):
    pass


SPLIT_FACTORS = [2, 3, 4, 5, 10, 20, 25, 50, 100]


def repair_splits(s: pd.Series, symbol: str = "") -> tuple[pd.Series, list[dict]]:
    """Yahoo sometimes misses an ETF's unit split, so old prices look 10x or 100x higher and the day of the
    split looks like a crash. A one-day move beyond -50%/+100% that matches a usual split ratio is treated as
    a split: earlier prices are divided by that ratio. Returns the repaired series and what was fixed."""
    fixes = []
    vals = s.to_numpy(dtype=float, copy=True)
    for i in range(1, len(vals)):
        prev, cur = vals[i - 1], vals[i]
        if not (prev > 0 and cur > 0):
            continue
        r = cur / prev
        if 0.5 <= r <= 2.0:
            continue
        f = 1 / r if r < 0.5 else r
        k = min(SPLIT_FACTORS, key=lambda x: abs(math.log(f / x)))
        if abs(math.log(f / k)) > 0.08:      # a real split lands within a few % of the ratio
            continue
        adj = (1 / k) if r < 0.5 else k
        vals[:i] = vals[:i] * adj
        fixes.append({"symbol": symbol, "date": str(s.index[i])[:10], "ratio": (f"1:{k}" if r < 0.5 else f"{k}:1")})
    return pd.Series(vals, index=s.index), fixes


def _clean(series: pd.Series, today: date) -> pd.Series:
    series = series.dropna()
    series = series[series > 0]
    series = series[[d <= today for d in series.index]]
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series.astype(float)


class YahooSource:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def closes(self, today: date) -> dict[str, pd.Series]:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise PriceError("yfinance is not installed. Run: pip install -r requirements.txt") from exc
        out = {}
        for etf in self.cfg.etfs:
            try:
                hist = yf.Ticker(etf.yahoo).history(period="450d", interval="1d", auto_adjust=False)
            except Exception as exc:  # network errors, Yahoo changes
                raise PriceError(f"Could not download prices for {etf.yahoo}: {exc}") from exc
            if hist is None or hist.empty or "Close" not in hist:
                raise PriceError(f"No price data returned for {etf.yahoo}. Check the 'yahoo' symbol in config.yaml.")
            idx = hist.index
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_convert("Asia/Kolkata")
            s = pd.Series(hist["Close"].values, index=[ts.date() for ts in idx])
            out[etf.symbol] = repair_splits(_clean(s, today), etf.symbol)[0]
        return out


class CsvSource:
    def __init__(self, cfg: Config):
        self.folder = cfg.csv_path
        self.cfg = cfg

    def closes(self, today: date) -> dict[str, pd.Series]:
        out = {}
        for etf in self.cfg.etfs:
            f = Path(self.folder) / f"{etf.symbol}.csv"
            if not f.exists():
                raise PriceError(f"Missing price file {f}")
            df = pd.read_csv(f)
            if not {"date", "close"} <= set(df.columns):
                raise PriceError(f"{f} needs columns: date,close")
            s = pd.Series(df["close"].values, index=pd.to_datetime(df["date"]).dt.date)
            out[etf.symbol] = _clean(s, today)
        return out


def make_source(cfg: Config):
    return YahooSource(cfg) if cfg.price_source == "yahoo" else CsvSource(cfg)
