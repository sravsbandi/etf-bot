"""Daily closing prices.

- yahoo: free daily prices from Yahoo Finance (via the yfinance package). During market hours the
  last row is today's price so far (may be delayed by about 15 minutes).
- csv:   your own files, one per ETF (SYMBOL.csv with columns date,close). Used for testing offline.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from .config import Config


class PriceError(Exception):
    pass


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
            out[etf.symbol] = _clean(s, today)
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
