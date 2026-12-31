"""Load and check config.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROLES = {"equity", "gold", "safe"}
PRICE_SOURCES = {"yahoo", "csv"}


class ConfigError(Exception):
    pass


@dataclass
class ETF:
    symbol: str          # NSE trading symbol, as used by Groww (e.g. NIFTYBEES)
    yahoo: str           # Yahoo Finance symbol (e.g. NIFTYBEES.NS)
    weight: float        # target share of the ETF portfolio, 0-1
    role: str            # equity | gold | safe


@dataclass
class SIP:
    enabled: bool = True
    amount: float = 10000
    day_of_month: int = 5


@dataclass
class TrendFilter:
    enabled: bool = True
    ma_days: int = 200


@dataclass
class DipTopup:
    enabled: bool = True
    ma_days: int = 50
    dip_pct: float = 5
    amount: float = 5000
    max_per_month: int = 2
    min_gap_days: int = 7


@dataclass
class Rebalance:
    allow_sell: bool = False
    band_pct: float = 5


@dataclass
class Risk:
    max_order_value: float = 25000
    max_daily_spend: float = 30000
    min_cash_reserve: float = 0
    limit_buffer_pct: float = 0.3
    max_price_jump_pct: float = 8
    max_orders_per_run: int = 8


@dataclass
class Paper:
    starting_cash: float = 100000
    cost_pct: float = 0.1


@dataclass
class Alerts:
    telegram: bool = False


@dataclass
class Picker:
    enabled: bool = True
    satellite_pct: float = 30          # share of each SIP that goes to the bot's picks
    initial_amount: float = 0          # one-time amount to start the picks part
    top_n: int = 3                     # how many picks to hold
    keep_rank: int = 6                 # a held pick is sold only when it drops below this rank
    min_buy: float = 1000              # smallest amount worth buying picks with
    min_daily_value: float = 10000000  # liquidity: average daily traded value (Rs 1 crore)
    retrain_days: int = 30             # re-learn the ranking weights this often
    safety_rule: bool = True           # pause picks while they trail the Nifty 50 on the unseen test years
    universe_file: str = "universe.yaml"
    regime_index: str = "^NSEI"
    vix_index: str = "^INDIAVIX"


@dataclass
class News:
    enabled: bool = True
    brake_score: float = -0.35         # news mood at or below this pauses new pick buys and dip top-ups
    min_headlines: int = 8             # fewer headlines than this: mood is not used


@dataclass
class Config:
    etfs: list[ETF]
    live_trading_enabled: bool = False
    price_source: str = "yahoo"
    csv_folder: str = "data/prices"
    state_folder: str = "state"
    sip: SIP = field(default_factory=SIP)
    trend_filter: TrendFilter = field(default_factory=TrendFilter)
    dip_topup: DipTopup = field(default_factory=DipTopup)
    rebalance: Rebalance = field(default_factory=Rebalance)
    risk: Risk = field(default_factory=Risk)
    paper: Paper = field(default_factory=Paper)
    alerts: Alerts = field(default_factory=Alerts)
    picker: Picker = field(default_factory=Picker)
    news: News = field(default_factory=News)
    base_dir: Path = Path(".")

    def etf(self, symbol: str) -> ETF:
        for e in self.etfs:
            if e.symbol == symbol:
                return e
        raise KeyError(symbol)

    @property
    def state_path(self) -> Path:
        p = Path(self.state_folder)
        return p if p.is_absolute() else self.base_dir / p

    @property
    def csv_path(self) -> Path:
        p = Path(self.csv_folder)
        return p if p.is_absolute() else self.base_dir / p


def _section(cls, raw, name):
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"'{name}' must be a section with settings under it")
    known = set(cls.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"Unknown setting(s) in '{name}': {', '.join(sorted(unknown))}")
    return cls(**raw)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}. Copy config.example.yaml to config.yaml first.")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    etfs_raw = raw.pop("etfs", None)
    if not etfs_raw:
        raise ConfigError("Add at least one ETF under 'etfs'.")
    etfs = []
    for i, e in enumerate(etfs_raw, 1):
        try:
            etf = ETF(symbol=str(e["symbol"]).strip().upper(), yahoo=str(e.get("yahoo") or f"{e['symbol']}.NS"),
                      weight=float(e["weight"]), role=str(e.get("role", "equity")).lower())
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"ETF #{i} needs 'symbol' and 'weight' ({exc})") from exc
        if etf.role not in ROLES:
            raise ConfigError(f"{etf.symbol}: role must be one of {sorted(ROLES)}")
        if etf.weight < 0:
            raise ConfigError(f"{etf.symbol}: weight can't be negative")
        etfs.append(etf)
    if len({e.symbol for e in etfs}) != len(etfs):
        raise ConfigError("Each ETF symbol can appear only once.")
    total = sum(e.weight for e in etfs)
    if abs(total - 1) > 0.001:
        raise ConfigError(f"ETF weights must add up to 1.0 (they add up to {total:.3f}).")

    sections = {"sip": SIP, "trend_filter": TrendFilter, "dip_topup": DipTopup, "rebalance": Rebalance,
                "risk": Risk, "paper": Paper, "alerts": Alerts, "picker": Picker, "news": News}
    kwargs = {name: _section(cls, raw.pop(name, None), name) for name, cls in sections.items()}
    top = {"live_trading_enabled", "price_source", "csv_folder", "state_folder"}
    unknown = set(raw) - top
    if unknown:
        raise ConfigError(f"Unknown setting(s): {', '.join(sorted(unknown))}")
    cfg = Config(etfs=etfs, base_dir=path.resolve().parent, **kwargs, **raw)

    if cfg.price_source not in PRICE_SOURCES:
        raise ConfigError(f"price_source must be one of {sorted(PRICE_SOURCES)}")
    if not 1 <= cfg.sip.day_of_month <= 28:
        raise ConfigError("sip.day_of_month must be between 1 and 28")
    if cfg.risk.max_order_value <= 0 or cfg.risk.max_daily_spend <= 0:
        raise ConfigError("risk limits must be above 0")
    if not 0 <= cfg.risk.limit_buffer_pct <= 2:
        raise ConfigError("risk.limit_buffer_pct should be between 0 and 2")
    if not 0 <= cfg.picker.satellite_pct <= 100:
        raise ConfigError("picker.satellite_pct must be between 0 and 100")
    if cfg.picker.top_n < 1 or cfg.picker.keep_rank < cfg.picker.top_n:
        raise ConfigError("picker.top_n must be at least 1 and keep_rank at least top_n")
    return cfg
