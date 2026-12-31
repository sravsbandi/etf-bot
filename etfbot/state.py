"""What the bot remembers between runs (state.json) and its trade history (trades.csv)."""
from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

LEDGER_FIELDS = ["date", "mode", "symbol", "side", "qty", "limit_price", "value", "reason", "status", "order_id", "note"]


@dataclass
class State:
    last_run_date: str | None = None          # YYYY-MM-DD of the last completed run
    last_sip_month: str | None = None         # YYYY-MM of the last SIP
    dip_month: str | None = None              # month the dip counter belongs to
    dip_count: int = 0                        # dip top-ups done in dip_month
    dip_last: dict = field(default_factory=dict)        # symbol -> YYYY-MM-DD of last dip top-up
    pending_orders: list = field(default_factory=list)  # live orders to check on the next run
    paper_cash: float | None = None
    paper_holdings: dict = field(default_factory=dict)  # symbol -> {"qty": int, "avg": float}
    satellite_holdings: dict = field(default_factory=dict)  # picks the bot chose: symbol -> units
    satellite_cash: float = 0.0               # money earmarked for picks, waiting to be invested
    satellite_started: bool = False           # initial_amount already added
    last_rotation_month: str | None = None    # YYYY-MM of the last monthly review of picks


class Store:
    def __init__(self, folder: Path, mode: str):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.state_file = self.folder / f"state_{mode}.json"
        self.ledger_file = self.folder / f"trades_{mode}.csv"
        self.log_file = self.folder / "runs.log"

    def load(self) -> State:
        if not self.state_file.exists():
            return State()
        data = json.loads(self.state_file.read_text(encoding="utf-8"))
        known = State.__dataclass_fields__
        return State(**{k: v for k, v in data.items() if k in known})

    def save(self, state: State) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(state), indent=2), encoding="utf-8")
        os.replace(tmp, self.state_file)

    def record(self, row: dict) -> None:
        new = not self.ledger_file.exists()
        with self.ledger_file.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})

    def log(self, text: str) -> None:
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")
