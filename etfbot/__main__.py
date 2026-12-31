"""Command line: python -m etfbot <command>

  run           daily run (paper by default; add --live for real orders)
  status        holdings, weights and gain (paper by default; --live for your Groww account)
  dashboard     write docs/data/dashboard.json for the dashboard page
  check-login   live, read-only: log in to Groww and show cash + holdings count
  test-order    live: place ONE small limit buy you confirm by typing YES
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from . import env
from .config import ConfigError, load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="etfbot", description="Rule-based ETF investing bot for Groww")
    ap.add_argument("--config", default="config.yaml", help="path to config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="daily run")
    r.add_argument("--live", action="store_true", help="place real orders (also needs live_trading_enabled: true)")
    r.add_argument("--dry-run", action="store_true", help="show what would happen; place nothing, save nothing")
    r.add_argument("--force", action="store_true", help="run again even if it already ran today")
    r.add_argument("--date", help="paper only: pretend today is YYYY-MM-DD (for testing with CSV prices)")

    s = sub.add_parser("status", help="show portfolio")
    s.add_argument("--live", action="store_true")

    dsh = sub.add_parser("dashboard", help="write the data file the dashboard page reads")
    dsh.add_argument("--live", action="store_true")
    dsh.add_argument("--out", default="docs/data/dashboard.json")
    dsh.add_argument("--preview", help="text file with a --dry-run output to show as today's plan")

    sub.add_parser("check-login", help="test the Groww login (read-only)")

    t = sub.add_parser("test-order", help="place one small limit BUY on Groww")
    t.add_argument("symbol")
    t.add_argument("qty", type=int)
    t.add_argument("price", type=float)

    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
    except ConfigError as exc:
        print(f"Config problem: {exc}")
        return 2
    env.load_env(cfg.base_dir / ".env")

    from . import runner  # imported after .env is loaded

    if a.cmd == "run":
        if a.date and a.live:
            print("--date works only in paper mode.")
            return 2
        today = date.fromisoformat(a.date) if a.date else None
        print(runner.run(cfg, live=a.live, today=today, dry_run=a.dry_run, force=a.force))
        return 0

    if a.cmd == "status":
        try:
            print(runner.status(cfg, live=a.live))
        except Exception as exc:
            print(f"Could not show status: {exc}")
            return 1
        return 0

    if a.cmd == "dashboard":
        from pathlib import Path as _P
        from . import dashboard
        out = _P(a.out) if _P(a.out).is_absolute() else cfg.base_dir / a.out
        preview = _P(a.preview).read_text(encoding="utf-8") if a.preview else None
        data = dashboard.write(cfg, out, mode="live" if a.live else "paper", preview_text=preview)
        print(f"Dashboard data written to {out}" + (f" (price problem: {data['price_error']})" if data.get("price_error") else ""))
        return 0

    from .broker import GrowwBroker
    try:
        b = GrowwBroker()
    except Exception as exc:
        print(f"Groww login failed: {exc}")
        print("Check GROWW_API_KEY / GROWW_TOTP_SECRET in .env, your API plan, and that this machine's IP is whitelisted.")
        return 1

    if a.cmd == "check-login":
        h = b.holdings()
        print("Login OK.")
        print(f"Holdings: {len(h)} stocks/ETFs · cash available for delivery: ₹{b.cash():,.2f}")
        mine = {e.symbol: h.get(e.symbol, 0) for e in cfg.etfs}
        print("Your config ETFs:", ", ".join(f"{s} {q}" for s, q in mine.items()))
        return 0

    if a.cmd == "test-order":
        if a.qty < 1 or a.qty * a.price > 5000:
            print("Test orders are limited to at most ₹5,000. Use a small quantity.")
            return 2
        print(f"About to place a REAL limit BUY on Groww: {a.qty} x {a.symbol.upper()} at ₹{a.price:,.2f} "
              f"(≈₹{a.qty * a.price:,.2f}), NSE, delivery, valid today.")
        if input("Type YES to place it: ").strip() != "YES":
            print("Cancelled.")
            return 1
        from .strategy import Intent
        res = b.place(Intent(a.symbol.upper(), "BUY", a.qty * a.price, "test", a.qty, a.price, a.price))
        print("Groww replied:", res)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
