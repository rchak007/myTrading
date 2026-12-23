#!/usr/bin/env python3
"""
night_sampler.py
================
Every 5 minutes overnight: the live Schwab quote for the SATY-Trades tickers,
stored as each hour's high / low / close (saty_swing.record_samples).

Chakravarti, 2026-12-23: "right now trading is going on and you cant friggn
get those bars". Schwab's price history (1- and 30-minute, tested with
probe_overnight.py) stops at 19:58 ET and has nothing for the overnight
session in progress, but the quote's "extended" price is live to the minute.
So the night's 1-hour bars are built from quotes; the hourly SATY-Trades run
(saty_trades_sheets.py) adds them to MULTI-DAY. Real history bars replace
them once Schwab publishes them.

    */5 * * * *  cd ~/github/myTrading && flock -n /tmp/saty_night.lock \
                 .venv/bin/python night_sampler.py >> ~/saty_night.log 2>&1

Read-only: one quotes call per run (~50 symbols), nothing written to the
sheet, no orders. Exits at once outside 20:00-09:30 ET on 23/5 nights.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ET = ZoneInfo("America/New_York")
ALWAYS = ("SPY", "QQQ")         # sampled even before a ticker list is saved


def main(force: bool = False) -> int:
    import saty_swing as ss
    now = datetime.now(ET)
    if not force and not ss.in_night_window(now):
        return 0
    import crypto_sheets
    crypto_sheets._load_env()
    import orders_sheet as osh
    try:
        tickers = json.loads(osh.SATY_INPUTS.read_text()).get("tickers") or []
    except (OSError, ValueError):
        tickers = []
    # SPY / QQQ always: the 0DTE pre-market read needs last night (2026-12-23).
    tickers = sorted(set(tickers) | set(ALWAYS))
    import jobStocksSignals as job
    import schwab_quotes
    syms = [ss.schwab_symbol(t) or t for t in tickers]
    quotes = schwab_quotes.fetch_quotes(job.get_schwab_client(), syms,
                                        log=lambda *a: print(*a))
    n = ss.record_samples(quotes, tickers, now)
    skipped = [t for t in tickers
               if not ss._extended_price(quotes.get(ss.schwab_symbol(t) or t) or {}, now)]
    print(f"{now:%m-%d %H:%M} ET  {n}/{len(tickers)} live prices recorded"
          + (f"; no live overnight price: {', '.join(skipped)}" if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(force="--force" in sys.argv))
