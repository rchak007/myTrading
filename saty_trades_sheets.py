#!/usr/bin/env python3
"""
saty_trades_sheets.py
=====================
SATY-Trades on the hour, 23/5, in the hours the stocks job does not run.

Chakravarti, 2026-12-22: "My multi-day meta was updated long time back says
1530 EST but now PST time is 922 PM and still bars are being formed." The
stocks job (jobStocksSignals, :15/:50 Mon-Fri 01-16 PT) writes SATY-Trades in
the day; MULTI-DAY now reads 23/5 bars (saty_swing.MULTIDAY_EXT), so the
overnight and evening hours need their own run. This is it: called from the
hourly crypto job (jobCryptoSignals, 24/7 at :00, same lock), so no new cron
line is needed on Pi 1.

    .venv/bin/python saty_trades_sheets.py            # if it is an overnight hour
    .venv/bin/python saty_trades_sheets.py --force    # now, whatever the hour

Tickers and held quantities come from the stocks job's last SATY-Trades write
(orders_sheet.save_saty_inputs). Writes only SATY-Trades from row 1 (summary, then details), as the
stocks job does. Never raises.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ET = ZoneInfo("America/New_York")
PT = ZoneInfo("America/Los_Angeles")


def should_run(now=None) -> bool:
    """True in 23/5 hours the stocks job does not cover.

    The session runs Sunday 20:00 ET to Friday 20:00 ET. A run at hh:00
    closes the hour before, so: Sunday from 21:00 ET, Friday up to 20:59 ET.
    The stocks job covers Mon-Fri 01:00-16:59 PT."""
    now = now or datetime.now(ET)
    et, pt = now.astimezone(ET), now.astimezone(PT)
    wd = et.weekday()                      # Mon 0 ... Sun 6
    if wd == 5:
        return False
    if wd == 6 and et.hour < 21:
        return False
    if wd == 4 and et.hour > 20:
        return False
    if pt.weekday() < 5 and 1 <= pt.hour <= 16:
        return False
    return True


def tickers_on_tab(book, osh) -> list[str]:
    """Tickers in SATY-Trades column A. Since 2026-12-24 the summary shows a
    held name as "ARM-18": the "-<qty>" is dropped here."""
    import re
    col = book.worksheet(osh.SATY_TAB).col_values(1)[osh.SATY_ROW0:]
    out = set()
    for c in col:
        c = re.sub(r"-\d+(\.\d+)?$", "", (c or "").strip()).upper()
        if c != "TICKER" and re.fullmatch(r"[A-Z][A-Z0-9.\-/]{0,9}", c):
            out.add(c)
    return sorted(out)


def run(log=print, force: bool = False) -> bool:
    if not force and not should_run():
        return False
    t0 = time.time()
    try:
        import crypto_sheets
        crypto_sheets._load_env()          # Schwab + Sheets keys; cron has none
        import pandas as pd
        import orders_sheet as osh
        import saty_swing
        book = osh._open_book()
        try:
            snap = json.loads(osh.SATY_INPUTS.read_text())
        except (OSError, ValueError):
            snap = {}
        tickers, held = snap.get("tickers") or [], snap.get("held") or {}
        if not tickers:
            # Nothing saved yet (first night): take the tickers the tab already
            # shows in column A. Held quantities are unknown until the stocks
            # job saves them, so the "You hold N" hints are left out.
            tickers = tickers_on_tab(book, osh)
            log(f"SATY-Trades (overnight): no saved ticker list yet — using the "
                f"{len(tickers)} on the tab (no holdings hints)")
            if tickers:                    # for night_sampler.py; the stocks job overwrites it
                osh.SATY_INPUTS.parent.mkdir(parents=True, exist_ok=True)
                osh.SATY_INPUTS.write_text(json.dumps(
                    {"saved": datetime.now().isoformat(), "tickers": tickers,
                     "held": {}, "from": "SATY-Trades column A"}))
        if not tickers:
            log("SATY-Trades (overnight): no tickers to read")
            return False
        tab = saty_swing.compute_table(tickers, log=log)
        positions = pd.DataFrame({"Acct": ["saved"] * len(held),
                                  "Ticker": list(held), "Qty": list(held.values())},
                                 columns=["Acct", "Ticker", "Qty"])
        upd = datetime.now(PT).strftime("%a %b %d %I:%M %p PT") + " · overnight hourly run"
        n = osh.write_saty_trades(book, tickers, tab, positions,
                                  log=log, updated=upd)
        log(f"SATY-Trades (overnight): {n} ticker(s) in {time.time() - t0:.0f}s")
        return True
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  SATY-Trades (overnight) failed ({type(e).__name__}: {e})")
    return False


if __name__ == "__main__":
    ok = run(force="--force" in sys.argv)
    sys.exit(0 if ok or "--force" not in sys.argv else 1)
