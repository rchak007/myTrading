#!/usr/bin/env python3
"""
saty_es_check.py
================
Can the bot read the FULL overnight session from Schwab? Read-only test.

Saty's "overnight supply / demand" is the overnight high / low. The bot now
uses SPY extended hours, but Schwab only has SPY 4-8 PM and 7-9:30 AM ET, so
the middle of the night is missing. ES (S&P 500 futures) trades almost 24h
(6 PM - 5 PM ET). This asks Schwab for ES price history and quotes and
prints what came back, next to the SPY-based numbers the bot uses today.

    .venv/bin/python saty_es_check.py              # today's overnight
    .venv/bin/python saty_es_check.py 2026-12-15   # that morning's overnight

No orders: only price history and quotes.
"""
import sys
import time
from datetime import date, datetime, timedelta, time as dtime
from pathlib import Path

try:                                       # cron sources .env for the bot
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

import saty_bot
from saty_bot import ET

SYMBOLS = ["/ES", "/ESZ26", "/ESH27", "/ESZ2026"]


def bars(mkt, sym, minutes, days, ext=True):
    """Raw call, so we see Schwab's own error text (Market.candles hides it)."""
    end = int(time.time() * 1000)
    try:
        r = mkt.raw.price_history(sym, periodType="day", period=days,
                                  frequencyType="minute", frequency=minutes,
                                  endDate=end, needExtendedHoursData=ext)
        code = getattr(r, "status_code", "?")
        body = r.json() if hasattr(r, "json") else r
    except Exception as e:                               # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:200]}"
    if not isinstance(body, dict) or not body.get("candles"):
        return [], f"HTTP {code}: {str(body)[:200]}"
    out = [{"t": datetime.fromtimestamp(c["datetime"] / 1000, ET),
            "high": float(c["high"]), "low": float(c["low"]),
            "close": float(c["close"])} for c in body["candles"]]
    return out, f"HTTP {code}"


def window(bs, start, end):
    return [b for b in bs if start <= b["t"] < end]


def main():
    day = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    prev = day - timedelta(days=3 if day.weekday() == 0 else 1)
    on_start = datetime.combine(prev, dtime(18, 0), ET)     # futures reopen 6 PM ET
    on_end = datetime.combine(day, dtime(9, 30), ET)
    cash_close = datetime.combine(prev, dtime(16, 0), ET)
    mkt = saty_bot.Market()

    print(f"Overnight window: {on_start:%a %m-%d %H:%M} -> {on_end:%a %m-%d %H:%M} ET\n")

    print("== Quotes ==")
    for s in SYMBOLS:
        try:
            print(f"  {s:<10} last = {mkt.last(s)}")
        except Exception as e:                           # noqa: BLE001
            print(f"  {s:<10} quote failed: {type(e).__name__}: {e}")

    print("\n== ES price history (5-min, extended hours) ==")
    es = None
    for s in SYMBOLS:
        b, why = bars(mkt, s, 5, 3)
        if not b:
            print(f"  {s:<10} NO BARS  ({why})")
            continue
        w = window(b, on_start, on_end)
        print(f"  {s:<10} {len(b)} bars, {b[0]['t']:%m-%d %H:%M} -> {b[-1]['t']:%m-%d %H:%M} ET; "
              f"{len(w)} in the overnight window ({why})")
        if w:
            hrs = sorted({x["t"].hour for x in w})
            print(f"             hours covered (ET): {hrs}")
            print(f"             overnight high {max(x['high'] for x in w):.2f}  "
                  f"low {min(x['low'] for x in w):.2f}")
            es = es or (s, b, w)

    print("\n== What the bot uses today: SPY extended hours (1-min) ==")
    spy, why = bars(mkt, "SPY", 1, 3)
    sw = window(spy or [], datetime.combine(prev, dtime(16, 0), ET), on_end)
    if sw:
        print(f"  {len(sw)} bars; hours covered (ET): {sorted({x['t'].hour for x in sw})}")
    else:
        print(f"  none ({why})")

    daily = mkt.candles("$SPX", minutes=None, days=0)
    spx_close = next((b["close"] for b in reversed(daily) if b["t"].date() == prev), None)
    spy_d = mkt.candles("SPY", minutes=None, days=0)
    spy_close = next((b["close"] for b in reversed(spy_d) if b["t"].date() == prev), None)

    print(f"\n== In SPX points (SPX close {prev}: {spx_close}) ==")
    if sw and spx_close and spy_close:
        r = spx_close / spy_close
        print(f"  from SPY ext : high {max(x['high'] for x in sw) * r:.2f}  "
              f"low {min(x['low'] for x in sw) * r:.2f}")
    if es and spx_close:
        s, b, w = es
        at_close = [x for x in b if x["t"] <= cash_close]
        if at_close:
            basis = at_close[-1]["close"] - spx_close      # futures premium over SPX
            print(f"  from {s:<7}: high {max(x['high'] for x in w) - basis:.2f}  "
                  f"low {min(x['low'] for x in w) - basis:.2f}  "
                  f"(ES - SPX basis {basis:+.2f} at the 4 PM close)")
    print("\nDone. Paste all of this back.")


if __name__ == "__main__":
    main()
