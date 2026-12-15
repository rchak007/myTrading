#!/usr/bin/env python3
"""
saty_atr_check.py
=================
Why does the SPX bot's Day ATR differ from TradingView / thinkorswim?
(2026-12-14: bot 122.51, TradingView 128.95.)

Read-only. Fetches $SPX daily bars from Schwab exactly the way the bot does
(saty_bot.Market.candles), computes the ATR the bot would use, and lines the
last bars up against Yahoo (^GSPC) so a bad or missing Schwab bar stands out.

    .venv/bin/python saty_atr_check.py            # levels for today
    .venv/bin/python saty_atr_check.py 2026-12-14 # levels for that session
"""
import sys
from datetime import date, datetime

import saty_levels as sl


def main():
    day = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    try:                                  # cron sources .env for the bot; do it here
        from pathlib import Path
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass
    import saty_bot
    mkt = saty_bot.Market()
    raw = []
    for attempt in range(4):              # Schwab price history times out now and then
        raw = mkt.candles("$SPX", minutes=None, days=0)
        if raw:
            break
        print(f"(no bars from Schwab, try {attempt + 1}/4 - retrying in 5 s)")
        import time
        time.sleep(5)
    if not raw:
        sys.exit("Schwab sent no daily bars after 4 tries - run it again in a minute.")
    daily = [b for b in raw if b["t"].date() < day]
    lv = sl.atr_levels(daily)
    print(f"Schwab: {len(raw)} daily bars, {len(daily)} before {day}; "
          f"first {daily[0]['t']}  last {daily[-1]['t']}")
    print(f"Schwab ATR(14) {lv['atr']:.2f}   prev close {lv['prev_close']:.2f}")

    yb = {}
    try:
        import yfinance as yf
        d = yf.Ticker("^GSPC").history(period="2y", interval="1d")
        ybars = [{"t": t.to_pydatetime(), "high": r.High, "low": r.Low,
                  "close": r.Close} for t, r in d.iterrows() if t.date() < day]
        ylv = sl.atr_levels(ybars)
        print(f"Yahoo  ATR(14) {ylv['atr']:.2f}   prev close {ylv['prev_close']:.2f}")
        yb = {b["t"].date(): b for b in ybars}
    except Exception as e:                               # noqa: BLE001
        print(f"(no Yahoo comparison: {type(e).__name__}: {e})")

    trs = sl.true_ranges(daily)
    print("\nlast 25 Schwab bars (timestamp as Schwab sends it, in ET):")
    print(f"{'Schwab time':<26}{'high':>10}{'low':>10}{'close':>10}{'TR':>9}"
          f"   vs Yahoo (high/low/close diff)")
    for b, tr in list(zip(daily, trs))[-25:]:
        y = yb.get(b["t"].date())
        cmp = ("  NO YAHOO BAR THAT DATE" if yb and not y else
               f"  {b['high'] - y['high']:+7.2f} {b['low'] - y['low']:+7.2f} "
               f"{b['close'] - y['close']:+7.2f}" if y else "")
        print(f"{str(b['t']):<26}{b['high']:>10.2f}{b['low']:>10.2f}"
              f"{b['close']:>10.2f}{tr:>9.2f}{cmp}")
    if yb:
        have = {b["t"].date() for b in daily}
        missing = [d for d in sorted(yb)[-60:] if d not in have]
        print(f"\nYahoo dates (last 60) missing from Schwab: {missing or 'none'}")


if __name__ == "__main__":
    main()
