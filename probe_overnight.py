#!/usr/bin/env python3
"""
probe_overnight.py
==================
Does Schwab's API give us the 24/5 OVERNIGHT session (8 PM - 4 AM ET)?

    .venv/bin/python probe_overnight.py            # META and SPY
    .venv/bin/python probe_overnight.py NVDA
    .venv/bin/python probe_overnight.py GOOGL --freq 5     # 1, 5, 10, 15 or 30-min bars

Read-only: price history and a quote, no account data, places nothing.
Ops verb: `schwab_overnight_check [SYMBOL]`.

WHY (2026-12-22)
    SATY-Trades uses Yahoo's regular-hours 1-hour bars. TradingView's 24H
    chart keeps drawing bars overnight, so the ribbon differs. Yahoo with
    prepost=True stops at 20:00 ET (tested); nothing from 20:00 to 04:00.
    This checks whether Schwab's price_history (needExtendedHoursData) and
    quotes cover the overnight hours.

Output is short on purpose: the ops sheet keeps 1500 characters.
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ET = ZoneInfo("America/New_York")


def session(t: datetime) -> str:
    m = t.hour * 60 + t.minute
    if 4 * 60 <= m < 9 * 60 + 30:
        return "pre"
    if 9 * 60 + 30 <= m < 16 * 60:
        return "reg"
    if 16 * 60 <= m < 20 * 60:
        return "post"
    return "NIGHT"


def bars(raw, sym: str, ext: bool, freq: int = 30) -> str:
    try:
        r = raw.price_history(sym, periodType="day", period=3 if freq >= 30 else 1,
                              frequencyType="minute", frequency=freq,
                              endDate=int(time.time() * 1000),
                              needExtendedHoursData=ext)
        body = r.json() if hasattr(r, "json") else r
        cs = (body or {}).get("candles") or []
    except Exception as e:                               # noqa: BLE001
        return f"error {type(e).__name__}: {str(e)[:80]}"
    if not cs:
        return "no bars"
    ts = [datetime.fromtimestamp(c["datetime"] / 1000, ET) for c in cs]
    n = Counter(session(t) for t in ts)
    night = [t for t in ts if session(t) == "NIGHT"]
    last_night = ""
    if night:                                  # e.g. "Mon 00:00-03:30 (8), Tue 00:00-03:30 (8)"
        runs, cur = [], [night[0]]
        for t in night[1:]:
            if (t - cur[-1]).total_seconds() <= max(1800, freq * 60):
                cur.append(t)
            else:
                runs.append(cur); cur = [t]
        runs.append(cur)
        last_night = " | NIGHT bars: " + ", ".join(
            f"{r[0]:%a %H:%M}-{r[-1]:%H:%M} ({len(r)})" for r in runs)
    first = f"first {ts[0]:%a %H:%M}, " if ext else ""
    return (f"{len(cs)} bars: pre {n['pre']} reg {n['reg']} post {n['post']} "
            f"NIGHT {n['NIGHT']} | {first}last {ts[-1]:%a %H:%M} c {cs[-1]['close']}"
            f"{last_night}")


def quote(raw, sym: str) -> str:
    try:
        fn = getattr(raw, "quote", None)
        r = fn(sym) if callable(fn) else raw.quotes([sym])
        body = r.json() if hasattr(r, "json") else r
        q = (body or {}).get(sym) or next(iter((body or {}).values()), {})
    except Exception as e:                               # noqa: BLE001
        return f"quote error {type(e).__name__}"
    out = []
    for part in ("quote", "extended", "regular"):
        d = q.get(part) or {}
        if not d:
            continue
        px = d.get("lastPrice", d.get("regularMarketLastPrice"))
        tt = d.get("tradeTime", d.get("regularMarketTradeTime"))
        when = (datetime.fromtimestamp(tt / 1000, ET).strftime("%a %H:%M")
                if isinstance(tt, (int, float)) and tt else "?")
        out.append(f"{part} {px} @ {when}")
    return " | ".join(out) or f"sections: {', '.join(q)[:80]}"


def _load_env(path: Path = HERE / ".env") -> None:
    """KEY=VALUE lines into os.environ, without overriding what is set."""
    import os
    try:
        from dotenv import load_dotenv
        load_dotenv(path, override=False)
        return
    except ImportError:
        pass
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    except OSError:
        pass


def main() -> int:
    args = sys.argv[1:]
    freq = 30
    if "--freq" in args[:-1]:
        i = args.index("--freq")
        freq = int(args[i + 1]) if args[i + 1] in ("1", "5", "10", "15", "30") else 30
        args = args[:i] + args[i + 2:]
    syms = [a.upper() for a in args[:1]] or ["META", "SPY"]
    _load_env()            # Schwab keys live in .env; a plain ssh shell has none
    import jobStocksSignals as job
    from stocks_orders import _raw_client
    raw = _raw_client(job.get_schwab_client())
    print(f"now {datetime.now(ET):%a %Y-%m-%d %H:%M} ET; NIGHT = 20:00-04:00 ET")
    for s in syms:
        print(f"\n{s} {freq}-min, regular only : {bars(raw, s, False, freq)}")
        print(f"{s} {freq}-min, extended hrs : {bars(raw, s, True, freq)}")
        print(f"{s} quote: {quote(raw, s)}")
    print("\nNIGHT > 0 = Schwab gives overnight bars; NIGHT 0 = it stops at 20:00 ET.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
