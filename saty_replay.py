#!/usr/bin/env python3
"""
saty_replay.py
==============
Replay one SPX session through the SAME engine the live SATY bot runs, on
3- or 10-minute bars, from Yahoo 1-minute data. Runs on Pi 2 (no Schwab
login needed). User, 2026-12-10: "do the replay for today and from tomorrow
our bot will do real time".

    .venv/bin/python saty_replay.py                 # today, 3-min bars
    .venv/bin/python saty_replay.py --bar 10
    .venv/bin/python saty_replay.py --atr 119.5     # use the live bot's ATR
    .venv/bin/python saty_replay.py --source schwab --email   # Pi 1: the bot's own feed

SOURCES. `yahoo` (default) runs anywhere. `schwab` runs on Pi 1 only (it
needs the Schwab login) and uses exactly the data the live bot uses: $SPX /
SPY / $VIX 1-minute bars and the $SPX daily bars for the ATR map. Schwab
keeps 1-minute history for about 10 days back. The `saty_replay` ops verb
runs this on Pi 1 and emails the result (user, 2026-12-10: "run from Pi1
which is actual source of bot").

WHAT IS REAL AND WHAT IS ESTIMATED
  * SPX, SPY and VIX 1-minute bars: real (Yahoo). 3-min bars are rolled up
    from them exactly as the live 3-min bot does (saty_bot.rollup).
  * Levels: Yahoo daily bars. Schwab's daily ATR has run a few points lower
    (12-09: 119.5 vs ~124), so --atr / --prev-close let you pin the live map.
  * OPTION PRICES ARE ESTIMATES. No API we have keeps historical option
    quotes. The 0DTE ATM SPXW is priced with Black-Scholes, IV = that
    minute's VIX, time = minutes to 4:00 PM. Expect 10-20% error on the
    premium; the entry/exit TIMES and SPX levels are exact.
  * Ticks: the live bot checks SPX every 30 s; here each 1-minute bar is
    walked open -> low/high -> close, so touches and stops inside the minute
    are seen (fills at those prices are a little optimistic).

Writes nothing to the live bots' folders: output goes to
~/.local/state/myTrading/saty-replay/<date>-<bar>m/ (state.json, bars.csv,
report.txt). Sends no email and places no order.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import date, datetime, timedelta, time as dtime
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import saty_bot as sb                                      # noqa: E402
import saty_levels as sl                                   # noqa: E402
from saty_engine import Engine                             # noqa: E402

ET = sb.ET
YEAR_MIN = 365 * 24 * 60


# ── option estimate ─────────────────────────────────────────────────────
def _ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_price(side: str, spot: float, strike: float, minutes_left: float,
             iv: float) -> float:
    """Black-Scholes, r = 0 (a few hours of carry is noise)."""
    t = max(minutes_left, 1.0) / YEAR_MIN
    v = iv * math.sqrt(t)
    d1 = (math.log(spot / strike) + 0.5 * v * v) / v
    d2 = d1 - v
    if side == "CALL":
        return spot * _ncdf(d1) - strike * _ncdf(d2)
    return strike * _ncdf(-d2) - spot * _ncdf(-d1)


class EstQuote:
    """quote(side, strike) for the engine, priced off the current minute."""

    def __init__(self, day: date):
        self.day, self.now, self.spx, self.vix = day, None, None, None

    def __call__(self, side: str, strike: int) -> dict | None:
        if self.spx is None or self.vix is None:
            return None
        left = (datetime.combine(self.day, dtime(16, 0), ET) - self.now).total_seconds() / 60
        mid = max(0.05, bs_price(side, self.spx, strike, left, self.vix / 100))
        half = max(0.05, mid * 0.02)
        return {"symbol": f"SPXW {self.day:%y%m%d}{side[0]}{strike} (EST)",
                "bid": round(mid - half, 2), "ask": round(mid + half, 2),
                "mid": round(mid, 2)}


# ── data ────────────────────────────────────────────────────────────────
def yahoo(symbol: str, interval: str, period: str) -> list[dict]:
    import yfinance as yf
    d = yf.download(symbol, period=period, interval=interval, progress=False,
                    auto_adjust=False)
    if d is None or d.empty:
        return []
    if hasattr(d.columns, "levels"):
        d.columns = d.columns.get_level_values(0)
    idx = d.index.tz_convert(ET) if d.index.tz is not None else d.index.tz_localize(ET)
    out = []
    for t, r in zip(idx, d.itertuples()):
        out.append({"t": t.to_pydatetime(), "open": float(r.Open), "high": float(r.High),
                    "low": float(r.Low), "close": float(r.Close),
                    "volume": float(getattr(r, "Volume", 0) or 0)})
    return out


def session(bars: list[dict]) -> list[dict]:
    return [b for b in bars if dtime(9, 30) <= b["t"].time() < dtime(16, 0)]


# ── replay ──────────────────────────────────────────────────────────────
def load_yahoo(day: date) -> dict:
    return {"spx1": session(yahoo("^GSPC", "1m", "7d")),
            "spy1": session(yahoo("SPY", "1m", "7d")),
            "vix1": yahoo("^VIX", "1m", "7d"),
            "daily": [b for b in yahoo("^GSPC", "1d", "2y") if b["t"].date() < day],
            "vdaily": [b for b in yahoo("^VIX", "1d", "1mo") if b["t"].date() < day]}


def load_schwab(day: date) -> dict:
    """The live bot's own feed (Pi 1). Same calls as saty_bot.Market."""
    mkt = sb.Market()
    return {"spx1": session(mkt.candles("$SPX", minutes=1, days=10)),
            "spy1": session(mkt.candles("SPY", minutes=1, days=10)),
            "vix1": mkt.candles("$VIX", minutes=1, days=10),
            "daily": [b for b in mkt.candles("$SPX", minutes=None, days=0)
                      if b["t"].date() < day],
            "vdaily": [b for b in mkt.candles("$VIX", minutes=None, days=0)
                       if b["t"].date() < day]}


def replay(day: date, bar_min: int, atr: float | None, prev_close: float | None,
           vix_open: float | None, out_dir: Path, source: str = "yahoo") -> Engine:
    data = (load_schwab if source == "schwab" else load_yahoo)(day)
    spx1, spy1, vix1 = data["spx1"], data["spy1"], data["vix1"]
    daily, vdaily = data["daily"], data["vdaily"]
    today1 = [b for b in spx1 if b["t"].date() == day]
    if not today1:
        raise SystemExit(f"no SPX 1-minute bars for {day} from {source}")
    if not daily or not vdaily:
        raise SystemExit(f"no daily SPX / VIX bars from {source}")

    lv = sl.atr_levels(daily)
    if atr or prev_close:          # pin the live bot's map
        a = atr or lv["atr"]
        pc = prev_close or lv["prev_close"]
        lv = {"prev_close": pc, "atr": a, "mode": "day",
              "levels": {k: (pc + f * a, pc - f * a) for k, f in sl.FIBS.items()}}
    vix0 = vix_open or vdaily[-1]["close"]

    sb.configure(bar_min)
    sb.STATE_DIR = out_dir                 # bars csv goes here, not the live folder
    eng = Engine()
    eng.s["bar_min"] = bar_min
    eng.s["exits"] = "thirds"              # same exits as the 10m / 3m bots (2026-12-28)
    try:
        import saty_news
        news, note = saty_news.news_today(day, log=lambda *_: None)
    except Exception:                                    # noqa: BLE001
        news, note = [], "news calendar not checked in the replay"
    eng.premarket(datetime.combine(day, dtime(9, 0), ET), lv, vix0,
                  sl.expected_move(lv["prev_close"], vix0), False, news, note)
    eng.s["history"] = {"trades": 0, "wins": 0, "pnl": 0.0}

    bars = sb.rollup(spx1, bar_min, now=today1[-1]["t"] + timedelta(minutes=bar_min + 5))
    spy = {b["t"]: b for b in sb.rollup(spy1, bar_min,
                                        now=today1[-1]["t"] + timedelta(minutes=bar_min + 5))}
    by_close = {b["t"] + timedelta(minutes=bar_min): b for b in bars if b["t"].date() == day}
    vix_by_min = {b["t"]: b["close"] for b in vix1}
    q = EstQuote(day)
    vix_last = vix0

    for m in today1:
        now = m["t"] + timedelta(minutes=1, seconds=20)
        vix_last = vix_by_min.get(m["t"], vix_last)
        q.now, q.spx, q.vix = now, m["close"], vix_last
        b = by_close.get(m["t"] + timedelta(minutes=1))
        if b is not None:
            closes = [x["close"] for x in bars if x["t"] <= b["t"]]
            rib = sl.ribbon(closes)
            sp = None
            sbar = spy.get(b["t"])
            if sbar:
                sp = sl.volume_split(sbar)
                prior = [x["volume"] for t, x in sorted(spy.items()) if t < b["t"]][-10:]
                sp["avg"] = sum(prior) / len(prior) if prior else 0
            bar = {**b, "t_close": b["t"] + timedelta(minutes=bar_min)}
            try:                         # logged only at the trigger, as live
                bar["ttm"] = sb.ttm_squeeze.read([x for x in bars if x["t"] <= b["t"]])
            except Exception:                            # noqa: BLE001
                bar["ttm"] = None
            before, n = eng.s["phase"], len(eng.s["steps"])
            eng.on_bar(now, bar, rib, sp, q)
            try:
                note = eng.bar_note(bar, rib, before, eng.s["steps"][n:])
            except Exception as e:                       # noqa: BLE001
                note = f"(note failed: {type(e).__name__})"
            sb.append_bar_row(day, sb.bar_row(eng, bar, rib, sp, before, note))
        # The live bot checks SPX every 30 s; a minute is replayed as its
        # open, its two extremes (in the order the candle most likely made
        # them) and its close, so a touch of the 8 EMA inside the minute is seen.
        path = ([m["open"], m["low"], m["high"], m["close"]] if m["close"] >= m["open"]
                else [m["open"], m["high"], m["low"], m["close"]])
        for px in path:
            q.spx = px
            eng.on_tick(now, px, q if eng.s["phase"] in ("IN_TRADE", "ARMED")
                        or now.time() >= eng.flat_at() else None)
            if eng.s["closed"]:
                break
        if eng.s["closed"]:
            break
    return eng


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--bar", type=int, default=3, choices=sb.BARS)
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (default today ET)")
    ap.add_argument("--atr", type=float, help="pin the ATR the live bot used")
    ap.add_argument("--prev-close", type=float, help="pin the live bot's prev close")
    ap.add_argument("--vix", type=float, help="premarket VIX (default: last daily close)")
    ap.add_argument("--source", choices=("yahoo", "schwab"), default="yahoo")
    ap.add_argument("--email", action="store_true",
                    help="email the replay to the SATY list; print a short summary only")
    a = ap.parse_args()
    day = date.fromisoformat(a.date) if a.date else sb.now_et().date()
    out = sb.STATE_BASE / "saty-replay" / f"{day.isoformat()}-{a.bar}m"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    eng = replay(day, a.bar, a.atr, a.prev_close, a.vix, out, a.source)
    subject, body = sb.render(eng.s)
    subject = subject.replace("] -", f"] REPLAY ({a.source}) -", 1)
    warn = ("REPLAY, not a live session. SPX bars are real ("
            f"{a.source}); OPTION PRICES ARE BLACK-SCHOLES ESTIMATES (IV = VIX).")
    text = (f"SUBJECT: {subject}\n{warn}\n\n{body}\n\nTRADES\n"
            + json.dumps(eng.s["trades"], indent=1, default=str))
    (out / "report.txt").write_text(text)
    (out / "state.json").write_text(json.dumps(eng.s, indent=1, default=str))
    summary = summarize(eng)
    if not a.email:
        print(text)
        print(f"\nfiles: {out}")
        return 0
    import saty_mail
    html = (f'<p style="font-family:Arial;font-size:13px;color:#d93025"><b>{warn}</b></p>'
            + sb.render_html(eng.s))
    bars = sb.bars_path(day)
    ok = saty_mail.send(subject, warn + "\n\n" + body, html=html,
                        attachments=[bars] if bars.exists() else [], log=print)
    print(summary)
    print(("emailed: " if ok else "EMAIL FAILED: ") + subject)
    return 0 if ok else 1


def summarize(eng: Engine) -> str:
    s = eng.s
    lines = [f"{s['date']} {s.get('bar_min')}-min replay: prev close "
             f"{s['prev_close']:,.2f}, ATR {s['atr']:,.2f}, day "
             f"{s['day_low'] or 0:,.2f}-{s['day_high'] or 0:,.2f}"]
    trig = sum(1 for st in s["steps"] if st["n"] == 5)
    lines.append(f"{trig} trigger close(s), {len(s['trades'])} paper trade(s)")
    for t in s["trades"]:
        lines.append(f"  {t.get('side')} {t.get('strike')} in {t.get('entry')} "
                     f"at {str(t.get('entry_at'))[11:16]}, out {t.get('exit')} "
                     f"at {str(t.get('exit_at'))[11:16]}, P&L {t.get('pnl')}")
    skips = [st["text"] for st in s["steps"] if st["n"] == 12][-3:]
    lines += [f"  last skip: {' '.join(x.split())[:140]}" for x in skips]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
