#!/usr/bin/env python3
"""
wave_rider.py — PAPER bot for "Wave Rider" (someone else's add-on to Saty's
Pivot Ribbon Pro), run next to our SATY bots for comparison
===========================================================================

Chakravarti, 2026-12-22: *"can you create our saty bot with another run using
wave rider"*. Paper only: there is no order code in this file.

NOT SATY'S METHOD. Wave Rider trades breakouts in the OPTION's own price and
does not require the SPX ±23.6% trigger. It runs here only to collect a
record against our bots. Source: the Pine script the user pasted
(v3.1 entry rules, v2.8 tested defaults), ported rule for rule:

  CONTRACTS  the morning ATM SPXW 0DTE call AND put (strike nearest SPX at
             the first tick after 9:30 ET), each its own "chart", 1 contract
  BARS       3-min, built from the option's mid quote every tick (Schwab has
             no price history for options). Close = last mid in the bar.
  EMAs       8 / 21 / 34 of the option's closes, seeded with the first
             9:30 bar's close, today only. "Today's open" = that close.
  BUY        on a bar close, ALL of:
             - close > the highest close of the previous 15-45 min of today's
               bars (the look-back grows from 15 to 45 min)
             - 8 > 21 > 34 EMA
             - close > today's open
             - SPX Phase Oscillator (3-min SPX bars) on the option's side:
               calls > 0, puts < 0
             - option price 0.50 - 50.00
             - bar starts 9:30 - 13:55 ET, fewer than 2 losses today on
               this contract, not already in a trade, no exit this bar
  SELL       on a bar close, the FIRST of:
             - 10 min (4 bars of 3) of closes below the 34 EMA   "EMA"
             - close <= entry -50%                                "STOP"
             - after the option has doubled: close <= 40% below its best
               close (only moves up)                              "LOCK"
             - a bar starting 15:55 ET or later                   "TIME"
  It re-enters on every new wave until 13:55 or 2 losses.

Left out: the 🔥 "explosion odds" marker (a label; it changes no trade) and
the optional Opening Drive entry (off by default in the script).
Restarting mid-day loses the bars it did not see: EMAs and the breakout
then start from the restart. Said in the email when it happens.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, time as dtime
from pathlib import Path

PARAMS = {
    "lb_min": 45, "min_lb_min": 15, "start": 930, "last": 1355,
    "min_p": 0.5, "max_p": 50.0, "max_loss": 2,
    "conf_min": 10, "hard_stop": 50.0, "lock_on": 100.0, "lock_pct": 40.0,
    "eod": 1555, "len_f": 8, "len_p": 21, "len_s": 34,
}
BAR_MIN = 3


def _bars(minutes: float, bar_min: int) -> int:
    return max(2, int(round(minutes / bar_min)))


@dataclass
class Series:
    """One contract's Wave Rider state. JSON-safe (asdict / Series(**d))."""
    side: str                       # CALL / PUT
    symbol: str
    bar_min: int = BAR_MIN
    eF: float | None = None
    eP: float | None = None
    eS: float | None = None
    day_ref: float | None = None
    sc: list = field(default_factory=list)      # today's closes, oldest first
    losses: int = 0
    in_pos: bool = False
    entry: float | None = None
    entry_at: str | None = None
    peak: float | None = None
    below: int = 0
    trades: list = field(default_factory=list)

    def on_bar(self, hhmm: int, close: float, spx_po: float | None,
               at: str = "", p: dict = PARAMS) -> list[dict]:
        """Feed one CLOSED bar (hhmm = its start time, ET). Returns events."""
        ev = []
        lb = _bars(p["lb_min"], self.bar_min)
        mn = _bars(p["min_lb_min"], self.bar_min)
        ex = max(1, int(round(p["conf_min"] / self.bar_min)))
        first = self.day_ref is None
        if first:
            self.eF = self.eP = self.eS = self.day_ref = close
            self.losses, self.sc = 0, []
        else:
            self.eF += 2.0 / (p["len_f"] + 1) * (close - self.eF)
            self.eP += 2.0 / (p["len_p"] + 1) * (close - self.eP)
            self.eS += 2.0 / (p["len_s"] + 1) * (close - self.eS)

        hh = None
        if len(self.sc) >= mn:
            hh = max(self.sc[-min(len(self.sc), lb):])

        exit_now = False
        if self.in_pos:
            self.peak = max(self.peak, close)
            self.below = self.below + 1 if close < self.eS else 0
            lock = (self.peak * (1 - p["lock_pct"] / 100)
                    if self.peak >= self.entry * (1 + p["lock_on"] / 100) else None)
            stop = max(self.entry * (1 - p["hard_stop"] / 100), lock or 0)
            eod = p["eod"] > 0 and hhmm >= p["eod"]
            if self.below >= ex or close <= stop or eod:
                why = ("EMA" if self.below >= ex else
                       ("STOP" if lock is None else "LOCK") if close <= stop else "TIME")
                ret = close / self.entry - 1
                if ret < 0:
                    self.losses += 1
                t = {"side": self.side, "symbol": self.symbol, "entry": self.entry,
                     "entry_at": self.entry_at, "exit": close, "exit_at": at,
                     "ret": round(ret, 4), "pnl": round((close - self.entry) * 100, 2),
                     "why": why}
                self.trades.append(t)
                ev.append({"type": "SELL", **t})
                self.in_pos, exit_now = False, True

        stacked = self.eF > self.eP > self.eS
        time_ok = p["start"] <= hhmm <= p["last"]
        loss_ok = p["max_loss"] == 0 or self.losses < p["max_loss"]
        allowed = not self.in_pos and not exit_now and time_ok and loss_ok
        price_ok = p["min_p"] <= close <= p["max_p"]
        brk = hh is not None and close > hh
        po_dir = (spx_po if self.side == "CALL" else -spx_po) if spx_po is not None else 0
        if (allowed and price_ok and brk and stacked and close > self.day_ref
                and po_dir > 0):
            self.in_pos, self.entry, self.entry_at = True, close, at
            self.peak, self.below = close, 0
            ev.append({"type": "BUY", "side": self.side, "symbol": self.symbol,
                       "price": close, "at": at, "breakout": hh,
                       "spx_po": spx_po})
        self.sc.append(close)
        return ev


# ── the runner (live quotes, paper fills) ───────────────────────────────
def _hhmm(t: datetime) -> int:
    return t.hour * 100 + t.minute


def run(sb, preview: bool = False) -> int:
    """sb = the configured saty_bot module (Market, log, now_et, STATE_DIR)."""
    import phase_oscillator
    import saty_mail

    log, ET = sb.log, sb.ET
    day = sb.now_et().date()
    if day.weekday() >= 5:
        log("weekend - nothing to do")
        return 0
    d = sb.STATE_DIR
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"done-{day}").exists():
        log("already done for today")
        return 0
    mkt = sb.Market()
    sp = d / f"wr-{day}.json"
    try:
        st = json.loads(sp.read_text())
        st["series"] = [Series(**x) for x in st["series"]]
        st["restarted"] = True
    except (OSError, ValueError, TypeError, KeyError):
        st = {"series": [], "strike": None, "bar": None, "last": {},
              "thread": None, "restarted": False, "events": []}

    def save():
        out = {**st, "series": [asdict(x) for x in st["series"]]}
        tmp = sp.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1, default=str))
        tmp.replace(sp)

    def mail(subject_tail, lines):
        body = "\n".join(lines)
        log(body)
        if preview:
            return
        first = st["thread"] is None
        if first:
            st["thread"] = saty_mail.new_thread_id()
        if not saty_mail.send(f"WAVE RIDER paper (3-min) {day} - {subject_tail}",
                              body + "\n\nPaper only. Not Saty's method: Wave Rider "
                              "is someone else's add-on, run for comparison.",
                              thread_id=st["thread"], first=first, log=log) and first:
            st["thread"] = None

    if st.get("restarted") and st["series"]:
        mail("restarted", ["Restarted mid-session: bars missed while it was down "
                           "are not in the EMAs or the breakout."])
        st["restarted"] = False

    OPEN, CLOSE = dtime(9, 30), dtime(16, 0)
    while True:
        now = sb.now_et()
        if now.time() < OPEN:
            time.sleep(min(sb.TICK_S, max(1, (datetime.combine(day, OPEN, ET) - now)
                                           .total_seconds())))
            continue
        if now.time() >= CLOSE:
            break
        if not st["series"]:
            spx = mkt.last("$SPX")
            if spx:
                k = int(round(spx / 5) * 5)
                syms = {}
                for side in ("CALL", "PUT"):
                    q = mkt.option(side, k, day)
                    if q:
                        syms[side] = q["symbol"]
                if len(syms) == 2:
                    st["strike"] = k
                    st["series"] = [Series(side, syms[side]) for side in ("CALL", "PUT")]
                    mail("contracts", [f"Morning ATM contracts (SPX {spx:,.2f}): "
                                       f"{syms['CALL']} and {syms['PUT']}, 1 each."])
                    save()
            if not st["series"]:
                if now.time() >= sb.NO_SESSION_BY:
                    log("WR: no SPX quote / option chain by 10:30 ET - holiday?")
                    (d / f"done-{day}").write_text(sb.now_et().isoformat())
                    return 0
                time.sleep(sb.TICK_S)
                continue

        # This tick's mids into the running bar.
        start = now.replace(second=0, microsecond=0,
                            minute=(now.minute // BAR_MIN) * BAR_MIN)
        if st["bar"] and st["bar"] != start.isoformat():
            _close_bar(sb, mkt, st, day, phase_oscillator, mail)
            save()
        st["bar"] = start.isoformat()
        for s in st["series"]:
            q = mkt.option(s.side, st["strike"], day)
            if q and q.get("mid"):
                st["last"][s.side] = q["mid"]
        save()
        time.sleep(sb.TICK_S)

    if st["bar"]:
        _close_bar(sb, mkt, st, day, phase_oscillator, mail)
    trades = [t for s in st["series"] for t in s.trades]
    total = sum(t["pnl"] for t in trades)
    lines = [f"{len(trades)} paper trade(s), P&L {total:+,.0f} (1 contract each)."]
    for t in trades:
        lines.append(f"  {t['side']} {t['entry_at'][11:16]} ${t['entry']:.2f} -> "
                     f"{t['exit_at'][11:16]} ${t['exit']:.2f}  {t['ret']:+.0%}  "
                     f"{t['pnl']:+,.0f}  ({t['why']})")
    open_ = [s for s in st["series"] if s.in_pos]
    for s in open_:
        lines.append(f"  still open at the close: {s.side} from ${s.entry:.2f}")
    mail("DONE", lines)
    _append_csv(d / "wr_trades.csv", day, trades)
    save()
    (d / f"done-{day}").write_text(sb.now_et().isoformat())
    return 0


def _close_bar(sb, mkt, st, day, phase_oscillator, mail):
    """The bar in st['bar'] has ended: feed each contract its close."""
    start = datetime.fromisoformat(st["bar"])
    at = (start + timedelta(minutes=BAR_MIN)).strftime("%Y-%m-%d %H:%M ET")
    po = None
    try:
        bars = [b for b in mkt.candles("$SPX", minutes=BAR_MIN, days=10)
                if b["t"] <= start]
        r = phase_oscillator.read(bars)
        po = r["osc"] if r else None
    except Exception as e:                               # noqa: BLE001
        sb.log(f"WR: SPX phase oscillator failed: {type(e).__name__}: {e}")
    for s in st["series"]:
        c = st["last"].get(s.side)
        if c is None:
            continue
        for e in s.on_bar(_hhmm(start), c, po, at=at):
            st["events"].append(e)
            if e["type"] == "BUY":
                mail(f"BUY {e['side']}", [
                    f"BUY {e['side']} {e['symbol']} at ${e['price']:.2f} ({at}): "
                    f"broke the {e['breakout']:.2f} breakout, 8>21>34, above today's "
                    f"open ${s.day_ref:.2f}, SPX Phase Oscillator {po:+.1f}."])
            else:
                mail(f"SELL {e['side']} {e['ret']:+.0%}", [
                    f"SELL {e['side']} {e['symbol']} at ${e['exit']:.2f} ({at}), "
                    f"bought ${e['entry']:.2f}: {e['ret']:+.0%}, {e['pnl']:+,.0f} "
                    f"({e['why']})."])
    st["bar"] = None


def _append_csv(path: Path, day, trades):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "side", "symbol", "entry_at", "entry", "exit_at",
                        "exit", "ret", "pnl", "why"])
        for t in trades:
            w.writerow([day, t["side"], t["symbol"], t["entry_at"], t["entry"],
                        t["exit_at"], t["exit"], t["ret"], t["pnl"], t["why"]])
