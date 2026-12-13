#!/usr/bin/env python3
"""
saty_engine.py
==============
The SPX 0DTE playbook as a state machine: the 22 numbered steps the user
wrote down (2026-12-06), turned into code that can say at any moment which
step it is on and why.

PAPER ONLY. Nothing here talks to a broker. Prices arrive as arguments, an
option quote arrives through a function the caller injects, and "buying" is a
row in a list. That is what makes the whole thing testable on Pi 2 with no
credentials, and what guarantees the bot cannot send an order: there is no
code path to one.

THE STEPS (numbers are the user's; each logged step carries its number)
  Before the open     1 map   2 VIX / size   3 news
  Waiting             4 watching from 9:45   5 trigger (10-min CLOSE past it)
  Confirmation        6 ribbon agrees   7 ribbon fanned, not twisting
                      8 under 70% of ATR used   9 risk rules   10 SPY volume
  Entry               11 pullback   12 cancel   13 strike   14 size
                      15 paper buy at the mid
  Managing            16 stop   17 trim at 61.8%   18 runner exit
                      19 time stop   20 flat by 3:55
  After the close     21 log   22 done for the day

ONE CONTRACT, SO STEP 17 CANNOT SELL HALF. With a single contract the "trim"
moves the option stop up to the entry price instead (the trade can no longer
lose) and the contract stays on as the runner. The playbook's own data
(p. 44) is that scaling out early cut profit from $36 to $19 a day, so the
1-lot keeps the upside rather than banking early. With CONTRACTS >= 2 half
are sold at 61.8% as written.

CONFIRMATION STEPS 6-10 ARE EVALUATED IN THE SAME INSTANT, on the trigger
bar, so they are logged together (one email, five lines) rather than as five
emails sent in the same second.
"""
from __future__ import annotations

from datetime import datetime, time as dtime, timedelta

# ── Tunables. Every one is a number the playbook left as judgement; the
#    defaults are stated so the log can be argued with. ───────────────────
CONTRACTS = 1
OPTION_STOP = 0.50          # -50% on the option (p. 42)
PULLBACK_TOL_ATR = 0.10     # bar low within 0.10 x daily ATR of the 8 EMA
FAN_MIN_ATR = 0.03          # 8-48 EMA gap (Pro ribbon) >= 3% of daily ATR = "fanned"
ATR_USED_MAX = 0.70         # skip new entries past 70% of ATR (p. 16)
FIRST_ENTRY = dtime(9, 45)  # no trades in the first 15 minutes
FIRST_TRIGGER_CLOSE = dtime(9, 40)
LAST_NEW_ENTRY = dtime(15, 0)   # after 3 PM only ~2 in 10 finish (p. 19)
FLAT_AT = dtime(15, 55)
SESSION_END = dtime(16, 0)
TIME_STOP_MIN = 60          # not working in 60 minutes -> out
MAX_TRADES = 2
MAX_LOSSES = 2
STRIKE_STEP = 5             # "nearest $5 strike"
# EMAIL ONLY WHEN A STEP HAPPENS. User, 2026-12-07: "why would you send 40
# email?? ... just send when you add next steps". So no timed status lines:
# a Holding line is written only when an open trade's lean FLIPS between
# profit and loss (a real change of state), never on a clock.
HOLD_EVERY_MIN = None       # None = no time-based holding updates
STATUS_EVERY_BAR = False    # True = a Watching/Armed line on every closed bar

# Playbook p. 19: share of Golden Gate (38.2%) crosses that reached 61.8% the
# same day, by the hour of the cross (SPX 2015-2026). Used only to TELL the
# user the odds while holding; it never changes what the bot does.
GG_FINISH_BY_HOUR = {9: 0.61, 10: 0.62, 11: 0.54, 12: 0.51, 13: 0.43,
                     14: 0.38, 15: 0.22}

SIDE_SIGN = {"CALL": +1, "PUT": -1}


def _t(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _m(x) -> str:
    """Signed dollars the way people write them: +$300, -$750."""
    return f"{'+' if x >= 0 else '-'}${abs(x):,.0f}"


def _f(x, nd=2) -> str:
    return f"{x:,.{nd}f}"


class Engine:
    """All state lives in self.s, a JSON-safe dict, so the runner can save it
    every tick and a restarted bot picks up mid-trade where it left off."""

    def __init__(self, state: dict | None = None):
        self.s = state or {
            "date": None, "phase": "PREMARKET", "side": None,
            "levels": {}, "atr": None, "prev_close": None,
            "vix": None, "exp_move": None, "half_size": False,
            "steps": [], "trades": [], "open": None,
            "day_high": None, "day_low": None,
            "watching": False, "last_skip": None, "missed": None,
            "flat_done": False, "closed": False,
        }

    # ── helpers ──────────────────────────────────────────────────────────
    @property
    def bar(self) -> str:
        """'10-min' or '3-min': the runner stores its bar length in the state
        (2026-12-10: a 10-min and a 3-min bot run side by side)."""
        return f"{self.s.get('bar_min', 10)}-min"

    def step(self, n: int, now: datetime, text: str, title: str | None = None):
        rec = {"n": n, "at": _t(now), "text": text}
        if title:
            rec["title"] = title
        self.s["steps"].append(rec)

    def lv(self, name: str, side: str) -> float:
        up, down = self.s["levels"][name]
        return up if side == "CALL" else down

    def past(self, price: float, level: float, side: str) -> bool:
        """Beyond `level` in the trade's favour."""
        return price > level if side == "CALL" else price < level

    def reached(self, price: float, level: float, side: str) -> bool:
        """At or beyond `level` in the trade's favour (targets count a touch)."""
        return price >= level if side == "CALL" else price <= level

    def losses(self) -> int:
        return sum(1 for t in self.s["trades"] if (t.get("pnl") or 0) < 0)

    def done_trading(self) -> bool:
        return (len(self.s["trades"]) >= MAX_TRADES
                or self.losses() >= MAX_LOSSES)

    def atr_used(self) -> float:
        hi, lo, atr = self.s["day_high"], self.s["day_low"], self.s["atr"]
        if hi is None or not atr:
            return 0.0
        return (hi - lo) / atr

    # ── steps 1-3: before the open ───────────────────────────────────────
    def premarket(self, now: datetime, lv: dict, vix: float, exp_move: float,
                  half_prev: bool, news: list[str], news_note: str = ""):
        s = self.s
        s["date"] = now.date().isoformat()
        s["levels"] = {k: list(v) for k, v in lv["levels"].items()}
        s["atr"], s["prev_close"] = lv["atr"], lv["prev_close"]
        s["vix"], s["exp_move"] = vix, exp_move
        L = s["levels"]
        self.step(1, now,
                  f"Map built. Prev close {_f(s['prev_close'])}, ATR(14) "
                  f"{_f(s['atr'])}.\n"
                  f"      +1 ATR {_f(L['full'][0])} | +61.8% {_f(L['mid'][0])} | "
                  f"Golden Gate {_f(L['gg'][0])} | CALL trigger {_f(L['trigger'][0])}\n"
                  f"      PUT trigger {_f(L['trigger'][1])} | Golden Gate "
                  f"{_f(L['gg'][1])} | -61.8% {_f(L['mid'][1])} | -1 ATR "
                  f"{_f(L['full'][1])}")
        # Hysteresis exactly as written in the notes (p. 14): half at 28,
        # back to normal only under 24, keep yesterday's setting between.
        half = True if vix >= 28 else (False if vix < 24 else bool(half_prev))
        s["half_size"] = half
        self.step(2, now,
                  f"VIX {_f(vix)} -> expected move +/-{_f(exp_move, 0)} pts "
                  f"({_f(s['prev_close'] - exp_move, 0)} to "
                  f"{_f(s['prev_close'] + exp_move, 0)}). Size: "
                  + ("HALF (VIX 28+, or still above 24 after it)." if half
                     else "normal."))
        if news:
            self.step(3, now, "NEWS TODAY: " + "; ".join(news)
                      + ". No entries near it; half size."
                      + (f" ({news_note})" if news_note else ""))
            s["half_size"] = True
        else:
            self.step(3, now, "No big news today (FOMC, CPI, PPI, jobs, PCE, GDP)."
                      + (f" {news_note}." if news_note else ""))
        s["phase"] = "WAIT"

    # ── every tick (about every 30 s) ────────────────────────────────────
    def on_tick(self, now: datetime, spx: float | None, quote=None):
        s = self.s
        if s["closed"]:
            return
        t = now.time()
        if spx is not None and t >= dtime(9, 30):
            s["day_high"] = spx if s["day_high"] is None else max(s["day_high"], spx)
            s["day_low"] = spx if s["day_low"] is None else min(s["day_low"], spx)

        if t >= FIRST_ENTRY and not s["watching"] and spx is not None:
            s["watching"] = True
            ct, pt = self.lv("trigger", "CALL"), self.lv("trigger", "PUT")
            self.step(4, now,
                      f"9:45 ET - watching. SPX {_f(spx)}. CALL trigger "
                      f"{_f(ct)} ({_f(ct - spx, 1)} pts away), PUT trigger "
                      f"{_f(pt)} ({_f(spx - pt, 1)} pts away). "
                      f"ATR used so far {self.atr_used():.0%}.")

        if s["phase"] == "IN_TRADE" and quote is not None and spx is not None:
            self._manage_tick(now, spx, quote)
        elif s["phase"] == "ARMED" and quote is not None and spx is not None:
            self._armed_tick(now, spx, quote)

        if t >= FLAT_AT and not s["flat_done"]:
            s["flat_done"] = True
            if s["phase"] == "IN_TRADE" and quote is not None:
                self._exit(now, quote, 20, "3:55 PM - flat, every single day.")
            else:
                self.step(20, now, "3:55 PM - flat. No open paper position.")
            if s["phase"] != "CLOSED":
                s["phase"] = "NO_MORE"

        if t >= SESSION_END and not s["closed"]:
            self.close_day(now)

    def note_range(self, bar: dict):
        """Catch-up bar: widen the day's high/low only, no signals."""
        s = self.s
        for k in ("high", "low"):
            v = float(bar[k])
            s["day_high"] = v if s["day_high"] is None else max(s["day_high"], v)
            s["day_low"] = v if s["day_low"] is None else min(s["day_low"], v)

    # ── every CLOSED 10-minute SPX bar ───────────────────────────────────
    def on_bar(self, now: datetime, bar: dict, rib: dict | None,
               spy: dict | None, quote=None):
        before = len(self.s["steps"])
        self._on_bar(now, bar, rib, spy, quote)
        if STATUS_EVERY_BAR and len(self.s["steps"]) == before and rib:
            self._status(now, bar, rib)

    def bar_note(self, bar: dict, rib: dict | None, phase_before: str,
                 new_steps: list[dict]) -> str:
        """One line for the bar-by-bar CSV: what the bot did on this bar, or
        WHY it did nothing (the emails only cover bars where a step fired).
        Log only - never changes a decision."""
        s = self.s
        if new_steps:
            return " | ".join(
                f"#{st['n']} " + " ".join(st["text"].split())[:160] for st in new_steps)
        if phase_before == "PREMARKET":
            return "before the map was built"
        if phase_before in ("NO_MORE", "CLOSED"):
            return "done for the day: no new entries"
        if rib is None:
            return f"not enough {self.bar} bars for the ribbon yet"
        c, lo, hi = float(bar["close"]), float(bar["low"]), float(bar["high"])
        close_t = bar["t_close"].time() if isinstance(bar["t_close"], datetime) \
            else bar["t_close"]
        if phase_before == "IN_TRADE":
            tr = s["trades"][s["open"]] if s.get("open") is not None else None
            if tr:
                return (f"holding {tr['side']} {tr['strike']} (in ${_f(tr['entry'])}, "
                        f"last mid ${_f(tr.get('last_mid') or tr['entry'])}): no stop, "
                        f"trim or exit on this bar")
            return "holding: no stop, trim or exit on this bar"
        if close_t < FIRST_TRIGGER_CLOSE:
            return (f"too early: the first trigger close that counts is the "
                    f"{FIRST_TRIGGER_CLOSE:%H:%M} bar")
        ct, pt = self.lv("trigger", "CALL"), self.lv("trigger", "PUT")
        if phase_before == "WAIT":
            side = "CALL" if c > ct else "PUT" if c < pt else None
            if side is None:
                return (f"inside the box (PUT trigger {_f(pt)} < close {_f(c)} < "
                        f"CALL trigger {_f(ct)}): wait")
            if s["missed"] == side:
                return (f"past the {side} trigger, but this side already ran to "
                        f"61.8% without a pullback: needs a close back in the box first")
            return (f"past the {side} trigger; same checks failed as the last "
                    f"trigger bar ({s.get('last_skip') or '?'}), so no new email")
        if phase_before == "ARMED":
            side = s["side"]
            ema8, tol = rib["ema8"], PULLBACK_TOL_ATR * s["atr"]
            if side == "CALL":
                gap, what = lo - ema8, f"low {_f(lo)}"
            else:
                gap, what = ema8 - hi, f"high {_f(hi)}"
            return (f"armed {side}, waiting for the pullback: bar {what} is "
                    f"{_f(gap, 1)} pts from the 8 EMA {_f(ema8)} (needs <= "
                    f"{_f(tol, 1)})")
        return f"phase {phase_before}: nothing to do"

    def _status(self, now, bar, rib):
        """The running line for a bar where no numbered step fired, so every
        10 minutes says where things stand. WAIT -> step 4, ARMED -> 11."""
        s = self.s
        if not s["watching"] or s["phase"] not in ("WAIT", "ARMED"):
            return
        c = float(bar["close"])
        ct, pt = self.lv("trigger", "CALL"), self.lv("trigger", "PUT")
        trend = "UP" if rib["bull"] else "DOWN" if rib["bear"] else "MIXED (chop)"
        if s["phase"] == "WAIT":
            self.step(4, now,
                      f"Watching. {self.bar} close {_f(c)}. CALL trigger {_f(ct)} "
                      f"({_f(ct - c, 1)} away), PUT trigger {_f(pt)} "
                      f"({_f(c - pt, 1)} away). Ribbon {trend}; 8/21/48 EMA "
                      f"{_f(rib['ema8'])}/{_f(rib['ema21'])}/{_f(rib['ema48'])}. "
                      f"ATR used {self.atr_used():.0%}.", title="Watching")
        else:
            side = s["side"]
            gap = (c - rib["ema8"]) * SIDE_SIGN[side]
            self.step(11, now,
                      f"Armed {side}, waiting for the pullback. {self.bar} close {_f(c)}, "
                      f"8 EMA {_f(rib['ema8'])} ({_f(gap, 1)} pts away; tolerance "
                      f"{_f(PULLBACK_TOL_ATR * s['atr'], 1)}). Cancels if it closes "
                      f"back past {_f(self.lv('trigger', side))} or runs to 61.8% "
                      f"{_f(self.lv('mid', side))}.", title="Armed")

    def _on_bar(self, now: datetime, bar: dict, rib: dict | None,
                spy: dict | None, quote=None):
        s = self.s
        if s["phase"] in ("PREMARKET", "NO_MORE", "CLOSED") or rib is None:
            return
        close_t = bar["t_close"].time() if isinstance(bar["t_close"], datetime) \
            else bar["t_close"]
        c = float(bar["close"])
        for k in ("high", "low"):
            v = float(bar[k])
            s["day_high"] = v if s["day_high"] is None else max(s["day_high"], v)
            s["day_low"] = v if s["day_low"] is None else min(s["day_low"], v)

        if s["phase"] == "IN_TRADE":
            self._manage_bar(now, bar, rib, quote)
            return
        if close_t < FIRST_TRIGGER_CLOSE:
            return
        if self.done_trading():
            self._no_more(now, f"{len(s['trades'])} trade(s), "
                          f"{self.losses()} loss(es): done for the day (step 22 rule).")
            return
        if close_t >= LAST_NEW_ENTRY and s["phase"] in ("WAIT", "ARMED"):
            self._no_more(now, "3:00 PM - no new entries after this "
                          "(only ~2 in 10 Golden Gates finish after 3 PM).")
            return

        if s["phase"] == "ARMED":
            self._armed_bar(now, bar, rib, quote)
            return

        # WAIT: is this bar a trigger close?
        side = ("CALL" if c > self.lv("trigger", "CALL")
                else "PUT" if c < self.lv("trigger", "PUT") else None)
        if side is None:
            s["missed"] = None             # back inside the box: re-arms both
            if s["last_skip"]:
                s["last_skip"] = None
            return
        if s["missed"] == side:
            return                          # ran away without us; need the box again
        self._confirm(now, side, bar, rib, spy)

    # ── steps 5-10 ───────────────────────────────────────────────────────
    def _confirm(self, now, side, bar, rib, spy):
        s = self.s
        c = float(bar["close"])
        trig = self.lv("trigger", side)
        atr = s["atr"]
        word = "above" if side == "CALL" else "below"
        good = rib["bull"] if side == "CALL" else rib["bear"]
        stable = rib["stable_bull"] if side == "CALL" else rib["stable_bear"]
        fan = abs(rib["spread"])
        fan_ok = stable and fan >= FAN_MIN_ATR * atr
        used = self.atr_used()
        used_ok = used < ATR_USED_MAX
        rules_ok = not self.done_trading()
        checks = [
            (6, good,
             f"Ribbon {'agrees' if good else 'DOES NOT agree'}: close {_f(c)}, "
             f"8 EMA {_f(rib['ema8'])}, 21 EMA {_f(rib['ema21'])}, 48 EMA "
             f"{_f(rib['ema48'])} ({'stacked ' + ('up' if side == 'CALL' else 'down') if good else 'not stacked'})."),
            (7, fan_ok,
             f"Fan {_f(fan, 1)} pts between 8 and 48 EMA (need >= "
             f"{_f(FAN_MIN_ATR * atr, 1)}), stacked for 3 bars: "
             f"{'yes' if stable else 'no'} -> {'fanned' if fan_ok else 'CHOP / twisting'}."),
            (8, used_ok,
             f"ATR used {used:.0%} (range {_f((s['day_high'] or c) - (s['day_low'] or c), 1)} "
             f"of {_f(atr, 1)}); limit {ATR_USED_MAX:.0%} -> "
             f"{'OK' if used_ok else 'TOO LATE, range spent'}."),
            (9, rules_ok,
             f"Risk rules: {len(s['trades'])} trade(s), {self.losses()} loss(es) "
             f"today (max {MAX_TRADES}/{MAX_LOSSES}) -> {'OK' if rules_ok else 'STOP'}."),
        ]
        ok = all(p for _, p, _ in checks)
        key = f"{side}:{','.join(str(n) for n, p, _ in checks if not p)}"
        if not ok and s["last_skip"] == key:
            return                          # same failure as last bar: don't re-email
        self.step(5, now, f"{side} TRIGGER: {self.bar} bar closed {_f(c)}, {word} "
                  f"the {side.lower()} trigger {_f(trig)}.")
        for n, p, txt in checks:
            self.step(n, now, ("PASS  " if p else "FAIL  ") + txt)
        if spy:
            agree = spy["buyers_win"] == (side == "CALL")
            self.step(10, now,
                      f"(logged only) SPY volume: buyers {spy['buy_pct']:.0f}% / "
                      f"sellers {spy['sell_pct']:.0f}%, vol {spy['volume']:,.0f} vs "
                      f"10-bar avg {spy.get('avg', 0):,.0f} -> "
                      f"{'agrees' if agree else 'disagrees'} with {side}.")
        else:
            self.step(10, now, "(logged only) SPY volume unavailable this bar.")
        # TTM Squeeze on this bot's own bars, LOGGED ONLY (2026-12-12: "For
        # Saty bot, we can calculate but i will later tell how to use ... just
        # mention what is the status of TTM Squeeze at the Trigger").
        if "ttm" in bar:
            import ttm_squeeze
            self.step(10, now, "(logged only) "
                      + ttm_squeeze.text(bar.get("ttm"), self.bar),
                      title="TTM Squeeze")
        if ok:
            s["phase"], s["side"], s["last_skip"] = "ARMED", side, None
            ema8 = s["armed_ema8"] = rib["ema8"]
            self.step(11, now,
                      f"SETUP OK - not in yet. Waiting for the pullback: SPX "
                      f"{'dips' if side == 'CALL' else 'bounces'} to the 8 EMA "
                      f"({_f(ema8)}, tolerance {_f(PULLBACK_TOL_ATR * s['atr'], 1)} pts) "
                      f"while still {word} {_f(trig)} - entry on the touch, no bar "
                      f"close needed. Don't chase.")
        else:
            s["last_skip"] = key
            failed = ", ".join(str(n) for n, p, _ in checks if not p)
            self.step(12, now, f"SKIPPED: step {failed} failed. Watching for "
                      f"the next trigger close.")

    # ── step 11/12 while ARMED ───────────────────────────────────────────
    def _armed_bar(self, now, bar, rib, quote):
        s = self.s
        side = s["side"]
        c, lo, hi = float(bar["close"]), float(bar["low"]), float(bar["high"])
        trig = self.lv("trigger", side)
        mid = self.lv("mid", side)
        good = rib["bull"] if side == "CALL" else rib["bear"]
        reason = None
        if not self.past(c, trig, side):
            reason = f"closed {_f(c)}, back inside the trigger box ({_f(trig)})"
        elif not (rib["fast_bull"] if side == "CALL" else not rib["fast_bull"]):
            reason = "the ribbon's fast cloud flipped against the trade"
        elif self.reached(c, mid, side):
            reason = (f"ran to {_f(c)}, through 61.8% ({_f(mid)}) with no "
                      f"pullback. Missed it; not chasing")
            s["missed"] = side
        if reason:
            s["phase"], s["side"] = "WAIT", None
            self.step(12, now, f"CANCELLED: {reason}. Back to watching.")
            return
        tol = PULLBACK_TOL_ATR * s["atr"]
        ema8 = rib["ema8"]
        # The touch is normally caught live by _armed_tick (every 30 s).
        # Safety net only: a wick shorter than one tick that the ticks
        # missed is taken here, at the bar's close.
        touched = (lo <= ema8 + tol) if side == "CALL" else (hi >= ema8 - tol)
        s["armed_ema8"] = ema8           # the live touch uses the newest 8 EMA
        if not touched:
            return
        if now.time() < FIRST_ENTRY:
            return
        self.step(11, now,
                  f"PULLBACK: bar {'low' if side == 'CALL' else 'high'} "
                  f"{_f(lo if side == 'CALL' else hi)} reached the 8 EMA "
                  f"({_f(ema8)}) between price checks; taken at the bar close "
                  f"{_f(c)}, still past the trigger."
                 )
        self._enter(now, side, c, quote)

    def _armed_tick(self, now, spx, quote):
        """Step 11 on the live price (user, 2026-12-10: "pullback is just to
        8 EMA & not close"). ARMED and SPX comes back to the last closed
        bar's 8 EMA (+/- 0.10 ATR) while still past the trigger and short of
        61.8% -> enter now, without waiting for the bar to close."""
        s = self.s
        side, ema8 = s["side"], s.get("armed_ema8")
        t = now.time()
        if ema8 is None or t < FIRST_ENTRY or t >= LAST_NEW_ENTRY:
            return
        tol = PULLBACK_TOL_ATR * s["atr"]
        touched = (spx <= ema8 + tol) if side == "CALL" else (spx >= ema8 - tol)
        if not touched:
            return
        if not self.past(spx, self.lv("trigger", side), side):
            return                     # back in the box: no entry; the bar close decides
        if self.reached(spx, self.lv("mid", side), side):
            return
        self.step(11, now,
                  f"PULLBACK: SPX {_f(spx)} touched the 8 EMA zone ({_f(ema8)} "
                  f"+/- {_f(tol, 1)}) while still past the trigger "
                  f"{_f(self.lv('trigger', side))}. Entering now - no bar close needed.")
        self._enter(now, side, spx, quote)

    # ── steps 13-16 ──────────────────────────────────────────────────────
    def _enter(self, now, side, spx, quote):
        s = self.s
        strike = int(round(spx / STRIKE_STEP) * STRIKE_STEP)
        q = quote(side, strike) if quote else None
        if not q or q.get("mid") in (None, 0):
            self.step(13, now, f"Strike {strike} {side[0]} chosen, but NO QUOTE "
                      f"from Schwab - staying armed, will retry.")
            return
        nxt = self.lv("gg", side)
        self.step(13, now,
                  f"Strike: SPXW {strike}{side[0]} 0DTE (nearest $5 to SPX "
                  f"{_f(spx)}; next level {_f(nxt)}). {q.get('symbol', '')} "
                  f"bid {_f(q['bid'])} / ask {_f(q['ask'])} / mid {_f(q['mid'])}.")
        n = CONTRACTS
        risk = q["mid"] * OPTION_STOP * 100 * n
        self.step(14, now,
                  f"Size: {n} contract(s) at ${_f(q['mid'] * 100 * n, 0)} premium; "
                  f"-50% stop risks ${_f(risk, 0)}."
                  + (" VIX/news says HALF size - can't halve 1 contract; noted."
                     if s["half_size"] and n == 1 else ""))
        entry = round(q["mid"], 2)
        self.step(15, now, f"PAPER BUY {n} x {q.get('symbol') or f'SPXW {strike}{side[0]}'} "
                  f"at the mid ${_f(entry)} (no real order sent).")
        stop_opt = round(entry * (1 - OPTION_STOP), 2)
        stop_px = s["prev_close"]
        self.step(16, now,
                  f"STOP written: option at ${_f(stop_opt)} (-50%), OR a {self.bar} "
                  f"close {'below' if side == 'CALL' else 'above'} prev close "
                  f"{_f(stop_px)}. Targets: 61.8% {_f(self.lv('mid', side))}, "
                  f"+1 ATR {_f(self.lv('full', side))}.")
        s["trades"].append({
            "side": side, "strike": strike, "symbol": q.get("symbol"),
            "contracts": n, "entry": entry, "entry_at": _t(now),
            "spx_entry": spx, "stop_opt": stop_opt, "trimmed": False,
            "trim_px": None, "exit": None, "exit_at": None, "why": None,
            "pnl": None, "last_mid": entry,
        })
        s["open"] = len(s["trades"]) - 1
        s["phase"] = "IN_TRADE"

    # ── a paper trade the user asked for, outside the rules ──────────────
    def manual_entry(self, now, side: str, spx: float | None, quote, why: str = ""):
        """2026-12-07: "pretend enter a call or put with 1 contract and keep
        track of what we invested and later at the end of day let me know".
        Same strike/size/fill/exit rules as a signal trade; flagged MANUAL."""
        s = self.s
        side = side.upper()
        if s["closed"] or now.time() >= dtime(15, 50):
            self.step(11, now, "MANUAL paper entry refused: too close to the "
                      "3:55 flat (or the session is over).", title="Manual entry")
            return False
        if s["phase"] == "IN_TRADE":
            self.step(11, now, "MANUAL paper entry refused: already in a paper "
                      "trade.", title="Manual entry")
            return False
        if spx is None or quote is None:
            self.step(11, now, "MANUAL paper entry: no SPX price right now - "
                      "queue it again.", title="Manual entry")
            return False
        before = len(s["trades"])
        prev_phase = s["phase"]
        self.step(11, now, f"MANUAL paper entry ({side}) at SPX {_f(spx)}. Not a "
                  f"rule signal{' - ' + why if why else ''}. Managed by the same "
                  f"exits; counts toward today's trade limit.", title="Manual entry")
        s["side"] = side
        self._enter(now, side, spx, quote)
        if len(s["trades"]) == before:               # no quote
            s["phase"], s["side"] = prev_phase, None
            return False
        tr = s["trades"][-1]
        tr["manual"] = True
        # The prev-close stop only makes sense if SPX is already on the
        # trade's side of it; otherwise it would fire on the first bar.
        if not self.past(spx, s["prev_close"], side):
            tr["bar_stop"] = None
            self.step(16, now, f"Manual trade: SPX {_f(spx)} is on the other side "
                      f"of prev close {_f(s['prev_close'])}, so that stop is off. "
                      f"Only the option -50% stop (${_f(tr['stop_opt'])}), the "
                      f"time stop and 3:55 flat apply.")
        return True

    # ── steps 16-19 while IN_TRADE ───────────────────────────────────────
    def _trade(self):
        return self.s["trades"][self.s["open"]]

    def _manage_tick(self, now, spx, quote):
        tr = self._trade()
        side = tr["side"]
        q = quote(side, tr["strike"])
        if q and q.get("mid"):
            tr["last_mid"] = q["mid"]
            if q["mid"] <= tr["stop_opt"]:
                why = ("option back to entry after the trim (breakeven stop)"
                       if tr["trimmed"] else "option hit the -50% stop")
                self._exit(now, quote, 16, f"STOPPED: {why}.", q=q)
                return
        if not tr["trimmed"] and self.reached(spx, self.lv("mid", side), side):
            self._trim(now, spx, q)
        if self.reached(spx, self.lv("full", side), side):
            self._exit(now, quote, 18, f"RUNNER EXIT: SPX {_f(spx)} reached +1 ATR "
                       f"{_f(self.lv('full', side))}.", q=q)

    def _trim(self, now, spx, q):
        tr = self._trade()
        tr["trimmed"] = True
        mid = q["mid"] if q and q.get("mid") else tr["last_mid"]
        if tr["contracts"] >= 2:
            half = tr["contracts"] // 2
            tr["trim_px"], tr["trim_n"] = mid, half
            self.step(17, now, f"TRIM: SPX {_f(spx)} hit 61.8%. Paper-sold {half} "
                      f"at ${_f(mid)}; stop on the rest moved to entry.")
        else:
            self.step(17, now,
                      f"61.8% HIT: SPX {_f(spx)}, option ${_f(mid)} "
                      f"({(mid / tr['entry'] - 1):+.0%}). 1 contract can't be halved, "
                      f"so the stop moves up to entry ${_f(tr['entry'])}: this "
                      f"trade can no longer lose. Running toward +1 ATR.")
        tr["stop_opt"] = max(tr["stop_opt"], tr["entry"])

    def _manage_bar(self, now, bar, rib, quote):
        s = self.s
        tr = self._trade()
        side = tr["side"]
        c = float(bar["close"])
        bar_stop = tr.get("bar_stop", s["prev_close"])
        if bar_stop is not None and not self.past(c, bar_stop, side):
            self._exit(now, quote, 16, f"STOPPED: {self.bar} close {_f(c)} back through "
                       f"prev close {_f(bar_stop)}.")
            return
        if tr["trimmed"] and rib and not self.past(c, rib["ema21"], side):
            self._exit(now, quote, 18, f"RUNNER EXIT: {self.bar} close {_f(c)} through "
                       f"the 21 EMA ({_f(rib['ema21'])}).")
            return
        held = now - datetime.fromisoformat(tr["entry_at"])
        if (not tr["trimmed"] and held >= timedelta(minutes=TIME_STOP_MIN)
                and (tr.get("last_mid") or 0) <= tr["entry"]):
            self._exit(now, quote, 19, f"TIME STOP: {int(held.total_seconds() // 60)} "
                       f"min in and not working (option ${_f(tr['last_mid'])} vs "
                       f"entry ${_f(tr['entry'])}).")
            return
        self._holding(now, c, rib)

    # ── the running scorecard while a paper trade is open ────────────────
    def lean(self, tr: dict) -> str:
        mid = tr.get("last_mid") or tr["entry"]
        if tr["trimmed"]:
            return "PROFIT (locked: stop is at entry)"
        return "PROFIT" if mid > tr["entry"] else ("LOSS" if mid < tr["entry"] else "FLAT")

    def _holding(self, now, spx, rib):
        """When the lean flips (or every HOLD_EVERY_MIN if set), write where the
        trade stands: unrealised P&L, distance to stop and targets, and which
        way it is leaning. Answers "would this end in profit or loss?" with
        the numbers rather than a guess."""
        s = self.s
        tr = self._trade()
        side = tr["side"]
        lean = self.lean(tr)
        last = tr.get("hold_at")
        flipped = lean.split()[0] != (tr.get("hold_lean") or "FLAT").split()[0]
        timed = (HOLD_EVERY_MIN is not None and last is not None and
                 now - datetime.fromisoformat(last) >= timedelta(minutes=HOLD_EVERY_MIN))
        due = flipped or timed
        if not due:
            return
        tr["hold_at"], tr["hold_lean"] = _t(now), lean
        mid = tr.get("last_mid") or tr["entry"]
        n = tr["contracts"]
        upnl = (mid - tr["entry"]) * 100 * n
        sgn = SIDE_SIGN[side]
        to_mid = (self.lv("mid", side) - spx) * sgn
        to_full = (self.lv("full", side) - spx) * sgn
        to_stop = (spx - s["prev_close"]) * sgn
        mins = int((now - datetime.fromisoformat(tr["entry_at"])).total_seconds() // 60)
        lines = [f"HOLDING {side} {tr['strike']} for {mins} min. SPX {_f(spx)}, option "
                 f"${_f(mid)} vs entry ${_f(tr['entry'])} -> unrealised "
                 f"{_m(upnl)} ({(mid / tr['entry'] - 1):+.0%}). Leaning {lean}."]
        if not tr["trimmed"]:
            lines.append(f"      {_f(to_mid, 1)} pts to 61.8% ({_f(self.lv('mid', side))}); "
                         f"{_f(to_stop, 1)} pts above the prev-close stop "
                         f"({_f(s['prev_close'])}); option stop ${_f(tr['stop_opt'])}.")
            if self.past(spx, self.lv("gg", side), side):
                odds = GG_FINISH_BY_HOUR.get(now.hour)
                if odds:
                    lines.append(f"      Past the Golden Gate: historically about "
                                 f"{odds:.0%} of crosses at this hour reach 61.8% "
                                 f"the same day (playbook p. 19).")
        else:
            lines.append(f"      {_f(to_full, 1)} pts to +1 ATR ({_f(self.lv('full', side))}); "
                         f"runner exits on a {self.bar} close through the 21 EMA "
                         f"({_f(rib['ema21']) if rib else '?'}).")
        self.step(16, now, "\n".join(lines), title="Holding")

    def _exit(self, now, quote, n, why, q=None):
        s = self.s
        tr = self._trade()
        if q is None and quote is not None:
            q = quote(tr["side"], tr["strike"])
        px = (q or {}).get("mid") or tr.get("last_mid") or 0.0
        px = round(px, 2)
        rest = tr["contracts"] - tr.get("trim_n", 0)
        pnl = (px - tr["entry"]) * 100 * rest
        if tr.get("trim_n"):
            pnl += (tr["trim_px"] - tr["entry"]) * 100 * tr["trim_n"]
        tr.update(exit=px, exit_at=_t(now), why=why, pnl=round(pnl, 2))
        self.step(n, now, f"{why} PAPER SELL at the mid ${_f(px)}. "
                  f"Entry ${_f(tr['entry'])} -> P&L {_m(pnl)} "
                  f"({(px / tr['entry'] - 1):+.0%}).")
        s["open"], s["side"] = None, None
        if self.done_trading():
            self._no_more(now, f"{len(s['trades'])} trade(s), {self.losses()} "
                          f"loss(es): no more trades today.")
        else:
            s["phase"] = "WAIT"

    def _no_more(self, now, why):
        s = self.s
        if s["phase"] == "NO_MORE":
            return
        s["phase"] = "NO_MORE"
        self.step(22, now, f"NO MORE ENTRIES: {why} Still logging until the close.")

    # ── steps 21-22 ──────────────────────────────────────────────────────
    def close_day(self, now):
        s = self.s
        if s["closed"]:
            return
        trades = s["trades"]
        total = sum(t["pnl"] or 0 for t in trades)
        lines = [f"{len(trades)} paper trade(s), total P&L {_m(total)}. "
                 f"Day range {_f((s['day_high'] or 0) - (s['day_low'] or 0), 1)} "
                 f"pts = {self.atr_used():.0%} of ATR."]
        for i, t in enumerate(trades, 1):
            n = t.get("contracts", 1)
            lines.append(f"      #{i} {'MANUAL ' if t.get('manual') else ''}{t['side']} "
                         f"{t['strike']} x{n}: invested ${_f(t['entry'] * 100 * n, 0)} "
                         f"(in ${_f(t['entry'])}), out ${_f(t['exit'] or 0)} -> "
                         f"{_m(t['pnl'] or 0)}  ({t['why']})")
        h = s.get("history") or {}
        if h.get("trades") is not None:
            n_all = h["trades"] + len(trades)
            pnl_all = h["pnl"] + total
            wins_all = h["wins"] + sum(1 for t in trades if (t["pnl"] or 0) > 0)
            lines.append(f"      RUNNING PAPER TOTAL: {n_all} trade(s), "
                         f"{wins_all} win(s), P&L {_m(pnl_all)}"
                         + (f" ({n_all}/30 before any verdict)." if n_all < 30 else "."))
        self.step(21, now, "LOG: " + "\n".join(lines))
        self.step(22, now, "DONE for the day. Review after 30 logged trades.")
        s["closed"], s["phase"] = True, "CLOSED"
