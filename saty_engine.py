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

SIZE AND RUNNERS (user, 2026-12-12: "by default lets buy 2 contracts ...
take profit on 1 when target is reached and then leave 1 runner but actively
move stop loss up ... if squeeze is under good conditions then lets buy 4
contracts and sell 2 at first target and keep 2 as runners").
  size     2 contracts; 4 when the TTM Squeeze at the trigger bar is on our
           side (squeeze_good). VIX / news half size halves it (2->1, 4->2).
  trim     half sold at 61.8%; the stop on the rest goes to entry at once.
  runner   the stop then only ever moves UP (a ratchet), three ways, the
           first one hit closes the runner(s):
             option trail: lock RUNNER_LOCK of the option's best gain so far
                           (RUNNER_LOCK_DEEP once SPX reaches 78.6%)
             SPX ladder:   a touch back to 38.2% after the trim; back to
                           61.8% once 78.6% has traded
             21 EMA:       a {bar} close through it (unchanged)
           and +1 ATR is still the final target: everything left is sold.
A 1-lot (half size of 2) cannot be halved: at 61.8% its stop goes to entry
and it becomes the runner, with the same trail.

CONFIRMATION STEPS 6-10 ARE EVALUATED IN THE SAME INSTANT, on the trigger
bar, so they are logged together (one email, five lines) rather than as five
emails sent in the same second.
"""
from __future__ import annotations

from datetime import datetime, time as dtime, timedelta

# ── Tunables. Every one is a number the playbook left as judgement; the
#    defaults are stated so the log can be argued with. ───────────────────
CONTRACTS = 2               # default size (2026-12-12; was 1)
CONTRACTS_SQUEEZE = 4       # when the TTM Squeeze is on our side
SQUEEZE_FRESH_BARS = 5      # "fired" counts if the release was <= 5 bars ago
SQUEEZE_MIN_DOTS = 3        # "on" counts from the 3rd red dot
RUNNER_LOCK = 0.50          # after the trim, keep >= 50% of the option's peak gain
RUNNER_LOCK_DEEP = 0.70     # ... 70% once SPX has reached 78.6%
# STOP. Playbook p. 42 says -50% on the option. User, 2026-12-15: use a
# TECHNICAL stop instead (Discord: Saty stops on a clear reversal through
# the 48 EMA; still to confirm with him). So before the trim the trade's
# stops are a bar CLOSE through the 48 EMA (or through prev close, if that
# comes first), the time stop and 3:55 flat. None = no option-% stop.
OPTION_STOP = None
TECH_STOP_EMA = "ema48"
MANUAL_OPTION_STOP = 0.50   # manual trade with no technical stop in force
# LOWER-HIGH EXIT (Saty's reply, 12/14/26): "needs to make a higher high over
# prior opening drive otherwise need to cut it ... Lower high ..., move stop
# b/e and/or scale/exit. If still holding, exit on 2nd lower high."
# A swing high = a closed bar whose high is above the bars either side of it
# (our definition; mirror for puts). Measured against the day's extreme
# before entry (the opening drive). 1st lower high: sell half (2+ contracts)
# and stop to breakeven on SPX; 2nd: out.
# OFF since 2026-12-16 (user: "SATY is the bible ... unless our coding is off").
# It was: his "short leash ON THIS ONE" was about one extended 12/14 entry, but
# the code applied it to every trade; the reference was the day's high before
# entry (12/16: the entry bar's own high), not the opening drive; and any 3-bar
# wiggle counted as a lower high. Cost: -$795, -$395 (12/15), -$565 (12/16)
# on trades the 48 EMA stop would have kept. Back on only once Saty's lessons
# define when the short leash applies and what a lower high is.
LOWER_HIGH_EXIT = False
LOWER_HIGH_EXIT_AFTER = 2
PULLBACK_TOL_ATR = 0.10     # bar low within 0.10 x daily ATR of the 8 EMA
FAN_MIN_ATR = 0.03          # 8-48 EMA gap (Pro ribbon) >= 3% of daily ATR = "fanned"
ATR_USED_MAX = 0.70         # skip new entries past 70% of ATR (p. 16)
FIRST_ENTRY = dtime(9, 45)  # no trades in the first 15 minutes
FIRST_TRIGGER_CLOSE = dtime(9, 40)
LAST_NEW_ENTRY = dtime(15, 0)   # after 3 PM only ~2 in 10 finish (p. 19)
FLAT_AT = dtime(15, 55)
SESSION_END = dtime(16, 0)
# Early-close days (Christmas Eve, the day after Thanksgiving: 1:00 PM ET).
# s["close_at"] = "HH:MM" ET, the real close the bot read from Schwab that
# morning. Every cut-off above keeps its distance from the close: on a 1 PM
# day no new entries after 12:00, flat at 12:55, the day ends at 1:00
# (2026-12-24: the bot flattened at 3:55 on a 1 PM day; the contract that
# was still open expired in the money and was exercised into 100 SPY).
NORMAL_CLOSE = dtime(16, 0)
TIME_STOP_MIN = 60          # not working in 60 minutes -> out
# Playbook p. 42/47: 2 trades or 2 losses ends the day. OFF while paper
# trading (user, 2026-12-14: "remove the 2 loss stop trading rule") so the
# bot logs every setup. Put back (2 / 2) before any live trading - see
# SATY-OPEN-ITEMS.md. None = no limit.
MAX_TRADES = None
MAX_LOSSES = None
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

# ── "SATY LATEST" rules (2026-12-24) ─────────────────────────────────────
# User: *"the time warp one will be according to what Saty's latest is with
# all the 30 videos"*. Set per bot by the runner (state["rules"] = "latest";
# the 3m/10m Time Warp bot only). Every other bot keeps the rules above.
# What changes, and where Saty says it (YOUTUBE/00 - SATY STRATEGY):
#   entry   a touch of the 8-13 zone; a pullback deeper than the 13 waits
#           for price to recover the 13 first (V17 [02:33], V18 [08:11]-[09:05])
#   strike  the closest $5 strike to the NEXT level, on its in-the-money side:
#           calls just below it, puts just above it (V18 [09:22])
#   trim    half at 50% (V24 [09:44]: "take profit at the 50 ... the 61.8,
#           ... leave runners")
#   runner  stops are market levels only (V29 [18:22]): each new ATR level
#           reached moves the SPX stop to the level below it (V18 [22:36]
#           "move stops up as levels break"; V24 [06:42] 70% next level), and a
#           close through the 21 = out (the bottom of the 13-21 zone, V17).
#           No option-% trail. +1 ATR still sells the rest (V3 [21:44]).
#   before the trim: unchanged (48 EMA close, prev-close close; V17-V19).
# ── "3m+PREP" (2026-12-28): Saty's pre-market prep (V19) on the 3-min rules.
# Set per bot by the runner (state["prep"] = saty_prep's dict; the 3m+Prep
# paper bot only). With no prep in the state nothing below changes anything.
#   VIX pivot  (Saty V19 [14:13]-[15:40]): at the trigger a CALL needs VIX
#              below the pivot (bullish), a PUT above it (bearish). A new
#              confirmation check, step 9.
#   bias       (V19 [08:20] "more targets on the side the trend favours";
#              our framing): the side against the pre-market bias sells
#              EVERYTHING at the first target (no runner). With-bias and
#              NEUTRAL days keep the normal trim + runner.
# ── "THIRDS" exits (2026-12-28) ─────────────────────────────────────────
# User: "lets buy 3 contracts --- sell 1 at 50% and then 2nd at 61.8 and then
# runner... with stop loss always dynamic 48 EMA.. For all the bots do that..
# the 3m live, 10 m paper, and new 3m+prep paper one." (Saty V24 [09:44]:
# "some at 50%, more at 61.8%, leave runners"; V24 [06:42]: once a level
# breaks, ~70% go on to the next.) Set per bot by the runner
# (state["exits"] = "thirds"); the Time Warp bot keeps "Saty latest".
#   size     3 contracts (6 with a good TTM Squeeze); VIX / news half size
#            rounds up (3 -> 2, 6 -> 3)
#   sales    1/3 at 50%, 1/3 at 61.8%, the rest is the runner (2 contracts:
#            1 + 1, no runner; 1 contract: sold at 61.8%)
#   stop     ALWAYS a bar close through the 48 EMA, before and after the
#            sales (no prev-close stop, no option trail, no 38.2% / 21 EMA
#            runner exits). The time stop (60 min, nothing sold yet, not
#            working) and the flat before the close stay.
#   runner   +1 ATR sells the rest.
THIRDS_CONTRACTS = 3
THIRDS_CONTRACTS_SQUEEZE = 6
THIRDS_LEVELS = ("half", "mid")


def thirds(n: int) -> list[list]:
    """[[level, contracts], ...] to sell; the rest of n is the runner."""
    if n >= 3:
        return [["half", n // 3], ["mid", n // 3]]
    if n == 2:
        return [["half", 1], ["mid", 1]]
    return [["mid", 1]]


LADDER = ("trigger", "gg", "half", "mid", "786", "full")
LADDER_NAME = {"trigger": "the trigger", "gg": "38.2% (Golden Gate)", "half": "50%",
               "mid": "61.8% (Golden Fib)", "786": "78.6%", "full": "+1 ATR"}
LATEST_TRIM = "half"


def _t(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _clock(t: dtime) -> str:
    """dtime(12, 55) -> '12:55 PM'."""
    h = t.hour % 12 or 12
    return f"{h}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def _m(x) -> str:
    """Signed dollars the way people write them: +$300, -$750."""
    return f"{'+' if x >= 0 else '-'}${abs(x):,.0f}"


def _f(x, nd=2) -> str:
    return f"{x:,.{nd}f}"


def squeeze_good(ttm: dict | None, side: str) -> tuple[bool, str]:
    """Is the TTM Squeeze on the trade's side at the trigger bar? -> 4 lots.

    Good = histogram on our side of zero AND building (aqua for a CALL, pink
    for a PUT), and either
      * FIRED in the last SQUEEZE_FRESH_BARS bars (the 5-8 bar break is young), or
      * still ON with SQUEEZE_MIN_DOTS+ red dots (the comment's entry rule:
        third red dot, histogram pointing the way).
    """
    if not ttm:
        return False, "no TTM Squeeze read"
    want = "BULL" if side == "CALL" else "BEAR"
    build = "aqua" if side == "CALL" else "pink"
    if ttm["side"] != want or ttm["color"] != build:
        return False, (f"momentum {ttm['momentum']} - not building our way")
    if ttm["state"] == "FIRED" and (ttm.get("fired_ago") or 99) <= SQUEEZE_FRESH_BARS:
        return True, (f"squeeze FIRED {ttm['fired_ago']} bar(s) ago after "
                      f"{ttm['was']} red dots, momentum {ttm['momentum']}")
    if ttm["state"] == "ON" and ttm["dots"] >= SQUEEZE_MIN_DOTS:
        return True, (f"squeeze ON, {ttm['dots']} red dots, momentum "
                      f"{ttm['momentum']}")
    if ttm["state"] == "FIRED":
        return False, f"squeeze fired {ttm['fired_ago']} bars ago - break is old"
    if ttm["state"] == "ON":
        return False, f"squeeze ON but only {ttm['dots']} red dot(s)"
    return False, "no squeeze"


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
    def latest(self) -> bool:
        """The "Saty latest" rules (Time Warp bot, 2026-12-24)."""
        return self.s.get("rules") == "latest"

    @property
    def thirds(self) -> bool:
        """The THIRDS exits (10m, 3m and 3m+Prep bots, 2026-12-28)."""
        return self.s.get("exits") == "thirds" and not self.latest

    def next_level(self, price: float, side: str) -> tuple[str, float] | None:
        """The first ladder level beyond `price` in the trade's direction."""
        for k in LADDER:
            v = self.lv(k, side)
            if self.past(v, price, side):
                return k, v
        return None

    def strike_for(self, spx: float, side: str) -> tuple[int, str]:
        """Strike and the reason. Latest: closest $5 to the next level on its
        ITM side (V18). Otherwise: nearest $5 to SPX (at the money)."""
        if self.latest:
            nl = self.next_level(spx, side)
            if nl:
                k, v = nl
                if side == "CALL":
                    st = int(v // STRIKE_STEP * STRIKE_STEP)
                else:
                    st = int(-(-v // STRIKE_STEP) * STRIKE_STEP)
                return st, (f"closest $5 to the next level, {LADDER_NAME[k]} {_f(v)}, "
                            f"on its in-the-money side (Saty, V18)")
        return int(round(spx / STRIKE_STEP) * STRIKE_STEP), f"nearest $5 to SPX {_f(spx)}"

    def trim_level(self, tr: dict | None = None) -> str:
        """The first profit level. Latest: 50%, or 61.8% when the entry was
        already past 50% (so the trim can't fire on the entry tick)."""
        if not self.latest:
            return "mid"
        return (tr or {}).get("trim_lvl") or LATEST_TRIM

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

    def cut(self, t: dtime) -> dtime:
        """A 4 PM-day cut-off moved to the same distance before today's
        real close (s["close_at"]). A normal day: unchanged."""
        c = self.s.get("close_at")
        if not c:
            return t
        try:
            h, m = (int(x) for x in str(c).split(":")[:2])
        except ValueError:
            return t
        early = (NORMAL_CLOSE.hour * 60 + NORMAL_CLOSE.minute) - (h * 60 + m)
        if early <= 0:
            return t
        mins = max(t.hour * 60 + t.minute - early, 0)
        return dtime(mins // 60, mins % 60)

    def flat_at(self) -> dtime:
        return self.cut(FLAT_AT)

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
        return ((MAX_TRADES is not None and len(self.s["trades"]) >= MAX_TRADES)
                or (MAX_LOSSES is not None and self.losses() >= MAX_LOSSES))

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
        if spx is not None:
            s["last_spx"] = spx               # for the trades-only summary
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

        if t >= self.flat_at() and not s["flat_done"]:
            s["flat_done"] = True
            fl = _clock(self.flat_at())
            early = " (EARLY CLOSE day)" if self.flat_at() != FLAT_AT else ""
            if s["phase"] == "IN_TRADE" and quote is not None:
                self._exit(now, quote, 20, f"{fl} - flat, every single day{early}.")
            else:
                self.step(20, now, f"{fl} - flat{early}. No open paper position.")
            if s["phase"] != "CLOSED":
                s["phase"] = "NO_MORE"

        if t >= self.cut(SESSION_END) and not s["closed"]:
            self.close_day(now)

    def _remember_bar(self, bar: dict):
        tc = bar.get("t_close") or bar.get("t")
        rec = {"tc": tc.isoformat() if isinstance(tc, datetime) else str(tc),
               "h": float(bar["high"]), "l": float(bar["low"])}
        hl = self.s.setdefault("hl", [])
        if not hl or hl[-1]["tc"] != rec["tc"]:
            hl.append(rec)
            del hl[:-240]

    # ── context (log only): levels the bot does not trade on yet ─────────
    def set_prep(self, now: datetime, prep: dict, src: str):
        """3m+Prep: keep the pre-market prep and log it (step 3, "Prep")."""
        s = self.s
        s["prep"] = prep
        v = prep.get("vix") or {}
        b = prep.get("bias", "NEUTRAL")
        fav = {"BULL": "CALL", "BEAR": "PUT"}.get(b)
        txt = [f"PREP ({src}): bias {b}"
               + (f" -> {fav}s keep the runner, {'PUT' if fav == 'CALL' else 'CALL'}s "
                  f"sell everything at the first target" if fav else
                  " -> both sides normal (trim + runner)") + "."]
        if v:
            txt.append(f"      VIX pivot {_f(v['pivot'], 1)} (VIX {_f(v['vix'])} {v['side']} "
                       f"it, {v['reads']}): a CALL needs VIX below it at the trigger, "
                       f"a PUT above it (Saty V19).")
        else:
            txt.append("      No VIX pivot: the VIX check passes (not blocking).")
        if prep.get("px") is not None:
            txt.append(f"      Pre-market SPX {_f(prep['px'])} from {prep.get('src')}, "
                       f"{prep.get('where', '')}; overnight high "
                       f"{_f(prep['on_high'])}, low {_f(prep['on_low'])}.")
        self.step(3, now, "\n".join(txt), title="Prep")

    def prep_vix_check(self, side: str) -> tuple[bool, str] | None:
        """None when this bot has no prep; else (ok, text) for step 9."""
        p = self.s.get("prep")
        if p is None:
            return None
        v = p.get("vix") or {}
        piv = v.get("pivot")
        now_v = (self.s.get("ctx") or {}).get("vix_now")
        if piv is None or now_v is None:
            return True, "PREP VIX pivot: no live VIX or no pivot -> not blocking."
        ok = now_v < piv if side == "CALL" else now_v > piv
        return ok, (f"PREP VIX pivot (Saty V19): VIX {_f(now_v)} "
                    f"{'below' if now_v < piv else 'above' if now_v > piv else 'at'} "
                    f"{_f(piv, 1)} -> {'OK' if ok else 'AGAINST'} the {side} "
                    f"(needs {'below' if side == 'CALL' else 'above'}).")

    def prep_against(self, side: str) -> bool:
        b = (self.s.get("prep") or {}).get("bias")
        return (b == "BULL" and side == "PUT") or (b == "BEAR" and side == "CALL")

    def set_context(self, now: datetime, ctx: dict):
        """Overnight / prior-day levels, VIX at the open. Written once as a
        step; later bars refresh VWAP / PO in s['ctx']. Never changes a
        decision (Phase A, 2026-12-15)."""
        s = self.s
        old = s.get("ctx") or {}
        s["ctx"] = {**old, **{k: v for k, v in ctx.items() if v is not None}}
        if old.get("written"):
            return
        s["ctx"]["written"] = True
        c = s["ctx"]
        parts = []
        if c.get("on_high") is not None:
            parts.append(f"overnight / pre-market high {_f(c['on_high'])} (supply), "
                         f"low {_f(c['on_low'])} (demand)")
        if c.get("pd_high") is not None:
            parts.append(f"prior day high {_f(c['pd_high'])}, low {_f(c['pd_low'])}")
        if c.get("vix_now") is not None:
            parts.append(f"VIX {_f(c['vix_now'])} vs prior close {_f(s.get('vix'))}")
        self.step(3, now, "CONTEXT (log only): " + "; ".join(parts) + "."
                  + (" SPX values converted from SPY extended hours." if
                     c.get("on_high") is not None else ""), title="Context")

    def context_line(self, spx: float | None, side: str | None) -> str:
        """Where price sits vs the context levels. '' if no context."""
        c = self.s.get("ctx") or {}
        if not c or spx is None:
            return ""
        bits = []
        if c.get("vwap") is not None:
            bits.append(f"VWAP {_f(c['vwap'])} ({_f(spx - c['vwap'], 1)} pts "
                        f"{'above' if spx >= c['vwap'] else 'below'})")
        po = c.get("po")
        if po:
            bits.append(f"3m PO {po.get('osc', 0):+.1f} ({po.get('zone', '?')})")
        lv = []
        for k, name in (("on_high", "overnight high"), ("pd_high", "prior day high"),
                        ("on_low", "overnight low"), ("pd_low", "prior day low")):
            v = c.get(k)
            if v is None:
                continue
            ahead = (v > spx) if side != "PUT" else (v < spx)
            if ahead:
                lv.append((abs(v - spx), name, v))
        if lv:
            d, name, v = min(lv)
            bits.append(f"nearest {'resistance' if side != 'PUT' else 'support'}: "
                        f"{name} {_f(v)} ({_f(d, 1)} pts away)")
        if c.get("vix_now") is not None and c.get("vix_open") is not None:
            bits.append(f"VIX {_f(c['vix_now'])} "
                        f"({'fading' if c['vix_now'] < c['vix_open'] else 'rising'} "
                        f"vs open {_f(c['vix_open'])})")
        return "Context: " + "; ".join(bits) + "." if bits else ""

    def note_range(self, bar: dict):
        """Catch-up bar: widen the day's high/low only, no signals."""
        s = self.s
        self._remember_bar(bar)
        for k in ("high", "low"):
            v = float(bar[k])
            s["day_high"] = v if s["day_high"] is None else max(s["day_high"], v)
            s["day_low"] = v if s["day_low"] is None else min(s["day_low"], v)

    # ── every CLOSED 10-minute SPX bar ───────────────────────────────────
    def on_bar(self, now: datetime, bar: dict, rib: dict | None,
               spy: dict | None, quote=None):
        before = len(self.s["steps"])
        if rib and rib.get(TECH_STOP_EMA) is not None:
            self.s["last_ema48"] = rib[TECH_STOP_EMA]   # for the stop line at entry
        self._remember_bar(bar)
        if bar.get("po"):
            self.s.setdefault("ctx", {})["po"] = bar["po"]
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
        if close_t >= self.cut(LAST_NEW_ENTRY) and s["phase"] in ("WAIT", "ARMED"):
            self._no_more(now, f"{_clock(self.cut(LAST_NEW_ENTRY))} - no new entries "
                          "after this (only ~2 in 10 Golden Gates finish in the "
                          "last hour).")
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
             f"today (max {MAX_TRADES or 'no limit'}/{MAX_LOSSES or 'no limit'}) -> "
             f"{'OK' if rules_ok else 'STOP'}."),
        ]
        pv = self.prep_vix_check(side)
        if pv is not None:
            checks.append((9, pv[0], pv[1]))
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
        sq_good, sq_why = squeeze_good(bar.get("ttm"), side)
        if "ttm" in bar:
            import ttm_squeeze
            self.step(10, now, "(sizes only, never blocks) "
                      + ttm_squeeze.text(bar.get("ttm"), self.bar)
                      + (f" -> GOOD for us: {CONTRACTS_SQUEEZE} contracts"
                         if sq_good else f" -> {CONTRACTS} contracts ({sq_why})"),
                      title="TTM Squeeze")
        if ok:
            s["phase"], s["side"], s["last_skip"] = "ARMED", side, None
            s["armed_sq"] = [sq_good, sq_why]
            ema8 = s["armed_ema8"] = rib["ema8"]
            s["armed_ema13"] = rib.get("ema13")
            if self.latest and rib.get("ema13") is not None:
                self.step(11, now,
                          f"SETUP OK - not in yet. Waiting for the pullback into the "
                          f"8-13 zone ({_f(ema8)} / {_f(rib['ema13'])}, tolerance "
                          f"{_f(PULLBACK_TOL_ATR * s['atr'], 1)} pts) while still {word} "
                          f"{_f(trig)}. Deeper than the 13: wait for price to recover "
                          f"it first (Saty, V17 / V18). Don't chase.")
                return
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
        s["armed_ema13"] = rib.get("ema13")
        if not touched:
            return
        if now.time() < FIRST_ENTRY:
            return
        if self.latest and self._too_deep(c, side):
            return                       # closed past the 13: wait for it to recover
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
        if ema8 is None or t < FIRST_ENTRY or t >= self.cut(LAST_NEW_ENTRY):
            return
        tol = PULLBACK_TOL_ATR * s["atr"]
        touched = (spx <= ema8 + tol) if side == "CALL" else (spx >= ema8 - tol)
        if not touched:
            return
        if not self.past(spx, self.lv("trigger", side), side):
            return                     # back in the box: no entry; the bar close decides
        if self.reached(spx, self.lv("mid", side), side):
            return
        if self.latest and self._too_deep(spx, side):
            return                     # deeper than the 13: wait for it to recover
        self.step(11, now,
                  f"PULLBACK: SPX {_f(spx)} touched the 8 EMA zone ({_f(ema8)} "
                  f"+/- {_f(tol, 1)}) while still past the trigger "
                  f"{_f(self.lv('trigger', side))}. Entering now - no bar close needed.")
        self._enter(now, side, spx, quote)

    def _too_deep(self, price: float, side: str) -> bool:
        """Latest rules: price past the 13 EMA by more than the tolerance, on
        the wrong side (CALL: below it). Saty: "wait for it to recover the 13"."""
        e13 = self.s.get("armed_ema13")
        if e13 is None:
            return False
        tol = PULLBACK_TOL_ATR * self.s["atr"]
        return price < e13 - tol if side == "CALL" else price > e13 + tol

    # ── steps 13-16 ──────────────────────────────────────────────────────
    def _enter(self, now, side, spx, quote):
        s = self.s
        strike, strike_why = self.strike_for(spx, side)
        q = quote(side, strike) if quote else None
        if not q or q.get("mid") in (None, 0):
            self.step(13, now, f"Strike {strike} {side[0]} chosen, but NO QUOTE "
                      f"from Schwab - staying armed, will retry.")
            return
        nxt = self.lv("gg", side)
        self.step(13, now,
                  f"Strike: SPXW {strike}{side[0]} 0DTE ({strike_why}; SPX {_f(spx)}; "
                  f"next level {_f(nxt)}). {q.get('symbol', '')} "
                  f"bid {_f(q['bid'])} / ask {_f(q['ask'])} / mid {_f(q['mid'])}.")
        sq_good, sq_why = (s.pop("armed_sq", None) or [False, "no squeeze read"])
        th = self.thirds
        if th:
            n = THIRDS_CONTRACTS_SQUEEZE if sq_good else THIRDS_CONTRACTS
        else:
            n = CONTRACTS_SQUEEZE if sq_good else CONTRACTS
        why_n = (f"TTM Squeeze on our side ({sq_why})" if sq_good
                 else "default size")
        if s["half_size"]:
            n = max(1, (n + 1) // 2) if th else max(1, n // 2)
            why_n += "; VIX/news HALF size"
        trim_n = n // 2
        plan = thirds(n) if th else None
        one = self.prep_against(side)
        if one:
            trim_n = 0
            why_n += (f"; AGAINST the pre-market bias "
                      f"({s['prep'].get('bias')}): all out at the first target, no runner")
        risk_txt = (f"-{OPTION_STOP:.0%} stop risks "
                    f"${_f(q['mid'] * OPTION_STOP * 100 * n, 0)}" if OPTION_STOP else
                    "technical stop (no option-% stop), so the whole premium is "
                    "at risk")
        tname = ("61.8%" if self.reached(spx, self.lv("half", side), side) else "50%") \
            if self.latest else "61.8%"
        self.step(14, now,
                  f"Size: {n} contract(s) ({why_n}) at ${_f(q['mid'] * 100 * n, 0)} "
                  f"premium; {risk_txt}. Plan: "
                  + (f"sell all {n} at {'50%' if th else tname} (against the prep bias)."
                     if one else
                     self._plan_text(plan, n) if th else
                     f"sell {trim_n} at {tname}, {n - trim_n} runner(s) on a rising stop."
                     if trim_n else f"1 contract - stop to entry at {tname}, then it runs "
                     "on a rising stop."))
        entry = round(q["mid"], 2)
        self.step(15, now, f"PAPER BUY {n} x {q.get('symbol') or f'SPXW {strike}{side[0]}'} "
                  f"at the mid ${_f(entry)} (no real order sent).")
        stop_opt = round(entry * (1 - OPTION_STOP), 2) if OPTION_STOP else 0.0
        stop_px = s["prev_close"]
        word = 'below' if side == 'CALL' else 'above'
        e48 = s.get("last_ema48")
        opt_txt = (f"option at ${_f(stop_opt)} (-{OPTION_STOP:.0%}), OR " if OPTION_STOP
                   else "")
        if th:
            self.step(16, now,
                      f"STOP written: a {self.bar} close {word} the 48 EMA"
                      f"{' (now ' + _f(e48) + ')' if e48 is not None else ''}, for every "
                      f"contract, before and after the sales (it moves with the EMA). "
                      f"Targets: 50% {_f(self.lv('half', side))}, 61.8% "
                      f"{_f(self.lv('mid', side))}, +1 ATR {_f(self.lv('full', side))} "
                      f"(runner).")
        else:
            self.step(16, now,
                    f"STOP written: {opt_txt}a {self.bar} close {word} the 48 EMA"
                    f"{' (now ' + _f(e48) + ')' if e48 is not None else ''} - the "
                    f"technical stop - OR a {self.bar} close {word} prev close "
                    f"{_f(stop_px)}. Targets: "
                    + (f"50% {_f(self.lv('half', side))} (trim), then level by level, "
                       if self.latest else "")
                    + f"61.8% {_f(self.lv('mid', side))}, +1 ATR {_f(self.lv('full', side))}.")
        s["trades"].append({
            "side": side, "strike": strike, "symbol": q.get("symbol"),
            "contracts": n, "entry": entry, "entry_at": _t(now),
            "spx_entry": spx, "stop_opt": stop_opt, "trimmed": False,
            "trim_px": None, "exit": None, "exit_at": None, "why": None,
            "pnl": None, "last_mid": entry, "squeeze": bool(sq_good),
            "peak": entry, "spx_stop": None, "spx_stop_name": None,
            "deep": False, "tech_stop": True,
            "ref_ext": (s["day_high"] if side == "CALL" else s["day_low"]),
            "lower_highs": 0, "swing_tc": None, "be_spx": None,
            "ema48_entry": e48,               # the technical stop line at entry
            "one_target": one,                # 3m+Prep: against the bias, no runner
            "plan": plan, "sales": [], "sold_i": 0,   # THIRDS: what to sell where
            "trim_lvl": (("mid" if self.reached(spx, self.lv("half", side), side)
                          else "half") if self.latest else None),
        })
        if th:
            s["trades"][-1]["bar_stop"] = None    # the 48 EMA is the only stop
        s["open"] = len(s["trades"]) - 1
        s["phase"] = "IN_TRADE"
        cl = self.context_line(spx, side)
        if cl:
            self.step(15, now, cl, title="Context at entry")
        if LOWER_HIGH_EXIT:
            hi = "high" if side == "CALL" else "low"
            self.step(16, now, f"SHORT LEASH: needs a {'higher high' if side == 'CALL' else 'lower low'} "
                      f"than the day's {hi} before entry "
                      f"({_f(s['trades'][-1]['ref_ext'])}). 1st failed swing: sell half, "
                      f"stop to breakeven (SPX {_f(spx)}); 2nd: out.",
                      title="Short leash")

    # ── a paper trade the user asked for, outside the rules ──────────────
    def manual_entry(self, now, side: str, spx: float | None, quote, why: str = ""):
        """2026-12-07: "pretend enter a call or put with 1 contract and keep
        track of what we invested and later at the end of day let me know".
        Same strike/size/fill/exit rules as a signal trade; flagged MANUAL."""
        s = self.s
        side = side.upper()
        if s["closed"] or now.time() >= self.cut(dtime(15, 50)):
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
                      f"of prev close {_f(s['prev_close'])}, so that stop is off.")
        # Same for the 48 EMA: a manual trade taken against the ribbon would
        # be stopped by the very next bar.
        e48 = s.get("last_ema48")
        if e48 is not None and not self.past(spx, e48, side):
            tr["tech_stop"] = False
            self.step(16, now, f"Manual trade: SPX {_f(spx)} is on the wrong side "
                      f"of the 48 EMA ({_f(e48)}), so the technical stop is off.")
        if tr.get("bar_stop", s["prev_close"]) is None and not tr["tech_stop"] \
                and not OPTION_STOP:
            tr["stop_opt"] = round(tr["entry"] * (1 - MANUAL_OPTION_STOP), 2)
            self.step(16, now, f"Manual trade with no technical stop: using an "
                      f"option -{MANUAL_OPTION_STOP:.0%} stop (${_f(tr['stop_opt'])}), "
                      f"plus the time stop and 3:55 flat.")
        return True

    @staticmethod
    def _plan_text(plan, n) -> str:
        name = {"half": "50%", "mid": "61.8%"}
        parts = [f"sell {k} at {name[l]}" for l, k in plan if k]
        run = n - sum(k for _, k in plan)
        return (", ".join(parts) + (f", {run} runner(s) to +1 ATR" if run else
                                    " (no runner)")
                + "; stop: a close through the 48 EMA the whole time.")

    def _scale(self, now, spx, quote, q):
        """THIRDS: sell the next slice at each level reached (50%, 61.8%)."""
        tr = self._trade()
        side, plan = tr["side"], tr["plan"]
        name = {"half": "50%", "mid": "61.8%"}
        while tr["sold_i"] < len(plan):
            lvl, k = plan[tr["sold_i"]]
            if not self.reached(spx, self.lv(lvl, side), side):
                return
            tr["sold_i"] += 1
            if not k:
                continue
            mid = q["mid"] if q and q.get("mid") else tr["last_mid"]
            sold = tr.get("trim_n") or 0
            tr["trim_px"] = round(((tr.get("trim_px") or 0) * sold + mid * k) / (sold + k), 4)
            tr["trim_n"] = sold + k
            tr["trimmed"] = True
            if not tr.get("trim_at"):
                tr["trim_at"], tr["spx_trim"] = _t(now), spx
            tr["sales"].append({"lvl": lvl, "n": k, "px": round(mid, 2), "at": _t(now),
                                "spx": spx})
            left = tr["contracts"] - tr["trim_n"]
            self.step(17, now, f"SOLD {k} at {name[lvl]}: SPX {_f(spx)} reached "
                      f"{_f(self.lv(lvl, side))}. Paper-sold at ${_f(mid)} "
                      f"({(mid / tr['entry'] - 1):+.0%}, "
                      f"{_m((mid - tr['entry']) * 100 * k)}). "
                      + (f"{left} left; the stop stays a {self.bar} close through the "
                         f"48 EMA." if left else "All sold."),
                      title=f"Sold at {name[lvl]}")
            if left <= 0:
                self._exit(now, quote, 17, f"ALL SOLD at {name[lvl]}.", q=q)
                return

    # ── steps 16-19 while IN_TRADE ───────────────────────────────────────
    def _trade(self):
        return self.s["trades"][self.s["open"]]

    def _manage_tick(self, now, spx, quote):
        tr = self._trade()
        side = tr["side"]
        q = quote(side, tr["strike"])
        if tr.get("be_spx") is not None and not self.past(spx, tr["be_spx"], side):
            self._exit(now, quote, 16, f"BREAKEVEN STOP: SPX {_f(spx)} back to the "
                       f"entry price {_f(tr['be_spx'])} after a "
                       f"{'lower high' if side == 'CALL' else 'higher low'}.", q=q)
            return
        if q and q.get("mid"):
            tr["last_mid"] = q["mid"]
            if tr["trimmed"] and not self.latest and not tr.get("plan"):
                self._trail(q["mid"])
            if tr["stop_opt"] and q["mid"] <= tr["stop_opt"]:
                if not tr["trimmed"]:
                    why = (f"option hit the -{OPTION_STOP or MANUAL_OPTION_STOP:.0%} "
                           f"stop")
                elif tr["stop_opt"] > tr["entry"] + 0.005:
                    why = (f"runner trailing stop: option fell to ${_f(tr['stop_opt'])}, "
                           f"which locks {tr.get('lock', RUNNER_LOCK):.0%} of its best "
                           f"gain (peak ${_f(tr['peak'])})")
                else:
                    why = "option back to entry after the trim (breakeven stop)"
                self._exit(now, quote, 16, f"STOPPED: {why}.", q=q)
                return
        if (tr["trimmed"] and tr.get("spx_stop") is not None
                and not self.past(spx, tr["spx_stop"], side)):
            self._exit(now, quote, 18, f"RUNNER STOP: SPX {_f(spx)} came back to "
                       f"{tr['spx_stop_name']} {_f(tr['spx_stop'])}.", q=q)
            return
        if tr.get("plan"):
            first = tr["plan"][0][0]
            if tr.get("one_target") and self.reached(spx, self.lv(first, side), side):
                self._exit(now, quote, 17, f"TARGET: SPX {_f(spx)} hit "
                           f"{LADDER_NAME[first]} ({_f(self.lv(first, side))}). Against "
                           f"the pre-market bias, so everything is sold here, no runner "
                           f"(prep, V19 \"more targets on the side the trend favours\").",
                           q=q)
                return
            self._scale(now, spx, quote, q)
            if self.s["open"] is None:
                return
            if self.reached(spx, self.lv("full", side), side):
                self._exit(now, quote, 18, f"RUNNER EXIT: SPX {_f(spx)} reached +1 ATR "
                           f"{_f(self.lv('full', side))}.", q=q)
            return
        if not tr["trimmed"] and self.reached(spx, self.lv(self.trim_level(tr), side), side):
            if tr.get("one_target"):
                self._exit(now, quote, 17, f"TARGET: SPX {_f(spx)} hit "
                           f"{LADDER_NAME[self.trim_level(tr)]} "
                           f"({_f(self.lv(self.trim_level(tr), side))}). Against the "
                           f"pre-market bias, so everything is sold here, no runner "
                           f"(prep, V19 \"more targets on the side the trend favours\").",
                           q=q)
                return
            self._trim(now, spx, q)
        if self.latest and tr["trimmed"]:
            self._ladder(now, spx, side)
        if (not self.latest and tr["trimmed"] and not tr.get("deep")
                and self.reached(spx, self.lv("786", side), side)):
            tr["deep"] = True
            tr["lock"] = RUNNER_LOCK_DEEP
            tr["spx_stop"], tr["spx_stop_name"] = self.lv("mid", side), "61.8%"
            self._trail(tr["last_mid"])
            self.step(16, now, f"STOP RAISED: SPX {_f(spx)} reached 78.6% "
                      f"({_f(self.lv('786', side))}). Runner stop now SPX back to 61.8% "
                      f"({_f(self.lv('mid', side))}), and the option trail keeps "
                      f"{RUNNER_LOCK_DEEP:.0%} of the best gain: stop "
                      f"${_f(tr['stop_opt'])} (peak ${_f(tr['peak'])}).",
                      title="Stop raised")
        if self.reached(spx, self.lv("full", side), side):
            self._exit(now, quote, 18, f"RUNNER EXIT: SPX {_f(spx)} reached +1 ATR "
                       f"{_f(self.lv('full', side))}.", q=q)

    def _ladder(self, now, spx, side):
        """Latest rules: each new level reached moves the runner's SPX stop to
        the level below it. Only ever up (in the trade's favour)."""
        tr = self._trade()
        best = tr.get("best_lvl", LADDER.index(self.trim_level(tr)))
        for i in range(best + 1, len(LADDER) - 1):       # +1 ATR exits instead
            if self.reached(spx, self.lv(LADDER[i], side), side):
                best = i
        if best == tr.get("best_lvl"):
            return
        tr["best_lvl"] = best
        lo = LADDER[best - 1]
        tr["spx_stop"], tr["spx_stop_name"] = self.lv(lo, side), LADDER_NAME[lo]
        if best > LADDER.index(self.trim_level(tr)):
            self.step(16, now, f"STOP RAISED: SPX {_f(spx)} reached "
                      f"{LADDER_NAME[LADDER[best]]} ({_f(self.lv(LADDER[best], side))}). "
                      f"Runner stop now SPX back to {LADDER_NAME[lo]} "
                      f"({_f(tr['spx_stop'])}): level by level (Saty, V18 / V24).",
                      title="Stop raised")

    def _trail(self, mid):
        """Ratchet the runner's option stop: never down, never below entry."""
        tr = self._trade()
        tr["peak"] = max(tr.get("peak") or tr["entry"], mid)
        lock = tr.get("lock", RUNNER_LOCK)
        trail = round(tr["entry"] + lock * (tr["peak"] - tr["entry"]), 2)
        tr["stop_opt"] = max(tr["stop_opt"], tr["entry"], trail)

    def _trim(self, now, spx, q):
        tr = self._trade()
        side = tr["side"]
        tr["trimmed"] = True
        mid = q["mid"] if q and q.get("mid") else tr["last_mid"]
        tr["lock"] = RUNNER_LOCK
        tr["spx_stop"], tr["spx_stop_name"] = self.lv("gg", side), "38.2% (Golden Gate)"
        if self.latest:
            tr["stop_opt"] = 0.0
            tl = self.trim_level(tr)
            tr["best_lvl"] = LADDER.index(tl)
            lo = LADDER[LADDER.index(tl) - 1]
            tr["spx_stop"], tr["spx_stop_name"] = self.lv(lo, side), LADDER_NAME[lo]
            plan = (f"Runner stops are market levels only: SPX back to {LADDER_NAME[lo]} "
                    f"{_f(tr['spx_stop'])} now, and each new level reached moves it "
                    f"to the level below (61.8% -> 50%, 78.6% -> 61.8%); or a "
                    f"{self.bar} close through the 21 EMA (the bottom of the 13-21 zone). "
                    f"+1 ATR {_f(self.lv('full', side))} sells the rest.")
            what = "50%" if tl == "half" else "61.8%"
        else:
            what = "61.8%"
        if not self.latest:
            tr["stop_opt"] = max(tr["stop_opt"], tr["entry"])
            self._trail(mid)
            plan = (f"Runner stop from here only moves UP: option trail "
                f"${_f(tr['stop_opt'])} (keeps {RUNNER_LOCK:.0%} of the best gain, "
                f"never below entry ${_f(tr['entry'])}), SPX back to 38.2% "
                f"{_f(tr['spx_stop'])}, or a {self.bar} close through the 21 EMA. "
                f"At 78.6% it tightens; +1 ATR {_f(self.lv('full', side))} sells the rest.")
        if tr.get("trim_n"):
            self.step(17, now, f"{what} HIT: SPX {_f(spx)}, option ${_f(mid)}. Half was "
                      f"already sold at the lower high, so the rest are runners now. "
                      + plan)
            return
        if tr["contracts"] >= 2:
            half = tr["contracts"] // 2
            tr["trim_px"], tr["trim_n"] = mid, half
            tr["trim_at"], tr["spx_trim"] = _t(now), spx
            self.step(17, now, f"TRIM: SPX {_f(spx)} hit {what}. Paper-sold {half} of "
                      f"{tr['contracts']} at ${_f(mid)} ({(mid / tr['entry'] - 1):+.0%}, "
                      f"{_m((mid - tr['entry']) * 100 * half)} banked). "
                      f"{tr['contracts'] - half} runner(s) left. " + plan)
        else:
            self.step(17, now,
                      f"{what} HIT: SPX {_f(spx)}, option ${_f(mid)} "
                      f"({(mid / tr['entry'] - 1):+.0%}). 1 contract can't be halved, "
                      f"so it becomes the runner. " + plan)

    def _swing_check(self, now, quote, c) -> bool:
        """Saty's lower-high rule on CLOSED bars. True if the trade was closed."""
        s = self.s
        tr = self._trade()
        side = tr["side"]
        hl = s.get("hl") or []
        if len(hl) < 3 or tr.get("ref_ext") is None:
            return False
        a, m, b = hl[-3], hl[-2], hl[-1]
        if (datetime.fromisoformat(m["tc"]) <= datetime.fromisoformat(tr["entry_at"])
                or m["tc"] == tr.get("swing_tc")):
            return False                      # swing bar must close after entry
        if side == "CALL":
            if not (m["h"] > a["h"] and m["h"] > b["h"]):
                return False
            v, better = m["h"], m["h"] > tr["ref_ext"]
        else:
            if not (m["l"] < a["l"] and m["l"] < b["l"]):
                return False
            v, better = m["l"], m["l"] < tr["ref_ext"]
        tr["swing_tc"] = m["tc"]
        word = "high" if side == "CALL" else "low"
        if better:
            prev, tr["ref_ext"], tr["lower_highs"] = tr["ref_ext"], v, 0
            self.step(16, now, f"{'HIGHER HIGH' if side == 'CALL' else 'LOWER LOW'}: "
                      f"swing {word} {_f(v)} beat {_f(prev)}. Trade healthy.",
                      title="Swing")
            return False
        tr["lower_highs"] += 1
        n_lh = tr["lower_highs"]
        name = "LOWER HIGH" if side == "CALL" else "HIGHER LOW"
        if n_lh >= LOWER_HIGH_EXIT_AFTER:
            self._exit(now, quote, 16, f"EXIT on the 2nd {name}: swing {word} {_f(v)} "
                       f"did not beat {_f(tr['ref_ext'])} (Saty: \"exit on 2nd lower "
                       f"high\"). {self.bar} close {_f(c)}.")
            return True
        q = quote(side, tr["strike"]) if quote else None
        mid = (q or {}).get("mid") or tr.get("last_mid") or tr["entry"]
        sold = ""
        if not tr["trimmed"] and not tr.get("trim_n") and tr["contracts"] >= 2:
            half = tr["contracts"] // 2
            tr["trim_px"], tr["trim_n"] = round(mid, 2), half
            tr["trim_at"], tr["spx_trim"] = _t(now), s.get("last_spx")
            sold = (f" Paper-sold {half} of {tr['contracts']} at ${_f(mid)} "
                    f"({(mid / tr['entry'] - 1):+.0%}, "
                    f"{_m((mid - tr['entry']) * 100 * half)}).")
        tr["be_spx"] = tr["spx_entry"]
        self.step(16, now, f"1st {name}: swing {word} {_f(v)} did not beat "
                  f"{_f(tr['ref_ext'])}.{sold} Stop now breakeven: SPX back to entry "
                  f"{_f(tr['spx_entry'])} closes the rest; a 2nd {name.lower()} exits.",
                  title="Lower high")
        return False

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
        e48 = rib.get(TECH_STOP_EMA) if rib else None
        if tr.get("tech_stop") and e48 is not None and not self.past(c, e48, side):
            self._exit(now, quote, 16, f"STOPPED (technical): {self.bar} close {_f(c)} "
                       f"through the 48 EMA ({_f(e48)}).")
            return
        if tr["trimmed"] and not tr.get("plan") and rib and not self.past(c, rib["ema21"], side):
            self._exit(now, quote, 18, f"RUNNER EXIT: {self.bar} close {_f(c)} through "
                       f"the 21 EMA ({_f(rib['ema21'])}).")
            return
        if LOWER_HIGH_EXIT and self._swing_check(now, quote, c):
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
        if tr["trimmed"] and not tr.get("plan"):
            if tr["stop_opt"] > tr["entry"] + 0.005:
                return f"PROFIT (locked: runner stop ${_f(tr['stop_opt'])})"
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
        if tr.get("plan"):                       # THIRDS: one stop, the 48 EMA
            left = tr["contracts"] - (tr.get("trim_n") or 0)
            nxt = [l for l, _ in tr["plan"][tr["sold_i"]:]] + ["full"]
            name = {"half": "50%", "mid": "61.8%", "full": "+1 ATR"}
            e48 = rib[TECH_STOP_EMA] if rib else None
            lines[0] = (f"HOLDING {side} {tr['strike']} for {mins} min, {left} of "
                        f"{tr['contracts']} left. SPX {_f(spx)}, option ${_f(mid)} vs "
                        f"entry ${_f(tr['entry'])} ({(mid / tr['entry'] - 1):+.0%}). "
                        f"Leaning {lean}.")
            lines.append(f"      next: {name[nxt[0]]} {_f(self.lv(nxt[0], side))} "
                         f"({_f((self.lv(nxt[0], side) - spx) * sgn, 1)} pts); stop: a "
                         f"{self.bar} close through the 48 EMA "
                         + (f"({_f(e48)}, {_f((spx - e48) * sgn, 1)} pts away)." if e48
                            is not None else "(?)."))
        elif not tr["trimmed"]:
            lines.append(f"      {_f(to_mid, 1)} pts to 61.8% ({_f(self.lv('mid', side))}); "
                         f"{_f(to_stop, 1)} pts above the prev-close stop "
                         f"({_f(s['prev_close'])}); technical stop: a {self.bar} close "
                         f"through the 48 EMA ({_f(rib[TECH_STOP_EMA]) if rib else '?'}"
                         f"{', ' + _f((spx - rib[TECH_STOP_EMA]) * sgn, 1) + ' pts away' if rib else ''})"
                         + (f"; option stop ${_f(tr['stop_opt'])}." if tr['stop_opt'] else "."))
            if self.past(spx, self.lv("gg", side), side):
                odds = GG_FINISH_BY_HOUR.get(now.hour)
                if odds:
                    lines.append(f"      Past the Golden Gate: historically about "
                                 f"{odds:.0%} of crosses at this hour reach 61.8% "
                                 f"the same day (playbook p. 19).")
        else:
            lines.append(f"      {_f(to_full, 1)} pts to +1 ATR ({_f(self.lv('full', side))}); "
                         f"runner stops: option ${_f(tr['stop_opt'])} (peak "
                         f"${_f(tr.get('peak') or mid)}), SPX back to "
                         f"{tr.get('spx_stop_name') or '?'} "
                         f"{_f(tr['spx_stop']) if tr.get('spx_stop') else ''}, or a "
                         f"{self.bar} close through the 21 EMA "
                         f"({_f(rib['ema21']) if rib else '?'}).")
        cl = self.context_line(spx, side)
        if cl:
            lines.append("      " + cl)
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
        tr.update(exit=px, exit_at=_t(now), why=why, pnl=round(pnl, 2),
                  spx_exit=s.get("last_spx"))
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
