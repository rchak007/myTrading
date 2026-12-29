#!/usr/bin/env python3
"""
saty_bot.py
===========
SPX 0DTE PAPER-TRADING bot: Saty ATR Levels + Pivot Ribbon + Volume Stack,
run from before the open to after the close on Pi 1, emailing every step.

    .venv/bin/python saty_bot.py            # the session (started by the ops poller)
    .venv/bin/python saty_bot.py --check    # print today's map, ribbon and an ATM quote; no email
    .venv/bin/python saty_bot.py --preview  # run the session but print emails instead of sending
    .venv/bin/python saty_bot.py --bar 3    # the same bot on 3-minute bars
    .venv/bin/python saty_bot.py --bar 3 --warp 10   # TIME WARP: 3-min candles,
                                                     # 10-min ribbon (3rd bot)

TWO BOTS, ONE CODE (2026-12-10). The user runs a 10-min and a 3-min bot side
by side. `--bar` is the only difference; each run is its own process with its
own state folder, lock, done-marker and email thread:
    10-min  ~/.local/state/myTrading/saty/      "[from SATY TRADING - 10 MIN] - Thu Dec 10"
     3-min  ~/.local/state/myTrading/saty-3m/   "[from SATY TRADING - 3 MIN] - Thu Dec 10"
A THIRD (2026-12-16): `--bar 3 --warp 10`, Saty's TIME WARP - 3-min candles
for the trigger close, the pullback touch and the stop closes, but the whole
ribbon (8/13/21/48 EMA, stacked, fanned) from COMPLETED 10-min bars:
    3m/10m  ~/.local/state/myTrading/saty-3m-tw10/  "[from SATY TRADING - 3m/10m TIME WARP] - ..."
Schwab's price history has no 3-minute bars (minute frequency is 1, 5, 10, 15
or 30 only), so the 3-min bot fetches 1-minute bars and rolls them up
(`rollup`), aligned to the 9:30 open like the chart.

PAPER ONLY. It reads Schwab market data ($SPX, $VIX, SPY bars, the SPXW
chain) and never calls an order endpoint. Schwab has no paper API, so a
"fill" is the mid price written to a log.

WHERE THINGS GO (all under ~/.local/state/myTrading/saty/)
    state-YYYY-MM-DD.json   the engine's whole state, saved every tick: a
                            restart mid-trade resumes, it does not re-enter
    done-YYYY-MM-DD         written after the close so the poller won't relaunch
    trades.csv              one row per paper trade, appended, never rewritten
    bars-YYYY-MM-DD.csv     one row per bar (10- or 3-min): OHLC, 8/13/21/48 EMA, fan,
                            ATR used, and what the bot decided (or why it
                            waited); attached to the end-of-day email
    bot.log                 everything printed
    disabled                if present, the poller won't start the bot (saty_off)
    SATY-BOT-JOURNAL        (Google Sheet, 2026-12-24) key events per bot per month:
                            steps, 30-min checkpoints, levels reached, trades, day
                            end. saty_journal.py; ID set with saty_journal_id

HOW IT STARTS. Pi 1's ops poller runs every minute; on weekdays between 06:00
and 12:55 PT it launches this detached under its own flock unless today's
done-marker exists or the bot is disabled. So no crontab edit and no Pi 1
login: `git_pull` is enough. A crash is retried by the next poll.

THE TIMING
    * the bars are refetched ~20 s after each bar boundary (10 or 3 min)
      and only CLOSED bars are fed to the engine
    * every 30 s: an SPX quote (and the option quote while a trade is open)
      drives the stops, the 61.8% trim, the +1 ATR exit and 3:55 flat
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import saty_levels as sl                                   # noqa: E402
import ttm_squeeze                                         # noqa: E402
import phase_oscillator                                    # noqa: E402
from saty_engine import Engine, FAN_MIN_ATR                # noqa: E402

ET = ZoneInfo("America/New_York")
PT = ZoneInfo("America/Los_Angeles")
STATE_BASE = Path(os.getenv("MYTRADING_STATE_DIR",
                            Path.home() / ".local" / "state" / "myTrading"))
BARS = (10, 3)                 # the bots that run; 10 is the original
SCHWAB_MINUTES = (1, 5, 10, 15, 30)
TICK_S = 30


WARPS = {3: (10,)}             # TIME WARP pairs allowed: 3-min candles + 10-min ribbon


def state_dir_for(bar_min: int, warp: int | None = None, wr: bool = False,
                  prep: bool = False) -> Path:
    """10-min keeps the original folder so its history (trades.csv) carries on."""
    if prep:
        return STATE_BASE / f"saty-{bar_min}m-prep"
    if wr:
        return STATE_BASE / f"saty-{bar_min}m-wr"
    if warp:
        return STATE_BASE / f"saty-{bar_min}m-tw{warp}"
    return STATE_BASE / ("saty" if bar_min == 10 else f"saty-{bar_min}m")


BAR_MIN = 10
WARP_MIN: int | None = None    # Time Warp: the ribbon's bar length (None = BAR_MIN)
WR = False                     # Wave Rider paper bot (wave_rider.py), 3-min only
PREP = False                   # 3m+Prep paper bot (saty_prep.py), 3-min only, NEVER live
STATE_DIR = state_dir_for(BAR_MIN)


def configure(bar_min: int, warp: int | None = None, wr: bool = False,
              prep: bool = False):
    """Point this module at one bot. Called once, before anything else."""
    global BAR_MIN, WARP_MIN, STATE_DIR, WR, PREP
    if bar_min not in BARS:
        raise ValueError(f"bar must be one of {BARS}, not {bar_min}")
    if warp and warp not in WARPS.get(bar_min, ()):
        raise ValueError(f"Time Warp {bar_min}/{warp} is not one of {WARPS}")
    if wr and (bar_min != 3 or warp):
        raise ValueError("Wave Rider runs on 3-min bars only, without Time Warp")
    if prep and (bar_min != 3 or warp or wr):
        raise ValueError("3m+Prep runs on 3-min bars only, without Time Warp or Wave Rider")
    BAR_MIN, WARP_MIN, WR, PREP = bar_min, (warp or None), bool(wr), bool(prep)
    STATE_DIR = state_dir_for(bar_min, warp, wr, prep)


def bar_label() -> str:
    return f"{BAR_MIN}-min"


def bot_name() -> str:
    """For subjects: "10 MIN", "3 MIN", "3m/10m TIME WARP", "3m+PREP"."""
    if PREP:
        return f"{BAR_MIN}m+PREP"
    if WARP_MIN:
        return f"{BAR_MIN}m/{WARP_MIN}m TIME WARP"
    # User, 2026-12-28: "3m is live bot can you send the subject also as LIVE?"
    # Only while saty_live is armed, so the subject never claims real orders
    # that aren't being sent.
    return f"{BAR_MIN} MIN" + (" LIVE" if live_armed() else "")


def live_armed() -> bool:
    """The 3-min bot with saty_live armed (saty_live_on): real SPY orders."""
    if BAR_MIN != 3 or WARP_MIN or WR or PREP:
        return False
    try:
        import saty_live
        return bool(saty_live.armed(STATE_DIR))
    except Exception:                                    # noqa: BLE001
        return False


def ribbon_for(b: dict, closed: list[dict], warp_closed: list[dict] | None):
    """The ribbon the engine sees at bar `b`: its own bars, or - Time Warp -
    the higher bars that had CLOSED by the time `b` closed, against b's close."""
    if WARP_MIN:
        end = b["t"] + timedelta(minutes=BAR_MIN)
        hi = [x["close"] for x in (warp_closed or [])
              if x["t"] + timedelta(minutes=WARP_MIN) <= end]
        return sl.warp_ribbon(hi, b["close"])
    return sl.ribbon([x["close"] for x in closed if x["t"] <= b["t"]])


def warp_bars(mkt, now) -> list[dict] | None:
    """Time Warp only: the higher time frame's closed SPX bars."""
    if not WARP_MIN:
        return None
    return [x for x in mkt.candles("$SPX", minutes=WARP_MIN, days=10)
            if x["t"] + timedelta(minutes=WARP_MIN) <= now]


def rollup(bars: list[dict], minutes: int, now: datetime | None = None) -> list[dict]:
    """1-minute bars -> `minutes`-minute bars, aligned to clock multiples
    (9:30, 9:33, ... for 3; the open is a multiple of 3, 5 and 10).

    A bucket whose last minute has not arrived yet is dropped when it is the
    newest one, so a half-built bar is never fed to the engine as closed; the
    runner refetches on its next tick."""
    out: list[dict] = []
    for b in bars:
        t = b["t"]
        start = t.replace(minute=(t.minute // minutes) * minutes, second=0, microsecond=0)
        if out and out[-1]["t"] == start:
            o = out[-1]
            o["high"] = max(o["high"], b["high"])
            o["low"] = min(o["low"], b["low"])
            o["close"] = b["close"]
            o["volume"] += b["volume"]
            o["_last"] = t
        else:
            out.append({"t": start, "open": b["open"], "high": b["high"],
                        "low": b["low"], "close": b["close"],
                        "volume": b["volume"], "_last": t})
    if out:
        last = out[-1]
        complete = last["_last"] >= last["t"] + timedelta(minutes=minutes - 1)
        if not complete and (now is None or now < last["t"] + timedelta(minutes=minutes + 2)):
            out.pop()
    for o in out:
        o.pop("_last", None)
    return out
BAR_SETTLE_S = 20
OPEN, CLOSE = dtime(9, 30), dtime(16, 0)
# NYSE early closes (1:00 PM ET), only the fallback when Schwab's market-
# hours read fails. Schwab's answer comes first every day.
EARLY_CLOSES = {"2026-11-27", "2026-12-24", "2027-11-26",
                "2028-07-03", "2028-11-24"}
NO_SESSION_BY = dtime(10, 30)  # bars come back, none for today by then -> holiday
HOLIDAY_TEXT = "No SPX session today (holiday or data outage). Done."


def now_et() -> datetime:
    return datetime.now(ET)


def log(msg: str):
    stamp = datetime.now(PT).strftime("%Y-%m-%d %H:%M:%S %Z")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        with (STATE_DIR / "bot.log").open("a") as f:
            f.write(line + "\n")
    except OSError:
        pass


# ── Schwab data ─────────────────────────────────────────────────────────
class Market:
    """Thin read-only wrapper. Every method returns None/[] on failure and
    logs; the loop treats a miss as 'try again next tick'."""

    def __init__(self):
        import jobStocksSignals as job
        from stocks_orders import _raw_client
        self.wrapper = job.get_schwab_client()
        self.raw = _raw_client(self.wrapper)

    def candles(self, symbol: str, *, minutes: int | None, days: int,
                ext: bool = False) -> list[dict]:
        # endDate MUST be given: without it Schwab ends the series at the
        # PREVIOUS business day's close, so today's bars never show up
        # (2026-12-07: the bot saw no bars and called it a holiday). Same
        # finding and same epoch-ms form as order_engine.py's daily fetch.
        end = int(time.time() * 1000)
        fetch = minutes if (not minutes or minutes in SCHWAB_MINUTES) else 1
        try:
            if minutes:
                r = self.raw.price_history(symbol, periodType="day", period=days,
                                           frequencyType="minute", frequency=fetch,
                                           endDate=end, needExtendedHoursData=ext)
            else:
                r = self.raw.price_history(symbol, periodType="year", period=1,
                                           frequencyType="daily", frequency=1,
                                           endDate=end)
            body = r.json() if hasattr(r, "json") else r
            out = []
            for c in (body or {}).get("candles") or []:
                out.append({"t": datetime.fromtimestamp(c["datetime"] / 1000, ET),
                            "open": float(c["open"]), "high": float(c["high"]),
                            "low": float(c["low"]), "close": float(c["close"]),
                            "volume": float(c.get("volume") or 0)})
            if minutes and fetch != minutes:
                out = rollup(out, minutes, now_et())
            if not minutes:                  # Schwab's fake weekend daily bar
                out = sl.drop_phantom_bars(out)
            return out
        except Exception as e:                           # noqa: BLE001
            log(f"price_history {symbol} failed: {type(e).__name__}: {e}")
            return []

    def close_at(self, day: date) -> tuple[str | None, str]:
        """Today's real regular-session close, "HH:MM" ET, from Schwab's
        market hours (equity). (None, why) when it can't be read."""
        try:
            fn = next((getattr(self.raw, n) for n in ("market_hours", "get_market_hours")
                       if callable(getattr(self.raw, n, None))), None)
            if fn is None:
                return None, "no market-hours call on the Schwab client"
            r = fn(["equity"], date=day.isoformat())
            body = r.json() if hasattr(r, "json") else r
            return session_close(body, day)
        except Exception as e:                           # noqa: BLE001
            return None, f"market hours failed: {type(e).__name__}: {e}"

    def last(self, symbol: str) -> float | None:
        from schwab_quotes import fetch_quotes, extract_price
        q = fetch_quotes(self.wrapper, [symbol], log=log)
        entry = q.get(symbol) or q.get(symbol.upper())
        if not entry:
            return None
        px, _ = extract_price(entry)
        return px

    def option(self, side: str, strike: int, day: date,
               root: str = "$SPX", prefix: str = "SPXW") -> dict | None:
        """Today's SPXW contract at exactly this strike: bid/ask/mid.
        root/prefix pick another underlying (SPY for saty_live)."""
        import option_chain as oc
        try:
            fn = next((getattr(self.raw, n) for n in
                       ("option_chains", "option_chain", "optionChains", "chains")
                       if callable(getattr(self.raw, n, None))), None)
            if fn is None:
                log("no option-chain method on this schwabdev client")
                return None
            r = fn(root, contractType=side, strike=strike,
                   fromDate=day.isoformat(), toDate=day.isoformat())
            body = r.json() if hasattr(r, "json") else r
            chain = oc.parse_chain(body or {})
        except Exception as e:                           # noqa: BLE001
            log(f"option chain {side} {strike} failed: {type(e).__name__}: {e}")
            return None
        right = side[0]
        for c in chain["contracts"]:
            if (c["right"] == right and c["expiry"] == day.isoformat()
                    and abs((c["strike"] or 0) - strike) < 0.01
                    and c["symbol"].replace(" ", "").startswith(prefix)
                    and c["bid"] is not None and c["ask"]):
                return {"symbol": c["symbol"].strip(), "bid": c["bid"],
                        "ask": c["ask"], "mid": (c["bid"] + c["ask"]) / 2,
                        "strike": c["strike"]}
        return None

    def spy_option(self, side: str, day: date, strike=None) -> dict | None:
        """Today's SPY contract: at `strike`, or nearest SPY's price ($1)."""
        if strike is None:
            px = self.last("SPY")
            if not px:
                return None
            strike = int(round(px))
        return self.option(side, strike, day, root="SPY", prefix="SPY")


# ── premarket inputs ────────────────────────────────────────────────────
def context_at_open(mkt: Market, day: date) -> dict:
    """Phase A context (log only): prior day high/low (SPX daily) and the
    overnight / pre-market high and low (SPY with extended hours - Schwab
    gives 4-8 PM and 7-9:30 AM ET - converted to SPX by the prior close
    ratio). Never raises; missing pieces are just left out."""
    ctx: dict = {}
    try:
        daily = [b for b in mkt.candles("$SPX", minutes=None, days=0)
                 if b["t"].date() < day]
        spy_d = [b for b in mkt.candles("SPY", minutes=None, days=0)
                 if b["t"].date() < day]
        if daily:
            ctx["pd_high"], ctx["pd_low"] = daily[-1]["high"], daily[-1]["low"]
        ratio = (daily[-1]["close"] / spy_d[-1]["close"]) if daily and spy_d else None
        prev = daily[-1]["t"].date() if daily else None
        ext = mkt.candles("SPY", minutes=1, days=3, ext=True)
        night = [b for b in ext if prev and (
            (b["t"].date() == prev and b["t"].time() >= CLOSE) or
            (b["t"].date() == day and b["t"].time() < OPEN))]
        if night and ratio:
            ctx["on_high"] = round(max(b["high"] for b in night) * ratio, 2)
            ctx["on_low"] = round(min(b["low"] for b in night) * ratio, 2)
        ctx["vix_now"] = ctx["vix_open"] = mkt.last("$VIX")
    except Exception as e:                               # noqa: BLE001
        log(f"context lookup failed: {type(e).__name__}: {e}")
    return ctx


def vwap_spx(spy_bars: dict, upto: datetime, day: date, ratio: float | None):
    """Session VWAP from SPY bars (SPX has no volume), in SPX points."""
    num = vol = 0.0
    for t, b in spy_bars.items():
        if t.date() == day and OPEN <= t.time() and t <= upto:
            v = float(b.get("volume") or 0)
            num += (b["high"] + b["low"] + b["close"]) / 3 * v
            vol += v
    if not vol or not ratio:
        return None
    return round(num / vol * ratio, 2)


def news_for(day: date) -> tuple[list[str], str]:
    """Official calendars (saty_news.py): FOMC from federalreserve.gov,
    CPI/PPI/jobs/PCE/GDP from FRED. Never raises."""
    try:
        import saty_news
        return saty_news.news_today(day, log=log)
    except Exception as e:                               # noqa: BLE001
        log(f"news lookup failed: {type(e).__name__}: {e}")
        return [], "COULD NOT CHECK the news calendars"


def previous_half_size(day: date) -> bool:
    files = sorted(p for p in STATE_DIR.glob("state-*.json")
                   if p.stem[6:] < day.isoformat())
    if not files:
        return False
    try:
        return bool(json.loads(files[-1].read_text())["engine"].get("half_size"))
    except Exception:                                    # noqa: BLE001
        return False


def build_map(mkt: Market, day: date):
    daily = [b for b in mkt.candles("$SPX", minutes=None, days=0)
             if b["t"].date() < day]
    lv = sl.atr_levels(daily)
    vix_daily = [b for b in mkt.candles("$VIX", minutes=None, days=0)
                 if b["t"].date() < day]
    vix = vix_daily[-1]["close"] if vix_daily else None
    return lv, vix, (daily[-1]["t"].date() if daily else None)


# ── email rendering ─────────────────────────────────────────────────────
STEP_TITLES = {
    1: "Map", 2: "VIX & size", 3: "News", 4: "Watching", 5: "Trigger",
    6: "Ribbon agrees", 7: "Ribbon fanned", 8: "ATR used", 9: "Risk rules",
    10: "SPY volume", 11: "Pullback", 12: "Cancel / skip", 13: "Strike",
    14: "Size", 15: "Paper buy", 16: "Stop", 17: "Trim / 61.8%",
    18: "Runner exit", 19: "Time stop", 20: "Flat 3:55", 21: "Log", 22: "Done",
}


def _hm(iso: str) -> str:
    t = datetime.fromisoformat(iso)
    return f"{t.astimezone(ET):%H:%M} ET / {t.astimezone(PT):%H:%M} PT"


def subject_for(day: str) -> str:
    """User, 2026-12-10: "[from SATY TRADING - 10 MIN] - Thu Dec 10", and the
    same with 3 MIN for the second bot. Each bot's day is one Gmail thread."""
    return f"[from SATY TRADING - {bot_name()}] - {datetime.fromisoformat(day):%a %b %d}"


def render(state: dict) -> tuple[str, str]:
    steps = state["steps"]
    day = state["date"]
    latest = steps[-1]
    subject = subject_for(day)
    head = (f"LATEST: Step {latest['n']} ({latest.get('title') or STEP_TITLES.get(latest['n'], '')}) "
            f"at {_hm(latest['at'])}\n{latest['text']}\n")
    L = state["levels"]
    card = ""
    if L:
        card = (f"\nTODAY'S MAP  prev close {state['prev_close']:,.2f} | ATR "
                f"{state['atr']:,.2f} | VIX {state['vix']:,.2f}\n"
                f"  CALL trigger {L['trigger'][0]:,.2f}  GG {L['gg'][0]:,.2f}  "
                f"61.8% {L['mid'][0]:,.2f}  +1 ATR {L['full'][0]:,.2f}\n"
                f"  PUT  trigger {L['trigger'][1]:,.2f}  GG {L['gg'][1]:,.2f}  "
                f"61.8% {L['mid'][1]:,.2f}  -1 ATR {L['full'][1]:,.2f}\n"
                f"  Phase now: {state['phase']}\n"
                + (f"  TIME WARP: {BAR_MIN}-min candles, ribbon from {WARP_MIN}-min bars\n"
                   f"  RULES: SATY LATEST (8-13 entry, next-level strike, 50% trim, "
                   f"level-by-level runner)\n" if WARP_MIN else ""))
    lines = ["", "ALL STEPS SO FAR", "-" * 60]
    for s in steps:
        lines.append(f"Step {s['n']:>2} {s.get('title') or STEP_TITLES.get(s['n'], ''):<14} "
                     f"{_hm(s['at'])}")
        lines.append(f"      {s['text']}")
    foot = ("\n\nPAPER TRADING ONLY - no real orders are sent. "
            "Education only, not financial advice.")
    return subject, head + card + "\n".join(lines) + foot


# What each step must meet, in plain words - the RULE column of the HTML table.
# The user asked 2026-12-07 for "a table ... step number in the first column,
# second column the description of everything that has to meet ... then the
# current state and whether it is a pass or not".
STEP_RULES = {
    1: "Levels = prev close ± ATR: trigger 23.6%, Golden Gate 38.2%, 61.8%, ±1 ATR",
    2: "Expected move = SPX × VIX ÷ 16. Half size if VIX ≥ 28 (normal again below 24)",
    3: "FOMC / CPI / PPI / jobs / PCE / GDP / Retail Sales / PMI today → half size, no entries near it",
    4: "From 9:45 ET, watch both triggers",
    5: "A {bar} bar CLOSES above the CALL trigger or below the PUT trigger",
    6: "CALL: close ≥ 8 ≥ 21 ≥ 48 EMA. PUT: close ≤ 8 ≤ 21 ≤ 48 EMA (Pro ribbon)",
    7: "Stacked for 3 bars AND 8-to-48 EMA gap ≥ 3% of ATR",
    8: "Day's range used < 70% of ATR",
    9: "Trade/loss limit per day (OFF while paper trading; live = 2 trades / 2 losses)",
    10: "SPY buyers vs sellers - logged only. TTM Squeeze on our side → 4 contracts (never blocks)",
    11: "Wait for SPX to come back to the 8 EMA (±10% ATR) while still past the trigger: enter on the touch, no close needed",
    12: "Skip if 6-9 fail. Cancel if back inside the box, fast cloud flips, or it runs to 61.8% first",
    13: "Nearest $5 SPXW strike, expiring today",
    14: "2 contracts; 4 if the TTM Squeeze is on our side (fired ≤5 bars ago, or 3+ red dots, histogram building our way). Half size halves it",
    15: "Paper buy at the mid",
    16: "Stops: a {bar} close through the 48 EMA (the technical stop) or back through prev close",
    17: "SPX reaches 61.8% → sell half; the rest are runners, stop to entry or better",
    18: "Runner stop only moves up: option keeps 50% of its best gain (70% after 78.6%), SPX back to 38.2% (61.8% after 78.6%), or a {bar} close through the 21 EMA. Sell the rest at ±1 ATR",
    19: "60 min in, not trimmed, not in profit → exit",
    20: "No new entries after 3:00 PM. Anything open is sold at 3:55 ET",
    21: "Each trade's P&L and the running paper total",
    22: "Session over",
}
TITLE_RULES = {
    "Holding": "Posted when the open trade flips between profit and loss",
    "Stop raised": "SPX reached 78.6%: the runner stop tightens",
    "LIVE SPY": "REAL order (saty_live.py): 2 SPY 0DTE contracts, same side as the paper trade; 1 out when it trims at 61.8%, the rest on its exit",
    "TTM Squeeze": "Squeeze on our side at the trigger → 4 contracts instead of 2",
    "Restarted": "-",
    "Context": "Log only, never blocks: overnight / pre-market high-low, prior day high-low, VIX",
    "Context at entry": "Log only: VWAP, 3-min PO, nearest resistance / support, VIX vs its open",
    "Swing": "Log only: swing highs / lows after entry",
    "Prep": "3m+Prep only: pre-market bias (SPY 10-min ribbon) + VIX pivot (Saty V19). "
            "CALL needs VIX below the pivot, PUT above; against the bias → sell all at 50%",
}
# THIRDS exits (user 2026-12-28): the 10m, 3m and 3m+Prep bots. Time Warp keeps
# the rules above.
THIRDS_RULES = {
    10: "SPY buyers vs sellers - logged only. TTM Squeeze on our side → 6 contracts (never blocks)",
    14: "3 contracts; 6 if the TTM Squeeze is on our side. Half size → 2",
    16: "The only stop: a {bar} close through the 48 EMA (dynamic, it moves with the EMA)",
    17: "Sell 1 at 50%, 1 at 61.8%; the last one is the runner",
    18: "Runner: sold at ±1 ATR, or the 48 EMA close stop",
}
THIRDS_TITLE_RULES = {
    "LIVE SPY": "REAL order (saty_live.py): 3 SPY 0DTE contracts, same side as the paper trade; 1 out at 50%, 1 at 61.8%, the runner on its exit",
    "TTM Squeeze": "Squeeze on our side at the trigger → 6 contracts instead of 3",
}

GREEN, RED, AMBER, BLUE, GREY = "#1e8e3e", "#d93025", "#e37400", "#1a73e8", "#5f6368"


BADGE_EMOJI = {
    "PASS": "✅", "FAIL": "❌", "SETUP OK": "🎯", "ENTRY": "🚀", "BOUGHT": "🛒",
    "EXIT": "🚪", "LOCKED": "🔒", "TRIM": "✂️", "SKIPPED": "⏭️", "CANCELLED": "🚫",
    "STOPPED": "🛑", "HALF SIZE": "⚠️", "RETRY": "🔁", "RESTART": "🔄",
    "REFUSED": "⛔", "MANUAL": "✋", "HOLDING": "⏳", "TRIGGER": "⚡",
    "INFO": "ℹ️", "SET": "🗺️", "NORMAL": "👍", "CLEAR": "☀️", "CHECK": "⚠️",
    "WATCHING": "👀", "DONE": "🏁", "OK": "✔️",
}


def badge_text(label: str, colour: str) -> str:
    """The badge as shown: emoji + label (user, 2026-12-08: "feel free to
    put nice emoji"). SOLD: money bag on a profit, down chart on a loss."""
    if label == "SOLD":
        return ("💰 " if colour == GREEN else "📉 ") + label
    e = BADGE_EMOJI.get(label)
    return f"{e} {label}" if e else label


def _verdict(step: dict) -> tuple[str, str, str]:
    """(label, colour, text with any leading PASS/FAIL removed)."""
    t = step["text"].strip()
    for word, colour in (("PASS", GREEN), ("FAIL", RED)):
        if t.startswith(word):
            return word, colour, t[len(word):].strip()
    up = t.upper()
    # Every exit (stop, runner, time stop, 3:55 flat) goes through one
    # "PAPER SELL ... P&L +$290" line: SOLD, green on a profit, red on a
    # loss (user, 2026-12-08).
    sold = re.search(r"PAPER SELL.*?P&L ([+-])\$", t, re.S)
    if sold:
        return "SOLD", (GREEN if sold.group(1) == "+" else RED), t
    table = [
        ("SETUP OK", "SETUP OK", BLUE), ("PULLBACK", "ENTRY", GREEN),
        ("🔴 LIVE SPY", "LIVE", RED), ("PAPER BUY", "BOUGHT", GREEN), ("RUNNER EXIT", "EXIT", GREEN),
        ("61.8% HIT", "LOCKED", GREEN), ("TRIM", "TRIM", GREEN),
        ("SKIPPED", "SKIPPED", RED), ("CANCELLED", "CANCELLED", AMBER),
        ("TIME STOP", "EXIT", RED), ("STOPPED", "STOPPED", RED),
        ("NEWS TODAY", "HALF SIZE", AMBER), ("NO QUOTE", "RETRY", AMBER),
        ("RESTARTED", "RESTART", AMBER),
        ("MANUAL PAPER ENTRY REFUSED", "REFUSED", RED), ("MANUAL", "MANUAL", BLUE), ("HOLDING", "HOLDING", BLUE),
        ("TRIGGER", "TRIGGER", BLUE), ("(LOGGED ONLY)", "INFO", GREY),
    ]
    for key, label, colour in table:
        if up.startswith(key) or (key in ("TRIGGER",) and key in up[:20]):
            return label, colour, t
    if step["n"] == 1:
        return "SET", GREY, t
    if step["n"] == 2:
        return ("HALF SIZE", AMBER, t) if "HALF" in up else ("NORMAL", GREEN, t)
    if step["n"] == 3:
        return ("CHECK", AMBER, t) if "COULD NOT" in up else ("CLEAR", GREEN, t)
    if step["n"] == 4:
        return "WATCHING", BLUE, t
    if step["n"] == 22:
        return "DONE", GREY, t
    return "OK", GREY, t


def trades_summary(state: dict) -> tuple[str, str, str]:
    """User, 2026-12-16: "after all is done ... final summary that only has
    BOUGHT AND SOLD details, so i dont need to scroll all the logs ...
    separate email right after last one when market closes". Its own thread."""
    import html as H
    day = datetime.fromisoformat(state["date"])
    trades = state.get("trades") or []
    total = sum(t.get("pnl") or 0 for t in trades)
    money = lambda x: f"{'-' if x < 0 else '+'}${abs(x):,.0f}"
    px = lambda x: f"${x:,.2f}" if x is not None else "?"
    spx = lambda x: f"SPX {x:,.2f}" if x is not None else ""
    subject = (f"[SATY TRADES - {bot_name()}] - {day:%a %b %d} - "
               + (f"{len(trades)} trade(s), {money(total)}" if trades else "no trades"))
    L = state.get("levels") or {}
    pc = state.get("prev_close")
    f2 = lambda x: f"{x:,.2f}" if x is not None else "?"
    lv = lambda k, side: (L.get(k) or (None, None))[0 if side == "CALL" else 1]
    mapline = (f"Map: prev close {f2(pc)} | ATR {f2(state.get('atr'))} | CALL trigger "
               f"{f2(lv('trigger', 'CALL'))} | PUT trigger {f2(lv('trigger', 'PUT'))}"
               if L else "")
    lines, rows = [f"BOUGHT / SOLD only, {bot_name()} bot, {day:%a %b %d}. "
                   f"Full log: the [from SATY TRADING - {bot_name()}] thread.",
                   mapline, ""], []
    for i, t in enumerate(trades, 1):
        n = t.get("contracts", 1)
        name = f"{t['side']} SPXW {t['strike']}{t['side'][0]} x{n}"
        if t.get("manual"):
            name += " (MANUAL)"
        cost = (t.get("entry") or 0) * 100 * n
        pct = (f" ({(t['pnl'] or 0) / cost:+.0%})"
               if t.get("pnl") is not None and cost else "")
        side, word = t["side"], ("below" if t["side"] == "CALL" else "above")
        info = [
            f"Trigger: {side} trigger {f2(lv('trigger', side))} (a {BAR_MIN}-min close "
            f"{'above' if side == 'CALL' else 'below'} it); entry SPX "
            f"{f2(t.get('spx_entry'))}" + (" - manual" if t.get("manual") else
                                           " on the 8 EMA pullback"),
            f"Strike: SPXW {t['strike']} {'call' if side == 'CALL' else 'put'}, 0DTE"
            f" ({t.get('symbol') or ''})".replace(" ()", ""),
            f"Stop: a {BAR_MIN}-min close {word} the "
            f"{str(WARP_MIN) + '-min ' if WARP_MIN else ''}48 EMA "
            f"({f2(t.get('ema48_entry'))} at entry, it moves)"
            + ("" if t.get("plan") else f" or {word} prev close {f2(pc)}"),
            (f"Targets: 50% {f2(lv('half', side))} | 61.8% {f2(lv('mid', side))} | "
             f"+1 ATR {f2(lv('full', side))} (runner)" if t.get("plan") else
             f"Targets: 61.8% {f2(lv('mid', side))} (trim half) | +1 ATR {f2(lv('full', side))}"),
        ]
        legs = [("BOUGHT", t.get("entry_at"), f"{n} at {px(t.get('entry'))}",
                 spx(t.get("spx_entry")), "")]
        rest = n - (t.get("trim_n") or 0)
        if t.get("sales"):
            for x in t["sales"]:
                legs.append(("SOLD", x.get("at"), f"{x['n']} at {px(x.get('px'))}",
                             spx(x.get("spx")),
                             {"half": "50%", "mid": "61.8%"}.get(x.get("lvl"), "")))
        elif t.get("trim_n"):
            legs.append(("SOLD", t.get("trim_at"), f"{t['trim_n']} at {px(t.get('trim_px'))}",
                         spx(t.get("spx_trim")), "trim"))
        if t.get("exit") is not None:
            if rest > 0:                     # THIRDS: nothing left when all sold
                why = " ".join(str(t.get("why") or "").split())
                legs.append(("SOLD", t.get("exit_at"), f"{rest} at {px(t['exit'])}",
                             spx(t.get("spx_exit")), why[:140]))
        else:
            legs.append(("OPEN", None, f"{rest} still open", "", ""))
        pnl = t.get("pnl")
        lines.append(f"#{i} {name}   P&L {money(pnl) if pnl is not None else 'open'}{pct}")
        lines += [f"   {x}" for x in info]
        for what, at, qty, sx, why in legs:
            lines.append(f"   {what:<6} {(_hm(at) if at else ''):<22} {qty:<14} {sx}"
                         + (f"  - {why}" if why else ""))
        lines.append("")
        rows.append(f'<tr style="background:#eef"><td colspan=5><b>#{i} {H.escape(name)}</b>'
                    f' &nbsp; P&amp;L <b>{money(pnl) if pnl is not None else "open"}{pct}</b></td></tr>')
        rows.append('<tr><td colspan=5 style="color:#444;font-size:13px">'
                    + "<br>".join(H.escape(x) for x in info) + "</td></tr>")
        for what, at, qty, sx, why in legs:
            colour = "#1a7f37" if what == "BOUGHT" else "#b42318" if what == "SOLD" else "#555"
            rows.append(f'<tr><td style="color:{colour}"><b>{what}</b></td>'
                        f'<td>{H.escape(_hm(at) if at else "")}</td><td>{H.escape(qty)}</td>'
                        f'<td>{H.escape(sx)}</td><td>{H.escape(why)}</td></tr>')
    if not trades:
        lines.append("No trades today.")
    lines.append(f"TOTAL {money(total)}" if trades else "")
    lines.append("\nPAPER TRADING ONLY - no real orders are sent.")
    html = ('<div style="font-family:sans-serif;font-size:14px">'
            f'<p>{H.escape(lines[0])}<br><b>{H.escape(mapline)}</b></p>'
            + ('<table cellpadding=5 style="border-collapse:collapse">'
               + "".join(rows) + "</table>" if trades else "<p>No trades today.</p>")
            + (f"<p><b>TOTAL {money(total)}</b></p>" if trades else "")
            + "<p style='color:#666'>PAPER TRADING ONLY - no real orders are sent.</p></div>")
    return subject, "\n".join(lines), html


def send_trades_summary(eng: Engine, meta: dict, preview: bool):
    """Once per day, after the session's last email."""
    if meta.get("summary_sent"):
        return
    subject, body, html = trades_summary(eng.s)
    if preview:
        print("\n" + "=" * 70 + f"\nSUBJECT: {subject}\n" + body + "\n" + "=" * 70)
        meta["summary_sent"] = True
        return
    import saty_mail
    if saty_mail.send(subject, body, html=html, thread_id=saty_mail.new_thread_id(),
                      first=True, log=log):
        meta["summary_sent"] = True


def render_html(state: dict) -> str:
    import html as _h
    esc = lambda x: _h.escape(str(x)).replace("\n", "<br>")   # noqa: E731
    steps = state["steps"]
    latest = steps[-1]
    lab, col, _ = _verdict(latest)
    td = "padding:6px 8px;border-bottom:1px solid #e0e0e0;vertical-align:top;"
    th = td + "background:#f1f3f4;text-align:left;font-weight:600;"
    out = [
        '<div style="font-family:Arial,Helvetica,sans-serif;font-size:13px;color:#202124;">',
        f'<p style="margin:0 0 8px"><b>LATEST: Step {latest["n"]} '
        f'({esc(latest.get("title") or STEP_TITLES.get(latest["n"], ""))})</b> '
        f'at {esc(_hm(latest["at"]))} &nbsp;<span style="color:#fff;background:{col};'
        f'padding:1px 6px;border-radius:3px;font-weight:600">{esc(badge_text(lab, col))}</span></p>',
    ]
    L = state.get("levels")
    if L:
        out.append(
            f'<table style="border-collapse:collapse;margin:0 0 12px;font-size:12px">'
            f'<tr><td style="{td}" colspan="5"><b>TODAY\'S MAP</b> &nbsp; prev close '
            f'{state["prev_close"]:,.2f} · ATR {state["atr"]:,.2f} · VIX {state["vix"]:,.2f}'
            f' · phase <b>{esc(state["phase"])}</b>'
            + (f'<br><b>TIME WARP:</b> {BAR_MIN}-min candles, ribbon (8/13/21/48 EMA) '
               f'from {WARP_MIN}-min bars<br><b>RULES: SATY LATEST</b> (8-13 entry, '
               f'next-level strike, 50% trim, level-by-level runner)' if WARP_MIN else '') + '</td></tr>'
            f'<tr><th style="{th}"></th><th style="{th}">Trigger</th>'
            f'<th style="{th}">Golden Gate</th><th style="{th}">61.8%</th>'
            f'<th style="{th}">±1 ATR</th></tr>'
            f'<tr><td style="{td}color:{GREEN}"><b>CALL</b></td>'
            f'<td style="{td}">{L["trigger"][0]:,.2f}</td><td style="{td}">{L["gg"][0]:,.2f}</td>'
            f'<td style="{td}">{L["mid"][0]:,.2f}</td><td style="{td}">{L["full"][0]:,.2f}</td></tr>'
            f'<tr><td style="{td}color:{RED}"><b>PUT</b></td>'
            f'<td style="{td}">{L["trigger"][1]:,.2f}</td><td style="{td}">{L["gg"][1]:,.2f}</td>'
            f'<td style="{td}">{L["mid"][1]:,.2f}</td><td style="{td}">{L["full"][1]:,.2f}</td></tr>'
            '</table>')
    out.append(
        f'<table style="border-collapse:collapse;width:100%;font-size:12px">'
        f'<tr><th style="{th}">#</th><th style="{th}">Step</th>'
        f'<th style="{th}">Rule (what must be met)</th>'
        f'<th style="{th}">What happened</th><th style="{th}">Result</th></tr>')
    for s in steps:
        title = s.get("title") or STEP_TITLES.get(s["n"], "")
        if state.get("exits") == "thirds" and not WARP_MIN:
            rule = (THIRDS_TITLE_RULES.get(s.get("title") or "")
                    or TITLE_RULES.get(s.get("title") or "")
                    or THIRDS_RULES.get(s["n"]) or STEP_RULES.get(s["n"], ""))
        else:
            rule = TITLE_RULES.get(s.get("title") or "", STEP_RULES.get(s["n"], ""))
        rule = rule.replace("{bar}", bar_label())
        if WARP_MIN and s["n"] in (6, 7, 11, 16, 18):
            rule += f" - EMAs from {WARP_MIN}-min bars (Time Warp)"
        lab, col, now = _verdict(s)
        out.append(
            f'<tr><td style="{td}"><b>{s["n"]}</b></td>'
            f'<td style="{td}white-space:nowrap"><b>{esc(title)}</b><br>'
            f'<span style="color:{GREY};font-size:11px">{esc(_hm(s["at"]))}</span></td>'
            f'<td style="{td}color:{GREY}">{esc(rule)}</td>'
            f'<td style="{td}">{esc(now)}</td>'
            f'<td style="{td}white-space:nowrap"><span style="color:#fff;background:{col};'
            f'padding:2px 6px;border-radius:3px;font-weight:600">{esc(badge_text(lab, col))}</span></td></tr>')
    out.append('</table><p style="color:#5f6368;font-size:11px;margin-top:12px">'
               'PAPER TRADING ONLY - no real orders are sent. Education only, not '
               'financial advice.</p></div>')
    return "".join(out)


# ── persistence ─────────────────────────────────────────────────────────
BAR_COLS = ["time_et", "open", "high", "low", "close",
            "ema8", "ema13", "ema21", "ema48", "ribbon", "stacked_3_bars",
            "fan_pts", "fan_need", "atr_used_pct", "spy_buyers_pct",
            "phase_before", "phase_after", "decision"]


def bars_path(day: date) -> Path:
    """One row per bar, so the day can be replayed next to the chart
    afterwards (2026-12-07: the emails only cover bars where a step fired).
    Attached to the end-of-day email."""
    return STATE_DIR / f"bars-{day.isoformat()}.csv"


def bar_row(eng: Engine, bar: dict, rib: dict | None, spy: dict | None,
            phase_before: str, decision: str) -> dict:
    def r(x, nd=2):
        return "" if x is None else round(float(x), nd)
    s = eng.s
    row = {"time_et": f"{bar['t']:%H:%M}", "open": r(bar["open"]),
           "high": r(bar["high"]), "low": r(bar["low"]), "close": r(bar["close"]),
           "atr_used_pct": round(eng.atr_used() * 100, 1),
           "spy_buyers_pct": r(spy["buy_pct"], 0) if spy else "",
           "phase_before": phase_before, "phase_after": s["phase"],
           "decision": decision}
    if rib:
        side = s.get("side")
        stable = (rib["stable_bull"] if side == "CALL" else rib["stable_bear"]
                  if side == "PUT" else rib["stable_bull"] or rib["stable_bear"])
        row.update({
            "ema8": r(rib["ema8"]), "ema13": r(rib["ema13"]),
            "ema21": r(rib["ema21"]), "ema48": r(rib["ema48"]),
            "ribbon": "UP" if rib["bull"] else "DOWN" if rib["bear"] else "MIXED",
            "stacked_3_bars": "yes" if stable else "no",
            "fan_pts": r(abs(rib["spread"]), 1),
            "fan_need": r(FAN_MIN_ATR * s["atr"], 1) if s.get("atr") else ""})
    return row


def append_bar_row(day: date, row: dict):
    """Never raises: a log file must not stop the trading loop."""
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        p = bars_path(day)
        new = not p.exists()
        with p.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=BAR_COLS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
    except Exception as e:                               # noqa: BLE001
        log(f"bars csv write failed: {type(e).__name__}: {e}")


def state_path(day: date) -> Path:
    return STATE_DIR / f"state-{day.isoformat()}.json"


def save(day: date, eng: Engine, meta: dict):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    p = state_path(day)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"engine": eng.s, "meta": meta}, indent=1))
    tmp.replace(p)


def load(day: date):
    p = state_path(day)
    if p.exists():
        d = json.loads(p.read_text())
        eng, meta = Engine(d["engine"]), d["meta"]
    else:
        eng, meta = Engine(), {"emailed": 0, "thread": None, "last_bar": None}
    eng.s["bar_min"] = BAR_MIN
    # 2026-12-24: the Time Warp bot runs "Saty latest" (saty_engine LADDER
    # block: 8-13 entry, next-level strike, 50% trim, level-by-level runner).
    if WARP_MIN:
        eng.s["rules"] = "latest"
        eng.s.pop("exits", None)
    else:
        eng.s.pop("rules", None)
        # 2026-12-28: 10m, 3m (live) and 3m+Prep buy 3: 1 at 50%, 1 at 61.8%,
        # a runner; the 48 EMA close is the only stop (saty_engine THIRDS).
        eng.s["exits"] = "thirds"
    return eng, meta


def paper_history() -> dict:
    """Totals of every paper trade logged on EARLIER days (trades.csv)."""
    f = STATE_DIR / "trades.csv"
    out = {"trades": 0, "wins": 0, "pnl": 0.0}
    try:
        for r in csv.DictReader(f.open()):
            p = float(r.get("pnl") or 0)
            out["trades"] += 1
            out["wins"] += p > 0
            out["pnl"] += p
    except OSError:
        pass
    return out


def append_trades(eng: Engine):
    f = STATE_DIR / "trades.csv"
    cols = ["date", "side", "strike", "symbol", "contracts", "entry", "entry_at",
            "spx_entry", "trimmed", "exit", "exit_at", "pnl", "why"]
    new = not f.exists()
    with f.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        for t in eng.s["trades"]:
            row = {"date": eng.s["date"], **t}
            if t.get("manual"):
                row["why"] = f"MANUAL - {t.get('why')}"
            w.writerow(row)


# ── the session ─────────────────────────────────────────────────────────
def flush_mail(eng: Engine, meta: dict, preview: bool):
    n = len(eng.s["steps"])
    if n <= meta["emailed"]:
        return
    import saty_mail
    subject, body = render(eng.s)
    if preview:
        print("\n" + "=" * 70 + f"\nSUBJECT: {subject}\n" + body + "\n" + "=" * 70)
        bp = bars_path(date.fromisoformat(eng.s["date"])) if eng.s.get("date") else None
        if eng.s["closed"] and bp and bp.exists():
            print(f"ATTACHMENT: {bp}")
        meta["emailed"] = n
        return
    first = meta["thread"] is None
    if first:
        meta["thread"] = saty_mail.new_thread_id()
    try:
        html = render_html(eng.s)
    except Exception as e:                               # noqa: BLE001
        log(f"html render failed, sending text only: {type(e).__name__}: {e}")
        html = None
    attach = []
    bp = bars_path(date.fromisoformat(eng.s["date"])) if eng.s.get("date") else None
    if eng.s["closed"] and bp and bp.exists():
        attach = [bp]
        n_bars = max(0, len(bp.read_text().splitlines()) - 1)
        note = (f"Attached: {bp.name} - every {bar_label()} bar today ({n_bars}), with the "
                f"ribbon, ATR used and what the bot decided on each one.")
        body += "\n\n" + note
        if html:
            html += f'<p style="font-family:sans-serif;font-size:13px">{note}</p>'
    if saty_mail.send(subject, body, html=html, thread_id=meta["thread"],
                      first=first, log=log, attachments=attach):
        meta["emailed"] = n
    elif first:
        meta["thread"] = None        # root never went out; next one becomes root


def paper_request_path(day: date) -> Path:
    return STATE_DIR / f"paper-{day.isoformat()}"


def take_paper_request(day: date) -> str | None:
    """CALL / PUT / AUTO written by the `saty_paper` ops verb; consumed once."""
    p = paper_request_path(day)
    try:
        side = p.read_text().strip().upper() or "AUTO"
        p.unlink()
    except OSError:
        return None
    return side if side in ("CALL", "PUT") else "AUTO"


def auto_side(rib: dict | None) -> tuple[str, str]:
    """The ribbon's lean: stacked first, then the fast cloud, then conviction."""
    if not rib:
        return "CALL", "no ribbon yet, defaulted to CALL"
    if rib["bull"]:
        return "CALL", "ribbon stacked up"
    if rib["bear"]:
        return "PUT", "ribbon stacked down"
    if rib["fast_bull"] != (rib["conviction"] == "bull"):
        side = "CALL" if rib["fast_bull"] else "PUT"
        return side, f"ribbon mixed, fast cloud {'up' if rib['fast_bull'] else 'down'}"
    return ("CALL" if rib["fast_bull"] else "PUT"), \
        f"ribbon mixed, leaning {'up' if rib['fast_bull'] else 'down'}"


def undo_false_holiday(day: date) -> bool:
    """If today ended ONLY because of the 'no SPX session' rule while the
    market is open, drop that Done, clear the done marker and note the
    restart as a step (so the next email tells everyone). Trades untouched."""
    p = state_path(day)
    if not p.exists():
        return False
    d = json.loads(p.read_text())
    eng, meta = Engine(d["engine"]), d["meta"]
    steps = eng.s["steps"]
    if not steps or steps[-1]["n"] != 22 or steps[-1]["text"] != HOLIDAY_TEXT:
        return False
    if eng.s["trades"]:
        return False
    steps.pop()
    eng.s["closed"] = False
    meta["emailed"] = min(meta["emailed"], len(steps))
    eng.step(4, now_et(), "RESTARTED. The 'no SPX session / Done' email was a "
             "bot data bug (Schwab sent bars only up to Friday), not a holiday. "
             "Fixed; watching again.", title="Restarted")
    save(day, eng, meta)
    (STATE_DIR / f"done-{day.isoformat()}").unlink(missing_ok=True)
    log("undid a false 'no session' Done; resuming")
    return True


def journal_label() -> str:
    """The bot's tab label in SATY-BOT-JOURNAL: 10m, 3m, TW, WR or 3m+Prep."""
    if PREP:
        return f"{BAR_MIN}m+Prep"
    return "WR" if WR else "TW" if WARP_MIN else f"{BAR_MIN}m"


def open_journal(preview: bool):
    """saty_journal.Journal for this bot, or None (preview, or no sheet ID).
    Fail-soft: the journal can never stop the bot."""
    if preview:
        return None
    try:
        import saty_journal
        j = saty_journal.Journal(journal_label(), log=log)
        return j if j.on else None
    except Exception as e:                               # noqa: BLE001
        log(f"JOURNAL: off ({type(e).__name__}: {e})")
        return None


def session_close(body, day: date) -> tuple[str | None, str]:
    """Schwab /markets reply -> ("HH:MM" ET of the regular close, source).
    The reply nests {"equity": {"EQ": {"sessionHours": {"regularMarket":
    [{"start": ..., "end": "2026-12-24T13:00:00-05:00"}]}}}}; walked
    generically so a renamed product key still works."""
    ends = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "regularMarket" and isinstance(v, list):
                    for seg in v:
                        if isinstance(seg, dict) and seg.get("end"):
                            ends.append(seg["end"])
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(body)
    best = None
    for e in ends:
        try:
            t = datetime.fromisoformat(str(e)).astimezone(ET)
        except ValueError:
            continue
        if t.date() == day and (best is None or t > best):
            best = t
    if best is None:
        return None, "Schwab market hours had no regular session for today"
    return best.strftime("%H:%M"), "Schwab market hours"


def todays_close(mkt, day: date) -> tuple[str, str]:
    """The close the bot plans around today: Schwab first, then the built-in
    early-close list, else 16:00."""
    c, why = mkt.close_at(day)
    if c:
        return c, why
    if day.isoformat() in EARLY_CLOSES:
        return "13:00", f"built-in early-close list ({why})"
    return "16:00", f"normal close assumed ({why})"


def load_prep(eng: Engine, mkt, now: datetime, day: date):
    """3m+Prep: the pre-market prep saty_premarket.py saved at 5:15 / 6:15 AM
    PT (the newest), or - if that run failed - worked out now. Never raises."""
    try:
        import saty_prep
        p = saty_prep.load(day)
        if p:
            at = datetime.fromisoformat(p["at"]).astimezone(PT)
            src = f"saved by the {at:%H:%M} PT pre-market run"
        else:
            p = saty_prep.read(mkt, now, day)
            src = "no pre-market file today, worked out at the open"
        eng.set_prep(now, p, src)
        log(f"prep: {src}; bias {p.get('bias')}, VIX pivot "
            f"{(p.get('vix') or {}).get('pivot')}")
    except Exception as e:                               # noqa: BLE001
        eng.s["prep"] = {}
        log(f"prep failed ({type(e).__name__}: {e}); trading as the plain 3-min bot")


def run(preview: bool = False) -> int:
    day = now_et().date()
    if day.weekday() >= 5:
        log("weekend - nothing to do")
        return 0
    undo_false_holiday(day)
    if (STATE_DIR / f"done-{day.isoformat()}").exists():
        log("already done for today")
        return 0
    mkt = Market()
    eng, meta = load(day)
    journal = open_journal(preview)
    last_rib = None

    if not eng.s["steps"]:
        lv, vix, last_day = build_map(mkt, day)
        if not lv or vix is None:
            log(f"could not build the map (levels={bool(lv)}, vix={vix}); retry later")
            return 1
        log(f"map from daily bar {last_day}: prev close {lv['prev_close']:.2f} "
            f"ATR {lv['atr']:.2f} VIX {vix:.2f}")
        eng.premarket(now_et(), lv, vix, sl.expected_move(lv["prev_close"], vix),
                      previous_half_size(day), *news_for(day))
        eng.s["history"] = paper_history()
        save(day, eng, meta)
        flush_mail(eng, meta, preview)
        if journal:
            journal.tick(now_et(), eng, meta)
        save(day, eng, meta)

    if not eng.s.get("close_at"):
        c, why = todays_close(mkt, day)
        eng.s["close_at"] = c
        log(f"today's close {c} ET ({why})")
        if c != "16:00":
            eng.step(1, now_et(), f"⚠️ EARLY CLOSE today: the market closes at "
                     f"{c} ET ({why}). No new entries after "
                     f"{eng.cut(dtime(15, 0)):%H:%M}, flat at {eng.flat_at():%H:%M} ET.",
                     title="Early close")
        save(day, eng, meta)

    def quote(side, strike):
        return mkt.option(side, strike, day)

    # REAL SPY 0DTE option orders (saty_live.py), 3-min bot only, OFF unless
    # armed with saty_live_on. Built every run; does nothing while unarmed.
    live = None
    if BAR_MIN == 3 and not WARP_MIN and not PREP and not WR and not preview:
        try:
            import saty_live
            live = saty_live.Live(
                STATE_DIR, saty_live.SchwabBroker(mkt.wrapper, mkt.raw, log=log),
                quote=mkt.spy_option, log=log)
        except Exception as e:                           # noqa: BLE001
            log(f"LIVE: not available ({type(e).__name__}: {e})")

    while not eng.s["closed"]:
        now = now_et()
        if now.time() < OPEN:
            time.sleep(min(TICK_S, max(1, (datetime.combine(day, OPEN, ET) - now)
                                       .total_seconds())))
            continue
        if not (eng.s.get("ctx") or {}).get("written"):
            eng.set_context(now, context_at_open(mkt, day))
            save(day, eng, meta)
        if PREP and eng.s.get("prep") is None:
            load_prep(eng, mkt, now, day)
            save(day, eng, meta)

        # Closed bars (BAR_MIN long) we haven't fed yet.
        boundary = now.replace(second=0, microsecond=0,
                               minute=(now.minute // BAR_MIN) * BAR_MIN)
        settled = (now - boundary).total_seconds() >= BAR_SETTLE_S
        last_bar = meta.get("last_bar")
        if settled and (last_bar is None or
                        datetime.fromisoformat(last_bar) + timedelta(minutes=BAR_MIN) < boundary):
            spx_bars = mkt.candles("$SPX", minutes=BAR_MIN, days=10)
            closed = [b for b in spx_bars if b["t"] + timedelta(minutes=BAR_MIN) <= now]
            wclosed = warp_bars(mkt, now)
            today = [b for b in closed if b["t"].date() == day]
            if not spx_bars:
                log("price_history returned nothing - retrying next tick")
            elif not today and now.time() >= NO_SESSION_BY:
                log(f"no SPX bars for today by {NO_SESSION_BY:%H:%M} ET - holiday")
                eng.step(22, now, HOLIDAY_TEXT)
                eng.s["closed"] = True
                break
            # Late start / restart: bars that closed long ago only feed the
            # day's range; signals come from the newest bar, so a stale
            # trigger can't open a trade at today's price.
            fresh = [b for b in today
                     if not (last_bar and b["t"] <= datetime.fromisoformat(last_bar))]
            stale = [b for b in fresh[:-1]
                     if b["t"] + timedelta(minutes=2 * BAR_MIN) < now]
            for b in stale:
                eng.note_range(b)
                meta["last_bar"] = b["t"].isoformat()
                append_bar_row(day, bar_row(
                    eng, b, ribbon_for(b, closed, wclosed),
                    None, eng.s["phase"],
                    "catch-up (bot was not running when this bar closed): "
                    "range only, no signals"))
            if stale:
                log(f"catch-up: {len(stale)} old bar(s) used for the range only")
                last_bar = meta["last_bar"]
            spy_bars = {b["t"]: b for b in mkt.candles("SPY", minutes=BAR_MIN, days=2)}
            vix_now = mkt.last("$VIX") if today else None
            for b in today:
                if last_bar and b["t"] <= datetime.fromisoformat(last_bar):
                    continue
                rib = ribbon_for(b, closed, wclosed)
                last_rib = rib
                spy = None
                sb = spy_bars.get(b["t"])
                if sb:
                    spy = sl.volume_split(sb)
                    prior = [x["volume"] for t, x in sorted(spy_bars.items())
                             if t < b["t"]][-10:]
                    spy["avg"] = sum(prior) / len(prior) if prior else 0
                bar = {**b, "t_close": b["t"] + timedelta(minutes=BAR_MIN)}
                try:                     # logged only at the trigger (2026-12-12)
                    bar["ttm"] = ttm_squeeze.read([x for x in closed if x["t"] <= b["t"]])
                except Exception:                        # noqa: BLE001
                    bar["ttm"] = None
                try:                     # context only (Phase A, 2026-12-15)
                    r = phase_oscillator.read([x for x in closed if x["t"] <= b["t"]])
                    bar["po"] = ({"osc": round(r["osc"], 1), "zone": r["zone"]}
                                 if r else None)
                    ratio = (b["close"] / sb["close"]) if sb and sb.get("close") else None
                    eng.set_context(now, {"vwap": vwap_spx(spy_bars, b["t"], day, ratio),
                                          "vix_now": vix_now})
                except Exception as e:                   # noqa: BLE001
                    log(f"context update failed: {type(e).__name__}: {e}")
                phase_before, n_before = eng.s["phase"], len(eng.s["steps"])
                eng.on_bar(now, bar, rib, spy, quote)
                try:
                    note = eng.bar_note(bar, rib, phase_before,
                                        eng.s["steps"][n_before:])
                except Exception as e:                   # noqa: BLE001
                    note = f"(note failed: {type(e).__name__})"
                append_bar_row(day, bar_row(eng, bar, rib, spy, phase_before, note))
                meta["last_bar"] = b["t"].isoformat()
                save(day, eng, meta)

        spx = mkt.last("$SPX")
        req = take_paper_request(day)
        if req:
            why = ""
            if req == "AUTO":
                cb = [b for b in mkt.candles("$SPX", minutes=BAR_MIN, days=10)
                      if b["t"] + timedelta(minutes=BAR_MIN) <= now]
                req, why = auto_side(ribbon_for(cb[-1], cb, warp_bars(mkt, now))
                                     if cb else None)
            log(f"manual paper entry requested: {req} {why}")
            eng.manual_entry(now, req, spx, quote, why)
        eng.on_tick(now, spx, quote if eng.s["phase"] in ("IN_TRADE", "ARMED")
                    or now.time() >= eng.flat_at() else None)
        if live is not None:
            live.sync(now, eng, spx)
        save(day, eng, meta)
        flush_mail(eng, meta, preview)
        if journal:
            journal.tick(now, eng, meta, last_rib)
        save(day, eng, meta)
        if eng.s["closed"]:
            break
        time.sleep(TICK_S)

    # Belt: after the loop, keep settling any live sell for up to ~5 minutes
    # so a 3:55 exit is not left working when the session ends.
    for _ in range(10):
        if live is None:
            break
        live.sync(now_et(), eng)
        if not live.st or live.st.get("open") is None or live.st.get("halted"):
            break
        time.sleep(TICK_S)
    if eng.s["trades"]:
        append_trades(eng)
    flush_mail(eng, meta, preview)
    save(day, eng, meta)
    try:
        send_trades_summary(eng, meta, preview)
    except Exception as e:                               # noqa: BLE001
        log(f"trades summary failed: {type(e).__name__}: {e}")
    if journal:
        try:
            journal.day_end(now_et(), eng, meta)
            if live is not None and live.st:
                import saty_journal
                saty_journal.live_trades(saty_journal.Journal("LIVE", log=log),
                                         now_et(), live.st)
        except Exception as e:                           # noqa: BLE001
            log(f"JOURNAL: day end failed ({type(e).__name__}: {e})")
    save(day, eng, meta)
    (STATE_DIR / f"done-{day.isoformat()}").write_text(now_et().isoformat())
    log("session finished")
    return 0


def check() -> int:
    """Read-only: today's map, the live ribbon and the ATM quote, printed."""
    day = now_et().date()
    mkt = Market()
    lv, vix, last_day = build_map(mkt, day)
    if not lv:
        print("could not build levels")
        return 1
    print(f"daily bar used: {last_day}   prev close {lv['prev_close']:.2f}   "
          f"ATR(14) {lv['atr']:.2f}   VIX {vix}")
    for k in ("full", "786", "mid", "half", "gg", "trigger"):
        print(f"  +{k:<8} {lv['levels'][k][0]:10.2f}")
    print(f"  close     {lv['prev_close']:10.2f}")
    for k in ("trigger", "gg", "half", "mid", "786", "full"):
        print(f"  -{k:<8} {lv['levels'][k][1]:10.2f}")
    if vix:
        print(f"expected move +/-{sl.expected_move(lv['prev_close'], vix):.1f}")
    bars = mkt.candles("$SPX", minutes=BAR_MIN, days=10)
    print(f"{bar_label()} SPX bars: {len(bars)} (last {bars[-1]['t'] if bars else '-'})")
    rib = ribbon_for(bars[-1], bars, warp_bars(mkt, now_et())) if bars else None
    if WARP_MIN:
        print(f"TIME WARP: {BAR_MIN}-min candles, ribbon from {WARP_MIN}-min bars")
    if rib:
        print("ribbon: " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                     for k, v in rib.items()))
    spx = mkt.last("$SPX")
    print(f"SPX last {spx}")
    if spx:
        k = int(round(spx / 5) * 5)
        for side in ("CALL", "PUT"):
            print(f"{side} {k}: {mkt.option(side, k, day)}")
    import saty_mail
    print(f"recipients configured: {len(saty_mail.recipients())}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--bar", type=int, default=10, choices=BARS,
                    help="bar length in minutes: 10 (default) or 3")
    ap.add_argument("--warp", type=int, default=None,
                    help="TIME WARP: the ribbon's bar length (only 10, with --bar 3)")
    ap.add_argument("--wr", action="store_true",
                    help="WAVE RIDER paper bot (wave_rider.py), with --bar 3")
    ap.add_argument("--prep", action="store_true",
                    help="3m+PREP paper bot: Saty's pre-market prep (saty_prep.py), --bar 3")
    a = ap.parse_args()
    configure(a.bar, a.warp, a.wr, a.prep)
    if a.check:
        return check()
    try:
        if WR:
            import wave_rider
            return wave_rider.run(sys.modules[__name__], preview=a.preview)
        return run(preview=a.preview)
    except Exception as e:                               # noqa: BLE001
        import traceback
        log(f"CRASH: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
