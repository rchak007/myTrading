#!/usr/bin/env python3
"""
saty_prep.py
============
Saty's pre-market PREP (Video 19, his daily routine) as numbers the
3m+Prep paper bot can use. User, 2026-12-28: "lets create new run in parallel
paper bot only which incorporates all new stuff ... call it 3m+Prep bot
because now we are using Saty's prep at 5:15 AM PST".

WHAT SATY DOES (V19)                          WHAT THIS FILE MAKES OF IT
  SPY 10-min chart, extended hours ON,          bias: the Pivot Ribbon on SPY
  at 8:10-8:15 ET: which way is the trend?      10-min bars incl. the night
                                                BULL / BEAR / NEUTRAL
  "more targets on the side the trend           (the bot: with-bias side keeps
  favours" [08:20]                              its runner; the other side sells
                                                everything at the first target)
  VIX pivot: "the ATR level it's closest to,    vix_pivot: VIX's own Day ATR
  and then the closest sort of .5 value next    levels; the one nearest VIX
  to that" [14:13]; VIX above = bearish,        now, rounded to the nearest .5
  below = bullish [15:40]                       (the bot: a CALL needs VIX below
                                                it, a PUT above, at the trigger)

The bias rule (clouds) and how the bot uses both are OUR FRAMING of V19;
the VIX pivot recipe is his. saty_premarket.py writes the prep at 5:15 and
6:15 AM PT to plan-YYYY-MM-DD.json (Pi 1 state folder); the bot reads the
newest at the open, and works it out itself if the file is missing.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import saty_levels as sl

STATE_BASE = Path(os.getenv("MYTRADING_STATE_DIR",
                            Path.home() / ".local" / "state" / "myTrading"))
PLAN_DIR = STATE_BASE / "saty-pre"


def plan_path(day) -> Path:
    return PLAN_DIR / f"plan-{day.isoformat()}.json"


def vix_pivot(vix_daily: list[dict], vix_now: float | None) -> dict | None:
    """Saty V19 [14:13]: VIX's Day ATR level nearest VIX now, then the
    nearest .5 to it. VIX above the pivot = bearish, below = bullish."""
    lv = sl.atr_levels(vix_daily) if vix_daily else None
    if not lv or vix_now is None:
        return None
    cands = [("previous close", lv["prev_close"])]
    for k, (up, dn) in lv["levels"].items():
        cands += [(f"+{k}", up), (f"-{k}", dn)]
    name, level = min(cands, key=lambda x: abs(x[1] - vix_now))
    pivot = round(level * 2) / 2
    side = "above" if vix_now > pivot else "below" if vix_now < pivot else "at"
    return {"pivot": pivot, "level": round(level, 2), "level_name": name,
            "vix": round(vix_now, 2), "side": side,
            "reads": {"above": "bearish", "below": "bullish", "at": "neutral"}[side]}


def bias(closes: list[float]) -> tuple[str, dict | None]:
    """The trend from the Pivot Ribbon (our framing of V19's chart read):
    both clouds green (8 >= 21 and 13 >= 48) = BULL, both red = BEAR,
    mixed = NEUTRAL."""
    r = sl.ribbon(closes)
    if r is None:
        return "NEUTRAL", None
    if r["fast_bull"] and r["slow_bull"]:
        b = "BULL"
    elif not r["fast_bull"] and not r["slow_bull"]:
        b = "BEAR"
    else:
        b = "NEUTRAL"
    return b, {k: round(r[k], 2) for k in ("close", "ema8", "ema13", "ema21", "ema48")}


def read(mkt, now: datetime, day) -> dict:
    """The prep from Schwab: bias on SPY 10-min (extended hours) and the
    VIX pivot. Never raises; missing pieces are None."""
    out: dict = {"at": now.isoformat(timespec="seconds"), "day": day.isoformat(),
                 "bias": "NEUTRAL", "rib": None, "vix": None}
    try:
        spy = [b for b in mkt.candles("SPY", minutes=10, days=5, ext=True)
               if b["t"] <= now]
        out["bias"], out["rib"] = bias([b["close"] for b in spy])
    except Exception as e:                               # noqa: BLE001
        out["rib_error"] = f"{type(e).__name__}: {e}"
    try:
        vd = [b for b in mkt.candles("$VIX", minutes=None, days=0)
              if b["t"].date() < day]
        try:
            vnow = mkt.last("$VIX")
        except Exception:                                # noqa: BLE001
            vnow = None
        if vnow is None and vd:
            vnow = vd[-1]["close"]
        out["vix"] = vix_pivot(vd, vnow)
    except Exception as e:                               # noqa: BLE001
        out["vix_error"] = f"{type(e).__name__}: {e}"
    return out


def lines(p: dict) -> list[str]:
    """Plain-text lines for the PRE tab and the bot's Prep step."""
    r = p.get("rib")
    out = [f"PREP BIAS: {p.get('bias', 'NEUTRAL')} (SPY 10-min Pivot Ribbon, extended "
           "hours, our framing of V19)"
           + (f": close {r['close']}, 8 EMA {r['ema8']}, 21 EMA {r['ema21']}, "
              f"13 EMA {r['ema13']}, 48 EMA {r['ema48']}" if r else ": no ribbon read")]
    v = p.get("vix")
    if v:
        out.append(f"PREP VIX PIVOT: {v['pivot']} (Saty V19: nearest VIX ATR level, "
                   f"{v['level_name']} {v['level']}, to the .5). VIX {v['vix']} is "
                   f"{v['side']} it -> {v['reads']}.")
    else:
        out.append("PREP VIX PIVOT: no VIX read")
    return out


def save(p: dict) -> Path:
    f = plan_path(datetime.fromisoformat(p["day"]).date())
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(p, indent=1))
    tmp.replace(f)
    return f


def load(day) -> dict | None:
    try:
        return json.loads(plan_path(day).read_text())
    except (OSError, ValueError):
        return None
