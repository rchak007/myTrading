#!/usr/bin/env python3
"""
ttm_squeeze.py
==============
TTM Squeeze, a line-for-line port of the TradingView script he pasted
(Chakravarti, 2026-12-12; the public "TTM Squeeze" by Greeny, based on the
DailyFX thread). Information only.

    bband   = sma(close, 20) + 2 * stdev(close, 20)       Pine stdev = population
    keltner = ema(close, 20) + 1 * ema(tr, 20)
    diff    = bband - keltner
    dot     = RED when diff < 0  (Bollinger inside Keltner: the SQUEEZE is on)
              GREEN otherwise    (released / no squeeze)
    e1      = (highest(high, 20) + lowest(low, 20)) / 2 + sma(close, 20)
    osc     = linreg(close - e1 / 2, 20, 0)                the histogram
    colour  = osc rising:  >= 0 aqua (#00ffff)      < 0 dark magenta (#cc00cc)
              osc falling: >= 0 dark aqua (#009b9b)  < 0 light pink (#ff9bff)

So bright = momentum building, dark = momentum fading, on either side.

How the comments he quoted read it (kept here so the text on the sheet can
say it, not so the code trades on it):
  * red dots = compression; green after red = the squeeze FIRED. The break
    usually continues the previous trend and lasts ~5-8 bars (John Carter).
  * aqua turning dark aqua = bullish momentum running out -> take profits.
  * one commenter only enters on the 3rd red dot, and reads a histogram
    that turns while the dots are red as the direction of the coming move.

The SPX bot only LOGS this at the trigger for now (his words: "For Saty bot,
we can calculate but i will later tell how to use").
"""
from __future__ import annotations

import math

LENGTH = 20
FIRE_WINDOW = 8          # bars after a release still called "fired" (Carter: 5-8)
WINDOW = 400             # bars used; EMAs settle long before this

COLOR = {("up", True): "aqua", ("up", False): "dark magenta",
         ("down", True): "dark aqua", ("down", False): "pink"}
MOMENTUM = {"aqua": "bull, building", "dark aqua": "bull, fading",
            "dark magenta": "bear, fading", "pink": "bear, building"}


def _sma(xs, i, n):
    return sum(xs[i - n + 1:i + 1]) / n


def _stdev(xs, i, n):
    m = _sma(xs, i, n)
    return math.sqrt(sum((x - m) ** 2 for x in xs[i - n + 1:i + 1]) / n)


def _ema(xs, n):
    """Pine ema: seeded with the SMA of the first n values."""
    out = [None] * len(xs)
    if len(xs) < n:
        return out
    a = 2.0 / (n + 1)
    v = sum(xs[:n]) / n
    out[n - 1] = v
    for i in range(n, len(xs)):
        v = a * xs[i] + (1 - a) * v
        out[i] = v
    return out


def _linreg_end(ys):
    """Value of the least-squares line at the LAST point (Pine offset 0)."""
    n = len(ys)
    xm = (n - 1) / 2.0
    ym = sum(ys) / n
    sxx = sum((x - xm) ** 2 for x in range(n))
    sxy = sum((x - xm) * (y - ym) for x, y in enumerate(ys))
    slope = sxy / sxx if sxx else 0.0
    return ym + slope * (n - 1 - xm)


def series(bars, length: int = LENGTH):
    """[(squeeze_on, osc)] per bar, oldest -> newest; None where not warm.

    `bars`: dicts with high / low / close (closed bars only), oldest first.
    """
    bars = list(bars)[-WINDOW:]
    h = [float(b["high"]) for b in bars]
    lo = [float(b["low"]) for b in bars]
    c = [float(b["close"]) for b in bars]
    n = len(c)
    tr = [h[0] - lo[0]] + [max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1]))
                           for i in range(1, n)]
    ema_c, ema_tr = _ema(c, length), _ema(tr[1:], length)
    ema_tr = [None] + ema_tr                 # Pine's tr is na on the first bar
    src = [None] * n
    for i in range(length - 1, n):
        e1 = (max(h[i - length + 1:i + 1]) + min(lo[i - length + 1:i + 1])) / 2 \
            + _sma(c, i, length)
        src[i] = c[i] - e1 / 2
    out = []
    for i in range(n):
        if i < 2 * length - 2 or ema_tr[i] is None or ema_c[i] is None:
            out.append(None)
            continue
        bb = _sma(c, i, length) + 2 * _stdev(c, i, length)
        kc = ema_c[i] + ema_tr[i]
        osc = _linreg_end(src[i - length + 1:i + 1])
        out.append((bb - kc < 0, osc))
    return out


def read(bars, length: int = LENGTH) -> dict | None:
    """The state on the LAST bar. None without enough history (~40 bars).

    state  ON     red dot on the last bar; `dots` = red dots in a row
           FIRED  green now, red within the last FIRE_WINDOW bars;
                  `fired_ago` (1 = this bar is the first green), `was` = how
                  many red dots the squeeze had
           OFF    no squeeze lately
    side   BULL / BEAR from the histogram's sign
    """
    s = [x for x in series(bars, length) if x is not None]
    if len(s) < 2:
        return None
    on, osc = s[-1]
    prev = s[-2][1]
    color = COLOR[("up" if osc > prev else "down", osc >= 0)]
    r = {"on": on, "osc": osc, "color": color, "momentum": MOMENTUM[color],
         "side": "BULL" if osc >= 0 else "BEAR", "dots": 0, "fired_ago": None,
         "was": 0}
    if on:
        k = len(s) - 1
        while k >= 0 and s[k][0]:
            k -= 1
        r["dots"] = len(s) - 1 - k
        r["state"] = "ON"
        return r
    k = len(s) - 1
    while k >= 0 and not s[k][0]:
        k -= 1
    ago = len(s) - 1 - k                     # bars since the last red dot
    if k >= 0 and ago <= FIRE_WINDOW:
        j = k
        while j >= 0 and s[j][0]:
            j -= 1
        r.update(state="FIRED", fired_ago=ago, was=k - j)
    else:
        r["state"] = "OFF"
    return r


def _num(x):
    a = abs(x)
    return f"{x:+.2f}" if a >= 1 else f"{x:+.4g}"


def text(r: dict | None, bar: str = "daily") -> str:
    """One line for the Dashboard / the bot email."""
    if not r:
        return "— not enough bars for TTM Squeeze —"
    mom = f"momentum {r['momentum']} ({r['color']} {_num(r['osc'])})"
    if r["state"] == "ON":
        d = r["dots"]
        nth = {1: "1st", 2: "2nd", 3: "3rd"}.get(d, f"{d}th")
        tip = ("3rd+ red dot: the entry window in the comment's rules"
               if d >= 3 else "wait for the 3rd red dot")
        return (f"🔴 SQUEEZE ON · {nth} red dot ({bar}) · {mom} · {tip}; "
                f"the histogram's direction hints at the break")
    if r["state"] == "FIRED":
        arrow = "↑ UP" if r["side"] == "BULL" else "↓ DOWN"
        line = (f"🟢 SQUEEZE FIRED {arrow} · {r['fired_ago']} bar(s) ago after "
                f"{r['was']} red dot(s) ({bar}) · {mom} · a break usually runs 5–8 bars")
        if r["color"] in ("dark aqua", "dark magenta"):
            line += " · ⚠️ momentum fading: take-profit zone"
        return line
    return f"⚪ no squeeze ({bar}) · {mom}"


def highlight(r: dict | None) -> str:
    """Paint key for the sheet: ttm_on / ttm_bull / ttm_bear / ttm_off."""
    if not r:
        return "ttm_off"
    if r["state"] == "ON":
        return "ttm_on"
    if r["state"] == "FIRED":
        return "ttm_bull" if r["side"] == "BULL" else "ttm_bear"
    return "ttm_off"


# Signals CSV columns (jobStocksSignals via saty_swing.table_from).
COLS = ["TTM_State", "TTM_Side", "TTM_Dots", "TTM_Fired_Ago", "TTM_Osc",
        "TTM_Color", "TTM_Line"]


def columns(bars, bar: str = "daily") -> dict:
    r = read(bars)
    if not r:
        return {}
    return {"TTM_State": r["state"], "TTM_Side": r["side"], "TTM_Dots": r["dots"],
            "TTM_Fired_Ago": r["fired_ago"], "TTM_Osc": round(r["osc"], 4),
            "TTM_Color": r["color"], "TTM_Line": text(r, bar)}


def highlight_from_row(row, pfx: str = "TTM_") -> str:
    """Same paint key from a signals row (the CSV columns above; `pfx` picks
    the mode: TTM_ daily, TTMMD_ 1-hour, TTMPos_ weekly)."""
    g = (lambda k: row.get(pfx + k) if hasattr(row, "get") else None)
    st = str(g("State") or "")
    if st == "ON":
        return "ttm_on"
    if st == "FIRED":
        return "ttm_bull" if str(g("Side")) == "BULL" else "ttm_bear"
    return "ttm_off"
