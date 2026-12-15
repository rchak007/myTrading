#!/usr/bin/env python3
"""
phase_oscillator.py
===================
Saty Phase Oscillator — a line-for-line port of the Pine v6 script he pasted
(Chakravarti, 2026-12-13; "Saty Phase Oscillator", (C) 2022-2026 Saty
Mahajan). Information only: NOT wired into any bot, sheet or email yet —
his words: "you can wait on how to use it - i will later study watch his
videos".

    pivot  = ema(close, 21)
    atr    = atr(14)                         Pine: rma of true range
    raw    = (close - pivot) / (3 * atr) * 100
    osc    = ema(raw, 3)                     the line

Zones (the plotted lines): +100 / +61.8 / +23.6 / -23.6 / -61.8 / -100
    >= +100   extended up        <= -100   extended down
    >= +61.8  distribution       <= -61.8  accumulation
    +-23.6    neutral band

Colour: green when osc >= 0, red below — or grey ("Compression") while the
compression tracker is on.

Compression tracker (Bollinger vs ATR around the 21 EMA pivot):
    stdev       = stdev(close, 21)           Pine stdev = population
    bband_up/dn = pivot +- 2 * stdev
    above pivot:  compression = bband_up - (pivot + 2 * atr)
                  in_expansion = bband_up - (pivot + 1.854 * atr)
    below pivot:  compression = (pivot - 2 * atr) - bband_dn
                  in_expansion = (pivot - 1.854 * atr) - bband_dn
    expansion   = compression[1] <= compression          (widening)
    tracker     = OFF if expansion and in_expansion > 0
                  ON  elif compression <= 0
                  OFF otherwise

Mean-reversion dots (yellow): the oscillator LEAVING a zone —
    leaving accumulation   osc[1] <= -61.8 and osc > -61.8
    leaving extreme down   osc[1] <= -100  and osc > -100
    leaving distribution   osc[1] >= 61.8  and osc < 61.8
    leaving extreme up     osc[1] >= 100   and osc < 100

"Time Warp" (computing it on another timeframe) is not ported: pass the bars
of the timeframe you want.
"""
from __future__ import annotations

import math

PIVOT_LEN = 21
ATR_LEN = 14
STDEV_LEN = 21
SMOOTH_LEN = 3
EXPANSION_ATR = 1.854
COMPRESSION_ATR = 2.0
WINDOW = 600             # bars used; the EMAs / RMA settle long before this

ZONES = [(100.0, "extended up"), (61.8, "distribution"), (23.6, "up"),
         (-23.6, "neutral"), (-61.8, "down"), (-100.0, "accumulation")]
# Below -100 = "extended down". The names for +-23.6..61.8 ("up" / "down")
# are ours; Saty's script only labels the lines.


def _ema(xs, n):
    """Pine ta.ema: seeded with the SMA of the first n non-missing values,
    None where not warm. Missing inputs before the seed are skipped."""
    out = [None] * len(xs)
    a = 2.0 / (n + 1)
    v, buf = None, []
    for i, x in enumerate(xs):
        if x is None:
            continue
        if v is None:
            buf.append(x)
            if len(buf) == n:
                v = sum(buf) / n
                out[i] = v
            continue
        v = a * x + (1 - a) * v
        out[i] = v
    return out


def _rma(xs, n):
    """Pine ta.rma (Wilder): seeded with the SMA of the first n values."""
    out = [None] * len(xs)
    v, buf = None, []
    for i, x in enumerate(xs):
        if v is None:
            buf.append(x)
            if len(buf) == n:
                v = sum(buf) / n
                out[i] = v
            continue
        v = (x + (n - 1) * v) / n
        out[i] = v
    return out


def _stdev(xs, i, n):
    w = xs[i - n + 1:i + 1]
    m = sum(w) / n
    return math.sqrt(sum((x - m) ** 2 for x in w) / n)


def zone(osc: float) -> str:
    for lvl, name in ZONES:
        if osc >= lvl if lvl > 0 else osc > lvl:
            return name
    return "extended down"


def series(bars):
    """One dict per bar (oldest -> newest), None where not warm.

    `bars`: dicts with high / low / close (closed bars only), oldest first.
    Keys: osc, raw, pivot, atr, above_pivot, compression (the tracker),
    and the four leaving_* crosses.
    """
    bars = list(bars)[-WINDOW:]
    h = [float(b["high"]) for b in bars]
    lo = [float(b["low"]) for b in bars]
    c = [float(b["close"]) for b in bars]
    n = len(c)
    # ta.atr = rma(tr(true), 14): the first bar's TR is high - low.
    tr = [h[0] - lo[0] if n else 0.0] + [
        max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1]))
        for i in range(1, n)]
    atr = _rma(tr, ATR_LEN)
    pivot = _ema(c, PIVOT_LEN)
    raw = [((c[i] - pivot[i]) / (3.0 * atr[i]) * 100.0)
           if pivot[i] is not None and atr[i] else None for i in range(n)]
    osc = _ema(raw, SMOOTH_LEN)

    out, comp_prev = [], None
    for i in range(n):
        if osc[i] is None or i < STDEV_LEN - 1:
            out.append(None)
            comp_prev = None
            continue
        p, a = pivot[i], atr[i]
        sd = _stdev(c, i, STDEV_LEN)
        above = c[i] >= p
        bb_up, bb_dn = p + 2.0 * sd, p - 2.0 * sd
        if above:
            comp = bb_up - (p + COMPRESSION_ATR * a)
            in_exp = bb_up - (p + EXPANSION_ATR * a)
        else:
            comp = (p - COMPRESSION_ATR * a) - bb_dn
            in_exp = (p - EXPANSION_ATR * a) - bb_dn
        expansion = comp_prev is not None and comp_prev <= comp
        if expansion and in_exp > 0:
            tracker = False
        elif comp <= 0:
            tracker = True
        else:
            tracker = False
        comp_prev = comp
        o = osc[i]
        o1 = osc[i - 1] if i > 0 else None
        out.append({
            "osc": o, "raw": raw[i], "pivot": p, "atr": a, "above_pivot": above,
            "compression": tracker,
            "leaving_accumulation": o1 is not None and o1 <= -61.8 and o > -61.8,
            "leaving_extreme_down": o1 is not None and o1 <= -100.0 and o > -100.0,
            "leaving_distribution": o1 is not None and o1 >= 61.8 and o < 61.8,
            "leaving_extreme_up": o1 is not None and o1 >= 100.0 and o < 100.0,
        })
    return out


def read(bars) -> dict | None:
    """The state on the LAST bar, or None without enough history (~25 bars)."""
    s = [x for x in series(bars) if x is not None]
    if not s:
        return None
    r = dict(s[-1])
    r["prev_osc"] = s[-2]["osc"] if len(s) > 1 else None
    r["zone"] = zone(r["osc"])
    r["color"] = ("grey (compression)" if r["compression"]
                  else "green" if r["osc"] >= 0 else "red")
    r["crosses"] = [k[len("leaving_"):].replace("_", " ") for k in
                    ("leaving_accumulation", "leaving_extreme_down",
                     "leaving_distribution", "leaving_extreme_up") if r[k]]
    return r


def text(r: dict | None, bar: str = "") -> str:
    """One line for a sheet / email, once he decides where it goes."""
    if not r:
        return "— not enough bars for the Phase Oscillator —"
    where = f" ({bar})" if bar else ""
    trend = ""
    if r.get("prev_osc") is not None:
        trend = " rising" if r["osc"] > r["prev_osc"] else " falling"
    line = f"PO {r['osc']:+.1f}{trend}{where} · {r['zone']}"
    if r["compression"]:
        line += " · COMPRESSION"
    if r["crosses"]:
        line += " · 🟡 leaving " + " & ".join(r["crosses"])
    return line
