#!/usr/bin/env python3
"""Tests for phase_oscillator.py. Run directly."""
import math
from datetime import datetime, timedelta

import phase_oscillator as po


def _bars(closes, spread=1.0):
    t0 = datetime(2026, 1, 1)
    return [{"t": t0 + timedelta(minutes=3 * i), "high": c + spread,
             "low": c - spread, "close": c} for i, c in enumerate(closes)]


def test_pine_ema_and_rma_seed_with_the_sma():
    assert po._ema([1, 2, 3, 4], 3) == [None, None, 2.0, 3.0]
    assert po._ema([None, None, 3, 6, 9], 2)[:4] == [None, None, None, 4.5]
    r = po._rma([2, 4, 6, 8], 2)
    assert r == [None, 3.0, 4.5, 6.25]


def test_steady_uptrend_is_positive_and_green():
    r = po.read(_bars([100 + 0.8 * i for i in range(120)]))
    assert r and r["osc"] > 23.6 and r["above_pivot"], r
    assert r["color"] in ("green", "grey (compression)")
    assert "PO +" in po.text(r, "3m")


def test_steady_downtrend_is_negative():
    r = po.read(_bars([200 - 0.8 * i for i in range(120)]))
    assert r["osc"] < -23.6 and not r["above_pivot"], r
    assert r["zone"] in ("down", "accumulation", "extended down")


def test_quiet_market_is_compression():
    wide = [100 + 6 * math.sin(i / 2.0) for i in range(60)]
    tight = [100 + 0.05 * ((-1) ** i) for i in range(40)]
    r = po.read(_bars(wide + tight, spread=1.5))
    assert r["compression"], r
    assert "COMPRESSION" in po.text(r)


def test_leaving_distribution_dot_after_a_spike_fades():
    closes = [100.0] * 60 + [100 + 4 * i for i in range(1, 12)]
    s = po.series(_bars(closes, spread=0.5))
    peak = max(x["osc"] for x in s if x)
    assert peak >= 61.8, peak
    closes += [closes[-1] - 6 * i for i in range(1, 15)]
    s = po.series(_bars(closes, spread=0.5))
    assert any(x and x["leaving_distribution"] for x in s)


def test_zone_names():
    assert po.zone(120) == "extended up"
    assert po.zone(70) == "distribution"
    assert po.zone(30) == "up"
    assert po.zone(0) == "neutral"
    assert po.zone(-30) == "down"
    assert po.zone(-70) == "accumulation"
    assert po.zone(-130) == "extended down"


def test_too_few_bars_is_none():
    assert po.read(_bars([100.0] * 10)) is None
    assert "not enough" in po.text(None)


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:                       # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
