#!/usr/bin/env python3
"""Tests for ttm_squeeze.py and its sheet / signals wiring. Run directly."""
import math
from datetime import datetime, timedelta

import pandas as pd

import ttm_squeeze as tq


def _bars(closes, spread=0.5):
    t0 = datetime(2026, 1, 1)
    return [{"t": t0 + timedelta(days=i), "high": c + spread, "low": c - spread,
             "close": c} for i, c in enumerate(closes)]


def _wide_then_tight(n_wide=60, n_tight=30):
    """Big swings (no squeeze), then a tight range (Bollinger inside Keltner)."""
    wide = [100 + 8 * math.sin(i / 2.0) for i in range(n_wide)]
    tight = [100 + 0.05 * ((-1) ** i) for i in range(n_tight)]
    return wide, tight


def test_tight_range_is_squeeze_on_with_dot_count():
    wide, tight = _wide_then_tight()
    r = tq.read(_bars(wide + tight, 1.0))
    assert r["state"] == "ON", r
    assert r["dots"] >= 3, r
    assert tq.highlight(r) == "ttm_on"
    assert "SQUEEZE ON" in tq.text(r)


def test_break_up_after_squeeze_is_fired_bull():
    wide, tight = _wide_then_tight()
    pre = [{"t": datetime(2026, 1, 1) + timedelta(days=i), "high": c + 4.0,
            "low": c - 4.0, "close": c} for i, c in enumerate(wide)]
    sq = [{"t": datetime(2026, 4, 1) + timedelta(days=i), "high": c + 1.0,
           "low": c - 1.0, "close": c} for i, c in enumerate(tight)]
    pop = [{"t": datetime(2026, 6, 1) + timedelta(days=i), "high": 100 + 3 * (i + 1) + 1,
            "low": 100 + 3 * (i + 1) - 1, "close": 100 + 3 * (i + 1)} for i in range(3)]
    r = tq.read(pre + sq + pop)
    assert r["state"] == "FIRED", r
    assert r["side"] == "BULL" and r["fired_ago"] >= 1 and r["was"] >= 3, r
    assert tq.highlight(r) == "ttm_bull"
    assert "FIRED ↑ UP" in tq.text(r)


def test_colours_follow_the_pine_script():
    assert tq.COLOR[("up", True)] == "aqua"            # #00ffff
    assert tq.COLOR[("down", True)] == "dark aqua"     # #009b9b
    assert tq.COLOR[("up", False)] == "dark magenta"   # #cc00cc
    assert tq.COLOR[("down", False)] == "pink"         # #ff9bff


def test_linreg_end_matches_a_straight_line():
    assert abs(tq._linreg_end([1, 3, 5, 7, 9]) - 9) < 1e-9
    assert abs(tq._linreg_end([2, 2, 2]) - 2) < 1e-9


def test_too_few_bars_is_none():
    assert tq.read(_bars([100.0] * 20)) is None
    assert "not enough" in tq.text(None)


def test_signals_table_carries_ttm_even_without_a_swing_read():
    import saty_swing
    closes = [100 + 5 * math.sin(i / 3.0) for i in range(50)]   # < 60: no SATY
    df = pd.DataFrame({"High": [c + 1 for c in closes], "Low": [c - 1 for c in closes],
                       "Close": closes},
                      index=pd.date_range("2026-01-01", periods=50, freq="B"))
    tab = saty_swing.table_from({"XYZ": df}, log=lambda *_: None,
                                hourly={"XYZ": saty_swing._bars(df)})   # Swing = 1h
    assert len(tab) == 1
    row = tab.iloc[0]
    assert pd.isna(row["Saty_State"])
    # Multi-day reads these bars as 1-hour; Swing rolls them into 4-hour
    # (2026-12-20), too few here for a squeeze.
    assert row["TTMMD_State"] in ("ON", "FIRED", "OFF")
    assert str(row["TTMMD_Line"]).strip()


def test_dashboard_row_is_labelled_and_painted_by_state():
    import orders_sheet as osh
    sig = pd.DataFrame([{"Ticker": "AAA", "TTM_State": "ON", "TTM_Side": "BEAR",
                         "TTM_Line": "🔴 SQUEEZE ON · 3rd red dot"},
                        {"Ticker": "BBB", "TTM_State": "FIRED", "TTM_Side": "BEAR",
                         "TTM_Line": "🟢 SQUEEZE FIRED ↓ DOWN"}])
    rows, marks = [], {k: [] for k in ("label", "ttm_on", "ttm_bull",
                                       "ttm_bear", "ttm_off")}

    def add(v):
        rows.append(v)
        return len(rows)

    osh._ttm_row(add, marks, "AAA", sig, "swing")
    osh._ttm_row(add, marks, "BBB", sig, "swing")
    osh._ttm_row(add, marks, "ZZZ", sig, "swing")  # no row: nothing written
    assert rows[0][1] == "TTM SQUEEZE · 4h" and "SQUEEZE ON" in rows[0][2]
    assert marks["ttm_on"] == [1] and marks["ttm_bear"] == [2]
    assert len(rows) == 2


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
