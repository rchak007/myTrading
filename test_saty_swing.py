#!/usr/bin/env python3
"""test_saty_swing.py — the Dashboard's SATY swing read, without a broker."""
import pandas as pd

import saty_swing as ss


def _df(closes, wick=1.0):
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    return pd.DataFrame({"High": [c + wick for c in closes],
                         "Low": [c - wick for c in closes],
                         "Close": closes}, index=idx)


def test_flat_market_waits_inside_the_box():
    r = ss.evaluate(_df([100.0] * 700))
    assert r["Saty_State"] == "WAIT" and r["Saty_Side"] == ""


def test_steady_uptrend_is_a_call_that_waits_for_the_pullback():
    r = ss.evaluate(_df([100 * 1.004 ** i for i in range(700)]))
    assert r["Saty_Side"] == "CALL" and r["Saty_State"] == "SETUP"
    assert "8 EMA" in r["Saty_Why"]


def test_too_little_history_is_none():
    assert ss.evaluate(_df([100.0] * 40)) is None


def test_ready_lines_carry_option_and_both_stops():
    row = {"Saty_State": "READY", "Saty_Side": "CALL", "Saty_Why": "x",
           "Saty_Asof": "2026-12-09", "Saty_PC": 90, "Saty_ATR": 20,
           "Saty_Trig_Up": 94.7, "Saty_Trig_Dn": 85.3, "Saty_618_Up": 102.4,
           "Saty_618_Dn": 77.6, "Saty_Full_Up": 110, "Saty_Full_Dn": 70}
    c = {"expiry": "2027-01-15", "strike": 100.0, "right": "C", "dte": 36,
         "delta": 0.51, "bid": 4.0, "ask": 4.4}
    lines = ss.dashboard_lines(row, c)
    assert "mid $4.20 = $420/contract" in lines[2]
    assert "option stop $2.10" in lines[2]
    assert "daily close below 90" in lines[3]
    assert ss.holding_hint(row, 0) == ""
    assert "add or buy back" in ss.holding_hint(row, 10)
    put = {**row, "Saty_Side": "PUT"}
    assert "trim" in ss.holding_hint(put, 10)


def test_pick_option_prefers_atm_in_30_45_days():
    base = {"right": "C", "bid": 5.0, "ask": 5.2, "mark": 5.1, "oi": 500}
    chain = {"contracts": [
        {**base, "strike": 100, "dte": 37, "delta": 0.52},
        {**base, "strike": 110, "dte": 37, "delta": 0.30},
        {**base, "strike": 100, "dte": 10, "delta": 0.50},   # too short
        {**base, "strike": 100, "dte": 37, "delta": 0.50, "right": "P"},
    ]}
    c = ss.pick_option(chain, "CALL")
    assert c["strike"] == 100 and c["dte"] == 37 and c["right"] == "C"


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"  ok  {name}")
            except Exception as e:                       # noqa: BLE001
                fails += 1; print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{fails} failure(s)")
