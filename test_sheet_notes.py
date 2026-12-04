#!/usr/bin/env python3
"""
test_sheet_notes.py
===================
The NOTES tab (TICKER · Date · NOTES, typed by hand) feeds one NOTES line in
each Dashboard block: the first three of that ticker's rows, "; "-joined.
"""
import pandas as pd

import orders_sheet as o


def test_parse_by_header_and_skip_blanks():
    vals = [["TICKER", "Date", "NOTES"],
            ["pbls", "12/4/26", "move the cash to SPY"],
            ["", "12/4/26", "no ticker, skipped"],
            ["SPCX", "12/5/26", ""],
            ["PBLS", "12/6/26", "fenced it"]]
    n = o.parse_sheet_notes(vals)
    assert n == {"PBLS": [("12/4/26", "move the cash to SPY"),
                          ("12/6/26", "fenced it")]}


def test_columns_found_by_name_not_position():
    vals = [["Date", "NOTES", "TICKER"], ["12/4/26", "hello", "GOOG"]]
    assert o.parse_sheet_notes(vals) == {"GOOG": [("12/4/26", "hello")]}


def _block(notes):
    o._SHEET_NOTES = notes
    pos = pd.DataFrame([{"Ticker": "BE", "Acct": "171", "Qty": 23,
                         "Avg_Cost": 217.85, "Market_Value": 6518.43,
                         "Unrealized_PL": 1507.88, "Has_Stop": "P",
                         "Has_Trim": "N", "Has_Dip": "N", "Has_Breakout": "N",
                         "Seed_Reserved": ""}])
    rows, _ = o.build_dashboard(pos, None, {"BE": {"quote": {"lastPrice": 283}}},
                                set(), None, None, None, only=["BE"])
    o._SHEET_NOTES = {}
    labels = [r[1] if len(r) > 1 else "" for r in rows]
    i = labels.index("NOTES")
    assert labels.index("ORDERS") > i, "NOTES must sit above ORDERS"
    return rows[i][2]


def test_first_three_joined_then_a_count():
    line = _block({"BE": [(f"12/{d}/26", f"n{d}") for d in range(1, 6)]})
    assert line.startswith("12/1/26 n1; 12/2/26 n2; 12/3/26 n3")
    assert "n4" not in line and "+2 more" in line


def test_no_notes_still_shows_the_line():
    assert _block({}) == "— none —"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")
