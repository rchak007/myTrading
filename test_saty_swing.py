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


# ── Schwab daily bars (2026-12-11: "use Schwab api ... and not yahoo") ──
class _FakeRaw:
    """Stands in for the schwabdev client; also proves it IS the source."""
    account_linked = True                       # _raw_client passes it through

    def __init__(self, days):
        self.days, self.calls = days, []

    def price_history(self, sym, **kw):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        self.calls.append((sym, kw))
        ct = ZoneInfo("America/Chicago")        # Schwab stamps dailies at 00:00 CT
        return {"candles": [
            {"datetime": int(datetime(d.year, d.month, d.day, tzinfo=ct).timestamp() * 1000),
             "open": 100 + i, "high": 101 + i, "low": 99 + i, "close": 100.5 + i}
            for i, d in enumerate(self.days)]}


def _et(y, m, d, hh, mm):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime(y, m, d, hh, mm, tzinfo=ZoneInfo("America/New_York"))


def test_daily_bars_come_from_schwab_cached_and_without_todays_live_bar():
    import tempfile
    from datetime import date
    from pathlib import Path
    ss.CACHE_DIR = Path(tempfile.mkdtemp())
    ss.PAUSE_S = 0
    raw = _FakeRaw([date(2026, 12, 9), date(2026, 12, 10), date(2026, 12, 11)])
    noon = _et(2026, 12, 11, 12, 0)
    out = ss.fetch_daily_many(["AAPL", "SN64-USD", "^SPX"], log=lambda *_: None,
                              client=raw, now=noon)
    assert sorted(c[0] for c in raw.calls) == ["$SPX", "AAPL"]   # crypto never asked
    assert all(c[1]["frequencyType"] == "daily" for c in raw.calls)
    df = out["AAPL"]
    assert [i.date() for i in df.index] == [date(2026, 12, 9), date(2026, 12, 10)]
    # Same day, still before the close: served from the cache, no new call.
    ss.fetch_daily_many(["AAPL"], log=lambda *_: None, client=raw,
                        now=_et(2026, 12, 11, 14, 0))
    assert len(raw.calls) == 2
    # After 16:15 ET: one refetch, and today's bar now counts.
    out = ss.fetch_daily_many(["AAPL"], log=lambda *_: None, client=raw,
                              now=_et(2026, 12, 11, 16, 30))
    assert len(raw.calls) == 3
    assert out["AAPL"].index[-1].date() == date(2026, 12, 11)


def test_saty_trades_rows_start_at_column_g_and_put_ready_first():
    import orders_sheet as osh
    base = {"Saty_PC": 100, "Saty_ATR": 10, "Saty_Trig_Up": 102.36,
            "Saty_Trig_Dn": 97.64, "Saty_618_Up": 106.18, "Saty_618_Dn": 93.82,
            "Saty_Full_Up": 110, "Saty_Full_Dn": 90, "Saty_Asof": "2026-12-10"}
    sig = pd.DataFrame([
        {"Ticker": "AAA", "Saty_State": "WAIT", "Saty_Side": "", "Saty_Why": "box", **base},
        {"Ticker": "BBB", "Saty_State": "READY", "Saty_Side": "CALL", "Saty_Why": "dip held", **base},
        {"Ticker": "CCC", "Saty_State": "SETUP", "Saty_Side": "PUT", "Saty_Why": "x", **base},
    ])
    pos = pd.DataFrame([{"Ticker": "BBB", "Acct": "1", "Qty": 10},
                        {"Ticker": "BBB", "Acct": osh.TOTAL, "Qty": 10}])
    rows = osh.build_saty_trades({"AAA", "BBB", "CCC"}, sig, pos, {})
    assert rows[0][0] == "TICKER"
    assert all(len(r) == 2 for r in rows)                  # G and H only
    tickers = [r[0] for r in rows[1:] if r[0] and not r[0].startswith("—")]
    assert tickers == ["BBB", "CCC", "AAA"]                # READY, SETUP, WAIT
    names = [r[0] for r in rows]
    assert names.index("BBB") < names.index("— NOT READY —") < names.index("CCC")
    bbb = [r[1] for r in rows if r[0] == "BBB" or r[0] == ""][:6]
    assert any("You hold 10" in ln for ln in bbb)          # held qty, TOTAL not doubled


def test_saty_trades_never_touches_columns_a_to_f():
    import orders_sheet as osh

    class WS:
        row_count = 100
        def __init__(self): self.cleared, self.updates = [], []
        def batch_clear(self, r): self.cleared += r
        def update(self, values, range_name, value_input_option): self.updates.append(range_name)
        def resize(self, rows): self.row_count = rows

    ws = WS()
    book = type("B", (), {"worksheet": lambda self, n: ws})()
    sig = pd.DataFrame([{"Ticker": "AAA", "Saty_State": "WAIT", "Saty_Side": "",
                         "Saty_Why": "box", "Saty_PC": 1, "Saty_Asof": "x"}])
    osh.write_saty_trades(book, {"AAA"}, sig, None, log=lambda *_: None)
    assert ws.updates == ["G1"]
    assert all(r.startswith("G") for r in ws.cleared)


def test_over_70pct_of_month_atr_used_is_late_not_ready():
    # A steady fall all month: past the put trigger, ribbon stacked down, and
    # the month's range is most of the monthly ATR -> LATE, never READY/SETUP.
    import saty_levels as sl
    d = pd.bdate_range("2025-01-01", "2026-12-10")
    closes, px = [], 100.0
    for day in d:
        if day.year == 2026 and day.month == 12:
            px -= 1.2
        closes.append(px)
    df = pd.DataFrame({"High": [c + 0.3 for c in closes],
                       "Low": [c - 0.3 for c in closes],
                       "Close": closes}, index=d)
    r = ss.evaluate(df)
    lv = sl.atr_levels(ss._bars(df), mode="swing", asof=d[-1].date())
    assert r["Saty_Used"] > 70, r
    if r["Saty_Side"] == "PUT" and r["Saty_State"] not in ("EXTENDED", "TRIGGER"):
        assert r["Saty_State"] == "LATE", r
    assert r["Saty_State"] not in ("READY", "SETUP"), (r, lv["atr"])


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"  ok  {name}")
            except Exception as e:                       # noqa: BLE001
                fails += 1; print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{fails} failure(s)")
