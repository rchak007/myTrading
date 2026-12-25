#!/usr/bin/env python3
"""test_saty_swing.py — the Dashboard's SATY swing read, without a broker."""
import pandas as pd

import saty_swing as ss


def _df(closes, wick=1.0):
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    return pd.DataFrame({"High": [c + wick for c in closes],
                         "Low": [c - wick for c in closes],
                         "Close": closes}, index=idx)


def _ev(df, **kw):
    """Swing reads 1-hour bars since 2026-12-16; the test bars stand in."""
    return ss.evaluate(df, chart=ss._bars(df), **kw)


def test_flat_market_waits_inside_the_box():
    r = _ev(_df([100.0] * 700))
    assert r["Saty_State"] == "WAIT" and r["Saty_Side"] == ""


def test_steady_uptrend_is_a_call_that_waits_for_the_pullback():
    r = _ev(_df([100 * 1.004 ** i for i in range(700)]))
    assert r["Saty_Side"] == "CALL" and r["Saty_State"] == "SETUP"
    assert "8 EMA" in r["Saty_Why"]


def test_too_little_history_is_none():
    assert _ev(_df([100.0] * 40)) is None
    assert ss.evaluate(_df([100.0] * 700)) is None     # Swing without 1-hour bars


def test_ready_lines_have_no_option_and_carry_the_stop():
    row = {"Saty_State": "READY", "Saty_Side": "CALL", "Saty_Why": "x",
           "Saty_Asof": "2026-12-09", "Saty_PC": 90, "Saty_ATR": 20,
           "Saty_Trig_Up": 94.7, "Saty_Trig_Dn": 85.3, "Saty_618_Up": 102.4,
           "Saty_618_Dn": 77.6, "Saty_Full_Up": 110, "Saty_Full_Dn": 70}
    lines = ss.dashboard_lines(row, "swing")
    assert not any("Option" in ln or "contract" in ln for ln in lines)
    assert "4-hour close below 90" in lines[2] and "Leans UP" in lines[2]
    assert ss.holding_hint(row, 0) == ""
    assert "add or buy back" in ss.holding_hint(row, 10)
    put = {**row, "Saty_Side": "PUT"}
    assert "trim" in ss.holding_hint(put, 10)
    md = {k.replace("Saty_", "SatyMD_"): v for k, v in row.items()}
    assert "1-hour close below 90" in ss.dashboard_lines(md, "multiday")[2]
    assert "last week's close" in ss.dashboard_lines(md, "multiday")[1]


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


def _lv(p):
    return {p + "PC": 100, p + "ATR": 10, p + "Trig_Up": 102.36,
            p + "Trig_Dn": 97.64, p + "618_Up": 106.18, p + "618_Dn": 93.82,
            p + "Full_Up": 110, p + "Full_Dn": 90, p + "Asof": "2026-12-10"}


def _sig3(t, md, md_side, sw="WAIT", pos="WAIT"):
    r = {"Ticker": t, **_lv("SatyMD_"), **_lv("Saty_"), **_lv("SatyPos_"),
         "SatyMD_State": md, "SatyMD_Side": md_side, "SatyMD_Why": "m",
         "Saty_State": sw, "Saty_Side": "", "Saty_Why": "s",
         "SatyPos_State": pos, "SatyPos_Side": "", "SatyPos_Why": "p",
         "TTMMD_Line": "🔴 SQUEEZE ON", "TTM_Line": "⚪ no squeeze",
         "TTMPos_Line": "🟢 FIRED"}
    return r


def test_saty_trades_a_is_ticker_bcd_are_modes_ready_on_multiday_first():
    import orders_sheet as osh
    sig = pd.DataFrame([_sig3("AAA", "WAIT", ""), _sig3("BBB", "READY", "CALL"),
                        _sig3("CCC", "SETUP", "PUT", sw="READY")])
    pos = pd.DataFrame([{"Ticker": "BBB", "Acct": "1", "Qty": 10},
                        {"Ticker": "BBB", "Acct": osh.TOTAL, "Qty": 10}])
    rows = osh.build_saty_trades({"AAA", "BBB", "CCC", "ZZZ"}, sig, pos)
    assert rows[0][0] == "TICKER" and "MULTI-DAY" in rows[0][1]
    assert "SWING" in rows[0][2] and "POSITION" in rows[0][3]
    assert all(len(r) == 4 for r in rows)                  # A:D only
    tickers = [r[0] for r in rows[1:] if r[0] and not r[0].startswith("—")]
    assert tickers == ["BBB", "CCC", "AAA"]                # by MULTI-DAY state
    names = [r[0] for r in rows]
    assert names.index("BBB") < names.index("— NOT READY —") < names.index("CCC")
    assert "" not in [r[0] + r[1] + r[2] + r[3] for r in rows]   # no blank rows
    b = names.index("BBB")
    block = rows[b:names.index("— NOT READY —")]
    assert block[0][1].startswith("🟢 CALL READY")
    assert any("TTM 1h: 🔴 SQUEEZE ON" == r[1] for r in block)
    assert any("TTM 4h: ⚪ no squeeze" == r[2] for r in block)
    assert any("TTM D: 🟢 FIRED" == r[3] for r in block)
    assert any(r[1].startswith("COMBINED (ATR + Ribbon + PO): ") for r in block)
    assert any(r[1].startswith("COMBINED + TTM: ") for r in block)
    assert any("You hold 10" in r[1] for r in block)       # TOTAL not doubled
    assert rows[-1][0] == "— NO READ —" and "ZZZ" in rows[-1][1]


def test_saty_trades_writes_from_row_1():
    import orders_sheet as osh

    class WS:
        row_count = 100
        def __init__(self): self.cleared, self.updates = [], []
        def batch_clear(self, r): self.cleared += r
        def update(self, values, range_name, value_input_option): self.updates.append(range_name)
        def resize(self, rows): self.row_count = rows

    ws = WS()
    book = type("B", (), {"worksheet": lambda self, n: ws})()
    sig = pd.DataFrame([_sig3("AAA", "WAIT", "")])
    osh.write_saty_trades(book, {"AAA"}, sig, None, log=lambda *_: None)
    assert ws.updates == ["A1"]
    assert ws.cleared and all(r.startswith("A1:") for r in ws.cleared)


def test_saty_trades_waits_out_the_sheets_write_quota():
    """2026-12-13: [429] write quota per minute skipped both SATY tabs."""
    import orders_sheet as osh

    class WS:
        row_count, col_count = 100, 26
        def __init__(self): self.fails, self.updates = 2, []
        def batch_clear(self, r):
            if self.fails:
                self.fails -= 1
                raise Exception("APIError: [429]: Quota exceeded for quota metric "
                                "'Write requests'")
        def update(self, values, range_name, value_input_option):
            self.updates.append(range_name)
        def resize(self, rows=None, cols=None): pass

    ws, slept = WS(), []
    book = type("B", (), {"worksheet": lambda self, n: ws})()
    sig = pd.DataFrame([_sig3("AAA", "WAIT", "")])
    osh.write_saty_trades(book, {"AAA"}, sig, None, log=lambda *_: None,
                          sleep=slept.append)
    assert ws.updates == ["A1"] and slept == [65, 65]


def test_saty_trades_clear_stays_inside_a_narrow_tab():
    """He deleted the old G:Z columns: clearing A52:Z then failed the write."""
    import orders_sheet as osh

    class WS:
        row_count, col_count = 100, 14
        def __init__(self): self.cleared, self.updates = [], []
        def batch_clear(self, r): self.cleared += r
        def update(self, values, range_name, value_input_option): self.updates.append(range_name)
        def resize(self, rows=None, cols=None):
            self.row_count = rows or self.row_count
            self.col_count = cols or self.col_count

    ws = WS()
    book = type("B", (), {"worksheet": lambda self, n: ws})()
    sig = pd.DataFrame([_sig3("AAA", "WAIT", "")])
    osh.write_saty_trades(book, {"AAA"}, sig, None, log=lambda *_: None)
    assert all(r.split(":")[1][0] == "N" for r in ws.cleared), ws.cleared
    assert ws.updates == ["A1"]
    ws2 = WS()
    ws2.col_count = 3
    book2 = type("B", (), {"worksheet": lambda self, n: ws2})()
    osh.write_saty_trades(book2, {"AAA"}, sig, None, log=lambda *_: None)
    assert ws2.col_count == 12 and ws2.cleared[0].split(":")[1][0] == "L"


def _go(t, md="WAIT", md_side="", sw="WAIT", sw_side="", ttm_md=None):
    """A row where READY means all 3 agree (PO with the side, no divergence)."""
    r = _sig3(t, md, md_side, sw=sw)
    r["Saty_Side"] = sw_side
    for p, side in (("SatyMD_", md_side), ("Saty_", sw_side)):
        r[p + "PO"] = 30 if side == "CALL" else (-30 if side == "PUT" else 0)
        r[p + "EMA8"] = 101
    for k, v in (ttm_md or {}).items():
        r["TTMMD_" + k] = v
    return r


def test_saty_summary_three_tables_each_sorted_by_its_own_mode():
    """2026-12-24: A:D by MULTI-DAY strength, E:H by SWING, I:L by POSITION."""
    import orders_sheet as osh
    sig = pd.DataFrame([
        _go("AAA"),
        _go("BBB", "READY", "PUT"),                         # MD rank 3 (no TTM read)
        _go("CCC", "READY", "CALL", ttm_md={"State": "FIRED", "Side": "BULL",
                                             "Color": "aqua", "Fired_Ago": 1}),
        _go("DDD", sw="READY", sw_side="CALL"),
    ])
    pos = pd.DataFrame([{"Ticker": "BBB", "Acct": "1", "Qty": 9},
                        {"Ticker": "BBB", "Acct": osh.TOTAL, "Qty": 9},
                        {"Ticker": "DDD", "Acct": "1", "Qty": 101.2}])
    rows = osh.build_saty_tab({"AAA", "BBB", "CCC", "DDD"}, sig, pos)
    assert all(len(r) == 12 for r in rows)
    assert "MULTI-DAY" in rows[0][0] and "SWING" in rows[0][4] and "POSITION" in rows[0][8]
    summ = rows[1:5]
    md = [r[0] for r in summ]
    assert md[:2] == ["CCC", "BBB-9"], md                  # strongest first
    assert [r[4] for r in summ][0] == "DDD-101.2"          # SWING table
    assert sorted(r[8] for r in summ) == sorted(md)        # same tickers
    assert rows[5] == [""] * 12                            # blank, then details
    assert rows[6][0] == "TICKER"
    cell = summ[0][1]
    assert cell.startswith("🟢 CALL READY") and "\nCOMBINED: " in cell and "\n+ TTM: " in cell
    # the row is the same ticker across its own table
    d = next(r for r in summ if r[4] == "DDD-101.2")
    assert d[6].startswith("🟢 CALL READY")


def test_saty_summary_any_ready_sorts_above_the_waits():
    """2026-12-24: HYPE CALL READY with a compression read sat among the WAITs."""
    import orders_sheet as osh
    coil = _go("HYP", "READY", "CALL")
    coil["SatyMD_PO_Comp"] = True                          # COMBINED: WAIT — compression
    sig = pd.DataFrame([_go("AAA"), _go("BBB"), coil, _go("NOS", "READY", "PUT"),
                        _go("SSS", "SETUP", "CALL")])
    rows = osh.build_saty_summary({"AAA", "BBB", "HYP", "NOS", "SSS"}, sig)
    assert [r[0] for r in rows[1:]] == ["NOS", "HYP", "SSS", "AAA", "BBB"]


def test_saty_crypto_summary_has_no_qty_suffix():
    import orders_sheet as osh
    sig = pd.DataFrame([_go("TAO-USD", "READY", "CALL")])
    pos = pd.DataFrame([{"Ticker": "TAO-USD", "Acct": "1", "Qty": 3}])
    rows = osh.build_saty_summary({"TAO-USD"}, sig, pos, crypto=True)
    assert rows[1][0] == "TAO-USD"


def test_strength_ladder():
    import saty_swing as sw
    strong = _go("A", "READY", "CALL", ttm_md={"State": "FIRED", "Side": "BULL",
                                                "Color": "aqua", "Fired_Ago": 2})
    assert sw.strength(strong, "multiday") == 1
    on = _go("A", "READY", "CALL", ttm_md={"State": "ON", "Side": "BEAR",
                                            "Color": "red", "Dots": 3})
    assert sw.strength(on, "multiday") == 2
    assert sw.strength(_go("A"), "multiday") == 12          # WAIT, nothing
    assert sw.strength({"Ticker": "A"}, "multiday") == 13   # no read


def test_overnight_reads_tickers_without_the_qty_suffix():
    import orders_sheet as osh
    import saty_trades_sheets as sts
    col = ["TICKER (by MULTI-DAY strength)", "ARM-18", "AEHR-9", "BRK-B", "NVDA",
           "", "TICKER", "ARM", "— NOT READY —", "DDD-101.2"]
    ws = type("W", (), {"col_values": lambda self, n: col})()
    book = type("B", (), {"worksheet": lambda self, n: ws})()
    assert sts.tickers_on_tab(book, osh) == ["AEHR", "ARM", "BRK-B", "DDD", "NVDA"]


def test_hourly_rollup_matches_tradingview_hours_and_drops_the_live_one():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    c = []
    for hh, mm, px in [(9, 0, 1), (9, 30, 10), (10, 0, 11), (10, 30, 12), (11, 0, 13),
                       (15, 30, 20), (16, 0, 99)]:
        t = datetime(2026, 12, 11, hh, mm, tzinfo=et)
        c.append({"datetime": int(t.timestamp() * 1000), "high": px + 1,
                  "low": px - 1, "close": px})
    now = datetime(2026, 12, 11, 11, 15, tzinfo=et)       # 10:30 bar still live
    h = ss.to_hourly(c, now)
    assert [b["t"].strftime("%H:%M") for b in h] == ["09:30"]
    assert h[0]["close"] == 11 and h[0]["high"] == 12 and h[0]["low"] == 9
    later = datetime(2026, 12, 11, 17, 0, tzinfo=et)
    h = ss.to_hourly(c, later)
    assert [b["t"].strftime("%H:%M") for b in h] == ["09:30", "10:30", "15:30"]


def test_weekly_drops_the_running_week():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    days = pd.bdate_range("2026-11-30", "2026-12-10")      # Thu Dec 10 last
    d = [{"t": i.to_pydatetime(), "high": 2.0, "low": 1.0, "close": 1.5} for i in days]
    wed = datetime(2026, 12, 10, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    assert len(ss.weekly(d, wed)) == 1
    sat = datetime(2026, 12, 12, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    assert len(ss.weekly(d, sat)) == 2


def test_table_has_all_three_modes():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    df = _df([100 * 1.002 ** i for i in range(1300)])
    t0 = datetime(2026, 9, 1, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    hourly = [{"t": t0 + timedelta(hours=i), "high": 101 + i * .01,
               "low": 99 + i * .01, "close": 100 + i * .01} for i in range(3000)]
    tab = ss.table_from({"AAA": df}, log=lambda *_: None, hourly={"AAA": hourly},
                        now=datetime(2030, 1, 1, tzinfo=ZoneInfo("America/New_York")))
    r = tab.iloc[0]
    for p in ("SatyMD_", "Saty_", "SatyPos_"):
        assert isinstance(r[p + "State"], str) and r[p + "State"], p
    for p in ("TTMMD_", "TTM_", "TTMPos_"):
        assert str(r[p + "Line"]).strip(), p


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
    r = _ev(df)
    lv = sl.atr_levels(ss._bars(df), mode="swing", asof=d[-1].date())
    assert r["Saty_Used"] > 70, r
    if r["Saty_Side"] == "PUT" and r["Saty_State"] not in ("EXTENDED", "TRIGGER"):
        assert r["Saty_State"] == "LATE", r
    assert r["Saty_State"] not in ("READY", "SETUP"), (r, lv["atr"])


def test_4h_rollup_stock_blocks_and_drops_the_unfinished_one():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    d0 = datetime(2026, 12, 14, 9, 30, tzinfo=et)
    h = [{"t": d0 + timedelta(hours=i), "high": 10 + i, "low": 5 + i,
          "close": 7 + i} for i in range(7)]                # 9:30 ... 15:30
    b = ss.to_4h(h)
    assert [x["t"].strftime("%H:%M") for x in b] == ["09:30", "13:30"]
    assert b[0]["high"] == 13 and b[0]["low"] == 5 and b[0]["close"] == 10
    assert ss.to_4h(h[:6])[-1]["t"].strftime("%H:%M") == "09:30"   # 15:30 not in yet
    assert len(ss.to_4h(h[:3])) == 0


def test_4h_rollup_crypto_utc_blocks():
    from datetime import datetime, timedelta, timezone
    d0 = datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc)
    h = [{"t": d0 + timedelta(hours=i), "high": 2, "low": 1, "close": 1.5}
         for i in range(10)]                                  # 00..09 UTC
    assert [x["t"].hour for x in ss.to_4h(h, crypto=True)] == [0, 4]


def test_divergence_bear_and_bull():
    def bars(hs):
        return [{"high": x + 1, "low": x - 1, "close": x} for x in hs]
    hs = [100] * 10 + [100, 102, 105, 102, 100, 99, 98, 99, 101, 103, 106]
    po_hi = [{"osc": 50.0}] * len(hs)
    po_hi = [{"osc": 80.0 if i == 12 else 40.0} for i in range(len(hs))]
    assert ss.divergence(bars(hs), po_hi) == "BEAR"           # new high, lower PO
    po_up = [{"osc": 40.0 if i == 12 else 90.0} for i in range(len(hs))]
    assert ss.divergence(bars(hs), po_up) == ""               # PO confirms
    ls = [200 - x for x in hs]
    po_lo = [{"osc": -80.0 if i == 12 else -40.0} for i in range(len(ls))]
    assert ss.divergence(bars(ls), po_lo) == "BULL"


def _combo_row(state, side="CALL", po=30.0, comp=False, div="", **ttm):
    r = {"Saty_State": state, "Saty_Side": side, "Saty_Why": "x", **_lv("Saty_"),
         "Saty_EMA8": 101, "Saty_Used": 40, "Saty_PO": po, "Saty_PO_Comp": comp,
         "Saty_PO_Div": div}
    r.update({"TTM_" + k: v for k, v in ttm.items()})
    return r


def test_combined_line_verdicts():
    assert ss.combo_line(_combo_row("READY"), "swing").startswith("🟢 CALL READY — all 3 agree")
    assert "4-hour close below 100" in ss.combo_line(_combo_row("READY"), "swing")
    assert "CAUTION" in ss.combo_line(_combo_row("READY", div="BEAR"), "swing")
    assert "STRETCHED" in ss.combo_line(_combo_row("READY", po=75), "swing")
    assert "doesn't confirm" in ss.combo_line(_combo_row("READY", po=-5), "swing")
    assert ss.combo_line(_combo_row("SETUP", "PUT", po=-30), "swing").startswith("🟡 PUT SETUP")
    assert ss.combo_line(_combo_row("READY", comp=True), "swing").startswith("⚪ WAIT — compression")
    assert ss.combo_line(_combo_row("WAIT", ""), "swing").startswith("⚪ WAIT — inside")
    assert ss.combo_line(_combo_row("TRIGGER"), "swing").startswith("⚪ NO TRADE")
    assert ss.combo_line(_combo_row("EXTENDED"), "swing").startswith("🟠 DON'T CHASE CALL")
    assert ss.combo_line({}, "swing") == ""
    assert "only 2 of 3" in ss.combo_line(_combo_row("READY", po=None), "swing")


def test_combined_ttm_line_verdicts():
    go = dict(State="FIRED", Side="BULL", Color="aqua", Dots=0, Fired_Ago=2)
    assert ss.combo_ttm_line(_combo_row("READY", **go), "swing").startswith("🟢🟢 STRONG CALL")
    on = dict(State="ON", Side="BULL", Color="aqua", Dots=4)
    assert "squeeze ON (4 red dots)" in ss.combo_ttm_line(_combo_row("READY", **on), "swing")
    bad = dict(State="OFF", Side="BEAR", Color="pink", Dots=0)
    assert "against us" in ss.combo_ttm_line(_combo_row("READY", **bad), "swing")
    fade = dict(State="OFF", Side="BULL", Color="dark aqua", Dots=0)
    assert "fading" in ss.combo_ttm_line(_combo_row("READY", **fade), "swing")
    assert ss.combo_ttm_line(_combo_row("WAIT", "", **on), "swing").startswith("⚪ WAIT — squeeze ON too")
    fired = dict(State="FIRED", Side="BEAR", Color="pink", Dots=0, Fired_Ago=1)
    assert ss.combo_ttm_line(_combo_row("WAIT", "", **fired), "swing").startswith("👀 WATCH")
    assert "TTM: no read" in ss.combo_ttm_line(_combo_row("READY"), "swing")


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"  ok  {name}")
            except Exception as e:                       # noqa: BLE001
                fails += 1; print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{fails} failure(s)")
