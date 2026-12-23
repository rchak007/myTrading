#!/usr/bin/env python3
"""
test_saty_23x5.py
=================
MULTI-DAY on 23/5 bars (2026-12-22): clock-hour bars over the whole session,
the Sunday-night week, the anchor on last week's last extended price, the
overnight fill from the live quote, and when the overnight run fires.
No network.
"""
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, "/home/chakravarti/github/myTrading")
import saty_swing as ss            # noqa: E402
import saty_trades_sheets as sts   # noqa: E402

ET = ZoneInfo("America/New_York")


def ms(t):
    return int(t.timestamp() * 1000)


def candle(t, c, h=None, l=None):
    return {"datetime": ms(t), "open": c, "high": h or c, "low": l or c, "close": c}


def test_ext_bars_are_clock_hours_across_the_night():
    d = datetime(2026, 12, 22, tzinfo=ET)
    cs = [candle(d.replace(hour=h, minute=m), 100 + h + m / 100)
          for h in (4, 9, 15, 19, 21, 23) for m in (0, 30)]
    now = d.replace(hour=23, minute=59)
    bars = ss.to_hourly_ext(cs, now)
    assert [b["t"].hour for b in bars] == [4, 9, 15, 19, 21], bars   # 23:00 not closed
    assert round(bars[1]["close"], 2) == 109.30                                # 9:30 is in the 9:00 bar
    assert [b["t"].strftime("%H:%M") for b in ss.to_hourly(cs, now)] == ["09:30", "14:30", "15:30"]


def test_sunday_night_opens_the_next_week():
    sun = datetime(2026, 12, 20, 21, 0, tzinfo=ET)
    mon = datetime(2026, 12, 21, 10, 0, tzinfo=ET)
    fri = datetime(2026, 12, 18, 19, 0, tzinfo=ET)
    assert ss.trade_week(sun) == ss.trade_week(mon)
    assert ss.trade_week(fri) < ss.trade_week(sun)


def _daily(n=200, start=datetime(2026, 4, 1)):
    days = [start + timedelta(days=i) for i in range(n * 2) if (start + timedelta(days=i)).weekday() < 5][:n]
    return pd.DataFrame({"High": [101.0] * n, "Low": [99.0] * n, "Close": [100.0] * n},
                        index=pd.DatetimeIndex(days))


def _chart(last_fri_ext=111.0):
    """Hourly 23/5 bars: a rising week ending Friday 19:00 at `last_fri_ext`,
    then Sunday night and Monday-Tuesday bars."""
    out = []
    t = datetime(2026, 12, 14, 4, 0, tzinfo=ET)
    px = 100.0
    while t <= datetime(2026, 12, 22, 19, 0, tzinfo=ET):
        if not (t.weekday() == 5 or (t.weekday() == 6 and t.hour < 20)
                or (t.weekday() == 4 and t.hour >= 20)):
            px += 0.05
            c = last_fri_ext if (t.weekday() == 4 and t.hour == 19) else px
            out.append({"t": t, "high": c + 0.1, "low": c - 0.1, "close": c})
        t += timedelta(hours=1)
    return out


def test_multiday_anchors_on_last_weeks_last_extended_price():
    df = _daily()
    ch = _chart(last_fri_ext=111.0)
    r = ss.evaluate(df, "multiday", chart=ch, ext_anchor=True)
    assert r is not None
    assert r["SatyMD_PC"] == 111.0, r["SatyMD_PC"]                # Friday 19:00 bar, not the 16:00 close
    assert "23/5 bars" in r["SatyMD_Asof"]
    plain = ss.evaluate(df, "multiday", chart=ch, ext_anchor=False)
    assert plain["SatyMD_PC"] == 100.0                        # the regular weekly close
    assert plain["SatyMD_ATR"] == r["SatyMD_ATR"]                 # ATR unchanged


def test_night_fill_adds_the_hour_history_lacks_and_history_wins():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        hist = [{"t": datetime(2026, 12, 22, 19, 0, tzinfo=ET), "high": 1, "low": 1, "close": 50.0}]
        now = datetime(2026, 12, 22, 22, 3, tzinfo=ET)
        q = {"AAA": {"extended": {"lastPrice": 51.5, "tradeTime": ms(now - timedelta(minutes=2))}}}
        ext = ss.night_fill({"AAA": list(hist)}, q, now, log=lambda *_: None, d=d)
        assert [b["t"].hour for b in ext["AAA"]] == [19, 21]
        assert ext["AAA"][-1]["close"] == 51.5 and ext["AAA"][-1]["q"]
        # next hour: another close; the 21:00 one is kept from disk
        now2 = now + timedelta(hours=1)
        q2 = {"AAA": {"extended": {"lastPrice": 52.0, "tradeTime": ms(now2)}}}
        ext = ss.night_fill({"AAA": list(hist)}, q2, now2, log=lambda *_: None, d=d)
        assert [b["t"].hour for b in ext["AAA"]] == [19, 21, 22]
        # Schwab's history catches up: its 21:00 bar wins, nothing duplicated
        real = hist + [{"t": datetime(2026, 12, 22, 21, 0, tzinfo=ET), "high": 1, "low": 1, "close": 60.0},
                       {"t": datetime(2026, 12, 22, 22, 0, tzinfo=ET), "high": 1, "low": 1, "close": 61.0}]
        ext = ss.night_fill({"AAA": list(real)}, {}, now2, log=lambda *_: None, d=d)
        assert [b["close"] for b in ext["AAA"]] == [50.0, 60.0, 61.0]


def test_late_run_records_a_provisional_close_that_the_next_run_replaces():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        hist = [{"t": datetime(2026, 12, 22, 19, 0, tzinfo=ET), "high": 1, "low": 1, "close": 50.0}]
        late = datetime(2026, 12, 23, 1, 48, tzinfo=ET)          # 22:48 PT
        q = lambda px, t: {"AAA": {"extended": {"lastPrice": px, "tradeTime": ms(t)}}}
        ext = ss.night_fill({"AAA": list(hist)}, q(40.0, late), late, log=lambda *_: None, d=d)
        assert [b["t"].hour for b in ext["AAA"]] == [19]          # 01:00 hour not over yet
        nxt = datetime(2026, 12, 23, 2, 1, tzinfo=ET)           # 02:01 opens the 02:00 bar
        ext = ss.night_fill({"AAA": list(hist)}, q(41.0, nxt), nxt, log=lambda *_: None, d=d)
        assert [(b["t"].hour, b["close"]) for b in ext["AAA"]] == [(19, 50.0), (1, 40.0)]


def test_five_minute_samples_make_a_real_hour_bar():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        t0 = datetime(2026, 12, 23, 1, 0, tzinfo=ET)
        for i, px in enumerate([10.0, 12.0, 9.0, 11.0]):
            t = t0 + timedelta(minutes=5 * i + 2)
            ss.record_samples({"AAA": {"extended": {"lastPrice": px, "tradeTime": ms(t)}}},
                              ["AAA"], t, d=d)
        ext = ss.merge_night({"AAA": []}, t0 + timedelta(hours=1, minutes=1),
                             log=lambda *_: None, d=d)
        b = ext["AAA"][-1]
        assert (b["t"].hour, b["high"], b["low"], b["close"]) == (1, 12.0, 9.0, 11.0), b


def test_old_night_file_format_still_loads():
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "AAA.json"
        f.write_text('{"2026-12-23T01:00:00-05:00": 40.0, "_prov": ["2026-12-23T01:00:00-05:00"]}')
        assert ss._night_load(f) == {"2026-12-23T01:00:00-05:00": {"h": 40.0, "l": 40.0, "c": 40.0}}


def test_night_window():
    def et(d, h, m=0):
        return datetime(2026, 12, d, h, m, tzinfo=ET)
    assert ss.in_night_window(et(22, 21))       # Tue night
    assert ss.in_night_window(et(23, 6))        # Wed early
    assert not ss.in_night_window(et(23, 9, 30))
    assert not ss.in_night_window(et(23, 17))   # post-market: history is live
    assert not ss.in_night_window(et(25, 21))   # Friday night
    assert not ss.in_night_window(et(26, 3))    # Saturday
    assert ss.in_night_window(et(27, 20))       # Sunday 20:00


def test_stale_quote_is_not_used():
    with tempfile.TemporaryDirectory() as tmp:
        now = datetime(2026, 12, 22, 22, 3, tzinfo=ET)
        q = {"AAA": {"extended": {"lastPrice": 51.5, "tradeTime": ms(now - timedelta(hours=3))}}}
        ext = ss.night_fill({"AAA": []}, q, now, log=lambda *_: None, d=Path(tmp))
        assert ext["AAA"] == []


def test_overnight_run_hours():
    def et(d, h):
        return datetime(2026, 12, d, h, 0, tzinfo=ET)
    assert sts.should_run(et(22, 21))          # Tue 21:00 ET = 18:00 PT
    assert sts.should_run(et(23, 3))           # Wed 03:00 ET = 00:00 PT
    assert not sts.should_run(et(23, 10))      # stocks job hours
    assert not sts.should_run(et(26, 12))      # Saturday
    assert not sts.should_run(et(27, 20))      # Sunday 20:00: no bar closed yet
    assert sts.should_run(et(27, 22))          # Sunday night
    assert sts.should_run(et(25, 20))          # Friday 20:00 closes the 19:00 bar
    assert not sts.should_run(et(25, 21))      # Friday after the session


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"  ok  {name}")
            except Exception as e:             # noqa: BLE001
                fails += 1
                print(f"FAIL  {name}: {type(e).__name__}: {e!r}")
    print(f"\n{fails} failure(s)")
    sys.exit(1 if fails else 0)
