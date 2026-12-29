#!/usr/bin/env python3
"""test_saty_premarket.py — the overnight / pre-market read, with a fake Schwab."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import saty_premarket as pm

ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 29, 8, 15, tzinfo=ET)        # Tue 8:15 ET (Saty's time)
PREV = datetime(2026, 12, 28, tzinfo=ET)


def daily(close, n=30, rng=40.0):
    out = []
    for i in range(n):
        t = PREV - timedelta(days=n - 1 - i)
        out.append({"t": t, "open": close, "high": close + rng / 2,
                    "low": close - rng / 2, "close": close, "volume": 1})
    return out


def bars(start, end, step_min, px_fn):
    out, t = [], start
    while t < end:
        p = px_fn(t)
        out.append({"t": t, "open": p, "high": p + 1, "low": p - 1, "close": p, "volume": 1})
        t += timedelta(minutes=step_min)
    return out


class FakeMkt:
    """SPX closed 6000 yesterday; ES 6050 at 4 PM (basis +50); overnight ES
    rallies to 6080 (SPX 6030 = past the 6009.44 CALL trigger)."""
    def candles(self, symbol, *, minutes, days, ext=False):
        if minutes is None:
            return {"$SPX": daily(6000.0), "$VIX": daily(15.0, rng=1),
                    "SPY": daily(600.0, rng=4)}[symbol]
        if symbol == "/ES":
            day_ = bars(PREV.replace(hour=9, minute=30), PREV.replace(hour=17),
                        5, lambda t: 6050.0)
            night = bars(PREV.replace(hour=18), NOW - timedelta(minutes=5), 5,
                         lambda t: 6050.0 + 30 * (t - PREV.replace(hour=18)) /
                         (NOW - PREV.replace(hour=18)))
            return day_ + night
        if symbol == "SPY":          # history: only to 20:00 and from 07:00
            a = bars(PREV.replace(hour=16), PREV.replace(hour=20), 1, lambda t: 600.0)
            b = bars(NOW.replace(hour=7), NOW - timedelta(minutes=1), 1, lambda t: 603.0)
            return a + b
        return []


def test_read_reports_each_source_and_converts_es_to_spx(monkeypatch):
    monkeypatch.setattr(pm, "night_samples", lambda *a: [])
    r = pm.read(FakeMkt(), NOW, log=lambda *_: None)
    assert r["ok"] and r["src"] == "/ES" and abs(r["basis"] - 50.0) < 1e-9
    assert r["es"]["lag_min"] <= 5 and "02" in r["es"]["hours"]     # all night
    assert "02" not in r["spy"]["hours"] and "19" in r["spy"]["hours"]
    assert 6025 < r["px"] < 6031                                    # ES - basis
    text = "\n".join(r["lines"])
    assert "above +61.8% Golden Fib" in text        # 6029.65 vs 6024.72 (ATR 40)
    assert "UP: break and hold" in text and "DOWN: break and hold" in text
    assert "SPY 24H samples (night_sampler): NOTHING" in text


def test_plan_past_the_call_trigger_uses_the_next_level_up_and_the_trigger_down():
    lv = {"prev_close": 6000.0, "atr": 40.0,
          "levels": {k: (6000 + f * 40, 6000 - f * 40)
                     for k, f in {"trigger": .236, "gg": .382, "half": .5,
                                  "mid": .618, "786": .786, "full": 1.0}.items()}}
    p = pm.plan(6012.0, lv)                    # past the 6009.44 CALL trigger
    assert p[0].startswith("UP: break and hold +38.2% 6,015.28 -> targets +50% 6,020.00")
    assert p[1].startswith("DOWN: break and hold CALL trigger 6,009.44 -> targets "
                           "previous close 6,000.00, PUT trigger 5,990.56")
    assert pm.where(6005.0, lv).startswith("inside the trigger box")


def test_poller_runs_it_once_per_slot(monkeypatch, tmp_path):
    import remote_ops as ro
    calls = []
    monkeypatch.setattr(ro, "SATY_PRE_DIR", tmp_path)
    monkeypatch.setattr(ro, "_saty_premarket_launch",
                        lambda tag: (calls.append(tag), (0, "started"))[1])
    mon = datetime(2026, 12, 28, 5, 14)
    for m in (14, 15, 16, 40):
        ro.saty_premarket_autostart(mon.replace(minute=m))
    assert calls == ["auto 05:15 PT"]
    ro.saty_premarket_autostart(mon.replace(hour=6, minute=20))
    assert calls[-1] == "auto 06:15 PT" and len(calls) == 2
    ro.saty_premarket_autostart(datetime(2026, 12, 26, 5, 20))          # Saturday
    assert len(calls) == 2


def test_night_tab_gets_each_hour_once_and_pre_gets_the_plan(monkeypatch, tmp_path):
    import saty_journal as sj

    class WS:
        def __init__(self):
            self.rows = []

        def append_rows(self, rows, value_input_option=None):
            self.rows += rows

        def freeze(self, rows=None):
            pass

    class Book:
        def __init__(self):
            self.tabs = {}

        def worksheet(self, n):
            if n not in self.tabs:
                raise KeyError(n)
            return self.tabs[n]

        def add_worksheet(self, title, rows, cols):
            self.tabs[title] = WS()
            return self.tabs[title]

    book = Book()
    real = sj.Journal

    def J(bot, log=print):
        return real(bot, log=lambda *_: None, opener=lambda: book)
    monkeypatch.setattr(sj, "Journal", J)
    monkeypatch.setattr(pm, "night_samples", lambda *a: [])
    monkeypatch.setattr(pm, "written_path", lambda day: tmp_path / "w.json")
    sent = []
    import saty_mail
    monkeypatch.setattr(saty_mail, "send", lambda *a, **k: sent.append(a) or True)

    r = pm.read(FakeMkt(), NOW, log=lambda *_: None)
    assert pm.send(r, log=lambda *_: None)
    night = book.tabs["NIGHT 2026-12"].rows
    assert night[0] == sj.NIGHT_COLS
    es = [x for x in night[1:] if x[3] == "/ES"]
    assert [x[1] for x in es][:2] == ["16:00", "18:00"] and es[-1][1] == "07:00"
    two = [x for x in es if x[1] == "02:00"][0]
    assert abs(two[11] - (two[7] - 50.0)) < 1e-6          # SPX close = ES - basis
    assert not sent                                       # no email by default
    pre = book.tabs["PRE 2026-12"].rows
    assert any(x[3] == "PLAN" and x[10].startswith("UP:") for x in pre)
    n = len(night)
    later = NOW.replace(hour=9, minute=15)                # the 6:15 PT run
    r2 = pm.read(FakeMkt(), later, log=lambda *_: None)
    pm.send(r2, log=lambda *_: None)
    new = book.tabs["NIGHT 2026-12"].rows[n:]
    assert new and all(x[1] == "08:00" for x in new)      # only the new hour


def test_the_real_launcher_starts_the_script_detached(monkeypatch, tmp_path):
    """The launcher itself, not a stand-in (2026-12-28: NameError 'sp' in it
    meant no run ever started, and the poller swallowed the error)."""
    import subprocess
    import remote_ops as ro
    seen = []

    class P:
        def __init__(self, argv, **kw):
            seen.append((argv, kw))
    monkeypatch.setattr(subprocess, "Popen", P)
    monkeypatch.setattr(ro, "SATY_PRE_DIR", tmp_path)
    monkeypatch.setattr(ro, "audit", lambda **k: None)
    code, msg = ro._saty_premarket_launch("test")
    assert code == 0 and "started" in msg
    argv, kw = seen[0]
    assert argv[:4] == ["setsid", "--fork", "timeout", "900"] and argv[-2] == "-u"
    assert argv[-1].endswith("saty_premarket.py") and kw["start_new_session"]
    assert "=== test ===" in (tmp_path / "premarket.log").read_text()


def test_a_failed_read_leaves_an_error_row_in_pre(monkeypatch, tmp_path):
    """2026-12-28: Schwab's token had expired; the run said 'journal written:
    True' but wrote nothing (the failure line matched no filter)."""
    import saty_journal as sj
    rows = {}

    class WS:
        def __init__(self, t):
            self.t = t

        def append_rows(self, r, value_input_option=None):
            rows.setdefault(self.t, []).extend(r)

        def freeze(self, rows=None):
            pass

    class Book:
        def worksheet(self, n):
            raise KeyError(n)

        def add_worksheet(self, title, rows, cols):
            return WS(title)

    real = sj.Journal
    monkeypatch.setattr(sj, "Journal", lambda bot, log=print: real(
        bot, log=lambda *_: None, opener=Book))
    monkeypatch.setattr(pm, "written_path", lambda day: tmp_path / "w.json")
    r = {"at": NOW, "ok": False,
         "lines": ["Pre-market read failed: EOFError: refresh token expired"]}
    assert pm.send(r, log=lambda *_: None)
    pre = rows["PRE 2026-12"]
    assert any(x[3] == "ERROR" and "refresh token" in x[10] for x in pre)
    assert "NIGHT 2026-12" not in rows


def test_an_evening_run_reads_tonight_for_the_next_session():
    """2026-12-28 6:32 PM PT run read Thu 4 PM -> Mon 9:25 ET (last night)."""
    mon_eve = datetime(2026, 12, 28, 21, 32, tzinfo=ET)
    assert pm.target_day(mon_eve) == datetime(2026, 12, 29).date()
    assert pm.target_day(NOW) == NOW.date()                          # 8:15 ET: today
    fri_eve = datetime(2027, 1, 1, 17, 0, tzinfo=ET)
    assert pm.target_day(fri_eve) == datetime(2027, 1, 4).date()     # -> Monday
    sat = datetime(2027, 1, 2, 10, 0, tzinfo=ET)
    assert pm.target_day(sat) == datetime(2027, 1, 4).date()


def test_night_rows_take_24h_samples_without_an_open():
    """night_sampler keeps only high / low / close (KeyError 'open' lost the write)."""
    h = {"t": datetime(2026, 12, 28, 19, tzinfo=ET), "high": 690.0, "low": 688.0,
         "close": 689.0}
    rows = pm.night_rows({"hours": [("SPY 24H samples", h, lambda x: x * 10)]}, set())
    assert rows[0][3] == "SPY 24H samples" and rows[0][4] == "" and rows[0][5] == 690.0
    assert rows[0][8] == "" and rows[0][9] == 6900.0
