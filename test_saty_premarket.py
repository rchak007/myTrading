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
