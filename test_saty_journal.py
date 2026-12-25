#!/usr/bin/env python3
"""test_saty_journal.py — SATY-BOT-JOURNAL rows, without Google."""
from datetime import datetime
from zoneinfo import ZoneInfo

import saty_journal as sj

ET = ZoneInfo("America/New_York")


class WS:
    def __init__(self, title):
        self.title, self.rows = title, []

    def append_rows(self, rows, value_input_option=None):
        self.rows += [list(r) for r in rows]

    def freeze(self, rows=None):
        pass


class Book:
    title = "SATY-BOT-JOURNAL"

    def __init__(self):
        self.tabs, self.fail = {}, 0

    def worksheet(self, name):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("APIError 500")
        if name not in self.tabs:
            raise KeyError(name)
        return self.tabs[name]

    def add_worksheet(self, title, rows, cols):
        self.tabs[title] = WS(title)
        return self.tabs[title]

    def worksheets(self):
        return list(self.tabs.values())


class Eng:
    def __init__(self):
        self.s = {"date": "2026-12-28", "steps": [], "trades": [], "phase": "WAIT",
                  "levels": {"trigger": [6010.0, 5990.0], "gg": [6015.0, 5985.0],
                             "half": [6020.0, 5980.0], "mid": [6024.0, 5976.0],
                             "786": [6031.0, 5969.0], "full": [6040.0, 5960.0]},
                  "prev_close": 6000.0, "atr": 40.0, "vix": 14.2,
                  "day_high": None, "day_low": None, "last_spx": None}

    def atr_used(self):
        h, l = self.s["day_high"], self.s["day_low"]
        return 0.0 if h is None else (h - l) / self.s["atr"]


def _t(h, m):
    return datetime(2026, 12, 28, h, m, tzinfo=ET)


def test_a_day_writes_steps_checkpoints_levels_trades_and_days():
    book = Book()
    j = sj.Journal("3m", log=lambda *_: None, opener=lambda: book)
    eng, meta = Eng(), {}
    eng.s["steps"].append({"n": 1, "at": "06:02", "text": "Map built."})
    j.tick(_t(6, 2), eng, meta)
    tab = book.tabs["3m 2026-12"]
    assert tab.rows[0] == sj.COLS
    assert tab.rows[1][3] == "STEP 1" and tab.rows[1][2] == "06:02" and tab.rows[1][1] == "03:02"
    # 9:31: the day starts, a checkpoint, the CALL trigger is reached
    eng.s.update(day_high=6012.0, day_low=6001.0, last_spx=6011.0)
    j.tick(_t(9, 31), eng, meta, {"bull": True})
    ev = [r[3] for r in tab.rows]
    assert ev.count("CHECKPOINT") == 1 and "LEVEL" in ev
    lv = [r for r in tab.rows if r[3] == "LEVEL"]
    assert len(lv) == 1 and "CALL trigger 6010" in lv[0][10]
    # same half hour: no second checkpoint, no repeated level
    j.tick(_t(9, 45), eng, meta, {"bull": True})
    assert [r[3] for r in tab.rows].count("CHECKPOINT") == 1
    assert [r[3] for r in tab.rows].count("LEVEL") == 1
    # 10:02: Golden Gate and 50% reached, a new checkpoint
    eng.s.update(day_high=6021.0, last_spx=6020.0)
    j.tick(_t(10, 2), eng, meta, {"bull": True})
    assert [r[3] for r in tab.rows].count("CHECKPOINT") == 2
    assert meta["journal_levels"] == ["trigger:up", "gg:up", "half:up"]
    # the close
    eng.s["trades"].append({"side": "CALL", "strike": 6010, "contracts": 2,
                            "entry": 9.5, "entry_at": "09:51", "spx_entry": 6012.0,
                            "trimmed": True, "exit": 14.0, "exit_at": "11:20",
                            "pnl": 700.0, "why": "+1 ATR"})
    j.day_end(_t(16, 5), eng, meta)
    t = [r for r in tab.rows if r[3] == "TRADE"][0]
    assert t[5] == "CALL" and t[6] == 6010 and t[7] == 2 and t[9] == 700.0
    end = [r for r in tab.rows if r[3] == "DAY END"][0]
    assert "1 trade(s)" in end[10] and "gg:up" in end[10]
    days = book.tabs["DAYS 2026-12"]
    assert days.rows[0] == sj.DAY_COLS and days.rows[1][1] == "3m" and days.rows[1][3] == 700.0
    j.day_end(_t(16, 6), eng, meta)                          # once only
    assert len(days.rows) == 2


def test_no_sheet_id_means_off(monkeypatch, tmp_path):
    monkeypatch.delenv("SATY_JOURNAL_ID", raising=False)
    monkeypatch.setattr(sj, "ID_FILE", tmp_path / "none")
    j = sj.Journal("10m")
    assert not j.on
    j.add(_t(9, 30), "STEP 1")
    assert j.flush() == 0 and not j.pending


def test_a_failed_write_keeps_the_rows_for_next_time():
    book = Book()
    book.fail = 1
    j = sj.Journal("TW", log=lambda *_: None, opener=lambda: book)
    j.add(_t(9, 30), "CHECKPOINT", spx=6000)
    assert j.flush() == 0 and j.pending["TW 2026-12"]
    assert j.flush() == 1 and not j.pending["TW 2026-12"]


def test_new_month_new_tab():
    assert sj.tab_name("10m", "2027-01-04") == "10m 2027-01"


def test_live_rows():
    book = Book()
    j = sj.Journal("LIVE", log=lambda *_: None, opener=lambda: book)
    sj.live_trades(j, _t(16, 5), {"trades": [{"side": "PUT", "strike": 600, "want": 2,
                                              "fill": 1.2, "pnl": -40.0, "held": 0,
                                              "symbol": "SPY 261228P600",
                                              "opened": "x",
                                              "sold": [{"qty": 2, "px": 1.0, "why": "stop"}]}],
                                  "halted": None})
    r = book.tabs["LIVE 2026-12"].rows[1]
    assert r[3] == "LIVE" and r[5] == "PUT" and "2 @ 1.0 (stop)" in r[10]


def test_verb_takes_a_link_and_saves_only_the_id(monkeypatch, tmp_path):
    import remote_ops as ro
    monkeypatch.setattr(sj, "ID_FILE", tmp_path / "id")
    monkeypatch.setattr(sj.Journal, "_open", lambda self: Book())
    rc, out = ro._saty_journal_id(
        "https://docs.google.com/spreadsheets/d/AbCdEfGhIjKlMnOpQrStUvWxYz012345/edit#gid=0")
    assert rc == 0 and "SATY-BOT-JOURNAL" in out
    assert (tmp_path / "id").read_text().strip() == "AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    rc, _ = ro._saty_journal_id("nonsense")
    assert rc == 2
