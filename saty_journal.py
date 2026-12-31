#!/usr/bin/env python3
"""
saty_journal.py — the SATY bots' day, written to a Google Sheet for later study.

Chakravarti, 2026-12-24: *"when the bots are running, we need to record
everything into maybe like a Google Sheet ... a separate one for each bot ...
We don't want every damn minute of it, but so that you know how the day moved
... so we can analyze our own trades kind of post-mortem ... date it December
2026, then when January starts ..."*

ONE WORKBOOK (SATY-BOT-JOURNAL, made by the user and shared with the ops
service account), TABS PER BOT PER MONTH: "10m 2026-12", "3m 2026-12",
"TW 2026-12", "WR 2026-12", "LIVE 2026-12", and "DAYS 2026-12" (one row per
bot per day). A new month makes new tabs by itself; old ones are the user's
to delete. The service account can't create Drive files (no storage of its
own), which is why it is one workbook the user made, not a file per month.

WHAT GETS A ROW (key events, not every bar — the bar-by-bar CSV stays on Pi 1):
    STEP        every step the bot emails (map, VIX, news, context, 9:45 watch,
                trigger, armed, entry, trim, exit, flat, close)
    CHECKPOINT  every 30 min, 9:30-16:00 ET: SPX, day range, ATR used, ribbon,
                distance to each trigger
    LEVEL       the first time the day's high / low reaches each ATR level
    TRADE       one row per paper trade at the close (side, strike, qty,
                entry, exit, P&L, why)
    DAY END     the bot's day summary (also written to DAYS)
    LIVE        each real SPY option trade from saty_live (3-min bot only)

WHERE THE SHEET ID LIVES. Not in the public repo: env SATY_JOURNAL_ID, else
~/.config/myTrading/saty-journal-id on Pi 1 (written by the saty_journal_id
ops verb). No ID = the journal is off and the bot runs exactly as before.

NEVER BREAKS A BOT. Every call is fail-soft: a Sheets error is logged once
per kind and the rows wait in memory for the next flush. A bot trading on
paper must not stop because a spreadsheet refused a write.
"""
from __future__ import annotations

import os
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
PT = ZoneInfo("America/Los_Angeles")
ID_FILE = Path(os.getenv("SATY_JOURNAL_ID_FILE",
                         Path.home() / ".config" / "myTrading" / "saty-journal-id"))
COLS = ["Date", "Time PT", "Time ET", "Event", "SPX", "Side", "Strike", "Qty",
        "Price", "P&L", "Detail"]
DAY_COLS = ["Date", "Bot", "Trades", "P&L", "Open", "High (ET)", "Low (ET)",
            "Close", "ATR used", "Levels reached", "Prev close", "ATR", "VIX", "Note"]
# CRYPTO <COIN> YYYY-MM (saty_crypto.py, Hyperliquid paper): times in UTC, PT.
CRYPTO_COLS = ["Date UTC", "PT", "Time UTC", "Event", "Price", "Side", "Thirds left",
               "P&L $", "Detail"]
# NIGHT YYYY-MM (saty_premarket.py): one row per hour per source overnight.
NIGHT_COLS = ["Date", "Hour ET", "Hour PT", "Source", "Open", "High", "Low", "Close",
              "SPX open", "SPX high", "SPX low", "SPX close", "Bars"]
CHECK_EVERY_MIN = 30
MAX_PENDING = 2000                 # rows kept in memory if Sheets is down

# Levels watched for LEVEL rows, nearest first (saty_levels.FIBS names).
LEVELS = [("trigger", "trigger"), ("gg", "Golden Gate 38.2%"), ("half", "50%"),
          ("mid", "61.8% Golden Fib"), ("786", "78.6%"), ("full", "1 ATR")]


def sheet_id() -> str:
    sid = os.getenv("SATY_JOURNAL_ID", "").strip()
    if sid:
        return sid
    try:
        return ID_FILE.read_text().strip()
    except OSError:
        return ""


def tab_name(bot: str, day: str) -> str:
    """'3m 2026-12' from the bot label and an ISO date."""
    return f"{bot} {day[:7]}"


def _f(x, nd=2):
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return ""


def _times(now: datetime) -> tuple[str, str, str]:
    et = now.astimezone(ET) if now.tzinfo else now.replace(tzinfo=ET)
    return et.date().isoformat(), et.astimezone(PT).strftime("%H:%M"), et.strftime("%H:%M")


class Journal:
    """One per bot run. `bot` is the tab label: 10m, 3m, TW, WR or LIVE."""

    def __init__(self, bot: str, log=print, opener=None):
        self.bot, self.log = bot, log
        self._opener = opener          # tests pass a fake book factory
        self._book = None
        self._tabs = {}
        self.pending: dict[str, list] = {}
        self._warned = set()
        self.on = bool(sheet_id()) or opener is not None

    # ── writing ──────────────────────────────────────────────────────────
    def _warn(self, kind: str, msg: str):
        if kind not in self._warned:
            self._warned.add(kind)
            self.log(f"JOURNAL: {msg}")

    def _open(self):
        if self._book is None:
            if self._opener is not None:
                self._book = self._opener()
            else:
                from google.oauth2.service_account import Credentials
                import gspread
                import orders_sheet as osh
                creds = os.getenv("REMOTE_OPS_CREDS",
                                  os.getenv("GSHEET_CREDS", "/etc/myTrading/gsheets-ops.json"))
                self._book = gspread.authorize(
                    Credentials.from_service_account_file(creds, scopes=osh.SCOPES)
                ).open_by_key(sheet_id())
        return self._book

    def _tab(self, name: str, cols: list[str]):
        ws = self._tabs.get(name)
        if ws is not None:
            return ws
        book = self._open()
        try:
            ws = book.worksheet(name)
        except Exception as e:                           # noqa: BLE001
            # Only a missing tab makes a new one; a transient API error must
            # not (a second add_worksheet of the same name fails, or worse).
            if not (isinstance(e, KeyError) or type(e).__name__ == "WorksheetNotFound"):
                raise
            ws = book.add_worksheet(title=name, rows=200, cols=len(cols))
            ws.append_rows([cols], value_input_option="RAW")
            try:
                ws.freeze(rows=1)
            except Exception:                            # noqa: BLE001
                pass
        self._tabs[name] = ws
        return ws

    def add(self, now: datetime, event: str, spx=None, side="", strike="", qty="",
            price="", pnl="", detail=""):
        if not self.on:
            return
        d, pt, et = _times(now)
        self._queue(tab_name(self.bot, d), [d, pt, et, event, _f(spx), side or "",
                                            strike if strike is not None else "",
                                            qty if qty is not None else "",
                                            _f(price) if price != "" else "",
                                            _f(pnl) if pnl != "" else "", detail or ""])

    def row(self, tab: str, row: list):
        """A raw row for a tab with its own columns (NIGHT)."""
        if self.on:
            self._queue(tab, row)

    def _queue(self, tab: str, row: list):
        q = self.pending.setdefault(tab, [])
        q.append(row)
        del q[:-MAX_PENDING]

    def flush(self) -> int:
        """Write every pending row (one append per tab). Returns rows written."""
        if not self.on or not any(self.pending.values()):
            return 0
        n = 0
        try:
            import orders_sheet as osh
            for tab, rows in list(self.pending.items()):
                if not rows:
                    continue
                cols = (DAY_COLS if tab.startswith("DAYS ") else
                        NIGHT_COLS if tab.startswith("NIGHT ") else
                        CRYPTO_COLS if tab.startswith("CRYPTO ") else COLS)
                ws = self._tab(tab, cols)
                osh._quota_retry(ws.append_rows, rows, value_input_option="RAW",
                                 log=self.log, what=f"journal {tab}")
                n += len(rows)
                self.pending[tab] = []
        except Exception as e:                           # noqa: BLE001
            self._book = None                            # reopen next time
            self._tabs = {}
            self._warn("flush", f"write failed, will retry ({type(e).__name__}: {e})")
        return n

    # ── the bot's day ────────────────────────────────────────────────────
    def steps(self, eng, meta: dict):
        """Mirror steps the journal hasn't seen yet (same ones as the emails)."""
        steps = eng.s.get("steps") or []
        k = int(meta.get("journaled") or 0)
        for st in steps[k:]:
            try:
                at = datetime.fromisoformat(f"{eng.s['date']}T{st['at']}").replace(tzinfo=ET)
            except Exception:                            # noqa: BLE001
                at = datetime.now(ET)
            title = st.get("title")
            ev = f"STEP {st.get('n')}" + (f" {title}" if title else "")
            self.add(at, ev, spx=eng.s.get("last_spx"), detail=st.get("text", ""))
        meta["journaled"] = len(steps)

    def checkpoint(self, now: datetime, eng, meta: dict, rib: dict | None = None):
        """Every 30 min from the open: where the day stands."""
        et = now.astimezone(ET)
        if not (dtime(9, 30) <= et.time() <= dtime(16, 0)):
            return
        slot = (et.hour * 60 + et.minute) // CHECK_EVERY_MIN
        if meta.get("journal_slot") == slot:
            return
        meta["journal_slot"] = slot
        s = eng.s
        spx = s.get("last_spx")
        bits = []
        if s.get("day_high") is not None:
            bits.append(f"day range {_f(s['day_low'])}–{_f(s['day_high'])}")
        try:
            bits.append(f"ATR used {eng.atr_used():.0%}")
        except Exception:                                # noqa: BLE001
            pass
        if rib:
            st = "stacked UP" if rib.get("bull") else "stacked DOWN" if rib.get("bear") \
                else "mixed"
            bits.append(f"ribbon {st}")
        L = s.get("levels") or {}
        if spx is not None and L.get("trigger"):
            ct, pt = L["trigger"]
            bits.append(f"CALL trigger {_f(ct)} ({_f(ct - spx, 1)} away), "
                        f"PUT trigger {_f(pt)} ({_f(spx - pt, 1)} away)")
        bits.append(f"phase {s.get('phase')}")
        self.add(now, "CHECKPOINT", spx=spx, detail="; ".join(bits))

    def levels(self, now: datetime, eng, meta: dict):
        """A LEVEL row the first time the day's high / low reaches a level."""
        s = eng.s
        L, hi, lo = s.get("levels") or {}, s.get("day_high"), s.get("day_low")
        if hi is None or not L:
            return
        hit = meta.setdefault("journal_levels", [])
        for key, name in LEVELS:
            up_dn = L.get(key)
            if not up_dn:
                continue
            for side, lvl, reached in (("up", up_dn[0], hi >= up_dn[0]),
                                       ("down", up_dn[1], lo <= up_dn[1])):
                tag = f"{key}:{side}"
                if reached and tag not in hit:
                    hit.append(tag)
                    nm = (("CALL " if side == "up" else "PUT ") + name) if key == "trigger" \
                        else (("+" if side == "up" else "−") + name)
                    self.add(now, "LEVEL", spx=s.get("last_spx"),
                             detail=f"reached {nm} {_f(lvl)} (day "
                                    f"{'high' if side == 'up' else 'low'} {_f(hi if side == 'up' else lo)})")

    def track_extremes(self, now: datetime, eng, meta: dict):
        """Remember when the day's high and low were made (for DAY END)."""
        s = eng.s
        et = now.astimezone(ET).strftime("%H:%M")
        if s.get("day_high") is not None:
            if meta.get("journal_hi") != s["day_high"]:
                meta["journal_hi"], meta["journal_hi_at"] = s["day_high"], et
            if meta.get("journal_lo") != s["day_low"]:
                meta["journal_lo"], meta["journal_lo_at"] = s["day_low"], et
            if meta.get("journal_open") is None and s.get("last_spx") is not None:
                meta["journal_open"] = s["last_spx"]

    def tick(self, now: datetime, eng, meta: dict, rib: dict | None = None):
        """Everything per loop pass, then one flush."""
        if not self.on:
            return
        try:
            self.steps(eng, meta)
            self.track_extremes(now, eng, meta)
            self.levels(now, eng, meta)
            self.checkpoint(now, eng, meta, rib)
        except Exception as e:                           # noqa: BLE001
            self._warn("tick", f"skipped a tick ({type(e).__name__}: {e})")
        self.flush()

    def day_end(self, now: datetime, eng, meta: dict, note: str = ""):
        """TRADE rows, the DAY END row, and the bot's line on DAYS."""
        if not self.on or meta.get("journal_day_end"):
            return
        try:
            self.steps(eng, meta)
            s = eng.s
            trades = s.get("trades") or []
            pnl = 0.0
            for t in trades:
                p = t.get("pnl")
                pnl += float(p or 0)
                self.add(now, "TRADE", spx=t.get("spx_entry"), side=t.get("side"),
                         strike=t.get("strike"), qty=t.get("contracts"),
                         price=t.get("entry") if t.get("entry") is not None else "",
                         pnl=p if p is not None else "",
                         detail=(f"in {t.get('entry_at')} @ {t.get('entry')}, "
                                 f"{'trimmed, ' if t.get('trimmed') else ''}"
                                 f"out {t.get('exit_at')} @ {t.get('exit')}: {t.get('why')}"
                                 + (" (MANUAL)" if t.get("manual") else "")))
            reached = ", ".join(meta.get("journal_levels") or []) or "none"
            try:
                used = f"{eng.atr_used():.0%}"
            except Exception:                            # noqa: BLE001
                used = ""
            hi, lo = s.get("day_high"), s.get("day_low")
            summary = (f"{len(trades)} trade(s), P&L {pnl:+.2f}; high {_f(hi)} at "
                       f"{meta.get('journal_hi_at', '?')} ET, low {_f(lo)} at "
                       f"{meta.get('journal_lo_at', '?')} ET; ATR used {used}; "
                       f"levels reached: {reached}")
            self.add(now, "DAY END", spx=s.get("last_spx"), pnl=round(pnl, 2),
                     detail=summary + (f". {note}" if note else ""))
            d = _times(now)[0]
            self._queue(f"DAYS {d[:7]}", [
                d, self.bot, len(trades), round(pnl, 2), _f(meta.get("journal_open")),
                f"{_f(hi)} @ {meta.get('journal_hi_at', '')}",
                f"{_f(lo)} @ {meta.get('journal_lo_at', '')}",
                _f(s.get("last_spx")), used, reached, _f(s.get("prev_close")),
                _f(s.get("atr")), _f(s.get("vix")), note])
            meta["journal_day_end"] = True
        except Exception as e:                           # noqa: BLE001
            self._warn("day_end", f"day summary skipped ({type(e).__name__}: {e})")
        self.flush()


def live_trades(journal_live: "Journal", now: datetime, live_state: dict | None):
    """LIVE rows for the real SPY option trades (saty_live), at the close."""
    if not journal_live.on or not live_state:
        return
    for t in live_state.get("trades") or []:
        sold = t.get("sold") or []
        out = "; ".join(f"{x.get('qty')} @ {x.get('px')} ({x.get('why')})" for x in sold
                        if isinstance(x, dict)) or "—"
        journal_live.add(now, "LIVE", side=t.get("side"), strike=t.get("strike"),
                         qty=t.get("want"), price=t.get("fill") or "",
                         pnl=t.get("pnl") if t.get("pnl") is not None else "",
                         detail=f"{t.get('symbol')} opened {t.get('opened')}; "
                                f"held {t.get('held')}; sold: {out}")
    if live_state.get("halted"):
        journal_live.add(now, "LIVE", detail=f"HALTED: {live_state['halted']}")
    journal_live.flush()
