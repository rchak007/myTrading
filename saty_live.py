#!/usr/bin/env python3
"""
saty_live.py — REAL SPY share orders that follow the 3-min SATY bot
====================================================================

Chakravarti, 2026-12-21: *"tomorrow on the 3 min bot in my charles Schwab
account i want to start with SPY only 2 shares. 1 sell at GG itself if we
already in profit and other sell at Golden Fib which is 61.8%. This is
account ending 431."* Options orders come later.

THIS PLACES REAL ORDERS. Everything else in the SATY bot is paper.

WHAT IT DOES
  The 3-min bot (saty_engine) keeps making its paper SPX option trades
  exactly as before. After every tick, sync() looks at the bot's trade and
  mirrors it with SPY shares:

    bot opens a CALL trade   → BUY 2 SPY (market)
    SPX reaches 38.2% (GG)   → SELL 1 if SPY is above our buy price. Skipped
                               if the entry was already at/past GG: then
                               both shares wait for 61.8%.
    SPX reaches 61.8%        → SELL whatever is left. No runner.
    bot exits for any reason → SELL whatever is left (48 EMA / prev close
                               stop, lower-high exit, time stop, 3:55 flat).

  PUT setups: logged, no order (shares only make money on CALLs; no short).
  MANUAL paper trades (saty_paper): never mirrored.

SAFETY
  - OFF unless armed: the file  <3-min bot dir>/live.json  (ops verb
    saty_live_on / saty_live_off). Only the 3-min bot, not Time Warp.
  - 2 live trades or 2 live losses per day, then no more live entries
    (the paper bot carries on).
  - NEVER RETRIES an order whose outcome is unknown (timeout, odd status).
    Live trading halts for the day and says so; check the account by hand.
    Retrying an unknown submit is how 2 shares become 4.
  - Its own state per day (live-YYYY-MM-DD.json), written BEFORE each order,
    so a restarted bot knows what it already holds.
  - If the bot process dies mid-trade the shares stay in the account.
    Nothing here can sell them until the bot runs again.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

SYMBOL = "SPY"
SHARES = 2
ACCT = "431"
MAX_LIVE_TRADES = 2
MAX_LIVE_LOSSES = 2
MAX_SELL_FAILS = 3      # rejected sells in a row before halting


def arm_path(state_dir: Path) -> Path:
    return Path(state_dir) / "live.json"


def armed(state_dir: Path) -> dict | None:
    """The arm file's settings, or None when live trading is off."""
    p = arm_path(state_dir)
    try:
        cfg = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if not cfg.get("on"):
        return None
    return cfg


def market_order(side: str, qty: int, symbol: str = SYMBOL) -> dict:
    """Schwab payload: a plain DAY market order for shares. Pure."""
    if side not in ("BUY", "SELL") or int(qty) <= 0:
        raise ValueError(f"bad order {side} {qty}")
    return {
        "orderType": "MARKET",
        "session": "NORMAL",
        "duration": "DAY",
        "orderStrategyType": "SINGLE",
        "orderLegCollection": [{
            "instruction": side,
            "quantity": int(qty),
            "instrument": {"symbol": symbol, "assetType": "EQUITY"},
        }],
    }


class SchwabPlacer:
    """place(side, qty) -> (status, note). status: OK | NOT_PLACED | UNKNOWN."""

    def __init__(self, wrapper, raw, acct: str = ACCT, log=print):
        self.wrapper, self.raw, self.acct, self.log = wrapper, raw, acct, log
        self._hash = None

    def _account_hash(self):
        if not self._hash:
            from order_engine import _account_hash
            self._hash = _account_hash(self.wrapper, self.acct, log=self.log)
        return self._hash

    def place(self, side: str, qty: int) -> tuple[str, str]:
        place = getattr(self.raw, "place_order", None)
        if not callable(place):
            return "NOT_PLACED", "this schwabdev client has no place_order()"
        h = self._account_hash()
        if not h:
            return "NOT_PLACED", f"no account hash for ...{self.acct}"
        body = market_order(side, qty)
        try:
            resp = place(h, body)
        except Exception as e:                           # noqa: BLE001
            return "UNKNOWN", f"{type(e).__name__}: {e}"
        code = getattr(resp, "status_code", None)
        if code not in (200, 201):
            text = str(getattr(resp, "text", ""))[:200]
            # A 4xx is a clean rejection; anything else we cannot be sure of.
            if isinstance(code, int) and 400 <= code < 500:
                return "NOT_PLACED", f"REJECTED HTTP {code} {text}"
            return "UNKNOWN", f"HTTP {code} {text}"
        oid = ""
        try:
            loc = (getattr(resp, "headers", {}) or {}).get("Location", "")
            oid = str(loc).rstrip("/").rsplit("/", 1)[-1] if loc else ""
        except Exception:                                # noqa: BLE001
            pass
        return "OK", f"Schwab order {oid or '(no id returned)'}"


class Live:
    """Mirrors the engine's open trade with SPY shares. Never raises."""

    def __init__(self, state_dir: Path, placer, price, log=print):
        self.dir = Path(state_dir)
        self.placer = placer          # .place(side, qty) -> (status, note)
        self.price = price            # () -> SPY last, or None
        self.log = log
        self.day = None
        self.st: dict = {}

    # ── state ────────────────────────────────────────────────────────────
    def _path(self, day) -> Path:
        return self.dir / f"live-{day}.json"

    def _load(self, day):
        if self.day == day:
            return
        self.day = day
        try:
            self.st = json.loads(self._path(day).read_text())
        except (OSError, ValueError):
            self.st = {"trades": [], "open": None, "halted": None, "seen": []}

    def _save(self):
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self._path(self.day).with_suffix(".tmp")
            tmp.write_text(json.dumps(self.st, indent=1, default=str))
            tmp.replace(self._path(self.day))
        except OSError as e:
            self.log(f"LIVE: could not save state: {e}")

    def _say(self, eng, now, n, text):
        self.log("LIVE: " + text)
        try:
            eng.step(n, now, "🔴 LIVE SPY: " + text, title="LIVE SPY")
        except Exception:                                # noqa: BLE001
            pass

    def losses(self) -> int:
        return sum(1 for t in self.st["trades"] if (t.get("pnl") or 0) < 0)

    # ── orders ───────────────────────────────────────────────────────────
    def _order(self, eng, now, side, qty, why) -> bool:
        """Place one order. Records intent first. False = not done."""
        lt = self.st["trades"][self.st["open"]] if self.st["open"] is not None else None
        px = self.price()
        rec = {"side": side, "qty": qty, "why": why, "at": now.isoformat(),
               "spy": px, "status": "SENDING"}
        if lt is not None:
            lt.setdefault("orders", []).append(rec)
        self._save()
        status, note = self.placer.place(side, qty)
        rec.update(status=status, note=note)
        if status == "UNKNOWN":
            self.st["halted"] = (f"{side} {qty} {SYMBOL} outcome UNKNOWN ({note}). "
                                 f"Check account ...{ACCT} by hand.")
            self._save()
            self._say(eng, now, 15, "⛔ HALTED for today: " + self.st["halted"])
            return False
        if status != "OK":
            if side == "SELL" and lt is not None:
                lt["sell_fails"] = lt.get("sell_fails", 0) + 1
                if lt["sell_fails"] >= MAX_SELL_FAILS:
                    self.st["halted"] = (f"SELL {qty} {SYMBOL} rejected "
                                         f"{lt['sell_fails']} times ({note}). Still "
                                         f"holding {lt['shares']}: sell by hand in ...{ACCT}.")
                    self._save()
                    self._say(eng, now, 15, "⛔ HALTED for today: " + self.st["halted"])
                    return False
            self._save()
            self._say(eng, now, 15, f"{side} {qty} {SYMBOL} NOT placed: {note}. "
                      + ("Will try again next tick." if side == "SELL" else
                         "No live trade this time."))
            return False
        self._save()
        self._say(eng, now, 15, f"{side} {qty} {SYMBOL} at market (~${px or 0:.2f}) "
                  f"in ...{ACCT}: {why}. {note}.")
        return True

    # ── the one entry point ──────────────────────────────────────────────
    def sync(self, now: datetime, eng, spx: float | None) -> None:
        try:
            self._sync(now, eng, spx)
        except Exception as e:                           # noqa: BLE001
            self.log(f"LIVE: sync failed: {type(e).__name__}: {e}")

    def _sync(self, now, eng, spx):
        self._load(now.date().isoformat())
        s = eng.s
        if self.st["open"] is not None:
            self._manage(now, eng, spx)
            return
        if s.get("open") is None or self.st.get("halted"):
            return
        idx = s["open"]
        if idx in self.st["seen"]:
            return
        tr = s["trades"][idx]
        self.st["seen"].append(idx)
        if tr.get("manual"):
            self._save()
            return
        if not armed(self.dir):
            self._save()
            return
        if tr["side"] != "CALL":
            self._save()
            self._say(eng, now, 15, "PUT setup: shares are CALL-only, no order.")
            return
        if (len(self.st["trades"]) >= MAX_LIVE_TRADES
                or self.losses() >= MAX_LIVE_LOSSES):
            self._save()
            self._say(eng, now, 15, f"daily limit reached ({len(self.st['trades'])} "
                      f"trade(s), {self.losses()} loss(es)): no live order.")
            return
        gg = eng.lv("gg", "CALL")
        self.st["trades"].append({
            "engine_idx": idx, "shares": 0, "fill": None,
            "gg": gg, "gg_skip": tr["spx_entry"] >= gg, "gg_sold": False,
            "sold": [], "pnl": None, "opened": now.isoformat()})
        self.st["open"] = len(self.st["trades"]) - 1
        if self._order(eng, now, "BUY", SHARES, "the 3-min bot entered a CALL"):
            lt = self.st["trades"][self.st["open"]]
            lt["shares"], lt["fill"] = SHARES, self.price()
            if lt["gg_skip"]:
                self._say(eng, now, 15, f"entry SPX {tr['spx_entry']:.2f} already at/past "
                          f"GG {gg:.2f}: both shares wait for 61.8%.")
            self._save()
        else:
            self.st["trades"].pop()
            self.st["open"] = None
            self._save()

    def _sell(self, eng, now, lt, qty, why) -> bool:
        if not self._order(eng, now, "SELL", qty, why):
            return False
        px = self.price() or lt["fill"] or 0
        lt["shares"] -= qty
        lt["sold"].append({"qty": qty, "spy": px, "why": why})
        if lt["shares"] <= 0:
            lt["pnl"] = round(sum((x["spy"] - (lt["fill"] or x["spy"])) * x["qty"]
                                  for x in lt["sold"]), 2)
            self.st["open"] = None
            self._say(eng, now, 15, f"flat. Approx P&L ${lt['pnl']:+.2f} "
                      f"(from quotes; Schwab's fills are the truth).")
        self._save()
        return True

    def _manage(self, now, eng, spx):
        lt = self.st["trades"][self.st["open"]]
        if self.st.get("halted"):
            return
        tr = eng.s["trades"][lt["engine_idx"]]
        if tr.get("exit") is not None:
            self._sell(eng, now, lt, lt["shares"], f"the bot exited ({tr.get('why')})")
            return
        if tr.get("trimmed") or (spx is not None and spx >= eng.lv("mid", "CALL")):
            self._sell(eng, now, lt, lt["shares"], "SPX reached 61.8%")
            return
        if (not lt["gg_skip"] and not lt["gg_sold"] and lt["shares"] >= 2
                and spx is not None and spx >= lt["gg"]):
            px = self.price()
            if px is not None and lt["fill"] is not None and px > lt["fill"]:
                if self._sell(eng, now, lt, 1, f"SPX at GG (38.2%) {lt['gg']:.2f}, "
                              f"SPY ${px:.2f} above buy ${lt['fill']:.2f}"):
                    lt["gg_sold"] = True
                    self._save()
