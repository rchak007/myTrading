#!/usr/bin/env python3
"""
saty_live.py — REAL SPY 0DTE option orders that follow the 3-min SATY bot
==========================================================================

Chakravarti, 2026-12-22: *"we only do call & put — we size 2 contracts ...
so we can sell 1 on profit & leave other to run"*. SPY options (about a tenth
of SPX's price), contract 1 out at 61.8%, contract 2 runs. Account ...431.

THIS PLACES REAL ORDERS. Everything else in the SATY bot is paper.

WHAT IT DOES — a copy of the paper bot's own trade
  The 3-min bot (saty_engine) keeps making its paper SPXW trade exactly as
  before; its levels, entries and exits all come from SPX. sync() runs after
  every tick and copies what the paper trade just did:

    paper BUY (CALL or PUT)     → BUY TO OPEN 3 SPY 0DTE contracts, same side,
                                  strike nearest SPY's price (2026-12-28; was 2)
    paper SELL at 50% / 61.8%   → SELL TO CLOSE 1 each time while 2+ are held
                                  (older trades: the one TRIM at 61.8%)
    paper EXIT, any reason      → SELL TO CLOSE the rest (48 EMA / prev close
                                  stop, runner stops, +1 ATR, time stop,
                                  3:55 flat)

  Half-size days (VIX / news): 1 contract, which is then the runner.
  MANUAL paper trades (saty_paper): never copied.

ORDERS
  LIMIT, DAY. Buys at the ASK, sells at the BID: marketable, so they fill at
  once in a normal market, but never at a price worse than the quote.
  An order still working after ORDER_WAIT_S is cancelled: a buy is then
  dropped (no chasing the entry), a sell is re-sent at the new bid.

SAFETY
  - OFF unless armed: <3-min bot dir>/live.json (verbs saty_live_on / _off).
  - 2 live trades or 2 live losses a day, then no more live entries.
  - An order whose outcome is unknown (timeout, odd reply) or a cancel that
    fails HALTS live trading for the day. Never retried: retrying an unknown
    submit is how 2 contracts become 4. Check the account by hand.
  - State saved per day (live-YYYY-MM-DD.json) BEFORE each order, so a
    restarted bot knows what it holds and what is working.
  - If the bot process dies holding contracts, they stay open. SPY 0DTE
    options expire at today's close: sell them by hand.
  - SOLD BY HAND (2026-12-23: a live contract was sold by hand before the
    bot's exit). Before every sell the bot reads the account's real position
    for that contract. Fewer than it thinks → it sells only what's left, or
    closes the trade "by hand" with one line instead of sending a sell that
    Schwab would refuse. Two reads on separate ticks must agree first, since
    a positions read can lag a fresh fill; a failed read changes nothing.
    A refused sell counts toward MAX_SELL_TRIES, so it can't loop all day.
  - EARLY CLOSES (2026-12-24: a 1 PM day; the bot still planned a 3:55
    flat, the last contract was exercised into 100 SPY). The engine now
    flattens 5 minutes before the day's REAL close (Schwab market hours).
    Belt: LAST_CALL_MIN minutes before that close, still holding anything
    (halted or not) → one "SELL BY HAND NOW" line in the email.
  - saty_live_flat (ops verb): "I closed it myself". Drops live-flat.json;
    the running bot closes today's open live trade on its next tick.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

UNDERLYING = "SPY"
CONTRACTS = 3              # 2026-12-28: 1 sold at 50%, 1 at 61.8%, 1 runner
ACCT = "431"
MAX_LIVE_TRADES = 2
MAX_LIVE_LOSSES = 2
ORDER_WAIT_S = 45            # a limit still working after this is cancelled
MAX_SELL_TRIES = 6           # re-sent sells before halting "sell by hand"
LAST_CALL_MIN = 3            # still holding this close to the close -> shout

DONE = {"FILLED"}
DEAD = {"CANCELED", "CANCELLED", "REJECTED", "EXPIRED", "REPLACED"}


def arm_path(state_dir: Path) -> Path:
    return Path(state_dir) / "live.json"


def armed(state_dir: Path) -> dict | None:
    """The arm file's settings, or None when live trading is off."""
    try:
        cfg = json.loads(arm_path(state_dir).read_text())
    except (OSError, ValueError):
        return None
    return cfg if cfg.get("on") else None


def option_order(instruction: str, qty: int, symbol: str, price: float) -> dict:
    """Schwab payload: one option leg, LIMIT, DAY. Pure."""
    if instruction not in ("BUY_TO_OPEN", "SELL_TO_CLOSE") or int(qty) <= 0:
        raise ValueError(f"bad order {instruction} {qty}")
    if not symbol or not price or price <= 0:
        raise ValueError(f"no symbol/price ({symbol!r}, {price!r})")
    return {
        "orderType": "LIMIT",
        "session": "NORMAL",
        "duration": "DAY",
        "price": f"{price:.2f}",
        "orderStrategyType": "SINGLE",
        "orderLegCollection": [{
            "instruction": instruction,
            "quantity": int(qty),
            "instrument": {"symbol": symbol, "assetType": "OPTION"},
        }],
    }


def fill_of(o: dict) -> tuple[float, float | None]:
    """(filled quantity, average price) of a Schwab order dict."""
    try:
        from order_reconcile import fill_details
        return fill_details(o)
    except Exception:                                    # noqa: BLE001
        return float(o.get("filledQuantity") or 0), None


class SchwabBroker:
    """The three calls this needs. Each returns (status, note, extra)."""

    def __init__(self, wrapper, raw, acct: str = ACCT, log=print):
        self.wrapper, self.raw, self.acct, self.log = wrapper, raw, acct, log
        self._hash = None

    def _h(self):
        if not self._hash:
            from order_engine import _account_hash
            self._hash = _account_hash(self.wrapper, self.acct, log=self.log)
        return self._hash

    def place(self, body: dict) -> tuple[str, str, str]:
        """-> (OK | NOT_PLACED | UNKNOWN, note, order_id)."""
        place = getattr(self.raw, "place_order", None)
        if not callable(place):
            return "NOT_PLACED", "this schwabdev client has no place_order()", ""
        h = self._h()
        if not h:
            return "NOT_PLACED", f"no account hash for ...{self.acct}", ""
        try:
            resp = place(h, body)
        except Exception as e:                           # noqa: BLE001
            return "UNKNOWN", f"{type(e).__name__}: {e}", ""
        code = getattr(resp, "status_code", None)
        if code not in (200, 201):
            text = str(getattr(resp, "text", ""))[:200]
            if isinstance(code, int) and 400 <= code < 500:
                return "NOT_PLACED", f"REJECTED HTTP {code} {text}", ""
            return "UNKNOWN", f"HTTP {code} {text}", ""
        oid = ""
        try:
            loc = (getattr(resp, "headers", {}) or {}).get("Location", "")
            oid = str(loc).rstrip("/").rsplit("/", 1)[-1] if loc else ""
        except Exception:                                # noqa: BLE001
            pass
        if not oid:
            return "UNKNOWN", "placed but Schwab returned no order id", ""
        return "OK", f"Schwab order {oid}", oid

    def status(self, oid: str) -> tuple[str, float, float | None]:
        """-> (Schwab status or '', filled qty, avg fill price)."""
        h = self._h()
        for name in ("order_details", "get_order", "order"):
            fn = getattr(self.raw, name, None)
            if callable(fn) and h:
                try:
                    r = fn(h, oid)
                    o = r.json() if hasattr(r, "json") else r
                    if isinstance(o, dict) and o.get("status"):
                        q, px = fill_of(o)
                        return str(o["status"]).upper(), q, px
                except Exception as e:                   # noqa: BLE001
                    self.log(f"LIVE: {name}({oid}) failed: {type(e).__name__}: {e}")
                break
        try:
            import stocks_orders
            for o in stocks_orders.fetch_schwab_orders(self.wrapper, days_back=1,
                                                       log=lambda m: None):
                if str(o.get("orderId")) == str(oid):
                    q, px = fill_of(o)
                    return str(o.get("status") or "").upper(), q, px
        except Exception as e:                           # noqa: BLE001
            self.log(f"LIVE: order lookup failed: {type(e).__name__}: {e}")
        return "", 0.0, None

    def cancel(self, oid: str) -> bool:
        try:
            from order_engine import cancel_order
            ok, note = cancel_order(self.wrapper, self.acct, oid, log=self.log)
            return ok
        except Exception:                                # noqa: BLE001
            return False

    def held(self, symbol: str) -> float | None:
        """Contracts of `symbol` really held in the account, or None = unknown."""
        try:
            data = self.wrapper.fetch_positions()
        except Exception as e:                           # noqa: BLE001
            self.log(f"LIVE: positions read failed: {type(e).__name__}: {e}")
            return None
        return held_in(data, self.acct, symbol)


def held_in(data, acct: str, symbol: str) -> float | None:
    """Net contracts of `symbol` in account ...acct from a Schwab positions
    payload. None when that account isn't in the payload (unknown, not 0).
    Pure. Schwab pads option symbols with spaces, so they're compared without."""
    want = str(symbol or "").replace(" ", "").upper()
    found, total = False, 0.0
    for a in data or []:
        sa = (a or {}).get("securitiesAccount") or {}
        if str(sa.get("accountNumber") or "").strip()[-3:] != acct:
            continue
        found = True
        for p in sa.get("positions") or []:
            sym = str((p.get("instrument") or {}).get("symbol") or "")
            if sym.replace(" ", "").upper() == want:
                total += float(p.get("longQuantity") or 0) - float(p.get("shortQuantity") or 0)
    return total if found else None


def flat_path(state_dir: Path) -> Path:
    """saty_live_flat drops a request here; the running bot applies it."""
    return Path(state_dir) / "live-flat.json"


class Live:
    """Copies the engine's open trade with SPY options. Never raises.

    broker: .place(body) / .status(oid) / .cancel(oid)
    quote:  (side, day, strike=None) -> {"symbol","strike","bid","ask"} for
            today's SPY contract at `strike` (None = nearest the money)
    """

    def __init__(self, state_dir: Path, broker, quote, log=print, clock=time.time):
        self.dir = Path(state_dir)
        self.broker, self.quote, self.log, self.clock = broker, quote, log, clock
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

    def _say(self, eng, now, text):
        self.log("LIVE: " + text)
        try:
            eng.step(15, now, "🔴 LIVE SPY: " + text, title="LIVE SPY")
        except Exception:                                # noqa: BLE001
            pass

    def _halt(self, eng, now, why):
        self.st["halted"] = why
        self._save()
        self._say(eng, now, "⛔ HALTED for today: " + why)

    def losses(self) -> int:
        return sum(1 for t in self.st["trades"] if (t.get("pnl") or 0) < 0)

    # ── entry point ──────────────────────────────────────────────────────
    def sync(self, now: datetime, eng, spx: float | None = None) -> None:
        try:
            self._load(now.date().isoformat())
            self._apply_flat(now, eng)
            self._last_call(now, eng)
            if self.st.get("halted"):
                return
            if self.st["open"] is not None:
                self._manage(now, eng)
            else:
                self._maybe_enter(now, eng)
        except Exception as e:                           # noqa: BLE001
            self.log(f"LIVE: sync failed: {type(e).__name__}: {e}")

    def _last_call(self, now, eng):
        """Minutes before the real close and still holding: say so, once."""
        if self.st.get("open") is None or self.st.get("last_call"):
            return
        lt = self.st["trades"][self.st["open"]]
        if lt.get("held", 0) <= 0:
            return
        c = (getattr(eng, "s", {}) or {}).get("close_at") or "16:00"
        try:
            h, m = (int(x) for x in str(c).split(":")[:2])
        except ValueError:
            h, m = 16, 0
        mins = h * 60 + m - (now.hour * 60 + now.minute)
        if mins > LAST_CALL_MIN:
            return
        self.st["last_call"] = now.isoformat(timespec="seconds")
        self._save()
        self._say(eng, now, f"🚨 SELL BY HAND NOW: still holding {lt['held']} "
                  f"{lt['symbol']} with the market closing at {c} ET. An in-the-"
                  f"money SPY option left open is EXERCISED into 100 shares per "
                  f"contract (a put: short 100). Account ...{ACCT}.")

    def _maybe_enter(self, now, eng):
        s = eng.s
        idx = s.get("open")
        if idx is None or idx in self.st["seen"]:
            return
        tr = s["trades"][idx]
        self.st["seen"].append(idx)
        self._save()
        if tr.get("manual") or not armed(self.dir):
            return
        if (len(self.st["trades"]) >= MAX_LIVE_TRADES
                or self.losses() >= MAX_LIVE_LOSSES):
            self._say(eng, now, f"daily limit reached ({len(self.st['trades'])} "
                      f"trade(s), {self.losses()} loss(es)): no live order.")
            return
        side = tr["side"]
        q = self.quote(side, now.date())
        if not q or not q.get("ask"):
            self._say(eng, now, f"no SPY {side} quote: no live trade this time.")
            return
        qty = (CONTRACTS + 1) // 2 if s.get("half_size") else CONTRACTS
        lt = {"engine_idx": idx, "side": side, "symbol": q["symbol"],
              "strike": q.get("strike"), "want": qty, "held": 0, "cost": 0.0,
              "fill": None, "trimmed": False, "sold": [], "pnl": None,
              "order": None, "sell_tries": 0, "opened": now.isoformat()}
        self.st["trades"].append(lt)
        self.st["open"] = len(self.st["trades"]) - 1
        self._send(eng, now, lt, "BUY_TO_OPEN", qty, q["ask"],
                   f"the bot bought a {side}")

    # ── orders ───────────────────────────────────────────────────────────
    def _send(self, eng, now, lt, instr, qty, px, why, trim=False) -> bool:
        px = round(float(px), 2)
        try:
            body = option_order(instr, qty, lt["symbol"], px)
        except ValueError as e:
            self._say(eng, now, f"{instr} not sent: {e}")
            return False
        lt["order"] = {"instr": instr, "qty": qty, "px": px, "why": why,
                       "id": None, "sent": self.clock(), "state": "SENDING",
                       "trim": trim}
        self._save()                         # intent on disk before the call
        status, note, oid = self.broker.place(body)
        if status == "UNKNOWN":
            self._halt(eng, now, f"{instr} {qty} {lt['symbol']} outcome UNKNOWN "
                       f"({note}). Check account ...{ACCT} by hand.")
            return False
        if status != "OK":
            lt["order"] = None
            if instr == "SELL_TO_CLOSE":
                lt["sell_tries"] += 1        # a refused sell counts: never loops all day
            self._save()
            self._say(eng, now, f"{instr} {qty} {lt['symbol']} NOT placed: {note}.")
            if instr == "BUY_TO_OPEN":
                self._close_out(lt)
            return False
        lt["order"].update(id=oid, state="WORKING")
        self._save()
        self._say(eng, now, f"{instr.replace('_', ' ')} {qty} {lt['symbol']} limit "
                  f"${px:.2f} in ...{ACCT}: {why}. {note}.")
        return True

    def _poll(self, eng, now, lt) -> bool:
        """Settle the working order. True when no order is working."""
        o = lt.get("order")
        if not o:
            return True
        if o["state"] == "SENDING":          # restarted mid-send: unknowable
            self._halt(eng, now, f"restarted while sending {o['instr']} "
                       f"{lt['symbol']}. Check account ...{ACCT} by hand.")
            return False
        status, qty, px = self.broker.status(o["id"])
        if status in DONE or status in DEAD:
            self._book(eng, now, lt, o, qty, px, status)
            return True
        if self.clock() - o["sent"] >= ORDER_WAIT_S:
            if not self.broker.cancel(o["id"]):
                # A cancel can fail because it just filled. Look once more.
                status, qty, px = self.broker.status(o["id"])
                if status in DONE or status in DEAD:
                    self._book(eng, now, lt, o, qty, px, status)
                    return True
                self._halt(eng, now, f"could not cancel {o['instr']} order "
                           f"{o['id']}. Check account ...{ACCT} by hand.")
                return False
            status, qty, px = self.broker.status(o["id"])
            self._book(eng, now, lt, o, qty, px, status or "CANCELED",
                       note=f"not filled in {ORDER_WAIT_S}s, cancelled")
            return True
        return False

    def _book(self, eng, now, lt, o, qty, px, status, note=""):
        qty = int(round(qty or 0))
        px = px if px is not None else o["px"]
        lt["order"] = None
        if o["instr"] == "BUY_TO_OPEN":
            if qty:
                lt["held"] += qty
                lt["cost"] += qty * px
                lt["fill"] = round(lt["cost"] / lt["held"], 2)
                self._say(eng, now, f"BOUGHT {qty} {lt['symbol']} at ${px:.2f}"
                          + (f" ({note})" if note else "") + ".")
            if qty < o["qty"]:
                self._say(eng, now, f"buy {status.lower()}: {o['qty'] - qty} "
                          f"contract(s) not bought" + (f" ({note})" if note else "")
                          + (". No live trade." if not lt["held"] else "."))
            if not lt["held"]:
                self._close_out(lt)
        else:
            if qty:
                lt["held"] -= qty
                if o.get("trim"):
                    lt["trimmed"] = True     # an unfilled trim is simply re-sent
                    lt["scaled"] = lt.get("scaled", 0) + 1
                lt["sold"].append({"qty": qty, "px": px, "why": o["why"]})
                self._say(eng, now, f"SOLD {qty} {lt['symbol']} at ${px:.2f} "
                          f"({(px - (lt['fill'] or px)) * 100 * qty:+.0f}): {o['why']}.")
            if qty < o["qty"]:
                lt["sell_tries"] += 1
            if lt["held"] <= 0:
                self._close_out(lt)
                self._say(eng, now, f"flat. Live P&L ${lt['pnl']:+.2f}.")
        self._save()

    def _close_out(self, lt):
        if lt["held"] <= 0:
            lt["pnl"] = round(sum((x["px"] - (lt["fill"] or x["px"])) * 100 * x["qty"]
                                  for x in lt["sold"]), 2)
            self.st["open"] = None
            if not lt["sold"] and not lt["fill"]:
                self.st["trades"].remove(lt)    # nothing bought: not a trade
        self._save()

    # ── sold by hand ─────────────────────────────────────────────────────
    def _closed_by_hand(self, eng, now, lt, gone, how):
        lt["by_hand"] = lt.get("by_hand", 0) + gone
        lt["held"] = 0
        lt["closed_by_hand"] = True
        lt.pop("hand_seen", None)
        self._close_out(lt)
        if not lt["sold"]:
            lt["pnl"] = None                 # your price isn't known to the bot
        self._save()
        self._say(eng, now, f"{how}: {gone} {lt['symbol']} closed by hand, so the "
                  f"bot will not sell it. Live trade closed"
                  + (f" (bot's own sales ${lt['pnl']:+.2f}; yours not counted)."
                     if lt["sold"] else "."))

    def _reconcile(self, eng, now, lt) -> bool:
        """Before a sell: compare with what the account really holds. Fewer
        than we think → you sold some by hand. Two reads on separate ticks
        must agree first (a positions read can lag a fresh fill). Unknown →
        go ahead as before. False = nothing left to manage."""
        fn = getattr(self.broker, "held", None)
        real = None
        if callable(fn):
            try:
                real = fn(lt["symbol"])
            except Exception:                            # noqa: BLE001
                real = None
        if real is None:
            return True
        real = max(int(round(real)), 0)
        if real >= lt["held"]:
            lt.pop("hand_seen", None)
            return True
        if lt.get("hand_seen") != real:                   # first sighting: re-check
            lt["hand_seen"] = real
            self._save()
            return False
        gone = lt["held"] - real
        if real == 0:
            self._closed_by_hand(eng, now, lt, gone, "account check")
            return False
        lt["by_hand"] = lt.get("by_hand", 0) + gone
        lt["held"] = real
        lt.pop("hand_seen", None)
        self._save()
        self._say(eng, now, f"account check: {gone} {lt['symbol']} sold by hand; "
                  f"the bot manages the {real} left.")
        return True

    def _apply_flat(self, now, eng):
        """saty_live_flat: 'I closed it myself'. Applied once no order is working."""
        p = flat_path(self.dir)
        if not p.exists():
            return
        try:
            req = json.loads(p.read_text())
        except (OSError, ValueError):
            req = {}
        if req.get("day") != self.day:
            p.unlink(missing_ok=True)                    # stale or broken: drop it
            return
        if self.st.get("open") is None:
            p.unlink(missing_ok=True)
            self._say(eng, now, "saty_live_flat: no open live trade, nothing to do.")
            return
        lt = self.st["trades"][self.st["open"]]
        if lt.get("order"):
            return                                       # settle it first (≤45 s)
        p.unlink(missing_ok=True)
        self._closed_by_hand(eng, now, lt, lt["held"], "saty_live_flat")

    # ── following the paper trade ────────────────────────────────────────
    def _manage(self, now, eng):
        lt = self.st["trades"][self.st["open"]]
        tr = eng.s["trades"][lt["engine_idx"]]
        exit_now = tr.get("exit") is not None
        o = lt.get("order")
        if o and o["instr"] == "BUY_TO_OPEN" and exit_now:
            o["sent"] = 0                      # the paper trade is over: stop buying
        if not self._poll(eng, now, lt):
            return
        if self.st["open"] is None or lt["held"] <= 0:
            return
        if lt["sell_tries"] >= MAX_SELL_TRIES:
            self._halt(eng, now, f"sell of {lt['symbol']} not filled after "
                       f"{lt['sell_tries']} tries. Still holding {lt['held']}: "
                       f"sell by hand in ...{ACCT}.")
            return
        # How many times the paper trade has sold part of itself: THIRDS
        # trades (2026-12-28) sell at 50% and at 61.8%; older ones trim once.
        # Live sells 1 contract per paper sale while it holds 2+, so the last
        # contract always rides to the paper trade's exit.
        if tr.get("plan") is not None:
            paper = len(tr.get("sales") or [])
        else:
            paper = 1 if (tr.get("trimmed") or tr.get("trim_n")) else 0
        done = lt.get("scaled", 1 if lt["trimmed"] else 0)
        want = paper > done
        due = exit_now or (want and lt["held"] >= 2)
        if due and not self._reconcile(eng, now, lt):
            return
        if exit_now:
            qty, why = lt["held"], f"the bot exited ({tr.get('why') or 'exit'})"
        elif want and lt["held"] >= 2:
            lvl = ((tr.get("sales") or [{}])[done] if tr.get("plan") is not None
                   and done < len(tr.get("sales") or []) else {}).get("lvl")
            at = {"half": "50%", "mid": "61.8%"}.get(lvl, "61.8%")
            qty, why = 1, f"the bot sold part at {at}: 1 out, {lt['held'] - 1} left"
        else:
            if want:                        # only 1 left: it rides to the exit
                lt["scaled"] = paper
                lt["trimmed"] = True
            return
        q = self.quote(lt["side"], now.date(), lt["strike"])
        bid = (q or {}).get("bid")
        if not bid:
            self._say(eng, now, f"no bid for {lt['symbol']}: will retry next tick.")
            lt["sell_tries"] += 1
            self._save()
            return
        self._send(eng, now, lt, "SELL_TO_CLOSE", qty, bid, why,
                   trim=not exit_now)
