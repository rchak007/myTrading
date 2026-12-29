#!/usr/bin/env python3
"""
test_saty_live.py
=================
Live SPY 0DTE option copying of the 3-min SATY bot's paper trade. A fake
engine, a fake broker and a fake clock: nothing here reaches Schwab.
"""
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, "/home/chakravarti/github/myTrading")
import saty_live as L           # noqa: E402

NOW = datetime(2026, 12, 22, 10, 0)


class Eng:
    def __init__(self):
        self.s = {"open": None, "trades": [], "steps": [], "half_size": False}

    def step(self, n, now, text, title=None):
        self.s["steps"].append(text)

    def enter(self, side="CALL", manual=False):
        self.s["trades"].append({"side": side, "trimmed": False, "exit": None,
                                 "manual": manual, "why": None})
        self.s["open"] = len(self.s["trades"]) - 1

    def trim(self):
        self.s["trades"][self.s["open"]]["trimmed"] = True

    def exit(self, why="STOPPED"):
        self.s["trades"][self.s["open"]].update(exit=1.0, why=why)
        self.s["open"] = None


class Broker:
    """mode: fill (fills at the limit) | hang (works for ever) | reject |
    unknown. partial=N fills only N of the first order."""

    def __init__(self, mode="fill", partial=None):
        self.mode, self.partial = mode, partial
        self.placed, self.orders, self.cancelled = [], {}, []

    def place(self, body):
        if self.mode == "reject":
            return "NOT_PLACED", "rejected", ""
        if self.mode == "unknown":
            self.placed.append(body)
            return "UNKNOWN", "timeout", ""
        oid = str(len(self.placed) + 1)
        self.placed.append(body)
        leg = body["orderLegCollection"][0]
        q = leg["quantity"]
        if self.partial is not None and oid == "1":
            q = self.partial
        self.orders[oid] = {"status": "WORKING" if self.mode == "hang" else "FILLED",
                            "qty": 0 if self.mode == "hang" else q,
                            "px": float(body["price"])}
        return "OK", f"order {oid}", oid

    def status(self, oid):
        o = self.orders[oid]
        return o["status"], o["qty"], o["px"]

    def cancel(self, oid):
        self.cancelled.append(oid)
        self.orders[oid]["status"] = "CANCELED"
        return True

    def legs(self):
        return [(b["orderLegCollection"][0]["instruction"],
                 b["orderLegCollection"][0]["quantity"], b["price"])
                for b in self.placed]


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def setup(armed=True, contracts=2, **kw):
    """contracts=2: the order mechanics tests were written for 2 (the size
    until 2026-12-28); the THIRDS tests below use the real 3."""
    L.CONTRACTS = contracts
    d = Path(tempfile.mkdtemp())
    if armed:
        L.arm_path(d).write_text(json.dumps({"on": True}))
    b, clock = Broker(**kw), Clock()
    px = {"bid": 1.00, "ask": 1.02}

    def quote(side, day, strike=None):
        return {"symbol": f"SPY   261222{side[0]}00680000", "strike": strike or 680,
                "bid": px["bid"], "ask": px["ask"]}

    live = L.Live(d, b, quote, log=lambda m: None, clock=clock)
    return live, b, Eng(), px, clock, d


def test_unarmed_places_nothing():
    live, b, e, *_ = setup(armed=False)
    e.enter()
    live.sync(NOW, e)
    assert b.placed == []


def test_call_buy_trim_runner_exit():
    live, b, e, px, *_ = setup()
    e.enter("CALL")
    live.sync(NOW, e)                              # buy at the ask
    live.sync(NOW, e)                              # fill booked
    assert b.legs() == [("BUY_TO_OPEN", 2, "1.02")]
    assert live.st["trades"][0]["held"] == 2
    leg = b.placed[0]["orderLegCollection"][0]
    assert leg["instrument"]["assetType"] == "OPTION"
    px["bid"] = 1.50
    e.trim()
    live.sync(NOW, e)                              # sell 1 at the bid
    live.sync(NOW, e)
    assert b.legs()[-1] == ("SELL_TO_CLOSE", 1, "1.50")
    live.sync(NOW, e)                              # runner: no more sells
    assert len(b.placed) == 2
    px["bid"] = 2.00
    e.exit("RUNNER EXIT")
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert b.legs()[-1] == ("SELL_TO_CLOSE", 1, "2.00")
    t = live.st["trades"][0]
    assert live.st["open"] is None and t["held"] == 0
    assert t["pnl"] == round((1.50 - 1.02) * 100 + (2.00 - 1.02) * 100, 2)


def test_put_trades_too():
    live, b, e, *_ = setup()
    e.enter("PUT")
    live.sync(NOW, e)
    assert b.legs() == [("BUY_TO_OPEN", 2, "1.02")]
    assert "P0068" in b.placed[0]["orderLegCollection"][0]["instrument"]["symbol"]


def test_exit_before_trim_sells_both():
    live, b, e, *_ = setup()
    e.enter()
    live.sync(NOW, e)
    live.sync(NOW, e)
    e.exit("STOPPED: 48 EMA")
    live.sync(NOW, e)
    assert b.legs()[-1] == ("SELL_TO_CLOSE", 2, "1.00")


def test_half_size_is_one_contract_and_it_runs():
    live, b, e, *_ = setup()
    e.s["half_size"] = True
    e.enter()
    live.sync(NOW, e)
    live.sync(NOW, e)
    e.trim()
    live.sync(NOW, e)
    assert b.legs() == [("BUY_TO_OPEN", 1, "1.02")]   # no trim sale
    e.exit()
    live.sync(NOW, e)
    assert b.legs()[-1] == ("SELL_TO_CLOSE", 1, "1.00")


def test_unfilled_buy_is_cancelled_and_dropped():
    live, b, e, _, clock, _ = setup(mode="hang")
    e.enter()
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert b.cancelled == []
    clock.t += L.ORDER_WAIT_S
    live.sync(NOW, e)
    assert b.cancelled == ["1"]
    assert live.st["open"] is None and live.st["trades"] == []
    live.sync(NOW, e)                              # same paper trade: no retry
    assert len(b.placed) == 1


def test_unfilled_sell_is_resent_at_the_new_bid():
    live, b, e, px, clock, _ = setup()
    e.enter()
    live.sync(NOW, e)
    live.sync(NOW, e)
    b.mode = "hang"
    e.exit()
    live.sync(NOW, e)                              # sell 2 @ 1.00, hangs
    clock.t += L.ORDER_WAIT_S
    px["bid"] = 0.90
    live.sync(NOW, e)                              # cancelled
    live.sync(NOW, e)                              # re-sent
    assert b.legs()[-1] == ("SELL_TO_CLOSE", 2, "0.90")


def test_partial_buy_keeps_what_filled():
    live, b, e, _, clock, _ = setup(partial=1)
    b.orders = {}
    e.enter()
    live.sync(NOW, e)
    b.orders["1"]["status"] = "WORKING"            # 1 of 2 filled, rest working
    clock.t += L.ORDER_WAIT_S
    live.sync(NOW, e)
    assert live.st["trades"][0]["held"] == 1
    e.exit()
    live.sync(NOW, e)
    assert b.legs()[-1] == ("SELL_TO_CLOSE", 1, "1.00")


def test_unknown_outcome_halts_and_never_retries():
    live, b, e, *_ = setup(mode="unknown")
    e.enter()
    live.sync(NOW, e)
    e.exit()
    e.enter()
    live.sync(NOW, e)
    assert len(b.placed) == 1 and live.st["halted"]


def test_manual_trades_are_not_copied():
    live, b, e, *_ = setup()
    e.enter(manual=True)
    live.sync(NOW, e)
    assert b.placed == []


def test_daily_limit_two_trades():
    live, b, e, *_ = setup()
    for _ in range(3):
        e.enter()
        live.sync(NOW, e)
        live.sync(NOW, e)
        e.exit()
        live.sync(NOW, e)
        live.sync(NOW, e)
    assert [x[0] for x in b.legs()].count("BUY_TO_OPEN") == 2


def test_restart_mid_trade_does_not_buy_again():
    live, b, e, *_, d = setup()
    e.enter()
    live.sync(NOW, e)
    live.sync(NOW, e)
    live2 = L.Live(d, b, live.quote, log=lambda m: None, clock=live.clock)
    live2.sync(NOW, e)
    assert len(b.placed) == 1
    e.exit()
    live2.sync(NOW, e)
    assert b.legs()[-1][0] == "SELL_TO_CLOSE"


def test_restart_while_sending_halts():
    live, b, e, *_, d = setup()
    e.enter()
    live._load(NOW.date().isoformat())
    live.st["seen"].append(0)
    live.st["trades"].append({"engine_idx": 0, "side": "CALL", "symbol": "X",
                              "strike": 680, "want": 2, "held": 0, "cost": 0.0,
                              "fill": None, "trimmed": False, "sold": [],
                              "pnl": None, "sell_tries": 0,
                              "order": {"instr": "BUY_TO_OPEN", "qty": 2, "px": 1.0,
                                        "why": "", "id": None, "sent": 0,
                                        "state": "SENDING"}})
    live.st["open"] = 0
    live._save()
    live2 = L.Live(d, b, live.quote, log=lambda m: None, clock=live.clock)
    live2.sync(NOW, e)
    assert live2.st["halted"] and b.placed == []


def test_old_shares_state_file_loads():
    live, b, e, *_, d = setup()
    (d / f"live-{NOW.date()}.json").write_text(json.dumps(
        {"trades": [], "open": None, "halted": None, "seen": [0]}))
    e.enter()                                      # idx 0 already seen
    live.sync(NOW, e)
    assert b.placed == []


def test_option_order_payload():
    o = L.option_order("BUY_TO_OPEN", 2, "SPY   261222C00680000", 1.234)
    assert o["orderType"] == "LIMIT" and o["duration"] == "DAY"
    assert o["price"] == "1.23"
    assert o["orderLegCollection"][0]["instrument"]["assetType"] == "OPTION"
    for bad in (("SELL", 1, "S", 1.0), ("BUY_TO_OPEN", 0, "S", 1.0),
                ("BUY_TO_OPEN", 1, "", 1.0), ("BUY_TO_OPEN", 1, "S", 0)):
        try:
            L.option_order(*bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass


# ── sold by hand (2026-12-23) ────────────────────────────────────────────
def _bought(n=1, **kw):
    """A live trade holding n contracts, with a broker that can report the
    real position (b.real; None = can't read)."""
    live, b, e, px, clock, d = setup(**kw)
    b.real = None
    b.held = lambda symbol: b.real
    if n == 1:
        e.s["half_size"] = True
    e.enter()
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert live.st["trades"][0]["held"] == n
    return live, b, e, px, clock, d


def test_sold_by_hand_no_sell_sent():
    live, b, e, *_ = _bought(1)
    b.real = 0                                     # the user sold it
    e.exit("STOPPED")
    live.sync(NOW, e)                              # first sighting: re-check, no sell
    assert [x[0] for x in b.legs()] == ["BUY_TO_OPEN"]
    assert live.st["open"] is not None
    live.sync(NOW, e)                              # confirmed: closed by hand
    assert [x[0] for x in b.legs()] == ["BUY_TO_OPEN"]
    t = live.st["trades"][0]
    assert live.st["open"] is None and t["held"] == 0 and t["closed_by_hand"]
    assert t["pnl"] is None and t["by_hand"] == 1
    assert sum("closed by hand" in s for s in e.s["steps"]) == 1
    live.sync(NOW, e)                              # quiet afterwards
    assert len(b.placed) == 1


def test_lagging_read_that_recovers_still_sells():
    live, b, e, *_ = _bought(1)
    b.real = 0                                     # stale read right after the fill
    e.exit()
    live.sync(NOW, e)
    b.real = 1                                     # next read: it's there
    live.sync(NOW, e)
    assert b.legs()[-1][:2] == ("SELL_TO_CLOSE", 1)
    assert "hand_seen" not in live.st["trades"][0]


def test_one_of_two_sold_by_hand_sells_the_rest():
    live, b, e, *_ = _bought(2)
    b.real = 1
    e.exit()
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert b.legs()[-1][:2] == ("SELL_TO_CLOSE", 1)
    live.sync(NOW, e)
    t = live.st["trades"][0]
    assert t["held"] == 0 and t["by_hand"] == 1 and live.st["open"] is None


def test_trim_after_one_sold_by_hand_keeps_the_runner():
    live, b, e, *_ = _bought(2)
    b.real = 1
    e.trim()
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert [x[0] for x in b.legs()] == ["BUY_TO_OPEN"]     # no trim: 1 left = runner
    assert live.st["trades"][0]["held"] == 1


def test_unknown_position_sells_as_before():
    live, b, e, *_ = _bought(1)
    b.real = None
    e.exit()
    live.sync(NOW, e)
    assert b.legs()[-1][:2] == ("SELL_TO_CLOSE", 1)


def test_refused_sell_counts_and_halts():
    live, b, e, *_ = _bought(1)
    b.mode = "reject"
    e.exit()
    for _ in range(L.MAX_SELL_TRIES + 3):
        live.sync(NOW, e)
    assert live.st["halted"] and "sell by hand" in live.st["halted"]
    assert live.st["trades"][0]["sell_tries"] == L.MAX_SELL_TRIES


def test_flat_request_closes_the_trade():
    live, b, e, _, _, d = _bought(1)
    L.flat_path(d).write_text(json.dumps({"day": NOW.date().isoformat()}))
    live.sync(NOW, e)
    t = live.st["trades"][0]
    assert live.st["open"] is None and t["closed_by_hand"] and t["pnl"] is None
    assert not L.flat_path(d).exists()
    e.exit()
    live.sync(NOW, e)
    assert len(b.placed) == 1                      # never tried to sell


def test_stale_flat_request_is_ignored():
    live, b, e, _, _, d = _bought(1)
    L.flat_path(d).write_text(json.dumps({"day": "2026-12-01"}))
    live.sync(NOW, e)
    assert live.st["open"] is not None and not L.flat_path(d).exists()


def test_held_in_matches_padded_symbols_and_account():
    data = [{"securitiesAccount": {"accountNumber": "99999431", "positions": [
        {"instrument": {"symbol": "SPY   261223C00732000"}, "longQuantity": 2},
        {"instrument": {"symbol": "SPY"}, "longQuantity": 10}]}},
        {"securitiesAccount": {"accountNumber": "11111222", "positions": [
            {"instrument": {"symbol": "SPY   261223C00732000"}, "longQuantity": 5}]}}]
    assert L.held_in(data, "431", "SPY 261223C00732000") == 2
    assert L.held_in(data, "431", "SPY   261223P00732000") == 0
    assert L.held_in(data, "555", "SPY   261223C00732000") is None
    assert L.held_in([], "431", "X") is None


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


def test_last_call_near_an_early_close_says_sell_by_hand_once():
    live, b, e, *_ = setup()
    e.s["close_at"] = "13:00"
    e.enter("CALL")
    live.sync(NOW.replace(hour=12, minute=30), e)
    live.sync(NOW.replace(hour=12, minute=30), e)          # 2 held
    live.sync(NOW.replace(hour=12, minute=56), e)
    assert not [s for s in e.s["steps"] if "SELL BY HAND NOW" in s]
    live.sync(NOW.replace(hour=12, minute=57), e)
    live.sync(NOW.replace(hour=12, minute=58), e)
    shout = [s for s in e.s["steps"] if "SELL BY HAND NOW" in s]
    assert len(shout) == 1 and "13:00 ET" in shout[0] and "still holding 2" in shout[0]


def test_last_call_also_when_halted():
    live, b, e, *_ = _bought(1)
    b.mode = "reject"
    e.exit()
    for _ in range(L.MAX_SELL_TRIES + 1):
        live.sync(NOW, e)
    assert live.st["halted"]
    live.sync(NOW.replace(hour=15, minute=58), e)          # normal day, 4 PM close
    assert [s for s in e.s["steps"] if "SELL BY HAND NOW" in s]


# ── THIRDS (2026-12-28): 3 contracts, 1 at 50%, 1 at 61.8%, 1 runner ───
def _sell(e, lvl):
    t = e.s["trades"][e.s["open"]]
    t.setdefault("plan", [["half", 1], ["mid", 1]])
    t.setdefault("sales", []).append({"lvl": lvl, "n": 1})
    t["trimmed"] = True


def test_real_size_is_three_and_it_sells_one_at_each_level():
    assert "\nCONTRACTS = 3 " in open(L.__file__).read()   # the real default
    live, b, e, px, *_ = setup(contracts=3)
    e.enter("CALL")
    e.s["trades"][0].update(plan=[["half", 1], ["mid", 1]], sales=[])
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert b.legs() == [("BUY_TO_OPEN", 3, "1.02")]
    px["bid"] = 1.40
    _sell(e, "half")
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert b.legs()[-1] == ("SELL_TO_CLOSE", 1, "1.40")
    live.sync(NOW, e)
    assert len(b.placed) == 2                     # nothing more until 61.8%
    px["bid"] = 1.80
    _sell(e, "mid")
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert b.legs()[-1] == ("SELL_TO_CLOSE", 1, "1.80")
    assert live.st["trades"][0]["held"] == 1
    live.sync(NOW, e)
    assert len(b.placed) == 3                     # the runner rides
    px["bid"] = 2.50
    e.exit("RUNNER EXIT: +1 ATR")
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert b.legs()[-1] == ("SELL_TO_CLOSE", 1, "2.50")
    t = live.st["trades"][0]
    assert t["held"] == 0 and t["pnl"] == round((1.40 + 1.80 + 2.50 - 3 * 1.02) * 100, 2)


def test_three_half_size_is_two_and_the_last_rides_to_the_exit():
    live, b, e, px, *_ = setup(contracts=3)
    e.s["half_size"] = True
    e.enter("PUT")
    e.s["trades"][0].update(plan=[["half", 1], ["mid", 1]], sales=[])
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert b.legs() == [("BUY_TO_OPEN", 2, "1.02")]
    _sell(e, "half")
    live.sync(NOW, e)
    live.sync(NOW, e)
    _sell(e, "mid")                                # paper sold its last one: exit
    e.exit("ALL SOLD at 61.8%.")
    live.sync(NOW, e)
    live.sync(NOW, e)
    assert [x[1] for x in b.legs()] == [2, 1, 1] and live.st["open"] is None
