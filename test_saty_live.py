#!/usr/bin/env python3
"""
test_saty_live.py
=================
Live SPY share mirroring of the 3-min SATY bot. A fake engine and a fake
broker: nothing here reaches Schwab.
"""
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, "/home/chakravarti/github/myTrading")
import saty_live as L           # noqa: E402

NOW = datetime(2026, 12, 22, 10, 0)
LEVELS = {"gg": (6038.2, 5961.8), "mid": (6061.8, 5938.2),
          "full": (6100.0, 5900.0), "trigger": (6023.6, 5976.4)}


class Eng:
    def __init__(self):
        self.s = {"open": None, "trades": [], "levels": LEVELS, "steps": []}

    def lv(self, name, side):
        up, down = self.s["levels"][name]
        return up if side == "CALL" else down

    def step(self, n, now, text, title=None):
        self.s["steps"].append(text)

    def enter(self, side="CALL", spx=6030.0, manual=False):
        self.s["trades"].append({"side": side, "spx_entry": spx, "trimmed": False,
                                 "exit": None, "manual": manual, "why": None})
        self.s["open"] = len(self.s["trades"]) - 1

    def exit(self, why="STOPPED"):
        self.s["trades"][self.s["open"]].update(exit=1.0, why=why)
        self.s["open"] = None


class Broker:
    def __init__(self, status="OK"):
        self.orders, self.status = [], status

    def place(self, side, qty):
        self.orders.append((side, qty))
        return self.status, "fake"


def setup(armed=True, status="OK"):
    d = Path(tempfile.mkdtemp())
    if armed:
        L.arm_path(d).write_text(json.dumps({"on": True}))
    spy = {"px": 600.0}
    b = Broker(status)
    live = L.Live(d, b, price=lambda: spy["px"], log=lambda m: None)
    return live, b, Eng(), spy, d


def test_unarmed_places_nothing():
    live, b, e, _, _ = setup(armed=False)
    e.enter()
    live.sync(NOW, e, 6030.0)
    assert b.orders == []


def test_gg_then_618_two_sells():
    live, b, e, spy, _ = setup()
    e.enter(spx=6030.0)
    live.sync(NOW, e, 6030.0)
    assert b.orders == [("BUY", 2)]
    spy["px"] = 601.0
    live.sync(NOW, e, 6039.0)                     # past GG, in profit
    assert b.orders[-1] == ("SELL", 1)
    live.sync(NOW, e, 6045.0)                     # no second GG sale
    assert len(b.orders) == 2
    spy["px"] = 603.0
    live.sync(NOW, e, 6062.0)                     # 61.8%
    assert b.orders[-1] == ("SELL", 1) and len(b.orders) == 3
    assert live.st["open"] is None
    assert live.st["trades"][0]["pnl"] == 4.0     # +1 and +3


def test_entry_past_gg_holds_both_for_618():
    live, b, e, spy, _ = setup()
    e.enter(spx=6040.0)
    live.sync(NOW, e, 6040.0)
    spy["px"] = 601.0
    live.sync(NOW, e, 6045.0)
    assert b.orders == [("BUY", 2)]
    live.sync(NOW, e, 6062.0)
    assert b.orders[-1] == ("SELL", 2)


def test_gg_not_in_profit_waits():
    live, b, e, spy, _ = setup()
    e.enter()
    live.sync(NOW, e, 6030.0)
    spy["px"] = 599.5
    live.sync(NOW, e, 6039.0)
    assert b.orders == [("BUY", 2)]


def test_bot_exit_sells_everything():
    live, b, e, _, _ = setup()
    e.enter()
    live.sync(NOW, e, 6030.0)
    e.exit("TIME STOP")
    live.sync(NOW, e, 6025.0)
    assert b.orders[-1] == ("SELL", 2)
    assert live.st["open"] is None


def test_put_and_manual_place_nothing():
    live, b, e, _, _ = setup()
    e.enter(side="PUT", spx=5970.0)
    live.sync(NOW, e, 5970.0)
    e.exit()
    e.enter(manual=True)
    live.sync(NOW, e, 6030.0)
    assert b.orders == []


def test_unknown_outcome_halts_and_never_retries():
    live, b, e, _, _ = setup(status="UNKNOWN")
    e.enter()
    live.sync(NOW, e, 6030.0)
    e.exit()
    e.enter()
    live.sync(NOW, e, 6030.0)
    assert b.orders == [("BUY", 2)]
    assert live.st["halted"]


def test_daily_limit_two_trades():
    live, b, e, _, _ = setup()
    for _ in range(3):
        e.enter()
        live.sync(NOW, e, 6030.0)
        e.exit()
        live.sync(NOW, e, 6025.0)
    assert b.orders.count(("BUY", 2)) == 2


def test_state_survives_a_restart():
    live, b, e, _, d = setup()
    e.enter()
    live.sync(NOW, e, 6030.0)
    live2 = L.Live(d, b, price=lambda: 600.0, log=lambda m: None)
    live2.sync(NOW, e, 6030.0)                    # must not buy again
    assert b.orders == [("BUY", 2)]
    e.exit()
    live2.sync(NOW, e, 6025.0)
    assert b.orders[-1] == ("SELL", 2)


def test_rejected_sells_halt_after_three():
    live, b, e, _, _ = setup()
    e.enter()
    live.sync(NOW, e, 6030.0)
    b.status = "NOT_PLACED"
    e.exit()
    for _ in range(5):
        live.sync(NOW, e, 6025.0)
    assert b.orders.count(("SELL", 2)) == 3
    assert "sell by hand" in live.st["halted"]


def test_market_order_payload():
    o = L.market_order("BUY", 2)
    assert o["orderType"] == "MARKET" and o["duration"] == "DAY"
    leg = o["orderLegCollection"][0]
    assert leg == {"instruction": "BUY", "quantity": 2,
                   "instrument": {"symbol": "SPY", "assetType": "EQUITY"}}


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"  ok  {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL  {name}: {e!r}")
    print(f"\n{fails} failure(s)")
    sys.exit(1 if fails else 0)
