#!/usr/bin/env python3
"""
test_wave_rider.py
==================
The Wave Rider port (wave_rider.Series) against the Pine rules, on made-up
3-min option closes. No network.
"""
import sys
from dataclasses import asdict

sys.path.insert(0, "/home/chakravarti/github/myTrading")
import wave_rider as W          # noqa: E402


def hhmm(i, start=930):
    m = (start // 100) * 60 + start % 100 + 3 * i
    return (m // 60) * 100 + m % 60


def feed(s, closes, po=10.0, start=930):
    ev = []
    for i, c in enumerate(closes):
        ev += s.on_bar(hhmm(i, start), c, po, at=f"bar{i}")
    return ev


# 5 flat bars (15 min of look-back), then a steady climb: breakout + stack.
FLAT = [2.0, 2.0, 2.0, 2.0, 2.0]
CLIMB = [2.1, 2.2, 2.3, 2.4]


def buys(ev):
    return [e for e in ev if e["type"] == "BUY"]


def sells(ev):
    return [e for e in ev if e["type"] == "SELL"]


def test_breakout_with_stack_and_po_buys():
    s = W.Series("CALL", "C")
    ev = feed(s, FLAT + CLIMB)
    b = buys(ev)
    assert len(b) == 1 and s.in_pos, ev
    assert b[0]["price"] > b[0]["breakout"]


def test_no_buy_before_15_minutes_of_bars():
    s = W.Series("CALL", "C")
    ev = feed(s, [2.0, 2.2, 2.4, 2.6])         # 4 bars: look-back not ready
    assert buys(ev) == []


def test_po_against_the_side_blocks():
    s = W.Series("CALL", "C")
    assert buys(feed(s, FLAT + CLIMB, po=-5.0)) == []
    p = W.Series("PUT", "P")
    assert len(buys(feed(p, FLAT + CLIMB, po=-5.0))) == 1   # puts want PO < 0


def test_below_todays_open_blocks():
    s = W.Series("CALL", "C")
    ev = feed(s, [3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.4, 1.6])
    assert buys(ev) == []


def test_ema_exit_after_10_minutes_below_34():
    s = W.Series("CALL", "C")
    feed(s, FLAT + CLIMB)
    ev = feed(s, [2.0, 2.0, 2.0, 2.0], start=hhmm(9))
    sl = sells(ev)
    assert len(sl) == 1 and sl[0]["why"] == "EMA", ev


def test_hard_stop_at_minus_50():
    s = W.Series("CALL", "C")
    feed(s, FLAT + CLIMB)
    entry = s.entry
    ev = feed(s, [entry * 0.5], start=hhmm(9))
    assert sells(ev)[0]["why"] == "STOP"
    assert s.losses == 1


def test_profit_lock_after_doubling():
    s = W.Series("CALL", "C")
    feed(s, FLAT + CLIMB)
    e = s.entry
    ev = feed(s, [e * 1.5, e * 2.2, e * 3.0], start=hhmm(9))
    assert sells(ev) == [], ev                 # still climbing
    ev = feed(s, [e * 1.7], start=hhmm(12))    # 3.0 -> 1.7 is > 40% off the best
    out = sells(ev)
    assert out and out[0]["why"] == "LOCK" and out[0]["ret"] > 0


def test_flat_at_1555():
    s = W.Series("CALL", "C")
    feed(s, FLAT + CLIMB, start=1300)
    assert s.in_pos
    ev = s.on_bar(1555, s.entry * 1.1, 10.0, at="x")
    assert sells(ev)[0]["why"] == "TIME"


def test_no_entries_after_1355():
    s = W.Series("CALL", "C")
    ev = feed(s, FLAT + CLIMB, start=1345)     # climb bars start 14:00+
    assert hhmm(5, 1345) == 1400
    assert buys(ev) == []


def test_two_losses_stop_the_day():
    s = W.Series("CALL", "C")
    feed(s, FLAT + CLIMB)
    feed(s, [s.entry * 0.4], start=hhmm(9))     # loss 1
    feed(s, [2.6, 2.8, 3.0, 3.2], start=hhmm(10))
    assert s.in_pos
    feed(s, [s.entry * 0.4], start=hhmm(14))    # loss 2
    ev = feed(s, [3.4, 3.6, 3.8, 4.0, 4.2], start=hhmm(15))
    assert s.losses == 2 and buys(ev) == []


def test_reenters_on_the_next_wave():
    s = W.Series("CALL", "C")
    feed(s, FLAT + CLIMB)
    feed(s, [s.entry * 0.45], start=hhmm(9))    # stopped
    ev = feed(s, [2.5, 2.7, 2.9, 3.1, 3.3], start=hhmm(10))
    assert len(buys(ev)) == 1


def test_state_round_trips_through_json():
    s = W.Series("CALL", "C")
    feed(s, FLAT + CLIMB)
    t = W.Series(**asdict(s))
    a = s.on_bar(hhmm(9), 2.0, 10.0)
    b = t.on_bar(hhmm(9), 2.0, 10.0)
    assert a == b and asdict(s) == asdict(t)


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
