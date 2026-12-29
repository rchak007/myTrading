#!/usr/bin/env python3
"""
test_saty.py
============
The SPX 0DTE paper bot, end to end with no broker: levels math, the step
machine on scripted days, the email body, and a JSON restart.

    .venv/bin/python test_saty.py
"""
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import saty_levels as sl
import saty_engine as se
from saty_engine import Engine

ET = ZoneInfo("America/New_York")
DAY = datetime(2026, 12, 7, tzinfo=ET)


def at(h, m, s=0):
    return DAY.replace(hour=0, minute=0, second=0) + timedelta(hours=h, minutes=m, seconds=s)


# Monday's real map: Fri close 7,297.07, ATR 130.61 (computed 2026-12-06).
LV = {"prev_close": 7297.07, "atr": 130.61,
      "levels": {k: (7297.07 + f * 130.61, 7297.07 - f * 130.61)
                 for k, f in sl.FIBS.items()}}
CT = LV["levels"]["trigger"][0]      # 7327.89
MID = LV["levels"]["mid"][0]         # 7377.79
FULL = LV["levels"]["full"][0]       # 7427.68


def rib(close, bull=True, spread=12.0, ema8=None):
    e8 = ema8 if ema8 is not None else close - 4
    sign = 1 if bull else -1
    return {"close": close, "ema8": e8, "ema13": e8 - sign, "ema21": e8 - 3 * sign,
            "ema48": e8 - spread * sign,
            "bull": bull, "bear": not bull, "fast_bull": bull, "slow_bull": bull,
            "conviction": "bull" if bull else "bear",
            "stable_bull": bull, "stable_bear": not bull,
            "spread": spread * sign}


def bar(h, m, o, hi, lo, c):
    return {"t_close": at(h, m), "open": o, "high": hi, "low": lo, "close": c}


class FakeOption:
    """Option mid moves 0.5 per SPX point from wherever we set it."""
    def __init__(self, mid):
        self.mid = mid

    def __call__(self, side, strike):
        return {"symbol": f"SPXW  261207{side[0]}0{strike}000", "bid": self.mid - .1,
                "ask": self.mid + .1, "mid": self.mid}


def fresh(vix=21.67, half_prev=False, news=()):
    e = Engine()
    e.premarket(at(9, 0), LV, vix, sl.expected_move(LV["prev_close"], vix),
                half_prev, list(news))
    return e


def nums(e):
    return [s["n"] for s in e.s["steps"]]


# ── levels ──────────────────────────────────────────────────────────────
def test_atr_constant_range():
    daily = [{"high": 110, "low": 100, "close": 105} for _ in range(30)]
    lv = sl.atr_levels(daily)
    assert abs(lv["atr"] - 10) < 1e-9
    assert abs(lv["levels"]["trigger"][0] - (105 + 2.36)) < 1e-9
    assert abs(lv["levels"]["full"][1] - 95) < 1e-9


def test_atr_uses_gaps_true_range():
    daily = [{"high": 101, "low": 99, "close": 100}] * 15 + \
            [{"high": 121, "low": 119, "close": 120}]   # 20-pt gap up
    tr = sl.true_ranges(daily)
    assert tr[-1] == 21, "true range must include the gap from the prior close"


def test_ema_is_sma_seeded():
    v = sl.ema_series([1, 2, 3, 4, 5], 3)
    assert v[:2] == [None, None] and v[2] == 2
    assert abs(v[3] - (0.5 * 4 + 0.5 * 2)) < 1e-12


def test_ribbon_stacks_on_a_steady_rise():
    r = sl.ribbon([100 + i * 0.5 for i in range(120)])
    assert r["bull"] and r["stable_bull"] and r["conviction"] == "bull"
    assert r["spread"] > 0


def test_ribbon_is_the_pro_version_slow_line_is_48():
    # Rise, then a dip: the 34 would still sit under the 21, the 48 is the line used.
    closes = [100 + i * 0.5 for i in range(120)]
    r = sl.ribbon(closes)
    e48 = sl.ema_series(closes, 48)[-1]
    e8 = sl.ema_series(closes, 8)[-1]
    e13 = sl.ema_series(closes, 13)[-1]
    assert "ema34" not in r and abs(r["ema48"] - e48) < 1e-9
    assert abs(r["spread"] - (e8 - e48)) < 1e-9
    assert r["slow_bull"] == (e13 >= e48)


def test_volume_flat_bar_is_even():
    v = sl.volume_split({"high": 5, "low": 5, "close": 5, "volume": 100})
    assert v["buy_pct"] == 50
    v = sl.volume_split({"high": 10, "low": 0, "close": 8, "volume": 100})
    assert abs(v["buy_pct"] - 80) < 1e-9 and v["buyers_win"]


# ── premarket ───────────────────────────────────────────────────────────
def test_premarket_writes_steps_1_to_3():
    e = fresh()
    assert nums(e) == [1, 2, 3]
    assert "7,327.89" in e.s["steps"][0]["text"]
    assert not e.s["half_size"]


def test_half_size_hysteresis():
    assert fresh(vix=29).s["half_size"]
    assert fresh(vix=26, half_prev=True).s["half_size"], "24-28 keeps yesterday's"
    assert not fresh(vix=26, half_prev=False).s["half_size"]
    assert not fresh(vix=23.9, half_prev=True).s["half_size"]
    assert fresh(vix=20, news=["08:30 ET CPI"]).s["half_size"], "news day = half"


# ── a full winning CALL day ─────────────────────────────────────────────
def test_call_day_runs_every_step_in_order():
    e = fresh()
    opt = FakeOption(15.0)
    e.on_tick(at(9, 45, 5), 7310.0)                       # step 4
    assert nums(e)[-1] == 4
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7335, 7312, 7333), rib(7333), None, opt)
    assert [5, 6, 7, 8, 9, 10, 11] == nums(e)[4:]
    assert e.s["phase"] == "ARMED"
    # Pullback: low tags the 8 EMA, close still above the trigger.
    e.on_bar(at(10, 0, 20), bar(10, 0, 7334, 7336, 7329, 7332),
             rib(7332, ema8=7330), None, opt)
    assert e.s["phase"] == "IN_TRADE"
    t = e.s["trades"][0]
    assert t["strike"] == 7330 and t["entry"] == 15.0
    assert {13, 14, 15, 16} <= set(nums(e))
    # 61.8% touched: 2 contracts -> sell 1, runner stop locks half the gain.
    assert t["contracts"] == 2
    opt.mid = 37.0
    e.on_tick(at(11, 0), MID + 0.5, opt)
    assert t["trimmed"] and t["trim_n"] == 1 and t["trim_px"] == 37.0
    assert t["stop_opt"] == 26.0                      # 15 + 50% of (37 - 15)
    # +1 ATR -> runner exit.
    opt.mid = 62.0
    e.on_tick(at(12, 0), FULL + 1, opt)
    assert t["exit"] == 62.0 and t["pnl"] == (37 - 15) * 100 + (62 - 15) * 100
    assert e.s["phase"] == "WAIT"
    e.on_tick(at(15, 55, 5), 7420.0)
    e.on_tick(at(16, 0, 5), 7420.0)
    assert nums(e)[-3:] == [20, 21, 22] and e.s["closed"]


def _in_call_trade(entry=15.0):
    e = fresh()
    opt = FakeOption(entry)
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7335, 7312, 7333), rib(7333), None, opt)
    e.on_bar(at(10, 0, 20), bar(10, 0, 7334, 7336, 7329, 7332),
             rib(7332, ema8=7330), None, opt)
    assert e.s["phase"] == "IN_TRADE"
    return e, opt


def test_holding_line_only_when_lean_flips():
    e, opt = _in_call_trade()
    holds = lambda: [x for x in e.s["steps"] if x.get("title") == "Holding"]
    opt.mid = 18.0
    e.on_tick(at(10, 5), 7340.0, opt)
    e.on_bar(at(10, 10, 20), bar(10, 10, 7332, 7345, 7331, 7342), rib(7342), None, opt)
    assert len(holds()) == 1
    h = holds()[0]["text"]
    assert "Leaning PROFIT" in h and "+$600" in h and "61.8%" in h
    assert "Golden Gate" not in h          # 7342 hasn't crossed GG 7346.96 yet
    # Still profit 10 minutes later: no new line, so no extra email.
    e.on_bar(at(10, 20, 20), bar(10, 20, 7342, 7350, 7338, 7348), rib(7348), None, opt)
    assert len(holds()) == 1
    # Lean flips to LOSS -> immediate update.
    opt.mid = 13.0
    e.on_tick(at(10, 25), 7333.0, opt)
    e.on_bar(at(10, 30, 20), bar(10, 30, 7348, 7349, 7330, 7334), rib(7334), None, opt)
    assert len(holds()) == 2 and "Leaning LOSS" in holds()[-1]["text"]


def test_holding_quotes_golden_gate_odds():
    e, opt = _in_call_trade()
    opt.mid = 24.0
    e.on_tick(at(10, 5), 7352.0, opt)
    e.on_bar(at(10, 10, 20), bar(10, 10, 7340, 7355, 7338, 7352), rib(7352), None, opt)
    h = [x for x in e.s["steps"] if x.get("title") == "Holding"][-1]["text"]
    assert "62%" in h, h


def test_day_log_carries_running_total():
    e, opt = _in_call_trade()
    e.s["history"] = {"trades": 4, "wins": 3, "pnl": 1200.0}
    opt.mid = 40.0
    e.on_tick(at(15, 55, 5), 7380.0, opt)
    e.on_tick(at(16, 0, 5), 7380.0, opt)
    log = [x for x in e.s["steps"] if x["n"] == 21][-1]["text"]
    assert "RUNNING PAPER TOTAL: 5 trade(s), 4 win(s), P&L +$6,200" in log, log


def test_failed_confirmation_is_logged_once_not_every_bar():
    e = fresh()
    e.on_tick(at(9, 45, 5), 7310.0)
    for m in (50,):
        e.on_bar(at(9, m, 20), bar(9, m, 7320, 7335, 7318, 7333),
                 rib(7333, bull=False), None)
    first = len(e.s["steps"])
    assert e.s["steps"][-1]["n"] == 12 and "step 6" in e.s["steps"][-1]["text"]
    e.on_bar(at(10, 0, 20), bar(10, 0, 7333, 7338, 7330, 7335),
             rib(7335, bull=False), None)
    assert len(e.s["steps"]) == first, "same failure must not re-email"


def test_quiet_bars_send_nothing():
    """Emails go out only when a step happens - no timed status lines."""
    e = fresh()
    e.on_tick(at(9, 45, 5), 7310.0)
    n = len(e.s["steps"])
    for m in (50, 60, 70, 80):
        e.on_bar(at(9, m, 20), bar(9, m, 7305, 7312, 7300, 7308), rib(7308), None)
    assert len(e.s["steps"]) == n


def test_option_down_50_is_no_longer_a_stop():
    """2026-12-15: technical stop replaced the -50% option stop."""
    e, opt = _in_call_trade(14.0)
    opt.mid = 6.9
    e.on_tick(at(10, 20), 7315.0, opt)
    assert e.s["phase"] == "IN_TRADE" and e.s["trades"][0]["exit"] is None


def test_close_through_the_48_ema_is_the_technical_stop():
    e, opt = _in_call_trade(14.0)
    stop_line = next(x["text"] for x in e.s["steps"] if x["n"] == 16)
    assert "48 EMA" in stop_line and "-50%" not in stop_line
    # close above the 48 (still above prev close): stays in
    e.on_bar(at(10, 10, 20), bar(10, 10, 7332, 7333, 7318, 7320),
             {**rib(7320), "ema48": 7316.0}, None, opt)
    assert e.s["phase"] == "IN_TRADE"
    opt.mid = 8.0
    e.on_bar(at(10, 20, 20), bar(10, 20, 7320, 7321, 7310, 7312),
             {**rib(7312), "ema48": 7316.0}, None, opt)
    t = e.s["trades"][0]
    assert t["exit"] == 8.0 and "technical" in t["why"] and "48 EMA" in t["why"]
    assert e.s["steps"][-1]["n"] == 16


def test_put_technical_stop_is_a_close_above_the_48():
    import saty_engine as se
    e = fresh()
    e.on_tick(at(9, 45, 5), 7280.0)
    opt = FakeOption(15.0)
    assert e.manual_entry(at(10, 0), "PUT", 7260.0, opt)
    tr = e.s["trades"][0]
    e.on_bar(at(10, 10, 20), bar(10, 10, 7260, 7270, 7255, 7262),
             {**rib(7262, bull=False), "ema48": 7268.0}, None, opt)
    assert e.s["phase"] == "IN_TRADE"
    e.on_bar(at(10, 20, 20), bar(10, 20, 7262, 7275, 7260, 7271),
             {**rib(7271, bull=False), "ema48": 7268.0}, None, opt)
    assert tr["exit"] is not None and "48 EMA" in tr["why"]


def _feed(e, opt, h, m, hi, lo, c, e48=7300.0):
    e.on_bar(at(h, m, 20), bar(h, m, c, hi, lo, c), {**rib(c), "ema48": e48}, None, opt)


def _lower_high_on(fn):
    """The lower-high exit is OFF since 2026-12-16; its tests switch it on so
    the code stays correct for when Saty's lessons say to bring it back."""
    def run():
        import saty_engine as se
        old, se.LOWER_HIGH_EXIT = se.LOWER_HIGH_EXIT, True
        try:
            fn()
        finally:
            se.LOWER_HIGH_EXIT = old
    run.__name__ = fn.__name__
    return run


def test_lower_high_exit_is_off_so_a_small_wiggle_does_not_stop_us():
    """12/16 shape: a 1-2 pt lower high must not close the trade any more."""
    import saty_engine as se
    assert se.LOWER_HIGH_EXIT is False
    e, opt = _in_call_trade(15.0)
    t = e.s["trades"][0]
    assert not any(x.get("title") == "Short leash" for x in e.s["steps"])
    _feed(e, opt, 10, 10, 7334, 7326, 7330)
    _feed(e, opt, 10, 20, 7335, 7327, 7331)
    _feed(e, opt, 10, 30, 7332, 7324, 7328)
    e.on_tick(at(10, 31), t["spx_entry"] - 0.5, opt)
    assert t["exit"] is None and t["be_spx"] is None and e.s["phase"] == "IN_TRADE"


@_lower_high_on
def test_first_lower_high_sells_half_and_moves_stop_to_breakeven():
    """12/14 shape: drive high, entry on the pullback, bounces fail lower."""
    e, opt = _in_call_trade(15.0)          # entry ~10:00 at SPX 7332, 2 contracts
    t = e.s["trades"][0]
    assert t["contracts"] == 2 and t["ref_ext"] >= 7336     # day high before entry
    assert any(x.get("title") == "Short leash" for x in e.s["steps"])
    _feed(e, opt, 10, 10, 7334, 7326, 7330)
    _feed(e, opt, 10, 20, 7335, 7327, 7331)                 # swing high 7335 < 7336
    _feed(e, opt, 10, 30, 7332, 7324, 7328)                 # confirms it
    assert t["lower_highs"] == 1 and t["trim_n"] == 1 and t["be_spx"] == t["spx_entry"]
    assert e.s["phase"] == "IN_TRADE"
    opt.mid = 13.0
    e.on_tick(at(10, 31), t["spx_entry"] - 0.5, opt)       # back to entry -> out
    assert t["exit"] == 13.0 and "BREAKEVEN" in t["why"]


@_lower_high_on
def test_second_lower_high_exits():
    e, opt = _in_call_trade(15.0)
    t = e.s["trades"][0]
    t["be_spx"] = None
    _feed(e, opt, 10, 10, 7334, 7326, 7333)
    _feed(e, opt, 10, 20, 7335, 7327, 7333)
    _feed(e, opt, 10, 30, 7332, 7324, 7333)                 # 1st lower high
    t["be_spx"] = 7300.0                                    # keep it open for the test
    _feed(e, opt, 10, 40, 7334, 7326, 7333)
    _feed(e, opt, 10, 50, 7333, 7325, 7333)                 # 2nd lower high (7334)
    assert t["exit"] is not None and "2nd LOWER HIGH" in t["why"]


@_lower_high_on
def test_higher_high_resets_the_leash():
    e, opt = _in_call_trade(15.0)
    t = e.s["trades"][0]
    _feed(e, opt, 10, 10, 7338, 7330, 7336)
    _feed(e, opt, 10, 20, 7345, 7334, 7342)                 # swing high 7345 > ref
    _feed(e, opt, 10, 30, 7343, 7335, 7340)
    assert t["lower_highs"] == 0 and t["ref_ext"] == 7345 and t["be_spx"] is None
    assert any(x.get("title") == "Swing" for x in e.s["steps"])


@_lower_high_on
def test_put_mirror_uses_higher_lows():
    e = fresh()
    e.on_tick(at(9, 45, 5), 7280.0)
    opt = FakeOption(15.0)
    assert e.manual_entry(at(10, 0), "PUT", 7260.0, opt)
    t = e.s["trades"][0]
    t["ref_ext"] = 7255.0
    b = lambda h, m, hi, lo, c: e.on_bar(at(h, m, 20), bar(h, m, c, hi, lo, c),
                                         {**rib(c, bull=False), "ema48": 7290.0}, None, opt)
    b(10, 10, 7266, 7258, 7262)
    b(10, 20, 7265, 7257, 7261)                             # swing low 7257 > 7255
    b(10, 30, 7268, 7259, 7263)
    assert t["lower_highs"] == 1 and t["be_spx"] == t["spx_entry"]


def test_context_is_logged_once_and_never_blocks():
    e = fresh()
    e.set_context(at(9, 31), {"on_high": 7330.5, "on_low": 7290.0, "pd_high": 7340.0,
                              "pd_low": 7280.0, "vix_now": 21.0, "vix_open": 21.5})
    e.set_context(at(9, 40), {"vwap": 7312.0})
    assert sum(1 for x in e.s["steps"] if x.get("title") == "Context") == 1
    line = e.context_line(7320.0, "CALL")
    assert "VWAP 7,312.00" in line and "overnight high 7,330.50" in line and "fading" in line
    e2, _ = _in_call_trade(15.0)                            # trades exactly as before


def test_vwap_and_overnight_context_from_spy():
    import saty_bot as sb
    d = DAY.date()
    T = lambda dd, h, m: datetime.combine(dd, datetime.min.time(), ET).replace(hour=h, minute=m)
    prev = d - timedelta(days=3)                       # Friday before a Monday

    class FakeMkt:
        def candles(self, symbol, minutes, days, ext=False):
            if minutes is None:
                c = 7000.0 if symbol == "$SPX" else 700.0
                return [{"t": T(prev, 0, 0), "high": c + 20, "low": c - 30, "close": c}]
            return [{"t": T(prev, 15, 0), "high": 710, "low": 690, "close": 700},   # day session
                    {"t": T(prev, 17, 0), "high": 705, "low": 699, "close": 703},   # after hours
                    {"t": T(d, 8, 0), "high": 711.8, "low": 702, "close": 706}]     # pre-market

        def last(self, symbol):
            return 22.5

    ctx = sb.context_at_open(FakeMkt(), d)
    assert ctx["pd_high"] == 7020 and ctx["pd_low"] == 6970
    assert ctx["on_high"] == 7118.0 and ctx["on_low"] == 6990.0    # x10 ratio
    assert ctx["vix_open"] == 22.5
    bars = {T(d, 9, 30): {"high": 101, "low": 99, "close": 100, "volume": 100},
            T(d, 9, 33): {"high": 103, "low": 101, "close": 102, "volume": 300},
            T(d, 8, 0): {"high": 90, "low": 90, "close": 90, "volume": 9999}}   # pre-market ignored
    assert sb.vwap_spx(bars, T(d, 9, 33), d, 10.0) == 1015.0


def _two_losing_trades(e):
    opt = FakeOption(14.0)
    e.on_tick(at(9, 45, 5), 7310.0)
    for h, m in ((9, 50), (10, 50)):
        opt.mid = 14.0
        e.on_bar(at(h, m, 20), bar(h, m, 7315, 7335, 7312, 7333), rib(7333), None, opt)
        m2 = m + 10
        e.on_bar(at(h, m2, 20), bar(h, m2, 7334, 7336, 7329, 7332),
                 rib(7332, ema8=7330), None, opt)
        assert e.s["phase"] == "IN_TRADE"
        opt.mid = 6.0
        # back inside the box AND through the 48 EMA: technical stop, a loss
        e.on_bar(at(h, m2 + 10, 20), bar(h, m2 + 10, 7320, 7322, 7300, 7310),
                 {**rib(7310), "ema48": 7318.0}, None, opt)
        assert e.s["phase"] != "IN_TRADE"


def test_two_losses_end_the_day_when_the_live_limit_is_on():
    import saty_engine as se
    saved = se.MAX_TRADES, se.MAX_LOSSES
    se.MAX_TRADES, se.MAX_LOSSES = 2, 2
    try:
        e = fresh()
        _two_losing_trades(e)
        assert e.s["phase"] == "NO_MORE"
        assert any(s["n"] == 22 and "NO MORE" in s["text"] for s in e.s["steps"])
    finally:
        se.MAX_TRADES, se.MAX_LOSSES = saved


def test_paper_bot_keeps_trading_after_two_losses():
    e = fresh()
    _two_losing_trades(e)
    assert len(e.s["trades"]) == 2
    assert e.s["phase"] != "NO_MORE"


def test_runaway_without_pullback_is_cancelled_not_chased():
    e = fresh()
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7335, 7312, 7333), rib(7333), None)
    e.on_bar(at(10, 0, 20), bar(10, 0, 7340, 7385, 7370, 7380),
             rib(7380, ema8=7340), None)
    assert e.s["phase"] == "WAIT" and e.s["missed"] == "CALL"
    assert "Missed" in e.s["steps"][-1]["text"]


def test_no_entries_after_3pm():
    e = fresh()
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(15, 0, 20), bar(15, 0, 7315, 7335, 7312, 7333), rib(7333), None)
    assert e.s["phase"] == "NO_MORE"


def test_state_survives_json_restart():
    e = fresh()
    opt = FakeOption(15.0)
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7335, 7312, 7333), rib(7333), None, opt)
    e.on_bar(at(10, 0, 20), bar(10, 0, 7334, 7336, 7329, 7332),
             rib(7332, ema8=7330), None, opt)
    e2 = Engine(json.loads(json.dumps(e.s)))
    opt.mid = 7.0
    e2.on_bar(at(10, 30, 20), bar(10, 30, 7320, 7321, 7312, 7314),
              {**rib(7314), "ema48": 7318.0}, None, opt)
    assert e2.s["trades"][0]["exit"] == 7.0, "restart must keep managing the trade"


def test_email_body_carries_every_step():
    import saty_bot
    e = fresh()
    e.on_tick(at(9, 45, 5), 7310.0)
    subj, body = saty_bot.render(e.s)
    assert subj == "[from SATY TRADING - 10 MIN] - Mon Dec 07"
    assert body.startswith("LATEST: Step 4")
    for n in (1, 2, 3, 4):
        assert f"Step  {n}" in body
    assert "06:45 PT" in body and "PAPER TRADING ONLY" in body


def test_recipients_parse_and_never_in_code():
    import saty_mail
    got = saty_mail.parse_recipients("a@x.com, b@y.org\nbad-entry  A@x.com")
    assert got == ["a@x.com", "b@y.org"]
    src = open(saty_mail.__file__).read() + open("saty_bot.py").read()
    assert "@gmail.com" not in src, "addresses belong on Pi 1, not in a public repo"


def test_false_holiday_is_undone_and_emailed():
    """2026-12-07: Schwab returned bars only to Friday, the bot wrote the
    'no session' Done at 9:55. The fix must undo it and email a restart note."""
    import tempfile
    from pathlib import Path
    import saty_bot
    old = saty_bot.STATE_DIR
    saty_bot.STATE_DIR = Path(tempfile.mkdtemp())
    try:
        day = at(9, 45).date()
        e = fresh()
        e.on_tick(at(9, 45, 5), 7249.3)
        e.step(22, at(9, 55), saty_bot.HOLIDAY_TEXT)
        e.s["closed"] = True
        meta = {"emailed": len(e.s["steps"]), "thread": "<x@y>", "last_bar": None}
        saty_bot.save(day, e, meta)
        (saty_bot.STATE_DIR / f"done-{day.isoformat()}").write_text("x")

        assert saty_bot.undo_false_holiday(day)
        e2, meta2 = saty_bot.load(day)
        assert not e2.s["closed"]
        assert [s["n"] for s in e2.s["steps"]] == [1, 2, 3, 4, 4]
        assert "RESTARTED" in e2.s["steps"][-1]["text"]
        assert len(e2.s["steps"]) > meta2["emailed"], "the restart must be emailed"
        assert not (saty_bot.STATE_DIR / f"done-{day.isoformat()}").exists()
        assert not saty_bot.undo_false_holiday(day), "only once"
    finally:
        saty_bot.STATE_DIR = old


def test_bar_note_explains_quiet_bars_and_steps():
    e = fresh()
    e.on_tick(at(9, 45, 5), 7300.0)
    b = {**bar(10, 0, 7300, 7305, 7295, 7302), "t": at(9, 50)}
    ph = e.s["phase"]
    e.on_bar(at(10, 0, 20), b, rib(7302), None)
    assert "inside the box" in e.bar_note(b, rib(7302), ph, [])
    # a trigger bar: the note is the steps it fired
    b2 = {**bar(10, 10, 7302, 7336, 7300, 7332), "t": at(10, 0)}
    n = len(e.s["steps"])
    e.on_bar(at(10, 10, 20), b2, rib(7332, ema8=7300), None)
    note = e.bar_note(b2, rib(7332, ema8=7300), "WAIT", e.s["steps"][n:])
    assert note.startswith("#5 CALL TRIGGER") and "#11 SETUP OK" in note
    assert e.s["phase"] == "ARMED"
    # armed, bar stays well above the 8 EMA: says how far and what's needed
    b3 = {**bar(10, 20, 7332, 7345, 7335, 7340), "t": at(10, 10)}
    r3 = rib(7340, ema8=7310)
    e.on_bar(at(10, 20, 20), b3, r3, None)
    note = e.bar_note(b3, r3, "ARMED", [])
    assert "waiting for the pullback" in note and "25.0 pts" in note and "13.1" in note


def test_bars_csv_is_written_and_attached_at_the_close():
    import csv as _csv
    import tempfile
    from pathlib import Path
    import saty_bot
    import saty_mail
    old_dir, old_send = saty_bot.STATE_DIR, saty_mail.send
    saty_bot.STATE_DIR = Path(tempfile.mkdtemp())
    sent = []
    saty_mail.send = lambda *a, **k: sent.append(k) or True
    try:
        day = at(9, 0).date()
        e = fresh()
        b = {**bar(10, 0, 7300, 7305, 7295, 7302), "t": at(9, 50)}
        saty_bot.append_bar_row(day, saty_bot.bar_row(e, b, rib(7302), None, "WAIT", "inside the box"))
        rows = list(_csv.DictReader(saty_bot.bars_path(day).open()))
        assert rows[0]["time_et"] == "09:50" and rows[0]["ema48"] and \
            rows[0]["decision"] == "inside the box" and rows[0]["ribbon"] == "UP"
        meta = {"emailed": 0, "thread": None, "last_bar": None}
        saty_bot.flush_mail(e, meta, preview=False)
        assert sent[-1]["attachments"] == [], "no attachment before the close"
        e.close_day(at(16, 0))
        saty_bot.flush_mail(e, meta, preview=False)
        assert sent[-1]["attachments"] == [saty_bot.bars_path(day)]
        assert "bars-" in sent[-1]["html"]
    finally:
        saty_bot.STATE_DIR, saty_mail.send = old_dir, old_send


def test_mail_send_carries_the_csv_attachment():
    import tempfile
    from pathlib import Path
    import saty_mail
    p = Path(tempfile.mkdtemp()) / "bars-2026-12-07.csv"
    p.write_text("time_et,close\n09:50,7302\n")
    got = {}

    class FakeSMTP:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def starttls(self): pass
        def login(self, *a): pass
        def send_message(self, msg):
            got["msg"] = msg
            return {}
    old_smtp, old_env = saty_mail.smtplib.SMTP, saty_mail._load_mail_env
    saty_mail.smtplib.SMTP = FakeSMTP
    saty_mail._load_mail_env = lambda: {"GMAIL_ADDRESS": "bot@example.com",
                                        "GMAIL_APP_PASSWORD": "x"}
    try:
        assert saty_mail.send("s", "body", html="<p>x</p>", to=["a@example.com"],
                              attachments=[p], log=lambda *_: None)
        atts = list(got["msg"].iter_attachments())
        assert [a.get_filename() for a in atts] == ["bars-2026-12-07.csv"]
        assert "09:50,7302" in atts[0].get_content()
    finally:
        saty_mail.smtplib.SMTP, saty_mail._load_mail_env = old_smtp, old_env


def test_sold_badge_is_green_on_profit_red_on_loss():
    import saty_bot
    win = {"n": 20, "text": "3:55 PM - flat, every single day. PAPER SELL at the mid $8.55. "
                            "Entry $5.65 -> P&L +$290 (+51%)."}
    loss = {"n": 16, "text": "STOPPED: option hit -50%. PAPER SELL at the mid $2.80. "
                             "Entry $5.65 -> P&L -$285 (-50%)."}
    assert saty_bot._verdict(win)[:2] == ("SOLD", saty_bot.GREEN)
    assert saty_bot._verdict(loss)[:2] == ("SOLD", saty_bot.RED)
    assert saty_bot.badge_text("SOLD", saty_bot.GREEN) == "💰 SOLD"
    assert saty_bot.badge_text("SOLD", saty_bot.RED) == "📉 SOLD"
    assert saty_bot.badge_text("PASS", saty_bot.GREEN) == "✅ PASS"


def test_catch_up_bar_widens_range_without_signals():
    e = fresh()
    e.on_tick(at(9, 45, 5), 7300.0)
    before = len(e.s["steps"])
    e.note_range(bar(9, 50, 7300, 7400, 7200, 7390))     # far past the call trigger
    assert e.s["day_high"] == 7400 and e.s["day_low"] == 7200
    assert len(e.s["steps"]) == before and e.s["phase"] == "WAIT"


def test_price_history_always_sends_end_date():
    src = open("saty_bot.py").read()
    assert src.count("endDate=end") == 2, "without endDate Schwab stops at the prior day"


def test_fomc_decision_day_is_last_meeting_day():
    import saty_news
    from datetime import date
    html = ('<h4>2026 FOMC Meetings</h4>'
            '<div class="fomc-meeting__month"><strong>December</strong></div>'
            '<div class="fomc-meeting__date">8-9*</div>'
            '<div class="fomc-meeting__month"><strong>Jan/Feb</strong></div>'
            '<div class="fomc-meeting__date">31-1</div>'
            '<div class="fomc-meeting__month"><strong>August</strong></div>'
            '<div class="fomc-meeting__date">22 (notation vote)</div>')
    got = saty_news.parse_fomc(html)
    assert date(2026, 12, 9) in got and date(2026, 12, 8) not in got
    assert date(2026, 2, 1) in got
    assert not any(d.month == 8 for d in got), "notation votes are not meetings"


def test_html_email_is_a_table_with_results():
    import saty_bot
    e = fresh()
    e.on_tick(at(9, 45, 5), 7310.0)
    e.step(6, at(10, 0), "PASS  Ribbon agrees: close 7,333")
    e.step(7, at(10, 0), "FAIL  Fan 2.0 pts")
    h = saty_bot.render_html(e.s)
    assert "<table" in h and "Rule (what must be met)" in h
    assert ">✅ PASS<" in h and ">❌ FAIL<" in h and ">👀 WATCHING<" in h
    assert "Ribbon agrees: close 7,333" in h, "PASS/FAIL word moves to the Result column"
    assert "PAPER TRADING ONLY" in h


def test_manual_put_is_tracked_and_reported_at_the_close():
    e = fresh()
    e.on_tick(at(9, 45, 5), 7230.0)
    opt = FakeOption(20.0)
    assert e.manual_entry(at(11, 45), "PUT", 7230.0, opt, "ribbon stacked down")
    tr = e.s["trades"][0]
    assert tr["manual"] and tr["side"] == "PUT" and tr["strike"] == 7230
    assert tr.get("bar_stop", "x") != None, "SPX below prev close: prev-close stop applies"
    # a bar closing below prev close must NOT stop a PUT
    e.on_bar(at(12, 0, 20), bar(12, 0, 7232, 7240, 7225, 7228), rib(7228, bull=False), None, opt)
    assert e.s["phase"] == "IN_TRADE"
    opt.mid = 26.0
    e.on_tick(at(15, 55, 5), 7215.0, opt)          # flat at 3:55
    assert tr["exit"] == 26.0 and tr["pnl"] == 1200.0
    e.on_tick(at(16, 0, 5), 7215.0)
    log = next(s["text"] for s in e.s["steps"] if s["n"] == 21)
    assert "MANUAL PUT 7230 x2: invested $4,000" in log and "+$1,200" in log


def test_manual_call_below_prev_close_turns_off_that_stop():
    e = fresh()
    e.on_tick(at(9, 45, 5), 7230.0)
    opt = FakeOption(18.0)
    assert e.manual_entry(at(11, 45), "CALL", 7230.0, opt)
    assert e.s["trades"][0]["bar_stop"] is None
    e.on_bar(at(12, 0, 20), bar(12, 0, 7232, 7240, 7225, 7235), rib(7235), None, opt)
    assert e.s["phase"] == "IN_TRADE", "must not stop out on the first bar"


def test_manual_entry_refused_while_in_a_trade():
    e = fresh()
    e.on_tick(at(9, 45, 5), 7230.0)
    opt = FakeOption(20.0)
    e.manual_entry(at(11, 45), "PUT", 7230.0, opt)
    assert not e.manual_entry(at(11, 50), "CALL", 7230.0, opt)
    assert len(e.s["trades"]) == 1


def test_no_order_endpoint_anywhere():
    for f in ("saty_bot.py", "saty_engine.py", "saty_levels.py", "saty_atr_check.py",
              "saty_es_check.py"):
        src = open(f).read()
        for bad in ("place_order", "order_place", "replace_order", "cancel_order"):
            assert bad not in src, f"{f} mentions {bad}"



def test_modes_roll_daily_bars_up_and_drop_the_running_period():
    from datetime import datetime, timedelta, date
    start = datetime(2025, 1, 1)
    daily = [{"t": start + timedelta(days=i), "high": 110 + (i % 7),
              "low": 100, "close": 105 + (i % 3)} for i in range(800)]
    asof = date(2027, 3, 11)
    w = sl.resample(daily, "multiday", asof)
    m = sl.resample(daily, "swing", asof)
    # the running week / month is never part of the anchor
    assert all(b["t"].date().isocalendar()[:2] != asof.isocalendar()[:2] for b in w)
    assert m[-1]["t"].date() == date(2027, 2, 28)
    assert m[-1]["high"] == max(b["high"] for b in daily
                                if (b["t"].year, b["t"].month) == (2027, 2))
    lv = sl.atr_levels(daily, mode="swing", asof=asof)
    # atr_levels drops weekend bars first (this fake data has every calendar day)
    m_wd = sl.resample(sl.drop_phantom_bars(daily), "swing", asof)
    assert lv["mode"] == "swing" and lv["prev_close"] == m_wd[-1]["close"]
    assert lv["atr"] > sl.atr_levels(daily, mode="multiday", asof=asof)["atr"]
    # Day mode is untouched: same answer with or without the new arguments
    assert sl.atr_levels(daily[:-1]) == {**sl.atr_levels(daily[:-1], mode="day")}


def test_pullback_enters_on_the_live_touch_without_a_bar_close():
    """User, 2026-12-10: "pullback is just to 8 EMA & not close"."""
    e = fresh()
    opt = FakeOption(15.0)
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7340, 7312, 7338), rib(7338, ema8=7334),
             None, opt)
    assert e.s["phase"] == "ARMED" and e.s["armed_ema8"] == 7334
    tol = se.PULLBACK_TOL_ATR * LV["atr"]                   # 13.06
    e.on_tick(at(9, 52), 7334 + tol + 3, opt)               # still stretched: wait
    assert e.s["phase"] == "ARMED"
    e.on_tick(at(9, 53), 7334 + tol - 1, opt)               # touch, mid-bar
    assert e.s["phase"] == "IN_TRADE"
    t = e.s["trades"][0]
    assert "T09:53:00" in t["entry_at"] and t["spx_entry"] == 7334 + tol - 1
    assert any("no bar close needed" in x["text"] for x in e.s["steps"] if x["n"] == 11)


def test_touch_inside_the_box_or_before_945_is_not_an_entry():
    e = fresh()
    opt = FakeOption(15.0)
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7340, 7312, 7338),
             rib(7338, ema8=CT + 2), None, opt)
    e.on_tick(at(9, 52), CT - 1, opt)       # at the 8 EMA but back in the box
    assert e.s["phase"] == "ARMED", "no entry while back inside the trigger box"
    e2 = fresh()
    e2.s.update(phase="ARMED", side="PUT", armed_ema8=7255.0)
    e2.on_tick(at(9, 40), 7254.0, opt)
    assert e2.s["phase"] == "ARMED", "no entries before 9:45"
    e2.on_tick(at(9, 46), 7254.0, opt)
    assert e2.s["phase"] == "IN_TRADE" and e2.s["trades"][0]["side"] == "PUT"


def test_three_minute_bot_rolls_one_minute_bars_and_keeps_its_own_folder():
    import saty_bot
    from datetime import datetime as D
    t0 = D(2026, 12, 10, 9, 30, tzinfo=ET)
    ones = [{"t": t0 + timedelta(minutes=i), "open": 100 + i, "high": 101 + i,
             "low": 99 + i, "close": 100.5 + i, "volume": 10} for i in range(8)]
    # 9:30-9:32, 9:33-9:35 complete; 9:36-9:37 still building -> dropped
    got = saty_bot.rollup(ones, 3, now=t0 + timedelta(minutes=8, seconds=20))
    assert [b["t"].minute for b in got] == [30, 33]
    assert got[0] == {"t": t0, "open": 100, "high": 103, "low": 99,
                      "close": 102.5, "volume": 30}
    # long after, a short last bucket (data gap) is kept rather than lost
    assert len(saty_bot.rollup(ones, 3, now=t0 + timedelta(hours=1))) == 3
    old = (saty_bot.BAR_MIN, saty_bot.STATE_DIR)
    try:
        saty_bot.configure(3)
        assert saty_bot.STATE_DIR.name == "saty-3m"
        e = fresh()
        e.s["bar_min"] = 3
        e.on_tick(at(9, 45, 5), 7310.0)
        subj, _ = saty_bot.render(e.s)
        assert subj == "[from SATY TRADING - 3 MIN] - Mon Dec 07"
        e.step(5, at(9, 51), f"PUT TRIGGER: {e.bar} bar closed 7290")
        h = saty_bot.render_html(e.s)
        assert "A 3-min bar CLOSES" in h and "3-min bar closed" in h and "10-min" not in h
        saty_bot.configure(10)
        assert saty_bot.STATE_DIR.name == "saty", "10-min keeps its history folder"
    finally:
        saty_bot.BAR_MIN, saty_bot.STATE_DIR = old


def test_ops_pick_one_or_both_bots():
    import remote_ops as ro
    assert ro._saty_args("") == ([10, 3, "tw", "wr", "prep"], [])
    assert ro._saty_args("PUT 3") == ([3], ["PUT"])
    assert ro._saty_args("10") == ([10], [])
    assert ro._saty_dir(3).name == "saty-3m" and ro._saty_dir(10) == ro.SATY_DIR
    assert ro._saty_lock(3) != ro._saty_lock(10)
    import re
    p10, p3 = ro._saty_pattern(10), ro._saty_pattern(3)
    bot = str(ro.REPO / "saty_bot.py")
    assert re.search(p10, f"py {bot}") and re.search(p10, f"py {bot} --bar 10")
    assert not re.search(p10, f"py {bot} --bar 3") and re.search(p3, f"py {bot} --bar 3")



# ── sizing and runners (2026-12-12) ────────────────────────────────────
SQ_GOOD = {"state": "FIRED", "side": "BULL", "color": "aqua",
           "momentum": "bull, building", "fired_ago": 2, "was": 6, "dots": 0,
           "osc": 3.0, "on": False}


def _trade_with(ttm, vix=21.67, entry=15.0):
    e = fresh(vix=vix)
    opt = FakeOption(entry)
    e.on_tick(at(9, 45, 5), 7310.0)
    b = bar(9, 50, 7315, 7335, 7312, 7333)
    b["ttm"] = ttm
    e.on_bar(at(9, 50, 20), b, rib(7333), None, opt)
    e.on_bar(at(10, 0, 20), bar(10, 0, 7334, 7336, 7329, 7332),
             rib(7332, ema8=7330), None, opt)
    assert e.s["phase"] == "IN_TRADE"
    return e, opt, e.s["trades"][0]


def test_default_is_two_contracts():
    e, opt, t = _trade_with(None)
    assert t["contracts"] == 2 and not t["squeeze"]


def test_good_squeeze_buys_four_and_trims_two():
    e, opt, t = _trade_with(SQ_GOOD)
    assert t["contracts"] == 4 and t["squeeze"]
    sq = [x for x in e.s["steps"] if x.get("title") == "TTM Squeeze"][0]["text"]
    assert "GOOD for us: 4 contracts" in sq
    opt.mid = 30.0
    e.on_tick(at(11, 0), MID + 0.5, opt)
    assert t["trim_n"] == 2


def test_squeeze_against_us_or_old_is_two():
    import saty_engine as se
    against = dict(SQ_GOOD, side="BEAR", color="pink", momentum="bear, building")
    assert not se.squeeze_good(against, "CALL")[0]
    old = dict(SQ_GOOD, fired_ago=7)
    assert not se.squeeze_good(old, "CALL")[0]
    fading = dict(SQ_GOOD, color="dark aqua", momentum="bull, fading")
    assert not se.squeeze_good(fading, "CALL")[0]
    on3 = dict(SQ_GOOD, state="ON", dots=3, fired_ago=None)
    assert se.squeeze_good(on3, "CALL")[0]
    on2 = dict(on3, dots=2)
    assert not se.squeeze_good(on2, "CALL")[0]
    put = dict(SQ_GOOD, side="BEAR", color="pink", momentum="bear, building")
    assert se.squeeze_good(put, "PUT")[0]


def test_half_size_halves_both_sizes():
    e, opt, t = _trade_with(SQ_GOOD, vix=30)
    assert t["contracts"] == 2
    e, opt, t = _trade_with(None, vix=30)
    assert t["contracts"] == 1


def test_runner_stop_ratchets_up_and_never_down():
    e, opt, t = _trade_with(None)
    opt.mid = 37.0
    e.on_tick(at(11, 0), MID + 0.5, opt)
    assert t["stop_opt"] == 26.0
    opt.mid = 45.0                                   # new peak -> stop 30
    e.on_tick(at(11, 5), MID + 5, opt)
    assert t["stop_opt"] == 30.0 and t["exit"] is None
    opt.mid = 40.0                                   # dips: stop stays 30
    e.on_tick(at(11, 10), MID + 3, opt)
    assert t["stop_opt"] == 30.0 and t["exit"] is None
    opt.mid = 29.5                                   # through it -> out
    e.on_tick(at(11, 15), MID + 1, opt)
    assert t["exit"] == 29.5
    assert t["pnl"] == (37 - 15) * 100 + (29.5 - 15) * 100
    assert "runner trailing stop" in t["why"]


def test_spx_back_to_golden_gate_stops_the_runner():
    e, opt, t = _trade_with(None)
    opt.mid = 37.0
    e.on_tick(at(11, 0), MID + 0.5, opt)
    gg = LV["levels"]["gg"][0]
    opt.mid = 30.0                                   # above the 26 trail
    e.on_tick(at(11, 5), gg - 0.1, opt)
    assert t["exit"] == 30.0 and "38.2%" in t["why"]


def test_78_6_raises_the_stop():
    e, opt, t = _trade_with(None)
    opt.mid = 37.0
    e.on_tick(at(11, 0), MID + 0.5, opt)
    lv786 = LV["levels"]["786"][0]
    opt.mid = 50.0
    e.on_tick(at(11, 20), lv786 + 0.5, opt)
    assert t["deep"] and t["spx_stop"] == MID
    assert t["stop_opt"] == round(15 + 0.70 * (50 - 15), 2)
    assert any(x.get("title") == "Stop raised" for x in e.s["steps"])
    opt.mid = 45.0
    e.on_tick(at(11, 25), MID - 0.1, opt)             # back to 61.8% -> out
    assert t["exit"] == 45.0 and "61.8%" in t["why"]

def test_schwab_fake_sunday_bar_is_dropped_from_the_atr():
    # 2026-12-14: Schwab sent Sunday 12/6 as high = low = close = Friday's
    # close; its 0 true range pulled the Day ATR from 128.95 to 122.51.
    from datetime import datetime, timedelta
    import saty_levels as sl
    t0 = datetime(2026, 11, 2)                       # a Monday
    bars, d = [], t0
    while len(bars) < 20:
        if d.weekday() < 5:
            bars.append({"t": d, "high": 105.0, "low": 95.0, "close": 100.0})
        d += timedelta(days=1)
    fake = {"t": datetime(2026, 11, 15), "high": 100.0, "low": 100.0, "close": 100.0}
    assert fake["t"].weekday() == 6
    with_fake = sorted(bars + [fake], key=lambda b: b["t"])
    assert sl.atr_levels(with_fake)["atr"] == sl.atr_levels(bars)["atr"] == 10.0


def test_crypto_keeps_weekend_bars_for_the_weekly_close():
    """2026-12-21, AAVE: dropping Sat/Sun anchored the crypto week on Friday's
    close and shrank its ATR. With weekends=True the week closes on Sunday."""
    import saty_levels as sl
    bars, d = [], datetime(2026, 9, 7)               # a Monday, 7-day weeks
    while d < datetime(2026, 12, 21):
        sun = d.weekday() == 6
        bars.append({"t": d, "high": 130.0 if sun else 105.0,
                     "low": 95.0, "close": 120.0 if sun else 100.0})
        d += timedelta(days=1)
    asof = datetime(2026, 12, 22).date()
    stock = sl.atr_levels(bars, mode="multiday", asof=asof)
    coin = sl.atr_levels(bars, mode="multiday", asof=asof, weekends=True)
    assert stock["prev_close"] == 100.0              # Friday
    assert coin["prev_close"] == 120.0               # Sunday
    assert coin["atr"] > stock["atr"]


def test_trades_only_summary_email_has_bought_sold_trigger_stop_targets():
    """User, 2026-12-16: a separate end-of-day email with only BOUGHT / SOLD,
    plus where it entered, the stop, targets, trigger and strike."""
    import saty_bot as b
    st = {"date": "2026-12-16", "prev_close": 6893.46, "atr": 128.6,
          "levels": {"trigger": (6924.16, 6862.76), "gg": (6942.6, 6844.3),
                     "mid": (6973.85, 6813.07), "full": (7023.54, 6763.38)},
          "trades": [{"side": "CALL", "strike": 6940, "contracts": 2, "entry": 15.70,
                      "entry_at": "2026-12-16T12:06:10-05:00", "spx_entry": 6939.18,
                      "ema48_entry": 6917.56, "trim_n": 1, "trim_px": 20.0,
                      "trim_at": "2026-12-16T12:40:00-05:00", "spx_trim": 6973.9,
                      "exit": 18.0, "exit_at": "2026-12-16T13:00:00-05:00",
                      "spx_exit": 6960.0, "pnl": 660.0, "why": "RUNNER EXIT"}]}
    sub, body, html = b.trades_summary(st)
    assert "TRADES" in sub and "+$660" in sub
    for need in ("BOUGHT", "SOLD", "CALL trigger 6,924.16", "6940", "48 EMA (6,917.56",
                 "prev close 6,893.46", "61.8% 6,973.85", "+1 ATR 7,023.54",
                 "1 at $20.00", "1 at $18.00", "SPX 6,939.18", "TOTAL +$660"):
        assert need in body, need
    assert "<table" in html and "BOUGHT" in html
    assert "no trades" in b.trades_summary({"date": "2026-12-16", "trades": []})[0]
    meta = {}
    eng = type("E", (), {"s": st})()
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        b.send_trades_summary(eng, meta, preview=True)
    assert meta["summary_sent"] is True                      # once per day


def test_manual_events_file_adds_pmi_and_retail_sales_is_a_fred_release():
    """2026-12-16: Saty lists Retail Sales and S&P PMI as events; FRED has
    Retail Sales (release 9), PMI comes from saty_events.csv."""
    from datetime import date
    import saty_news as sn
    assert sn.FRED_RELEASES[9][0] == "Retail Sales"
    assert sn.manual_events(date(2026, 12, 16)) == ["09:45 ET S&P PMI (flash)"]
    assert sn.manual_events(date(2026, 12, 17)) == []


def test_time_warp_ribbon_uses_closed_10min_bars_against_the_3min_close():
    """2026-12-16: Saty's Time Warp - 3-min candles, 10-min ribbon."""
    from datetime import datetime, timedelta
    import saty_bot as b
    import saty_levels as sl
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    t0 = datetime(2026, 12, 15, 9, 30, tzinfo=et)
    ten = [{"t": t0 + timedelta(minutes=10 * i), "close": 7000 + i} for i in range(60)]
    try:
        b.configure(3, 10)
        assert b.STATE_DIR.name == "saty-3m-tw10" and b.bot_name() == "3m/10m TIME WARP"
        assert "TIME WARP" in b.subject_for("2026-12-16")
        # a 3-min bar 10:00-10:03 on the last day: only 10-min bars CLOSED by 10:03
        bar3 = {"t": ten[-1]["t"] + timedelta(minutes=3), "close": 7100.0}
        rib = b.ribbon_for(bar3, [], ten)
        want = sl.ribbon([x["close"] for x in ten])   # the 60th bar closes at +10 > 10:03
        want_closed = sl.ribbon([x["close"] for x in ten[:-1]])
        assert rib["ema8"] == want_closed["ema8"] != want["ema8"]
        assert rib["close"] == 7100.0 and rib["warp"] and rib["bull"]
        low = b.ribbon_for({**bar3, "close": 6900.0}, [], ten)   # 3m close under the EMAs
        assert not low["bull"] and not low["stable_bull"]
    finally:
        b.configure(10)
    assert b.WARP_MIN is None and b.STATE_DIR.name == "saty"


def test_ops_launcher_knows_five_bots_and_keeps_their_processes_apart():
    import re
    import remote_ops as r
    assert r.SATY_BARS == (10, 3, "tw", "wr", "prep")
    assert r._saty_args("tw")[0] == ["tw"] and r._saty_args("")[0] == list(r.SATY_BARS)
    assert r._saty_args("wr")[0] == ["wr"]
    assert r._saty_args("prep")[0] == ["prep"] == r._saty_args("3m+prep")[0]
    assert r._saty_cli("tw") == ["--bar", "3", "--warp", "10"]
    assert r._saty_cli("wr") == ["--bar", "3", "--wr"]
    assert r._saty_cli("prep") == ["--bar", "3", "--prep"]
    bot = str(r.REPO / "saty_bot.py")
    assert re.search(r._saty_pattern(3), bot + " --bar 3")
    assert not re.search(r._saty_pattern(3), bot + " --bar 3 --warp 10")
    assert not re.search(r._saty_pattern(3), bot + " --bar 3 --wr")
    assert not re.search(r._saty_pattern(3), bot + " --bar 3 --prep")
    assert re.search(r._saty_pattern("tw"), bot + " --bar 3 --warp 10")
    assert re.search(r._saty_pattern("wr"), bot + " --bar 3 --wr")
    assert re.search(r._saty_pattern("prep"), bot + " --bar 3 --prep")
    assert len({r._saty_lock(b) for b in r.SATY_BARS}) == 5
    assert len({r._saty_dir(b) for b in r.SATY_BARS}) == 5
    assert "satytw" in r.LOGS and "satywr" in r.LOGS and "satyprep" in r.LOGS
    assert r._saty_name("prep") == "3m+Prep"

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"\n{len(fns)} passed")



# ── "Saty latest" rules: the Time Warp bot only (2026-12-24) ────────────
GG = LV["levels"]["gg"][0]           # 7346.96
HALF = LV["levels"]["half"][0]       # 7362.38
L786 = LV["levels"]["786"][0]        # 7399.73


def latest():
    e = fresh()
    e.s["rules"] = "latest"
    return e


def test_latest_strike_trim_at_50_and_runner_stops_level_by_level():
    e = latest()
    opt = FakeOption(15.0)
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7335, 7312, 7333), rib(7333), None, opt)
    assert any("8-13 zone" in x["text"] for x in e.s["steps"] if x["n"] == 11)
    e.on_bar(at(10, 0, 20), bar(10, 0, 7334, 7336, 7329, 7332),
             rib(7332, ema8=7330), None, opt)
    t = e.s["trades"][0]
    # next level above 7332 is the Golden Gate 7346.96 -> 7345 calls (ITM side)
    assert t["strike"] == 7345 and t["trim_lvl"] == "half"
    opt.mid = 25.0
    e.on_tick(at(10, 30), HALF + 0.5, opt)                 # 50% -> trim
    assert t["trimmed"] and t["trim_n"] == 1 and t["trim_px"] == 25.0
    assert t["stop_opt"] == 0.0 and abs(t["spx_stop"] - GG) < 1e-9
    opt.mid = 32.0
    e.on_tick(at(11, 0), MID + 0.5, opt)                   # 61.8% -> stop to 50%
    assert abs(t["spx_stop"] - HALF) < 1e-9
    opt.mid = 40.0
    e.on_tick(at(11, 30), L786 + 1, opt)                   # 78.6% -> stop to 61.8%
    assert abs(t["spx_stop"] - MID) < 1e-9
    opt.mid = 31.0                                         # an option dip alone: no exit
    e.on_tick(at(11, 40), L786 - 2, opt)
    assert t["exit"] is None
    e.on_tick(at(11, 50), MID - 0.5, opt)                  # back to 61.8% -> out
    assert t["exit"] == 31.0 and "61.8%" in t["why"]
    assert t["pnl"] == (25 - 15) * 100 + (31 - 15) * 100


def test_latest_waits_when_the_pullback_is_deeper_than_the_13():
    for rules, want in ((None, "IN_TRADE"), ("latest", "ARMED")):
        e = fresh()
        if rules:
            e.s["rules"] = rules
        opt = FakeOption(15.0)
        e.on_tick(at(9, 45, 5), 7310.0)
        e.on_bar(at(9, 50, 20), bar(9, 50, 7340, 7362, 7338, 7360),
                 rib(7360, ema8=7356), None, opt)            # 13 EMA = 7355
        assert e.s["phase"] == "ARMED"
        e.on_tick(at(9, 52), 7340.0, opt)                     # 15 pts under the 13
        assert e.s["phase"] == want, rules
    e.on_tick(at(9, 54), 7350.0, opt)                         # recovered the 13 zone
    assert e.s["phase"] == "IN_TRADE"


def test_latest_entry_past_50_takes_profit_at_61_8():
    e = latest()
    opt = FakeOption(15.0)
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7360, 7372, 7358, 7370),
             rib(7370, ema8=7366), None, opt)
    e.on_tick(at(9, 52), 7368.0, opt)
    t = e.s["trades"][0]
    assert t["trim_lvl"] == "mid" and t["strike"] == 7375     # next level 61.8% 7377.79
    e.on_tick(at(9, 55), 7369.0, opt)
    assert not t["trimmed"]
    e.on_tick(at(10, 5), MID + 0.5, opt)
    assert t["trimmed"] and abs(t["spx_stop"] - HALF) < 1e-9


def test_only_the_time_warp_bot_runs_latest_rules(tmp_path=None):
    import saty_bot as sb
    try:
        sb.configure(3, 10)
        eng, _ = sb.load(datetime(2030, 1, 2).date())
        assert eng.latest
        sb.configure(3)
        eng, _ = sb.load(datetime(2030, 1, 2).date())
        assert not eng.latest
        sb.configure(10)
        eng, _ = sb.load(datetime(2030, 1, 2).date())
        assert not eng.latest
    finally:
        sb.configure(10)


# ── early-close days (2026-12-24: 1 PM close, the bot planned a 3:55 flat) ──
def test_early_close_moves_every_cutoff_to_the_real_close():
    e, opt = _in_call_trade()
    e.s["close_at"] = "13:00"
    assert e.flat_at().strftime("%H:%M") == "12:55"
    assert e.cut(se.LAST_NEW_ENTRY).strftime("%H:%M") == "12:00"
    opt.mid = 18.0
    e.on_tick(at(12, 54, 50), 7340.0, opt)
    assert e.s["phase"] == "IN_TRADE"
    e.on_tick(at(12, 55, 5), 7340.0, opt)                 # flat at 12:55, not 3:55
    tr = e.s["trades"][-1]
    assert tr["exit"] is not None and e.s["phase"] != "IN_TRADE"
    flat = [x for x in e.s["steps"] if x["n"] == 20][-1]["text"]
    assert flat.startswith("12:55 PM - flat") and "EARLY CLOSE" in flat
    e.on_tick(at(13, 0, 5), 7340.0, opt)
    assert e.s["closed"]


def test_a_normal_close_changes_nothing():
    e = fresh()
    assert e.flat_at() == se.FLAT_AT
    e.s["close_at"] = "16:00"
    assert e.flat_at() == se.FLAT_AT and e.cut(se.LAST_NEW_ENTRY) == se.LAST_NEW_ENTRY
    e.s["close_at"] = "garbage"
    assert e.flat_at() == se.FLAT_AT


def test_bot_reads_the_close_from_schwab_then_the_list():
    import saty_bot as sb
    from datetime import date
    body = {"equity": {"EQ": {"date": "2026-12-24", "isOpen": True, "sessionHours": {
        "preMarket": [{"start": "2026-12-24T07:00:00-05:00", "end": "2026-12-24T09:30:00-05:00"}],
        "regularMarket": [{"start": "2026-12-24T09:30:00-05:00",
                           "end": "2026-12-24T13:00:00-05:00"}]}}}}
    assert sb.session_close(body, date(2026, 12, 24)) == ("13:00", "Schwab market hours")
    assert sb.session_close({"equity": {"EQ": {"isOpen": False}}}, date(2026, 12, 25))[0] is None

    class M:
        def __init__(self, r):
            self.r = r

        def close_at(self, day):
            return self.r
    assert sb.todays_close(M(("13:00", "Schwab market hours")), date(2026, 12, 24))[0] == "13:00"
    c, why = sb.todays_close(M((None, "timeout")), date(2026, 12, 24))
    assert c == "13:00" and "built-in" in why
    assert sb.todays_close(M((None, "timeout")), date(2026, 12, 28))[0] == "16:00"


# ── 3m+PREP: Saty's pre-market prep on the 3-min rules (2026-12-28) ────
def _prep(bias="NEUTRAL", pivot=16.0, vix_now=15.0):
    e = fresh()
    e.set_prep(at(9, 30), {"bias": bias, "vix": {"pivot": pivot, "level": pivot,
                                                "level_name": "+trigger", "vix": vix_now,
                                                "side": "below", "reads": "bullish"}},
               "test")
    e.s["ctx"] = {"vix_now": vix_now}
    return e


def _arm_call(e, opt):
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7340, 7312, 7338), rib(7338, ema8=7334),
             None, opt)


def test_prep_vix_pivot_blocks_a_call_when_vix_is_above_it():
    opt = FakeOption(15.0)
    e = _prep(vix_now=17.0)                       # above the 16 pivot: bearish
    _arm_call(e, opt)
    assert e.s["phase"] == "WAIT"
    assert any("AGAINST the CALL" in x["text"] for x in e.s["steps"] if x["n"] == 9)
    e2 = _prep(vix_now=15.0)                      # below: bullish, the CALL arms
    _arm_call(e2, opt)
    assert e2.s["phase"] == "ARMED"
    assert any(x.get("title") == "Prep" for x in e2.s["steps"])


def test_prep_against_the_bias_sells_everything_at_the_first_target():
    opt = FakeOption(15.0)
    e = _prep(bias="BEAR")                        # a CALL is against the bias
    _arm_call(e, opt)
    e.on_tick(at(9, 53), 7334.0, opt)
    t = e.s["trades"][0]
    assert e.s["phase"] == "IN_TRADE" and t["one_target"]
    opt.mid = 30.0
    e.on_tick(at(10, 20), MID + 1, opt)           # 61.8%: all out, no runner
    assert t["exit"] == 30.0 and not t["trimmed"] and e.s["phase"] == "WAIT"
    assert t["pnl"] == (30.0 - 15.0) * 100 * t["contracts"]
    e2 = _prep(bias="BULL")                       # with the bias: normal trim
    _arm_call(e2, opt := FakeOption(15.0))
    e2.on_tick(at(9, 53), 7334.0, opt)
    opt.mid = 30.0
    e2.on_tick(at(10, 20), MID + 1, opt)
    assert e2.s["trades"][0]["trimmed"] and e2.s["phase"] == "IN_TRADE"


def test_no_prep_changes_nothing():
    e = fresh()
    assert e.prep_vix_check("CALL") is None and not e.prep_against("PUT")


def test_vix_pivot_is_the_nearest_vix_level_to_the_half():
    import saty_prep
    from datetime import datetime as D
    daily = [{"t": D(2026, 12, 1) + timedelta(days=i), "open": 15.0, "high": 16.0,
              "low": 14.0, "close": 15.0, "volume": 0} for i in range(30)]
    p = saty_prep.vix_pivot(daily, 15.6)          # ATR 2: trigger +0.47 -> 15.47
    assert p["level_name"] == "+trigger" and p["pivot"] == 15.5 and p["reads"] == "bearish"
    assert saty_prep.bias([100.0 + i for i in range(60)])[0] == "BULL"
    assert saty_prep.bias([200.0 - i for i in range(60)])[0] == "BEAR"


def test_the_prep_bot_is_paper_only_and_has_its_own_folder():
    import saty_bot as b
    try:
        b.configure(3, prep=True)
        assert b.PREP and b.STATE_DIR.name == "saty-3m-prep"
        assert b.journal_label() == "3m+Prep" and b.bot_name() == "3m+PREP"
    finally:
        b.configure(10)
    assert not b.PREP
    src = open(b.__file__).read()
    assert "not WARP_MIN and not PREP and not WR and not preview" in src   # no live hook


def test_the_3min_subject_says_live_only_while_armed(monkeypatch, tmp_path):
    import json as _j
    import saty_bot as b
    try:
        b.configure(3)
        monkeypatch.setattr(b, "STATE_DIR", tmp_path)
        assert b.bot_name() == "3 MIN"
        (tmp_path / "live.json").write_text(_j.dumps({"on": True}))
        assert b.bot_name() == "3 MIN LIVE"
        assert b.subject_for("2026-12-29") == "[from SATY TRADING - 3 MIN LIVE] - Tue Dec 29"
        b.configure(3, prep=True)
        monkeypatch.setattr(b, "STATE_DIR", tmp_path)
        assert b.bot_name() == "3m+PREP"                 # never LIVE
    finally:
        b.configure(10)
    assert b.bot_name() == "10 MIN"


# ── THIRDS exits: 10m, 3m (live) and 3m+Prep (2026-12-28) ──────────────
HALF_UP = LV["levels"]["half"][0]


def _thirds_trade(opt, squeeze=False):
    e = fresh()
    e.s["exits"] = "thirds"
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7340, 7312, 7338), rib(7338, ema8=7334),
             None, opt)
    e.on_tick(at(9, 53), 7334.0, opt)
    return e


def test_thirds_buys_3_sells_1_at_50_1_at_618_and_the_runner_at_1_atr():
    opt = FakeOption(15.0)
    e = _thirds_trade(opt)
    t = e.s["trades"][0]
    assert t["contracts"] == 3 and t["plan"] == [["half", 1], ["mid", 1]]
    assert t["bar_stop"] is None                       # no prev-close stop
    opt.mid = 22.0
    e.on_tick(at(10, 5), HALF_UP + 0.5, opt)            # 50%: 1 sold
    assert t["trim_n"] == 1 and t["sales"][0]["px"] == 22.0 and t["stop_opt"] == 0.0
    opt.mid = 30.0
    e.on_tick(at(10, 20), MID + 0.5, opt)               # 61.8%: the 2nd
    assert t["trim_n"] == 2 and [x["lvl"] for x in t["sales"]] == ["half", "mid"]
    assert e.s["phase"] == "IN_TRADE"
    opt.mid = 12.0                                      # no option trail: still in
    e.on_tick(at(10, 30), MID - 30, opt)
    assert e.s["phase"] == "IN_TRADE"
    opt.mid = 45.0
    e.on_tick(at(11, 0), FULL + 0.5, opt)               # +1 ATR: the runner
    assert t["exit"] == 45.0 and e.s["phase"] == "WAIT"
    assert t["pnl"] == round((22.0 + 30.0 + 45.0 - 3 * 15.0) * 100, 2)


def test_thirds_stop_is_only_the_48_ema_close_even_after_the_sales():
    opt = FakeOption(15.0)
    e = _thirds_trade(opt)
    t = e.s["trades"][0]
    opt.mid = 22.0
    e.on_tick(at(10, 5), HALF_UP + 0.5, opt)
    # a close through prev close's old spot and the 21 EMA but above the 48: stays
    r = rib(7330.0, ema8=7340.0)
    r.update(ema21=7335.0, ema48=7320.0)
    e.on_bar(at(10, 9, 20), bar(10, 9, 7340, 7342, 7329, 7330), r, None, opt)
    assert e.s["phase"] == "IN_TRADE"
    r2 = dict(r, ema48=7335.0)
    e.on_bar(at(10, 12, 20), bar(10, 12, 7330, 7331, 7325, 7326), r2, None, opt)
    assert t["exit"] is not None and "48 EMA" in t["why"]
    assert t["pnl"] == round((22.0 - 15.0) * 100 * 3, 2)    # 1 at 50%, 2 at the stop


def test_thirds_half_size_is_two_and_both_are_sold():
    opt = FakeOption(15.0)
    e = fresh(vix=30)                                   # VIX 28+: half size
    e.s["exits"] = "thirds"
    e.on_tick(at(9, 45, 5), 7310.0)
    e.on_bar(at(9, 50, 20), bar(9, 50, 7315, 7340, 7312, 7338), rib(7338, ema8=7334),
             None, opt)
    e.on_tick(at(9, 53), 7334.0, opt)
    t = e.s["trades"][0]
    assert t["contracts"] == 2
    e.on_tick(at(10, 5), HALF_UP + 0.5, opt)
    opt.mid = 30.0
    e.on_tick(at(10, 20), MID + 0.5, opt)
    assert t["trim_n"] == 2 and t["exit"] is not None and e.s["phase"] == "WAIT"


def test_time_warp_keeps_its_own_rules_and_old_trades_keep_theirs():
    e = fresh()
    e.s.update(exits="thirds", rules="latest")
    assert not e.thirds                                 # latest wins
    e2 = fresh()
    assert not e2.thirds                                # no flag: the old exits
