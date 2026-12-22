#!/usr/bin/env python3
"""
saty_levels.py
==============
The arithmetic behind Saty Mahajan's three TradingView indicators, ported so
the SPX 0DTE paper bot can compute what the chart shows. Pure functions, no
broker, no clock: everything here is testable against fixtures.

  * ATR Levels  (Day mode)  -> atr_levels()
  * Pivot Ribbon            -> ribbon()
  * Volume Stack            -> volume_split()

FIDELITY TO THE PINE. The values have to match the chart, or the bot and the
user are looking at different maps:

  - ATR is Wilder's (Pine `ta.atr` = `ta.rma` of true range), seeded with a
    simple mean of the first `length` true ranges, exactly as `ta.rma` is.
  - Day mode anchors on YESTERDAY's close and YESTERDAY's ATR
    (`close[1]`, `ta.atr(14)[1]` with "Use current close" OFF), so the lines
    are fixed for the whole session. Callers pass completed daily bars only.
  - `ta.ema` is seeded with an SMA of the first `length` values.
  - The ribbon reads CLOSED bars only (the Pine uses `[rt_offset]` on the
    live bar for the same reason).

The playbook author matched his own port to TradingView within ~1.9 SPX
points (p. 18); the bot logs its levels at the open so they can be checked.
"""
from __future__ import annotations

# Saty's ladder. "trigger" is his 23.6%; the rest are the Fibonacci lines the
# ATR Levels indicator draws between the close and +/-1 ATR.
FIBS = {
    "trigger": 0.236,
    "gg": 0.382,          # Golden Gate
    "half": 0.5,
    "mid": 0.618,         # first profit target
    "786": 0.786,
    "full": 1.0,          # +/-1 ATR, the full-range target
}


def true_ranges(daily):
    """daily: oldest -> newest dicts with high/low/close. First bar has no
    previous close, so its true range is high - low (Pine's ta.tr does the
    same on bar 0)."""
    out = []
    for i, b in enumerate(daily):
        h, l = float(b["high"]), float(b["low"])
        if i == 0:
            out.append(h - l)
            continue
        pc = float(daily[i - 1]["close"])
        out.append(max(h - l, abs(h - pc), abs(l - pc)))
    return out


def wilder(values, length):
    """Pine ta.rma: SMA seed over the first `length`, then (prev*(n-1)+x)/n."""
    if len(values) < length:
        return None
    v = sum(values[:length]) / length
    for x in values[length:]:
        v = (v * (length - 1) + x) / length
    return v


# The indicator's "Trading Type". Each one is the same arithmetic on a bigger
# bar: Day = daily ATR anchored on yesterday's close, Multiday = weekly ATR on
# last week's close, and so on. User, 2026-12-10: "tomorrow ... lets use Swing
# more and 1 hr chart" — so the mode is a parameter, not baked in.
MODES = {"day": "D", "multiday": "W", "swing": "M", "position": "Q",
         "longterm": "Y"}


def _period_key(d, code):
    if code == "D":
        return d
    if code == "W":
        y, w, _ = d.isocalendar()
        return (y, w)
    if code == "M":
        return (d.year, d.month)
    if code == "Q":
        return (d.year, (d.month - 1) // 3)
    return d.year


def resample(daily, mode: str = "day", asof=None):
    """Daily bars -> COMPLETED bars of the mode's period.

    `asof` is the session the levels are for. Any period that contains it is
    still running, so it is dropped: Swing on a Wednesday must anchor on LAST
    month's close, exactly as the indicator does with "Use current close" off.
    """
    code = MODES[mode]
    if code == "D":
        return [b for b in daily if asof is None or b["t"].date() < asof]
    cur = _period_key(asof, code) if asof is not None else None
    out, key = [], None
    for b in daily:
        k = _period_key(b["t"].date(), code)
        if k == cur:
            continue
        if k != key:
            out.append({"t": b["t"], "high": float(b["high"]),
                        "low": float(b["low"]), "close": float(b["close"])})
            key = k
        else:
            o = out[-1]
            o["high"] = max(o["high"], float(b["high"]))
            o["low"] = min(o["low"], float(b["low"]))
            o["close"] = float(b["close"])
            o["t"] = b["t"]
    return out


def drop_phantom_bars(daily):
    """Schwab's $SPX daily history can hold a fake weekend bar (seen: Sunday
    2026-12-06, high = low = close = Friday's close). Its true range is 0, which
    pulled the Day ATR down from 128.95 (TradingView/thinkorswim) to 122.51.
    Drop weekend-dated bars and zero-range bars; a real SPX session never has
    high == low."""
    out = []
    for b in daily:
        t = b.get("t")
        if t is not None and hasattr(t, "weekday") and t.weekday() >= 5:
            continue
        if float(b["high"]) == float(b["low"]):
            continue
        out.append(b)
    return out


def atr_levels(daily, length: int = 14, mode: str = "day",
               asof=None, weekends: bool = False) -> dict | None:
    """Saty ATR Levels from daily bars, in any Trading Type.

    Day (default) is what the SPX bot uses: pass COMPLETED daily bars. For the
    other modes, daily bars are rolled up into weeks / months / quarters /
    years first (`resample`), dropping the period that contains `asof`.

    Returns {"prev_close", "atr", "mode", "levels": {name: (up, down)}} or
    None if there is not enough history (Long-term needs 15 years).

    weekends=True for CRYPTO: its Saturday and Sunday bars are real sessions.
    drop_phantom_bars (an SPX fix) threw them away, so a crypto week "closed"
    on Friday and lost two days of range: AAVE 2026-12-21 anchored on Friday's
    96.45 with ATR 20.1, where TradingView (Binance) had Sunday's ~94.4 and
    22.9, and the sheet showed a PUT that TradingView did not.
    """
    if not weekends:
        daily = drop_phantom_bars(daily)
    if mode != "day":
        daily = resample(daily, mode, asof)
    if len(daily) < length + 1:
        return None
    atr = wilder(true_ranges(daily), length)
    pc = float(daily[-1]["close"])
    levels = {k: (pc + f * atr, pc - f * atr) for k, f in FIBS.items()}
    return {"prev_close": pc, "atr": atr, "mode": mode, "levels": levels}


def ema_series(values, length):
    """Pine ta.ema over a list. None until `length` values exist."""
    out = [None] * len(values)
    if len(values) < length:
        return out
    alpha = 2.0 / (length + 1)
    v = sum(values[:length]) / length
    out[length - 1] = v
    for i in range(length, len(values)):
        v = alpha * values[i] + (1 - alpha) * v
        out[i] = v
    return out


def ribbon(closes, *, stable_bars: int = 3) -> dict | None:
    """Saty Pivot Ribbon on CLOSED bars (oldest -> newest).

    PRO version (Saty Pivot Ribbon Pro, user switched 2026-12-07): the slow
    EMA is 48, not the free script's 34. The Playbook names 8-13, 21 and 48
    (p.24); 34 appears only on p.40, on the option's own chart.

    Returns the last bar's 8/13/21/48 EMAs plus:
      bull / bear   -- price >= 8 >= 21 >= 48 (or the mirror)
      fast_bull     -- fast cloud colour (8 vs 21; also the 21's pivot bias)
      slow_bull     -- slow cloud colour: Pro's default "pullback overlap"
                       cloud, 13 vs 48
      conviction    -- "bull" if 13 >= 48 else "bear" (the arrows)
      stable_bull / stable_bear -- the stack held for the last `stable_bars`
                       closed bars: the numeric stand-in for "not twisting"
      spread        -- ema8 - ema48 in index points (the fan width)
    """
    if len(closes) < 48 + stable_bars:
        return None
    e = {n: ema_series(closes, n) for n in (8, 13, 21, 48)}

    def stacked(i, up):
        c, a, b, d = closes[i], e[8][i], e[21][i], e[48][i]
        if None in (a, b, d):
            return False
        return (c >= a >= b >= d) if up else (c <= a <= b <= d)

    last = len(closes) - 1
    return {
        "close": closes[last],
        "ema8": e[8][last], "ema13": e[13][last], "ema21": e[21][last],
        "ema48": e[48][last],
        "bull": stacked(last, True),
        "bear": stacked(last, False),
        "fast_bull": e[8][last] >= e[21][last],
        "slow_bull": e[13][last] >= e[48][last],
        "conviction": "bull" if e[13][last] >= e[48][last] else "bear",
        "stable_bull": all(stacked(last - k, True) for k in range(stable_bars)),
        "stable_bear": all(stacked(last - k, False) for k in range(stable_bars)),
        "spread": e[8][last] - e[48][last],
    }


def warp_ribbon(closes_hi, close_lo: float, *, stable_bars: int = 3) -> dict | None:
    """Saty's TIME WARP (2026-12-16, his Pivot Ribbon video + playbook p.24-25):
    candles on the lower time frame, the whole EMA system on the higher one —
    e.g. 3-min candles with the 10-min ribbon.

    `closes_hi` = the higher time frame's COMPLETED bars (oldest -> newest), so
    the line never changes after the bot acted on it (a live TradingView chart
    moves it while the 10-min bar is still forming). The stack is checked with
    the lower bar's close against the higher EMAs (what the chart shows), and
    "stable" = the higher ribbon held for `stable_bars` of ITS bars too."""
    r = ribbon(closes_hi, stable_bars=stable_bars)
    if r is None:
        return None
    c = float(close_lo)
    bull = c >= r["ema8"] >= r["ema21"] >= r["ema48"]
    bear = c <= r["ema8"] <= r["ema21"] <= r["ema48"]
    r.update(close=c, bull=bull, bear=bear,
             stable_bull=r["stable_bull"] and bull,
             stable_bear=r["stable_bear"] and bear, warp=True)
    return r


def volume_split(bar) -> dict:
    """Saty Volume Stack proxy: the share of the candle each side "won".

    buy% = (close - low) / (high - low). A flat bar (high == low) would divide
    by zero in the Pine; here it is called 50/50 rather than crashing.
    """
    h, l, c = float(bar["high"]), float(bar["low"]), float(bar["close"])
    v = float(bar.get("volume") or 0)
    rng = h - l
    buy = 0.5 if rng <= 0 else (c - l) / rng
    return {"buy_pct": buy * 100, "sell_pct": (1 - buy) * 100,
            "buyers_win": buy >= 0.5, "volume": v}


def expected_move(close: float, vix: float) -> float:
    """SPX x VIX / 100 / sqrt(252): one standard deviation for the day."""
    return close * vix / 100.0 / (252 ** 0.5)
