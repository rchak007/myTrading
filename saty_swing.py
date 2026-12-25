#!/usr/bin/env python3
"""
saty_swing.py
=============
Saty's method in three Trading Types for every Dashboard ticker: MULTI-DAY,
SWING and POSITION. Information only — nothing here places an order.

Chakravarti, 2026-12-10: Swing on the daily chart, "whether we are ready to do
a CALL or PUT". 2026-12-12: *"on dashboard do SATY-MULTI-DAY, SATY-SWING,
SATY-POSITION all the 3 ones ... have TTD Squeeze row for MULTI DAY ... etc.
SATY-DAY does not make sense as its intra day"*, and *"i dont need any options
related data"* — so no option contract is looked up any more.
2026-12-16: *"change the Swing mode to Hourly chart bars ... Swing-hourly. as i
saw one of Saty videos. this is just informational anyway"* — Swing now reads
the same 1-hour bars as Multi-day (Saty's chart for Swing: 1h).
2026-12-20: *"change Swing mode to 4h bars & position mode should be 1D
bars"* — Swing now reads 4-hour bars, Position daily bars.

    mode       levels from                   chart bars (ribbon, trigger, TTM, PO)
    MULTI-DAY  last week's close, weekly ATR   1-hour (Schwab 30-min rolled up,
                                               regular hours, 9:30 10:30 ...)
               2026-12-22, stocks: 23/5 clock-hour bars and the anchor on
               last week's LAST EXTENDED price (MULTIDAY_EXT, see below)
    SWING      last month's close, monthly ATR 4-hour (the 1-hour bars rolled
                                               up: 9:30-13:30, 13:30-16:00;
                                               crypto: 00 04 08 ... UTC)
    POSITION   last quarter's close, quarterly daily
               ATR

COMBINED LINES (2026-12-20, SATY-Trades / SATY-Crypto only; study notes in
Documentation/SATY/SATY-ATR-PIVOT-OSCILLATOR.md — OUR framing, not Saty's rules):
    combo_line      ATR Levels + Pivot Ribbon + Phase Oscillator, one verdict
    combo_ttm_line  the same verdict plus the TTM Squeeze (energy / size)

THE SAME RULES AS THE SPX BOT, ONE OR MORE SIZES UP:
    trigger   a CLOSED chart bar past 23.6%
    ribbon    8/21/48 EMA on the chart bars, stacked 3 bars, fan >= 3% of ATR
    pullback  the last bar dipped to the 8 EMA (±10% ATR) and still closed past
    61.8%     past it = don't chase
    70%       over 70% of the period's ATR already used = LATE
    stop      a chart-bar close back through the anchor (the period's close)

The CALL / PUT read is the chart's alone. It does not know or care what is
held: a PUT READY on a stock you own is a chart warning, not a sell order.

States, most actionable first:
    READY     trigger + ribbon + fan + pulled back to the 8 EMA and held
    SETUP     trigger + ribbon + fan, waiting for the pullback (don't chase)
    LATE      would be READY / SETUP, but over 70% of the period's ATR is used
    EXTENDED  already past 61.8% — the easy part of the move is gone
    TRIGGER   past the trigger but the ribbon disagrees or is flat (chop)
    WAIT      inside the trigger box
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

import saty_levels as sl

FAN_MIN_ATR = 0.03           # as saty_engine
ATR_USED_MAX = 0.70          # as saty_engine: no new entry past 70% of ATR used
PULLBACK_TOL_ATR = 0.10      # as saty_engine

MODES = ("multiday", "swing", "position")
MODE_INFO = {
    "multiday": {"label": "SATY-MULTI-DAY", "bar": "1-hour", "short": "1h",
                 "period": "week", "anchor": "last week's close",
                 "pfx": "SatyMD_", "ttm": "TTMMD_", "code": "W"},
    "swing":    {"label": "SATY-SWING", "bar": "4-hour", "short": "4h",
                 "period": "month", "anchor": "last month's close",
                 "pfx": "Saty_", "ttm": "TTM_", "code": "M"},
    "position": {"label": "SATY-POSITION", "bar": "daily", "short": "D",
                 "period": "quarter", "anchor": "last quarter's close",
                 "pfx": "SatyPos_", "ttm": "TTMPos_", "code": "Q"},
}
FIELDS = ["State", "Side", "Close", "PC", "ATR", "Trig_Up", "Trig_Dn", "618_Up",
          "618_Dn", "Full_Up", "Full_Dn", "EMA8", "Used", "Why", "Asof",
          "PO", "PO_Comp", "PO_Div"]


def cols(mode: str) -> list[str]:
    return [MODE_INFO[mode]["pfx"] + f for f in FIELDS]


def ttm_cols(mode: str) -> list[str]:
    import ttm_squeeze
    p = MODE_INFO[mode]["ttm"]
    return [p + c[len("TTM_"):] for c in ttm_squeeze.COLS]


COLS = cols("swing")         # the Swing columns keep their 2026-12-10 names


def all_cols() -> list[str]:
    return [c for m in MODES for c in cols(m) + ttm_cols(m)]


def _bars(df: pd.DataFrame) -> list[dict]:
    return [{"t": pd.Timestamp(i).to_pydatetime(), "high": float(r["High"]),
             "low": float(r["Low"]), "close": float(r["Close"])}
            for i, r in df.iterrows()]


def _r(x: float):
    """2 decimals for prices >= 1, else 4 significant digits — a $0.004 coin
    rounded to cents reads "0.00 – 0.00"."""
    x = float(x)
    return round(x, 2) if abs(x) >= 1 else float(f"{x:.4g}")


def _f(x: float) -> str:
    return f"{_r(x):,.2f}" if abs(x) >= 1 else f"{_r(x):g}"


def weekly(daily: list[dict], now=None, crypto: bool = False) -> list[dict]:
    """Daily bars -> COMPLETED weekly bars (ISO weeks, Mon-Fri / Mon-Sun).

    The running week is dropped until it is over: Friday after the close for
    stocks, the end of Sunday (UTC) for crypto.
    """
    out, key = [], None
    for b in daily:
        k = b["t"].date().isocalendar()[:2]
        if k != key:
            out.append(dict(b))
            key = k
        else:
            o = out[-1]
            o["high"] = max(o["high"], b["high"])
            o["low"] = min(o["low"], b["low"])
            o["close"], o["t"] = b["close"], b["t"]
    if out and now is not None:
        last = out[-1]["t"].date().isocalendar()[:2]
        cur = now.date().isocalendar()[:2]
        if last == cur:
            done = (not crypto) and (now.weekday() >= 5 or (
                now.weekday() == 4 and (now.hour, now.minute) >= CLOSE_DONE))
            if not done:
                out = out[:-1]
    return out


def divergence(chart: list[dict], po: list, *, recent: int = 5,
               lookback: int = 40) -> str:
    """BEAR / BULL / "" — the current push against the previous one.

    BEAR: the highest high of the last `recent` bars tops the previous swing
    high (a bar higher than the 2 on each side, 6-`lookback` bars back) while
    the Phase Oscillator at the new high is LOWER than at the old one (and
    the old one was above 0). BULL is the mirror on lows. Saty's video reads
    it by eye; this is our stand-in, not his rule.
    """
    n = len(chart)
    if n < recent + 10 or len(po) != n:
        return ""

    def osc(i):
        return po[i]["osc"] if po[i] else None

    def check(key, top):
        better = (lambda a, b: a > b) if top else (lambda a, b: a < b)
        pick = max if top else min
        new_i = pick(range(n - recent, n), key=lambda i: chart[i][key])
        for i in range(n - recent - 1, max(n - lookback, 2) - 1, -1):
            if i + 2 >= n:
                continue
            v = chart[i][key]
            nb = [chart[j][key] for j in (i - 2, i - 1, i + 1, i + 2)]
            if all(better(v, x) or v == x for x in nb) and any(better(v, x) for x in nb):
                a, b = osc(i), osc(new_i)
                if a is None or b is None:
                    return False
                return (better(chart[new_i][key], v) and
                        (a > 0 and b < a if top else a < 0 and b > a))
        return False

    if check("high", True):
        return "BEAR"
    if check("low", False):
        return "BULL"
    return ""


def po_fields(chart: list[dict], P: str) -> dict:
    """Phase Oscillator on the mode's chart bars: value, compression, divergence."""
    import phase_oscillator as po
    try:
        s = po.series(chart)
        last = next((x for x in reversed(s) if x), None)
        if not last:
            return {}
        bars = list(chart)[-len(s):]
        return {P + "PO": round(last["osc"], 1), P + "PO_Comp": bool(last["compression"]),
                P + "PO_Div": divergence(bars, s)}
    except Exception:                                   # noqa: BLE001
        return {}


def to_4h(hourly: list[dict], crypto: bool = False) -> list[dict]:
    """COMPLETED 1-hour bars -> COMPLETED 4-hour bars.

    Stocks: TradingView's regular-hours 4h bars, 9:30-13:30 and 13:30-16:00.
    Crypto: UTC blocks 00 04 08 12 16 20. The last block is kept only once
    its final hour is in (12:30 / 15:30 ET, or hh+3 UTC).
    """
    out, key = [], None
    for b in hourly:
        t = b["t"]
        if crypto:
            k, last_h = (t.date(), t.hour // 4), (t.hour // 4) * 4 + 3
            is_last = t.hour == last_h
        else:
            m = t.hour * 60 + t.minute
            if not (OPEN_MIN <= m < CLOSE_MIN):
                continue
            blk = 0 if m < 13 * 60 + 30 else 1
            k = (t.date(), blk)
            is_last = m == (12 * 60 + 30 if blk == 0 else 15 * 60 + 30)
        if k != key:
            out.append({"t": t, "high": b["high"], "low": b["low"],
                        "close": b["close"], "_done": is_last})
            key = k
        else:
            o = out[-1]
            o["high"], o["low"] = max(o["high"], b["high"]), min(o["low"], b["low"])
            o["close"], o["_done"] = b["close"], o["_done"] or is_last
    if out and not out[-1]["_done"]:
        out = out[:-1]
    for o in out:
        o.pop("_done")
    return out


def trade_week(t) -> tuple:
    """The trading week a 23/5 bar belongs to: Sunday evening's overnight
    session (from 20:00 ET) opens the NEXT week, so Sunday counts forward."""
    from datetime import timedelta
    d = t.date() + timedelta(days=1) if t.weekday() == 6 else t.date()
    y, w, _ = d.isocalendar()
    return (y, w)


def evaluate(df: pd.DataFrame, mode: str = "swing", chart: list[dict] | None = None,
             now=None, crypto: bool = False, ext_anchor: bool = False) -> dict | None:
    """One ticker's state in one mode. `df` = COMPLETED daily bars (levels,
    and the daily chart for Position); `chart` = the 1-hour bars for
    Multi-day, the 4-hour bars for Swing. None without enough history. Keys
    carry the mode's prefix."""
    info = MODE_INFO[mode]
    P = info["pfx"]
    df = df.dropna(subset=["High", "Low", "Close"])
    daily = _bars(df)
    if mode == "position":
        chart = daily
    if not chart or len(chart) < 51 or len(daily) < 30:
        return None
    last = chart[-1]
    asof = last["t"].date()
    lv_asof = asof
    if ext_anchor and last["t"].weekday() == 6:      # Sunday night = next week
        from datetime import timedelta
        lv_asof = asof + timedelta(days=1)
    lv = sl.atr_levels(daily, mode=mode, asof=lv_asof, weekends=crypto)
    if lv is None:
        return None
    if ext_anchor:
        # MULTI-DAY on 23/5 bars: anchor on last week's LAST extended price
        # (Friday ~20:00 ET), not its 16:00 close. The weekly ATR stays.
        wk = trade_week(last["t"])
        before = [b for b in chart if trade_week(b["t"]) < wk]
        if before:
            pc = before[-1]["close"]
            lv = dict(lv, prev_close=pc,
                      levels={k: (pc + f * lv["atr"], pc - f * lv["atr"])
                              for k, f in sl.FIBS.items()})
    rib = sl.ribbon([b["close"] for b in chart])
    if rib is None:
        return None
    bar, period = info["bar"], info["period"]

    L, atr, pc = lv["levels"], lv["atr"], lv["prev_close"]
    c, lo, hi = last["close"], last["low"], last["high"]
    hourly = mode in ("multiday", "swing")
    stamp = (f"{last['t']:%Y-%m-%d %H:%M} ET" if hourly and not crypto
             else f"{last['t']:%Y-%m-%d %H:%M} UTC" if hourly
             else str(asof))
    if ext_anchor:
        stamp += " · 23/5 bars" + (", last close from the live quote" if last.get("q") else "")
    out = {P + "Close": _r(c), P + "PC": _r(pc), P + "ATR": _r(atr),
           P + "Trig_Up": _r(L["trigger"][0]), P + "Trig_Dn": _r(L["trigger"][1]),
           P + "618_Up": _r(L["mid"][0]), P + "618_Dn": _r(L["mid"][1]),
           P + "Full_Up": _r(L["full"][0]), P + "Full_Dn": _r(L["full"][1]),
           P + "EMA8": _r(rib["ema8"]), P + "Asof": stamp, P + "Side": ""}
    out.update(po_fields(chart, P))

    # ATR used = this period's high-low so far / the period's ATR — Saty's
    # "<Mode> Range ... is N% of ATR". 1-hour bars for the week, 4-hour for
    # the month (they include today), daily for the quarter.
    src = chart if hourly else daily
    if ext_anchor:
        key = trade_week(last["t"])
        cur = [b for b in src if trade_week(b["t"]) == key]
    else:
        key = sl._period_key(asof, info["code"])
        cur = [b for b in src if sl._period_key(b["t"].date(), info["code"]) == key]
    used = ((max(b["high"] for b in cur) - min(b["low"] for b in cur)) / atr
            if atr and cur else 0.0)
    out[P + "Used"] = round(used * 100)

    def done(state, why):
        out[P + "State"], out[P + "Why"] = state, why
        return out

    if L["trigger"][1] <= c <= L["trigger"][0]:
        return done("WAIT", f"inside the trigger box "
                            f"({_f(L['trigger'][1])} – {_f(L['trigger'][0])})")

    side = "CALL" if c > L["trigger"][0] else "PUT"
    up = side == "CALL"
    out[P + "Side"] = side
    trig = L["trigger"][0 if up else 1]
    word = "above" if up else "below"

    if (c >= L["mid"][0]) if up else (c <= L["mid"][1]):
        return done("EXTENDED", f"closed {_f(c)}, already past 61.8% "
                                f"({_f(L['mid'][0 if up else 1])}) — don't chase")

    stacked = rib["stable_bull"] if up else rib["stable_bear"]
    fanned = abs(rib["spread"]) >= FAN_MIN_ATR * atr
    if not (stacked and fanned):
        why = []
        if not stacked:
            why.append(f"ribbon not stacked {'up' if up else 'down'} for 3 {bar} bars")
        if not fanned:
            why.append(f"ribbon flat ({_f(abs(rib['spread']))} < "
                       f"{_f(FAN_MIN_ATR * atr)})")
        return done("TRIGGER", f"closed {word} {side.lower()} trigger {_f(trig)}, "
                               f"but {' and '.join(why)} — chop, no trade")

    if used > ATR_USED_MAX:
        return done("LATE", f"closed {word} trigger {_f(trig)}, ribbon stacked "
                            f"{'up' if up else 'down'} — but {used:.0%} of the "
                            f"{period}'s ATR is already used (limit "
                            f"{ATR_USED_MAX:.0%}). Late: skip a new entry")

    tol = PULLBACK_TOL_ATR * atr
    ema8 = rib["ema8"]
    touched = (lo <= ema8 + tol) if up else (hi >= ema8 - tol)
    holds = (c > trig) if up else (c < trig)
    if touched and holds:
        return done("READY", f"closed {_f(c)} {word} trigger {_f(trig)}, ribbon "
                             f"stacked {'up' if up else 'down'}, the last {bar} bar "
                             f"dipped to the 8 EMA {_f(ema8)} and held")
    return done("SETUP", f"closed {word} trigger {_f(trig)}, ribbon stacked "
                         f"— wait for a {bar} bar that dips to the 8 EMA "
                         f"{_f(ema8)} (±{_f(tol)}) and still closes {word} "
                         f"{_f(trig)}. Don't chase")


# Daily bars come from SCHWAB, the same feed as the SPX bots and the orders
# engine. Chakravarti, 2026-12-11: *"make sure all SATY bot, and this
# dashboard calcs all use Schwab api for getting the bars etc. and not
# yahoo"*. No Yahoo fallback: a ticker Schwab cannot price shows "no swing
# read" rather than a number from a different feed.
#
# A COMPLETED daily bar only changes once a day, while the signals job runs
# many times a day, so each ticker's bars are cached on disk and fetched at
# most twice per ET day: once during the day (bars up to yesterday) and once
# after 16:15 ET (today's close). That keeps ~140 tickers well inside
# Schwab's 120 requests/minute.
CACHE_DIR = Path(os.getenv("MYTRADING_STATE_DIR",
                           Path.home() / ".local" / "state" / "myTrading")) / "saty-daily"
HISTORY_YEARS = 5            # 15 completed quarters for a 14-quarter ATR (Position)
CLOSE_DONE = (16, 15)        # ET: today's daily bar counts as closed after this
PAUSE_S = 0.55               # between uncached Schwab calls (~110/min)


def _now_et():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York"))


def schwab_symbol(t: str) -> str | None:
    """Schwab's spelling, or None for what Schwab doesn't carry (crypto)."""
    t = str(t).upper().strip()
    if not t or t.endswith("-USD") or "=" in t:
        return None
    if t.startswith("^"):                      # ^SPX -> $SPX
        return "$" + t[1:]
    return t


def _cache_fresh(meta: dict, now) -> bool:
    if meta.get("day") != str(now.date()):
        return False
    if int(meta.get("years") or 3) < HISTORY_YEARS:   # cached before 5y (2026-12-12)
        return False
    after_close = (now.hour, now.minute) >= CLOSE_DONE
    return bool(meta.get("after_close")) or not after_close


def _frame(candles, now) -> pd.DataFrame:
    """Schwab candles -> High/Low/Close by ET date, COMPLETED sessions only."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    rows = {}
    for c in candles or []:
        d = datetime.fromtimestamp(c["datetime"] / 1000, et).date()
        rows[pd.Timestamp(d)] = (float(c["high"]), float(c["low"]),
                                 float(c["close"]))
    df = pd.DataFrame.from_dict(rows, orient="index",
                                columns=["High", "Low", "Close"]).sort_index()
    if len(df) and df.index[-1].date() >= now.date() and (
            now.hour, now.minute) < CLOSE_DONE:
        df = df.iloc[:-1]                      # today's live bar is not a close
    return df


def fetch_daily_many(tickers, log=print, client=None, now=None) -> dict[str, pd.DataFrame]:
    """Daily bars per ticker from Schwab price_history (cached, see above)."""
    import json
    import time
    now = now or _now_et()
    tks = sorted({str(t).upper() for t in tickers if t})
    out, raw, fetched, missing = {}, None, 0, []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for t in tks:
        sym = schwab_symbol(t)
        if sym is None:
            continue
        f = CACHE_DIR / f"{t.replace('/', '_')}.json"
        body = None
        try:
            cached = json.loads(f.read_text()) if f.exists() else None
            if cached and _cache_fresh(cached, now):
                body = cached
        except Exception:                               # noqa: BLE001
            body = None
        if body is None:
            if raw is None:
                if client is None:
                    import jobStocksSignals as job
                    client = job.get_schwab_client()
                from stocks_orders import _raw_client
                raw = _raw_client(client)
            if fetched:
                time.sleep(PAUSE_S)
            fetched += 1
            try:
                r = raw.price_history(sym, periodType="year", period=HISTORY_YEARS,
                                      frequencyType="daily", frequency=1,
                                      endDate=int(time.time() * 1000))
                js = r.json() if hasattr(r, "json") else r
                candles = (js or {}).get("candles") or []
            except Exception as e:                      # noqa: BLE001
                log(f"  SATY: Schwab daily bars failed for {t} ({type(e).__name__})")
                continue
            body = {"day": str(now.date()), "years": HISTORY_YEARS,
                    "after_close": (now.hour, now.minute) >= CLOSE_DONE,
                    "candles": candles}
            if candles:
                try:
                    f.write_text(json.dumps(body))
                except Exception:                       # noqa: BLE001
                    pass
        df = _frame(body.get("candles"), now)
        if len(df):
            out[t] = df
        else:
            missing.append(t)
    if missing:
        log(f"  SATY: no Schwab daily bars for {', '.join(missing[:12])}"
            + (" …" if len(missing) > 12 else ""))
    log(f"  SATY: daily bars from Schwab for {len(out)} ticker(s) "
        f"({fetched} fetched, {len(out) + len(missing) - fetched} from today's cache)")
    return out


# ── crypto: Yahoo, as the CRYPTO tab already is ─────────────────────────
# Chakravarti, 2026-12-11, on SATY-Crypto: *"these ok to get prices from
# whereever they are getting now"* — Schwab carries no crypto. Crypto trades
# 24/7, so a "daily close" is Yahoo's 00:00 UTC (4-5 PM PT) bar boundary;
# today's UTC bar is still live and is dropped. One download per UTC day,
# cached, because the Dashboard cycle runs many times a day.
def fetch_crypto_daily(tickers, log=print, now=None) -> dict[str, pd.DataFrame]:
    import json
    from datetime import datetime, timezone
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(timezone.utc).date()
    tks = sorted({str(t).upper() for t in tickers if t})
    if not tks:
        return {}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = CACHE_DIR / f"crypto5y-{today}.json"
    data = {}
    try:
        data = json.loads(f.read_text()) if f.exists() else {}
    except Exception:                                    # noqa: BLE001
        data = {}
    need = [t for t in tks if t not in data]
    if need:
        import yfinance as yf
        raw = yf.download(need, period="5y", interval="1d", auto_adjust=False,
                          group_by="ticker", progress=False, threads=True)
        for t in need:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = df[["High", "Low", "Close"]].dropna()
                data[t] = [[str(i.date()), float(r["High"]), float(r["Low"]),
                            float(r["Close"])] for i, r in df.iterrows()]
            except Exception:                            # noqa: BLE001
                data[t] = []
        for old in list(CACHE_DIR.glob("crypto-*.json")) + list(CACHE_DIR.glob("crypto5y-*.json")):
            if old != f:
                old.unlink(missing_ok=True)
        try:
            f.write_text(json.dumps(data))
        except Exception:                                # noqa: BLE001
            pass
    out, missing = {}, []
    for t in tks:
        rows = [r for r in data.get(t) or [] if r[0] < str(today)]
        if not rows:
            missing.append(t)
            continue
        out[t] = pd.DataFrame([r[1:] for r in rows], columns=["High", "Low", "Close"],
                              index=pd.to_datetime([r[0] for r in rows]))
    if missing:
        log(f"  SATY crypto: no Yahoo bars for {', '.join(missing[:12])}"
            + (" …" if len(missing) > 12 else ""))
    log(f"  SATY crypto: daily bars from Yahoo for {len(out)} ticker(s)"
        f" ({len(need)} downloaded)")
    return out


# ── 1-hour bars for MULTI-DAY and SWING ───────────────────────────────────────────
# Schwab has no 60-minute frequency (1, 5, 10, 15, 30), so 30-minute bars are
# rolled up into TradingView's regular-hours hours: 9:30, 10:30 ... 15:30
# (the last one is half an hour). Cached per ticker and refetched only once a
# new hourly bar has closed, so a signals cycle inside the same hour is free.
HOURLY_DAYS = 180            # Swing's 4-hour bars need it: ~250 of them
HOURLY_DAYS_FALLBACK = 60    # if Schwab refuses the longer window
OPEN_MIN, CLOSE_MIN = 9 * 60 + 30, 16 * 60


def _last_boundary(now):
    """The most recent moment an hourly bar closed (ET), weekdays only."""
    from datetime import timedelta
    d = now
    for _ in range(8):
        if d.weekday() < 5:
            marks = [m for m in list(range(OPEN_MIN + 60, CLOSE_MIN, 60)) + [CLOSE_MIN]
                     if d.date() < now.date() or m <= now.hour * 60 + now.minute]
            if marks:
                m = max(marks)
                return d.replace(hour=m // 60, minute=m % 60, second=0, microsecond=0)
        d = (d - timedelta(days=1)).replace(hour=23, minute=59)
    return now


def to_hourly(candles, now) -> list[dict]:
    """Schwab 30-min candles -> COMPLETED regular-hours 1-hour bars (ET)."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    groups = {}
    for c in candles or []:
        t = datetime.fromtimestamp(c["datetime"] / 1000, et)
        m = t.hour * 60 + t.minute
        if not (OPEN_MIN <= m < CLOSE_MIN):
            continue
        slot = (m - OPEN_MIN) // 60
        k = (t.date(), slot)
        g = groups.get(k)
        if g is None:
            start = t.replace(hour=0, minute=0, second=0, microsecond=0) + \
                timedelta(minutes=OPEN_MIN + 60 * slot)
            groups[k] = {"t": start, "high": float(c["high"]), "low": float(c["low"]),
                         "close": float(c["close"]), "_last": t}
        else:
            g["high"] = max(g["high"], float(c["high"]))
            g["low"] = min(g["low"], float(c["low"]))
            if t >= g["_last"]:
                g["close"], g["_last"] = float(c["close"]), t
    out = []
    for k in sorted(groups):
        g = groups.pop(k)
        g.pop("_last")
        start = g["t"]
        end_min = min(start.hour * 60 + start.minute + 60, CLOSE_MIN)
        end = start.replace(hour=end_min // 60, minute=end_min % 60)
        if end <= now:
            out.append(g)
    return out


# ── MULTI-DAY on 23/5 bars (2026-12-22) ─────────────────────────────────
# Chakravarti: "we are doing multi-day so actual ATR is 7 days at a time. so i
# feel its ok to take extended hrs" and "take last week extended hrs close".
# So MULTI-DAY reads clock-hour bars over the whole 23/5 session (pre-market,
# regular, after-hours, overnight 20:00-04:00 ET) and anchors on LAST WEEK'S
# LAST EXTENDED PRICE (Friday ~20:00 ET), with the weekly ATR unchanged.
# Swing and Position stay on regular hours. Not yet confirmed by Saty.
# Schwab's history carries finished overnight sessions but not the one in
# progress (probe_overnight.py, 2026-12-23 00:49 ET: last NIGHT bar Tue 03:30),
# so the hours it lacks are filled from the live "extended" quote, one close
# per hourly run, kept on disk (high = low = close).
MULTIDAY_EXT = os.getenv("SATY_MULTIDAY_EXT", "1") != "0"
NIGHT_KEEP_DAYS = 8


def _floor_hour(now):
    return now.replace(minute=0, second=0, microsecond=0)


def in_regular_hours(now) -> bool:
    m = now.hour * 60 + now.minute
    return now.weekday() < 5 and OPEN_MIN <= m < CLOSE_MIN


def to_hourly_ext(candles, now) -> list[dict]:
    """Schwab 30-min candles (extended hours included) -> COMPLETED clock-hour
    bars (ET) across the whole session: 04:00, 05:00 ... 23:00, 00:00 ..."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    groups = {}
    for c in candles or []:
        t = datetime.fromtimestamp(c["datetime"] / 1000, et)
        start = _floor_hour(t)
        g = groups.get(start)
        if g is None:
            groups[start] = {"t": start, "high": float(c["high"]), "low": float(c["low"]),
                             "close": float(c["close"]), "_last": t}
        else:
            g["high"] = max(g["high"], float(c["high"]))
            g["low"] = min(g["low"], float(c["low"]))
            if t >= g["_last"]:
                g["close"], g["_last"] = float(c["close"]), t
    out = []
    for start in sorted(groups):
        g = groups[start]
        g.pop("_last")
        if start + timedelta(hours=1) <= now:
            out.append(g)
    return out


def _extended_price(entry: dict, now, max_age_min: int = 30):
    """The live extended-session price from a raw Schwab quote, if fresh."""
    from datetime import datetime
    ex = (entry or {}).get("extended") or {}
    px, tt = ex.get("lastPrice"), ex.get("tradeTime")
    if not px or not tt:
        return None
    age = (now - datetime.fromtimestamp(tt / 1000, now.tzinfo)).total_seconds()
    return float(px) if 0 <= age <= max_age_min * 60 else None


NIGHT_WINDOW = (20 * 60, 9 * 60 + 30)   # ET: Schwab's history lacks the live night;
                                        # post-market (16-20) comes through live


def in_night_window(now) -> bool:
    """20:00-09:30 ET inside the 23/5 week (Sunday 20:00 to Friday 09:30)."""
    m, wd = now.hour * 60 + now.minute, now.weekday()
    if m >= NIGHT_WINDOW[0]:
        return wd in (6, 0, 1, 2, 3)          # Sun-Thu evenings
    if m < NIGHT_WINDOW[1]:
        return wd in (0, 1, 2, 3, 4)          # Mon-Fri early mornings
    return False


def _night_load(f: Path) -> dict:
    """{hour start iso: {"h", "l", "c"}}. Reads the 2026-12-22 format too
    (iso: close, plus a "_prov" list)."""
    import json
    try:
        raw = json.loads(f.read_text()) if f.exists() else {}
    except Exception:                                    # noqa: BLE001
        raw = {}
    out = {}
    for k, v in raw.items():
        if k.startswith("_"):
            continue
        if isinstance(v, (int, float)):
            v = {"h": v, "l": v, "c": v}
        if isinstance(v, dict) and {"h", "l", "c"} <= set(v):
            out[k] = v
    return out


def record_samples(quotes: dict, tickers, now, d: Path | None = None) -> int:
    """Store the live extended price per ticker in its hour's high/low/close.

    Called every few minutes overnight by night_sampler.py, and once by each
    hourly SATY run. The sample goes into the CURRENT hour; when the hour
    before has no sample at all and it is early in the hour (< :30), the
    price also stands in as that hour's close (first run of the night)."""
    import json
    from datetime import datetime, timedelta
    d = d or CACHE_DIR / "night"
    d.mkdir(parents=True, exist_ok=True)
    cur = _floor_hour(now)
    prev = cur - timedelta(hours=1)
    cutoff = now - timedelta(days=NIGHT_KEEP_DAYS)
    n = 0
    for t in tickers:
        px = _extended_price(quotes.get(schwab_symbol(t) or t) or quotes.get(t), now)
        if not px:
            continue
        f = d / f"{t.replace('/', '_')}.json"
        hours = _night_load(f)
        if not in_regular_hours(cur):
            h = hours.get(cur.isoformat())
            hours[cur.isoformat()] = ({"h": px, "l": px, "c": px} if h is None else
                                      {"h": max(h["h"], px), "l": min(h["l"], px), "c": px})
        if now.minute < 30 and prev.isoformat() not in hours and not in_regular_hours(prev):
            hours[prev.isoformat()] = {"h": px, "l": px, "c": px}
        hours = {k: v for k, v in hours.items() if datetime.fromisoformat(k) >= cutoff}
        try:
            f.write_text(json.dumps(hours))
            n += 1
        except Exception:                                # noqa: BLE001
            pass
    return n


def merge_night(ext: dict, now, log=print, d: Path | None = None) -> dict:
    """Add the COMPLETED hours Schwab's history lacks, from the stored
    samples. A real history bar for the same hour always wins."""
    from datetime import datetime, timedelta
    d = d or CACHE_DIR / "night"
    added = 0
    for t, bars in ext.items():
        hours = _night_load(d / f"{t.replace('/', '_')}.json")
        have = {b["t"] for b in bars}
        last = bars[-1]["t"] if bars else None
        extra = []
        for k, v in hours.items():
            s = datetime.fromisoformat(k)
            if s not in have and (last is None or s > last) and s + timedelta(hours=1) <= now:
                extra.append({"t": s, "high": v["h"], "low": v["l"], "close": v["c"], "q": True})
        if extra:
            ext[t] = sorted(bars + extra, key=lambda b: b["t"])
            added += len(extra)
    if added:
        log(f"  SATY: {added} overnight 1-hour bar(s) from live quotes "
            "(Schwab's history does not have the live night)")
    return ext


def night_fill(ext: dict, quotes: dict, now, log=print, d: Path | None = None) -> dict:
    """record_samples + merge_night: what each hourly SATY run does.
    2026-12-23: Schwab's price history (1- and 30-minute) has no bars for the
    overnight session in progress, while the quote's "extended" price is live
    (probe_overnight.py). So the night is built from quotes: night_sampler.py
    every 5 minutes, plus one sample per hourly run."""
    record_samples(quotes, list(ext), now, d=d)
    return merge_night(ext, now, log=log, d=d)


def fetch_hourly_many(tickers, log=print, client=None, now=None) -> dict[str, list]:
    """1-hour regular-hours bars per ticker from Schwab (see fetch_hourly_both)."""
    return fetch_hourly_both(tickers, log=log, client=client, now=now)[0]


def fetch_hourly_both(tickers, log=print, client=None, now=None):
    """({ticker: regular-hours 1-hour bars}, {ticker: 23/5 clock-hour bars}).

    One Schwab call per ticker, cached until the next bar closes. With
    MULTIDAY_EXT the call includes extended hours: the regular-hours bars are
    cut from the same candles (identical to before), the 23/5 ones are new."""
    import json
    import time
    from datetime import datetime, timedelta
    now = now or _now_et()
    ext_on = MULTIDAY_EXT
    boundary = _floor_hour(now) if ext_on else _last_boundary(now)
    d = CACHE_DIR / ("hourly-ext" if ext_on else "hourly")
    d.mkdir(parents=True, exist_ok=True)
    out, out_ext, raw, fetched, missing = {}, {}, None, 0, []
    for t in sorted({str(x).upper() for x in tickers if x}):
        sym = schwab_symbol(t)
        if sym is None:
            continue
        f = d / f"{t.replace('/', '_')}.json"
        body = None
        try:
            cached = json.loads(f.read_text()) if f.exists() else None
            if cached and datetime.fromisoformat(cached["fetched"]) >= boundary:
                body = cached
        except Exception:                               # noqa: BLE001
            body = None
        if body is None:
            if raw is None:
                if client is None:
                    import jobStocksSignals as job
                    client = job.get_schwab_client()
                from stocks_orders import _raw_client
                raw = _raw_client(client)
            if fetched:
                time.sleep(PAUSE_S)
            fetched += 1
            end = int(now.timestamp() * 1000)
            candles = []
            for kw in ({"startDate": int((now - timedelta(days=HOURLY_DAYS)).timestamp() * 1000)},
                       {"startDate": int((now - timedelta(days=HOURLY_DAYS_FALLBACK)).timestamp() * 1000)},
                       {"period": 10}):         # fallback: Schwab's max "day" period
                try:
                    r = raw.price_history(sym, periodType="day", frequencyType="minute",
                                          frequency=30, endDate=end,
                                          needExtendedHoursData=ext_on, **kw)
                    js = r.json() if hasattr(r, "json") else r
                    candles = (js or {}).get("candles") or []
                except Exception:                       # noqa: BLE001
                    candles = []
                if candles:
                    break
            body = {"fetched": now.isoformat(), "candles": candles}
            if candles:
                try:
                    f.write_text(json.dumps(body))
                except Exception:                       # noqa: BLE001
                    pass
        bars = to_hourly(body.get("candles"), now)
        if bars:
            out[t] = bars
        else:
            missing.append(t)
        if ext_on:
            xb = to_hourly_ext(body.get("candles"), now)
            if xb:
                out_ext[t] = xb
    if missing:
        log(f"  SATY: no Schwab 1-hour bars for {', '.join(missing[:12])}"
            + (" …" if len(missing) > 12 else ""))
    log(f"  SATY: 1-hour bars from Schwab for {len(out)} ticker(s) ({fetched} fetched)"
        + (" · MULTI-DAY on 23/5 bars" if ext_on else ""))
    return out, out_ext


def fetch_crypto_hourly(tickers, log=print, now=None) -> dict[str, list]:
    """Crypto 1-hour bars from Yahoo (24/7, UTC), cached per UTC hour."""
    import json
    from datetime import datetime, timedelta, timezone
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    tks = sorted({str(t).upper() for t in tickers if t})
    if not tks:
        return {}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = CACHE_DIR / f"crypto1h-{now:%Y%m%d%H}.json"
    data = {}
    try:
        data = json.loads(f.read_text()) if f.exists() else {}
    except Exception:                                    # noqa: BLE001
        data = {}
    need = [t for t in tks if t not in data]
    if need:
        import yfinance as yf
        raw = yf.download(need, period=f"{HOURLY_DAYS}d", interval="1h",
                          auto_adjust=False, group_by="ticker", progress=False,
                          threads=True)
        for t in need:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = df[["High", "Low", "Close"]].dropna()
                data[t] = [[pd.Timestamp(i).tz_convert("UTC").isoformat()
                            if pd.Timestamp(i).tzinfo else pd.Timestamp(i).isoformat(),
                            float(r["High"]), float(r["Low"]), float(r["Close"])]
                           for i, r in df.iterrows()]
            except Exception:                            # noqa: BLE001
                data[t] = []
        for old in CACHE_DIR.glob("crypto1h-*.json"):
            if old != f:
                old.unlink(missing_ok=True)
        try:
            f.write_text(json.dumps(data))
        except Exception:                                # noqa: BLE001
            pass
    out = {}
    for t in tks:
        bars = []
        for r in data.get(t) or []:
            ts = datetime.fromisoformat(r[0])
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if ts + timedelta(hours=1) <= now:          # the live hour is not a close
                bars.append({"t": ts, "high": r[1], "low": r[2], "close": r[3]})
        if bars:
            out[t] = bars
    log(f"  SATY crypto: 1-hour bars from Yahoo for {len(out)} ticker(s)")
    return out


# ── one table, all three modes + their TTM Squeeze ──────────────────────
def table_from(data: dict, log=print, hourly: dict | None = None, now=None,
               crypto: bool = False, hourly_ext: dict | None = None) -> pd.DataFrame:
    """hourly_ext (stocks, MULTIDAY_EXT): 23/5 bars for MULTI-DAY, which then
    also anchors on last week's last extended price. Swing keeps `hourly`."""
    import ttm_squeeze
    hourly = hourly or {}
    hourly_ext = hourly_ext or {}
    rows = []
    for t in sorted(set(data) | set(hourly)):
        df = data.get(t)
        row = {"Ticker": t}
        h1 = hourly.get(t) or []
        charts = {"multiday": hourly_ext.get(t) or h1,
                  "swing": to_4h(h1, crypto) if h1 else []}
        for mode in MODES:
            info = MODE_INFO[mode]
            chart = None
            try:
                if df is not None and len(df):
                    r = evaluate(df, mode, chart=charts.get(mode), now=now, crypto=crypto,
                                 ext_anchor=(mode == "multiday" and bool(hourly_ext.get(t))))
                    row.update(r or {})
            except Exception as e:                      # noqa: BLE001
                log(f"  SATY {mode}: {t} failed ({e})")
            # TTM Squeeze on the same chart bars. Its own try: a squeeze
            # failure must not cost the SATY read, nor the reverse.
            try:
                if mode in charts:
                    chart = charts[mode]
                elif df is not None and len(df):
                    chart = _bars(df.dropna(subset=["High", "Low", "Close"]))
                sq = ttm_squeeze.columns(chart or [], info["bar"])
                row.update({info["ttm"] + k[len("TTM_"):]: v for k, v in sq.items()})
            except Exception as e:                      # noqa: BLE001
                log(f"  TTM {mode}: {t} failed ({e})")
        if len(row) > 1:
            rows.append(row)
    return pd.DataFrame(rows, columns=["Ticker"] + all_cols())


def compute_crypto_table(tickers, log=print) -> pd.DataFrame:
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    daily = fetch_crypto_daily(tickers, log=log)
    try:
        hourly = fetch_crypto_hourly(tickers, log=log)
    except Exception as e:                               # noqa: BLE001
        log(f"  SATY crypto: 1-hour bars failed ({type(e).__name__}) — no MULTI-DAY / SWING")
        hourly = {}
    return table_from(daily, log=log, hourly=hourly, now=now, crypto=True)


def compute_table(tickers, log=print, client=None) -> pd.DataFrame:
    now = _now_et()
    daily = fetch_daily_many(tickers, log=log, client=client, now=now)
    try:
        hourly, ext = fetch_hourly_both(tickers, log=log, client=client, now=now)
    except Exception as e:                               # noqa: BLE001
        log(f"  SATY: 1-hour bars failed ({type(e).__name__}) — no MULTI-DAY / SWING this cycle")
        hourly, ext = {}, {}
    if ext and not in_regular_hours(now):
        try:
            import schwab_quotes
            if client is None:
                import jobStocksSignals as job
                client = job.get_schwab_client()
            syms = [schwab_symbol(t) or t for t in ext]
            ext = night_fill(ext, schwab_quotes.fetch_quotes(client, syms, log=log),
                             now, log=log)
        except Exception as e:                           # noqa: BLE001
            log(f"  SATY: overnight quote fill skipped ({type(e).__name__}: {e})")
    return table_from(daily, log=log, hourly=hourly, now=now, hourly_ext=ext)


def attach_saty_columns(df: pd.DataFrame, tickers, log_fn=print, client=None):
    """Merge the SATY + TTM columns (all three modes) onto the signals table."""
    if "Ticker" not in df.columns:
        return df, "SATY skipped: no Ticker column"
    tab = compute_table(tickers, log=log_fn, client=client)
    if tab.empty:
        return df, "SATY skipped: nothing computed"
    df = df.drop(columns=[c for c in all_cols() if c in df.columns])
    df = df.merge(tab, on="Ticker", how="left")
    parts = []
    for mode in MODES:
        n = tab[MODE_INFO[mode]["pfx"] + "State"].value_counts().to_dict()
        parts.append(f"{mode}: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))
    return df, "SATY " + " · ".join(parts)


# ── text for the Dashboard / SATY tabs ──────────────────────────────────
EMOJI = {"READY": "🟢", "SETUP": "🟡", "LATE": "🟠", "EXTENDED": "🟠", "TRIGGER": "⚪",
         "WAIT": "⚪"}


def _used(v):
    try:
        f = float(v)
        return None if f != f else int(f)
    except (TypeError, ValueError):
        return None


def _get(row, mode):
    P = MODE_INFO[mode]["pfx"]

    def g(k):
        v = row.get(P + k) if hasattr(row, "get") else None
        if v is None or (isinstance(v, float) and v != v):
            return None
        return v
    return g


def state_of(row, mode) -> str:
    s = str(_get(row, mode)("State") or "").strip()
    return "" if s.lower() == "nan" else s


def dashboard_lines(row, mode: str = "swing", crypto: bool = False) -> list[str]:
    """Text lines for one mode. `row` is a signals row (dict-like)."""
    info = MODE_INFO[mode]
    g = _get(row, mode)
    state = state_of(row, mode)
    if not state:
        return [f"— no {info['label'][5:].lower()} read (not enough "
                f"{info['bar']} history) —"]
    side = str(g("Side") or "").strip()
    head = f"{EMOJI.get(state, '')} {side + ' ' if side else ''}{state}".strip()
    lines = [f"{head}  ·  {info['bar']} bars  ·  {g('Why')}  (as of {g('Asof')})"]
    used = _used(g("Used"))
    anchor = info["anchor"]
    if "23/5" in str(g("Asof") or ""):
        anchor = "last week's last extended-hours price"
    lines.append(
        f"Levels: anchor {g('PC')} ({anchor}) · ATR {g('ATR')}"
        f"  ·  trigger {g('Trig_Up')} / {g('Trig_Dn')}  ·  61.8% "
        f"{g('618_Up')} / {g('618_Dn')}  ·  ±1 ATR {g('Full_Up')} / {g('Full_Dn')}"
        + (f"  ·  ATR used {used}%" if used is not None else ""))
    if state == "READY":
        up = side == "CALL"
        lines.append(
            f"{'Leans UP: buy / add' if up else 'Leans DOWN: trim / stay out'}  ·  "
            f"Stop: a {info['bar']} close {'below' if up else 'above'} {g('PC')}  ·  "
            f"Targets: 61.8% {g('618_Up' if up else '618_Dn')}, then ±1 ATR "
            f"{g('Full_Up' if up else 'Full_Dn')}")
    return lines


def ttm_line(row, mode: str) -> str:
    v = row.get(MODE_INFO[mode]["ttm"] + "Line") if hasattr(row, "get") else None
    s = "" if v is None else str(v)
    return "" if s.lower() == "nan" else s


def holding_hint(row, held_qty: float, mode: str = "swing") -> str:
    """What the chart read could mean for shares you already own.

    Chakravarti, 2026-12-10: *"if something is ready for PUT or CALL - in
    some ways i can use that to trim my position or in some case exit
    temporarily and get back when its CALL or buy some"*. The signal itself
    stays blind to holdings; this line is the only place they meet, and it
    is a suggestion to look, never an order.
    """
    info = MODE_INFO[mode]
    g = _get(row, mode)
    state = state_of(row, mode)
    side = str(g("Side") or "")
    if not held_qty or held_qty <= 0:
        return ""
    if side == "PUT" and state in ("READY", "SETUP"):
        return (f"You hold {held_qty:g}: chart leans DOWN — consider a trim or a "
                f"temporary exit of the non-core part; buy back when it turns "
                f"CALL (above {g('Trig_Up')}). Core / fenced shares: leave.")
    if state == "LATE":
        return (f"You hold {held_qty:g}: chart leans "
                f"{'DOWN' if side == 'PUT' else 'UP'} but {_used(g('Used'))}% "
                f"of the {info['period']}'s ATR is used — "
                + ("a trim now is late; the 61.8% level "
                   f"{g('618_Dn')} is close." if side == "PUT"
                   else "don't add here; it's a trim zone if it stalls."))
    if side == "PUT" and state == "EXTENDED":
        return (f"You hold {held_qty:g}: already past the 61.8% down level — "
                f"the drop is mostly done; trimming here is late.")
    if side == "CALL" and state == "READY":
        return (f"You hold {held_qty:g}: CALL READY — a place to add or buy back "
                f"shares, stop on a {info['bar']} close below {g('PC')}.")
    if side == "CALL" and state == "EXTENDED":
        return (f"You hold {held_qty:g}: past 61.8% up — a trim zone, not an add "
                f"zone (next: ±1 ATR {g('Full_Up')}).")
    return ""


# ── COMBINED verdicts (2026-12-20) ─────────────────────────────────────
# Chakravarti: "add 1 line as combined signal of ATR/Ribbon/Oscillator final
# signal ... CALL or PUT ready & some explanation" and "another combined one
# which adds the TTM Squeeze too". The order is the one in
# Documentation/SATY/SATY-ATR-PIVOT-OSCILLATOR.md: levels (where) -> ribbon
# (which way) -> Phase Oscillator (how strong / tiring). OUR framing until
# Saty says how he combines them; information only.
def _num(v):
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def combo(row, mode: str) -> dict | None:
    """{"key", "side", "text"} for ATR + Ribbon + Phase Oscillator, or None.

    key: GO (READY, all agree) / SETUP (all agree, wait for the 8 EMA dip) /
         CAUTION (READY or SETUP that the oscillator questions) / LATE /
         EXTENDED / CHOP / COIL (magenta) / WAIT
    """
    info = MODE_INFO[mode]
    g = _get(row, mode)
    state = state_of(row, mode)
    if not state:
        return None
    side = str(g("Side") or "").strip()
    up = side == "CALL"
    po = _num(g("PO"))
    comp = _truthy(g("PO_Comp"))
    div = str(g("PO_Div") or "").strip().upper()
    div = "" if div == "NAN" else div
    pot = f"PO {po:+.0f}" if po is not None else "PO —"
    against = (up and div == "BEAR") or (side == "PUT" and div == "BULL")
    dword = ("bearish divergence (price made a higher high, PO a lower high)"
             if div == "BEAR" else
             "bullish divergence (price made a lower low, PO a higher low)")

    def out(key, text):
        return {"key": key, "side": side, "text": text}

    if comp and state != "EXTENDED":
        lean = f" Levels + ribbon lean {side}." if state in ("READY", "SETUP") else ""
        return out("COIL", f"⚪ WAIT — compression (PO magenta, {pot}): energy is "
                           f"building; wait for the breakout and its colour.{lean}")
    if state == "WAIT":
        return out("WAIT", f"⚪ WAIT — inside the trigger box ({g('Trig_Dn')} – "
                           f"{g('Trig_Up')}); {pot}. Nothing to do until a "
                           f"{info['bar']} close outside it.")
    if state == "TRIGGER":
        return out("CHOP", f"⚪ NO TRADE — past the {side.lower()} trigger but the "
                           f"ribbon doesn't agree (chop); {pot}.")
    tired = f" {dword[0].upper()}{dword[1:]}: the move is tiring." if against else ""
    if state == "EXTENDED":
        return out("EXTENDED", f"🟠 DON'T CHASE {side} — already past 61.8% "
                               f"({g('618_Up' if up else '618_Dn')}); {pot}.{tired}"
                               + (" If you hold: trim zone / tighten the stop."
                                  if up else ""))
    if state == "LATE":
        return out("LATE", f"🟠 {side} LATE — {_used(g('Used'))}% of the "
                           f"{info['period']}'s ATR is used; {pot}. Skip a new "
                           f"entry.{tired}")
    # READY / SETUP: levels and ribbon agree — what does the oscillator say?
    stretched = po is not None and (po >= 61.8 if up else po <= -61.8)
    wrong = po is not None and (po < 0 if up else po > 0)
    colour = "green" if up else "red"
    if po is None:
        return out("CAUTION", f"🟡 {side} {state} — levels + ribbon agree, but no "
                              f"Phase Oscillator read: only 2 of 3 checked.")
    if against:
        return out("CAUTION", f"🟡 {side} {state}, but CAUTION — {dword}. Smaller "
                              f"size; stop to the 21 EMA instead of the 48.")
    if stretched:
        return out("CAUTION", f"🟡 {side} {state}, but STRETCHED — {pot} is beyond "
                              f"{'+' if up else '-'}61.8: don't chase, wait for a "
                              f"pullback to the 8 EMA {g('EMA8')}.")
    if wrong:
        return out("CAUTION", f"🟡 {side} {state}, but the PO doesn't confirm "
                              f"({pot}, not {colour}): wait for it to turn {colour}.")
    if state == "READY":
        return out("GO", f"🟢 {side} READY — all 3 agree: closed past the trigger, "
                         f"ribbon stacked {'up' if up else 'down'}, {pot} {colour} "
                         f"with no divergence. Stop: a {info['bar']} close "
                         f"{'below' if up else 'above'} {g('PC')}; target 61.8% "
                         f"{g('618_Up' if up else '618_Dn')}.")
    return out("SETUP", f"🟡 {side} SETUP — all 3 agree ({pot} {colour}); wait for "
                        f"a {info['bar']} bar that dips to the 8 EMA {g('EMA8')} "
                        f"and holds.")


def combo_line(row, mode: str) -> str:
    c = combo(row, mode)
    return c["text"] if c else ""


def combo_ttm(row, mode: str) -> tuple[int, str]:
    """combo() plus the TTM Squeeze: is energy stored (ON), released (FIRED),
    and is its momentum with the trade? The SPX bot already uses it the same
    way — for SIZE, not as a gate (SATY-KNOWLEDGE, 2026-12-12).

    Returns (rank, text). rank 1 = strongest ... 13 = no read; the SATY-Trades
    summary sorts on it (2026-12-24, our framing, not Saty's). The rank is set
    in the same branch as the text so the two can never disagree."""
    import ttm_squeeze
    c = combo(row, mode)
    if not c:
        return 13, ""
    T = MODE_INFO[mode]["ttm"]
    tg = (lambda k: row.get(T + k) if hasattr(row, "get") else None)
    st = str(tg("State") or "").strip().upper()
    if st not in ("ON", "FIRED", "OFF"):
        nr = {"GO": 3, "SETUP": 5, "CAUTION": 6, "LATE": 9, "EXTENDED": 10,
              "CHOP": 11}.get(c["key"], 12)
        return nr, c["text"].split(" — ")[0] + " · TTM: no read"
    tside = str(tg("Side") or "").strip().upper()          # BULL / BEAR
    mom = ttm_squeeze.MOMENTUM.get(str(tg("Color") or ""), "")
    fading = "fading" in mom
    dots = _used(tg("Dots")) or 0
    ago = _used(tg("Fired_Ago"))
    key, side = c["key"], c["side"]
    want = {"CALL": "BULL", "PUT": "BEAR"}.get(side, "")
    with_us = bool(want) and tside == want
    arrow = "up" if tside == "BULL" else "down"
    head = c["text"].split(" — ")[0]

    if key == "GO":
        if st == "FIRED" and with_us and not fading:
            return 1, (f"🟢🟢 STRONG {side} — all 4 agree: squeeze fired {arrow} "
                    f"{ago} bar(s) ago, momentum building. Full size (the SPX bot "
                    f"sizes up when the squeeze is on our side).")
        if st == "ON":
            return 2, (f"🟢 {side} READY + squeeze ON ({dots} red dots): energy stored; "
                    f"the histogram leans {tside} ({'with' if with_us else 'against'} "
                    f"us). A fire {arrow} would add push.")
        if not with_us:
            return 4, (f"🟡 {side} READY, but TTM momentum is {mom} (against us): "
                    f"smaller size.")
        if fading:
            return 4, (f"🟡 {side} READY, but TTM momentum is fading: near a "
                    f"take-profit zone; don't add size.")
        return 3, (f"🟢 {side} READY — TTM momentum {mom} agrees, no squeeze: "
                f"normal size.")
    if key in ("WAIT", "COIL"):
        if st == "ON":
            return 8, (f"⚪ WAIT — squeeze ON too ({dots} red dots): coiled. The "
                    f"histogram leans {tside}; watch for a close past the "
                    f"{'call' if tside == 'BULL' else 'put'} trigger that way.")
        if st == "FIRED":
            return 7, (f"👀 WATCH — squeeze fired {arrow} {ago} bar(s) ago: if a bar "
                    f"closes past the {'call' if tside == 'BULL' else 'put'} trigger "
                    f"with the ribbon, it becomes a setup.")
        return 12, f"{head} — no squeeze, TTM momentum {mom}: nothing building."
    if st == "ON":
        note = f"squeeze ON ({dots} red dots): energy building"
    elif st == "FIRED":
        note = (f"squeeze fired {arrow} {ago} bar(s) ago "
                f"({'supports it' if with_us else 'against it'})")
    else:
        note = "no squeeze"
    note += f", momentum {mom}" if mom else ""
    if fading and key in ("EXTENDED", "LATE") and with_us:
        note += " — take-profit zone"
    rank = {"SETUP": 5, "CAUTION": 6, "LATE": 9, "EXTENDED": 10}.get(c["key"], 11)
    return rank, f"{head} — {note}."


def combo_ttm_line(row, mode: str) -> str:
    return combo_ttm(row, mode)[1]


def strength(row, mode: str) -> int:
    """1 (strongest: all 4 agree) ... 13 (no read). See combo_ttm."""
    if not state_of(row, mode):
        return 13
    return combo_ttm(row, mode)[0]


STATE_TIER = {"READY": 0, "SETUP": 1}


def sort_key(row, mode: str) -> tuple[int, int]:
    """Summary order: the state first, then strength within it.

    Chakravarti, 2026-12-24: HYPE was CALL READY but its COMBINED read was
    "WAIT — compression", so it sorted among the WAITs. *"Shouldn't you put
    call ready after the put? ... the waits are later"* — every READY (call
    or put) on top, then SETUP, then the rest; strength orders each group."""
    st = state_of(row, mode)
    if not st:
        return (3, 13)
    return (STATE_TIER.get(st, 2), strength(row, mode))
