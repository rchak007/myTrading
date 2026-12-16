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

    mode       levels from                   chart bars (ribbon, trigger, TTM)
    MULTI-DAY  last week's close, weekly ATR   1-hour (Schwab 30-min rolled up,
                                               regular hours, 9:30 10:30 ...)
    SWING      last month's close, monthly ATR 1-hour (same bars as Multi-day;
                                               daily until 2026-12-16)
    POSITION   last quarter's close, quarterly weekly (built from daily)
               ATR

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
    "swing":    {"label": "SATY-SWING", "bar": "1-hour", "short": "1h",
                 "period": "month", "anchor": "last month's close",
                 "pfx": "Saty_", "ttm": "TTM_", "code": "M"},
    "position": {"label": "SATY-POSITION", "bar": "weekly", "short": "W",
                 "period": "quarter", "anchor": "last quarter's close",
                 "pfx": "SatyPos_", "ttm": "TTMPos_", "code": "Q"},
}
FIELDS = ["State", "Side", "Close", "PC", "ATR", "Trig_Up", "Trig_Dn", "618_Up",
          "618_Dn", "Full_Up", "Full_Dn", "EMA8", "Used", "Why", "Asof"]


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


def evaluate(df: pd.DataFrame, mode: str = "swing", chart: list[dict] | None = None,
             now=None, crypto: bool = False) -> dict | None:
    """One ticker's state in one mode. `df` = COMPLETED daily bars (levels,
    and the weekly chart for Position); `chart` = the 1-hour bars for
    Multi-day and Swing. None without enough history. Keys carry the mode's
    prefix."""
    info = MODE_INFO[mode]
    P = info["pfx"]
    df = df.dropna(subset=["High", "Low", "Close"])
    daily = _bars(df)
    if mode == "position":
        chart = weekly(daily, now, crypto)
    if not chart or len(chart) < 51 or len(daily) < 30:
        return None
    last = chart[-1]
    asof = last["t"].date()
    lv = sl.atr_levels(daily, mode=mode, asof=asof)
    if lv is None:
        return None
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
    out = {P + "Close": _r(c), P + "PC": _r(pc), P + "ATR": _r(atr),
           P + "Trig_Up": _r(L["trigger"][0]), P + "Trig_Dn": _r(L["trigger"][1]),
           P + "618_Up": _r(L["mid"][0]), P + "618_Dn": _r(L["mid"][1]),
           P + "Full_Up": _r(L["full"][0]), P + "Full_Dn": _r(L["full"][1]),
           P + "EMA8": _r(rib["ema8"]), P + "Asof": stamp, P + "Side": ""}

    # ATR used = this period's high-low so far / the period's ATR — Saty's
    # "<Mode> Range ... is N% of ATR". 1-hour bars for the week / month (they
    # include today; 60 days of them cover the month), daily for the quarter.
    src = chart if hourly else daily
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
HOURLY_DAYS = 60             # ~400 hourly bars: plenty for the 48 EMA to settle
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


def fetch_hourly_many(tickers, log=print, client=None, now=None) -> dict[str, list]:
    """1-hour bars per ticker from Schwab (cached until the next bar closes)."""
    import json
    import time
    from datetime import datetime, timedelta
    now = now or _now_et()
    boundary = _last_boundary(now)
    d = CACHE_DIR / "hourly"
    d.mkdir(parents=True, exist_ok=True)
    out, raw, fetched, missing = {}, None, 0, []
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
                       {"period": 10}):         # fallback: Schwab's max "day" period
                try:
                    r = raw.price_history(sym, periodType="day", frequencyType="minute",
                                          frequency=30, endDate=end,
                                          needExtendedHoursData=False, **kw)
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
    if missing:
        log(f"  SATY: no Schwab 1-hour bars for {', '.join(missing[:12])}"
            + (" …" if len(missing) > 12 else ""))
    log(f"  SATY: 1-hour bars from Schwab for {len(out)} ticker(s) ({fetched} fetched)")
    return out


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
               crypto: bool = False) -> pd.DataFrame:
    import ttm_squeeze
    hourly = hourly or {}
    rows = []
    for t in sorted(set(data) | set(hourly)):
        df = data.get(t)
        row = {"Ticker": t}
        for mode in MODES:
            info = MODE_INFO[mode]
            chart = None
            try:
                if df is not None and len(df):
                    r = evaluate(df, mode, chart=hourly.get(t), now=now, crypto=crypto)
                    row.update(r or {})
            except Exception as e:                      # noqa: BLE001
                log(f"  SATY {mode}: {t} failed ({e})")
            # TTM Squeeze on the same chart bars. Its own try: a squeeze
            # failure must not cost the SATY read, nor the reverse.
            try:
                if mode in ("multiday", "swing"):
                    chart = hourly.get(t)
                elif df is not None and len(df):
                    d = _bars(df.dropna(subset=["High", "Low", "Close"]))
                    chart = weekly(d, now, crypto)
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
        hourly = fetch_hourly_many(tickers, log=log, client=client, now=now)
    except Exception as e:                               # noqa: BLE001
        log(f"  SATY: 1-hour bars failed ({type(e).__name__}) — no MULTI-DAY / SWING this cycle")
        hourly = {}
    return table_from(daily, log=log, hourly=hourly, now=now)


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
    lines.append(
        f"Levels: anchor {g('PC')} ({info['anchor']}) · ATR {g('ATR')}"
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
