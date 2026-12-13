#!/usr/bin/env python3
"""
saty_swing.py
=============
Saty's method in SWING mode on a DAILY chart, for every Dashboard ticker.
Information only — nothing here places an order.

Chakravarti, 2026-12-10: *"run swing mode with Daily chart and tell me
whether we are ready to do a CALL or PUT and also give the STRIKE and premium
- for info for now. and what is stop loss."* Stops: *"make same as 0DTE
playbook"*. Universe: held + BETH + IO-FUND (the Dashboard blocks); option
prices looked up only for READY names.

THE SAME RULES AS THE SPX BOT, ONE SIZE UP:

    0DTE bot (saty_engine)            this module
    Day mode levels                   Swing mode levels (last month's close,
                                      monthly ATR)
    10-min bars                       daily bars
    trigger = 10-min CLOSE past       trigger = daily CLOSE past 23.6%
    ribbon 8/21/48 on 10-min          ribbon 8/21/48 on daily, stacked 3 bars
    fan >= 3% of ATR                  fan >= 3% of the (monthly) ATR
    pullback to 8 EMA, close holds    same, on the daily bar
    past 61.8% = don't chase          same
    stop: option -50% OR close back   stop: option -50% OR a DAILY close back
          through prev close                through last month's close
    strike: nearest ATM, 0DTE         strike: ~0.50 delta, 30-45 days out

The CALL / PUT read is the chart's alone. It does not know or care what is
held: a PUT READY on a stock you own is a chart warning, not a sell order.

States, most actionable first:
    READY     trigger + ribbon + fan + pulled back to the 8 EMA and held
    SETUP     trigger + ribbon + fan, waiting for the pullback (don't chase)
    LATE      would be READY / SETUP, but over 70% of the month's ATR is
              already used (the 0DTE bot's step 8, same limit). Added
              2026-12-11 so the sheet agrees with the chart's SATY Check box
    EXTENDED  already past 61.8% — the easy part of the move is gone
    TRIGGER   past the trigger but the ribbon disagrees or is flat (chop)
    WAIT      inside the trigger box
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

import saty_levels as sl

MODE = "swing"
FAN_MIN_ATR = 0.03           # as saty_engine
ATR_USED_MAX = 0.70          # as saty_engine: no new entry past 70% of ATR used
PULLBACK_TOL_ATR = 0.10      # as saty_engine
OPTION_STOP = 0.50           # as saty_engine: -50% on the option
TARGET_DELTA = 0.50          # ATM, as the 0DTE bot's nearest strike
DTE_LO, DTE_HI = 30, 45
DTE_WIDE = (21, 60)          # if nothing liquid in 30-45

COLS = ["Saty_State", "Saty_Side", "Saty_Close", "Saty_PC", "Saty_ATR",
        "Saty_Trig_Up", "Saty_Trig_Dn", "Saty_618_Up", "Saty_618_Dn",
        "Saty_Full_Up", "Saty_Full_Dn", "Saty_EMA8", "Saty_Used", "Saty_Why", "Saty_Asof"]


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


def evaluate(df: pd.DataFrame) -> dict | None:
    """One ticker's swing state from its daily bars (oldest -> newest, the
    last one being the most recent CLOSED session). None without history."""
    df = df.dropna(subset=["High", "Low", "Close"])
    if len(df) < 60:
        return None
    bars = _bars(df)
    last = bars[-1]
    lv = sl.atr_levels(bars, mode=MODE, asof=last["t"].date())
    if lv is None:
        return None
    rib = sl.ribbon([b["close"] for b in bars])
    if rib is None:
        return None

    L, atr, pc = lv["levels"], lv["atr"], lv["prev_close"]
    c, lo, hi = last["close"], last["low"], last["high"]
    out = {"Saty_Close": _r(c), "Saty_PC": _r(pc),
           "Saty_ATR": _r(atr),
           "Saty_Trig_Up": _r(L["trigger"][0]),
           "Saty_Trig_Dn": _r(L["trigger"][1]),
           "Saty_618_Up": _r(L["mid"][0]),
           "Saty_618_Dn": _r(L["mid"][1]),
           "Saty_Full_Up": _r(L["full"][0]),
           "Saty_Full_Dn": _r(L["full"][1]),
           "Saty_EMA8": _r(rib["ema8"]),
           "Saty_Asof": str(last["t"].date()), "Saty_Side": ""}

    # ATR used = this month's high-low so far / the monthly ATR — what Saty's
    # table calls "Swing Range ... is N% of ATR". Completed days only.
    ym = (last["t"].year, last["t"].month)
    month = [b for b in bars if (b["t"].year, b["t"].month) == ym]
    used = (max(b["high"] for b in month) - min(b["low"] for b in month)) / atr \
        if atr else 0.0
    out["Saty_Used"] = round(used * 100)

    if L["trigger"][1] <= c <= L["trigger"][0]:
        out.update(Saty_State="WAIT",
                   Saty_Why=f"inside the trigger box "
                            f"({_f(L['trigger'][1])} – {_f(L['trigger'][0])})")
        return out

    side = "CALL" if c > L["trigger"][0] else "PUT"
    up = side == "CALL"
    out["Saty_Side"] = side
    trig = L["trigger"][0 if up else 1]
    word = "above" if up else "below"

    if (c >= L["mid"][0]) if up else (c <= L["mid"][1]):
        out.update(Saty_State="EXTENDED",
                   Saty_Why=f"closed {_f(c)}, already past 61.8% "
                            f"({_f(L['mid'][0 if up else 1])}) — don't chase")
        return out

    stacked = rib["stable_bull"] if up else rib["stable_bear"]
    fanned = abs(rib["spread"]) >= FAN_MIN_ATR * atr
    if not (stacked and fanned):
        why = []
        if not stacked:
            why.append(f"ribbon not stacked {'up' if up else 'down'} for 3 days")
        if not fanned:
            why.append(f"ribbon flat ({_f(abs(rib['spread']))} < "
                       f"{_f(FAN_MIN_ATR * atr)})")
        out.update(Saty_State="TRIGGER",
                   Saty_Why=f"closed {word} {side.lower()} trigger {_f(trig)}, "
                            f"but {' and '.join(why)} — chop, no trade")
        return out

    if used > ATR_USED_MAX:
        out.update(Saty_State="LATE",
                   Saty_Why=f"closed {word} trigger {_f(trig)}, ribbon stacked "
                            f"{'up' if up else 'down'} — but {used:.0%} of the "
                            f"month's ATR is already used (limit "
                            f"{ATR_USED_MAX:.0%}). Late: skip a new entry")
        return out

    tol = PULLBACK_TOL_ATR * atr
    ema8 = rib["ema8"]
    touched = (lo <= ema8 + tol) if up else (hi >= ema8 - tol)
    holds = (c > trig) if up else (c < trig)
    if touched and holds:
        out.update(Saty_State="READY",
                   Saty_Why=f"closed {_f(c)} {word} trigger {_f(trig)}, ribbon "
                            f"stacked {'up' if up else 'down'}, today dipped to "
                            f"the 8 EMA {_f(ema8)} and held")
    else:
        out.update(Saty_State="SETUP",
                   Saty_Why=f"closed {word} trigger {_f(trig)}, ribbon stacked "
                            f"— wait for a daily bar that dips to the 8 EMA "
                            f"{_f(ema8)} (±{_f(tol)}) and still closes {word} "
                            f"{_f(trig)}. Don't chase")
    return out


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
HISTORY_YEARS = 3            # 15+ completed months for a 14-month ATR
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
            body = {"day": str(now.date()),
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
    f = CACHE_DIR / f"crypto-{today}.json"
    data = {}
    try:
        data = json.loads(f.read_text()) if f.exists() else {}
    except Exception:                                    # noqa: BLE001
        data = {}
    need = [t for t in tks if t not in data]
    if need:
        import yfinance as yf
        raw = yf.download(need, period="3y", interval="1d", auto_adjust=False,
                          group_by="ticker", progress=False, threads=True)
        for t in need:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = df[["High", "Low", "Close"]].dropna()
                data[t] = [[str(i.date()), float(r["High"]), float(r["Low"]),
                            float(r["Close"])] for i, r in df.iterrows()]
            except Exception:                            # noqa: BLE001
                data[t] = []
        for old in CACHE_DIR.glob("crypto-*.json"):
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


def table_from(data: dict, log=print) -> pd.DataFrame:
    import ttm_squeeze
    rows = []
    for t, df in data.items():
        try:
            r = evaluate(df)
        except Exception as e:                          # noqa: BLE001
            log(f"  SATY: {t} failed ({e})")
            r = None
        # TTM Squeeze on the same daily bars (2026-12-12). Its own try: a
        # squeeze failure must not cost the SATY read, nor the reverse — it
        # needs ~40 bars where Swing mode needs ~15 months.
        try:
            sq = ttm_squeeze.columns(_bars(df.dropna(subset=["High", "Low", "Close"])))
        except Exception as e:                          # noqa: BLE001
            log(f"  TTM: {t} failed ({e})")
            sq = {}
        if r or sq:
            rows.append({"Ticker": t, **(r or {}), **sq})
    return pd.DataFrame(rows, columns=["Ticker"] + COLS + ttm_squeeze.COLS)


def compute_crypto_table(tickers, log=print) -> pd.DataFrame:
    return table_from(fetch_crypto_daily(tickers, log=log), log=log)


def compute_table(tickers, log=print, client=None) -> pd.DataFrame:
    return table_from(fetch_daily_many(tickers, log=log, client=client), log=log)


def attach_saty_columns(df: pd.DataFrame, tickers, log_fn=print, client=None):
    """Merge the SATY columns onto the signals table (jobStocksSignals)."""
    if "Ticker" not in df.columns:
        return df, "SATY skipped: no Ticker column"
    tab = compute_table(tickers, log=log_fn, client=client)
    if tab.empty:
        return df, "SATY skipped: nothing computed"
    import ttm_squeeze
    df = df.drop(columns=[c for c in COLS + ttm_squeeze.COLS if c in df.columns])
    df = df.merge(tab, on="Ticker", how="left")
    n = tab["Saty_State"].value_counts().to_dict()
    sq = tab["TTM_State"].value_counts().to_dict()
    return df, ("SATY swing: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items()))
                + " · TTM squeeze: " + ", ".join(f"{k} {v}" for k, v in sorted(sq.items())))


# ───────────────────────────────────────────────────────── the option
def pick_option(chain: dict, side: str) -> dict | None:
    """The contract to BUY: liquid, ~0.50 delta, 30-45 days (21-60 if none).

    Not option_chain.pick(): that one chooses a contract to SELL and refuses
    anything in the money. Buying ATM wants the opposite filters.
    """
    import option_chain as oc
    r = "C" if side == "CALL" else "P"
    for lo, hi in ((DTE_LO, DTE_HI), DTE_WIDE):
        cands = [c for c in chain.get("contracts", [])
                 if c["right"] == r and lo <= c["dte"] <= hi
                 and c["delta"] is not None and oc._liquid(c)]
        if cands:
            return min(cands, key=lambda c: (abs(abs(c["delta"]) - TARGET_DELTA),
                                             abs(c["dte"] - 37), -(c["oi"] or 0)))
    return None


def option_line(c: dict) -> str:
    mid = (c["bid"] + c["ask"]) / 2.0
    stop = mid * (1 - OPTION_STOP)
    return (f"{c['expiry']} {c['strike']:g} {c['right']}  ·  {c['dte']} DTE  ·  "
            f"Δ {abs(c['delta']):.2f}  ·  bid {c['bid']:.2f} / ask {c['ask']:.2f}"
            f"  ·  mid ${mid:.2f} = ${mid * 100:,.0f}/contract  ·  "
            f"option stop ${stop:.2f} (-50%)")


EMOJI = {"READY": "🟢", "SETUP": "🟡", "LATE": "🟠", "EXTENDED": "🟠", "TRIGGER": "⚪",
         "WAIT": "⚪"}


def _used(v):
    try:
        f = float(v)
        return None if f != f else int(f)
    except (TypeError, ValueError):
        return None


def dashboard_lines(row, option: dict | None = None,
                    option_note: str = "", crypto: bool = False) -> list[str]:
    """Text lines for the Dashboard's SATY section. `row` is a signals row
    (dict-like) carrying the Saty_* columns."""
    g = (lambda k: row.get(k) if hasattr(row, "get") else None)
    state = str(g("Saty_State") or "").strip()
    if not state or state.lower() == "nan":
        return ["— no swing read (not enough daily history) —"]
    side = str(g("Saty_Side") or "").strip()
    if side.lower() == "nan":
        side = ""
    head = f"{EMOJI.get(state, '')} {side + ' ' if side else ''}{state}".strip()
    lines = [f"{head}  ·  Swing · daily  ·  {g('Saty_Why')}  "
             f"(as of {g('Saty_Asof')} close)"]
    lines.append(
        f"Levels: anchor {g('Saty_PC')} (last month's close) · ATR {g('Saty_ATR')}"
        f"  ·  trigger {g('Saty_Trig_Up')} / {g('Saty_Trig_Dn')}  ·  61.8% "
        f"{g('Saty_618_Up')} / {g('Saty_618_Dn')}  ·  ±1 ATR "
        f"{g('Saty_Full_Up')} / {g('Saty_Full_Dn')}"
        + (f"  ·  ATR used {_used(g('Saty_Used'))}%" if _used(g('Saty_Used')) is not None else ""))
    if state == "READY":
        up = side == "CALL"
        if crypto:                    # no listed options: buy / sell the coin
            lines.append(
                f"{'Buy' if up else 'Sell / stay out'}  ·  Stop: a daily close "
                f"{'below' if up else 'above'} {g('Saty_PC')}  ·  Targets: 61.8% "
                f"{g('Saty_618_Up' if up else 'Saty_618_Dn')}, then ±1 ATR "
                f"{g('Saty_Full_Up' if up else 'Saty_Full_Dn')}")
            return lines
        lines.append("Option: " + (option_line(option) if option
                                    else (option_note or "no liquid contract "
                                          "at ~0.50Δ, 21-60 days")))
        lines.append(
            f"Stop: option -50% OR a daily close {'below' if up else 'above'} "
            f"{g('Saty_PC')}  ·  Targets: 61.8% "
            f"{g('Saty_618_Up' if up else 'Saty_618_Dn')}, then ±1 ATR "
            f"{g('Saty_Full_Up' if up else 'Saty_Full_Dn')}")
    return lines


def holding_hint(row, held_qty: float) -> str:
    """What the chart read could mean for shares you already own.

    Chakravarti, 2026-12-10: *"if something is ready for PUT or CALL - in
    some ways i can use that to trim my position or in some case exit
    temporarily and get back when its CALL or buy some"*. The signal itself
    stays blind to holdings; this line is the only place they meet, and it
    is a suggestion to look, never an order.
    """
    g = (lambda k: row.get(k) if hasattr(row, "get") else None)
    state = str(g("Saty_State") or "")
    side = str(g("Saty_Side") or "")
    if not held_qty or held_qty <= 0:
        return ""
    if side == "PUT" and state in ("READY", "SETUP"):
        return (f"You hold {held_qty:g}: chart leans DOWN — consider a trim or a "
                f"temporary exit of the non-core part; buy back when it turns "
                f"CALL (above {g('Saty_Trig_Up')}). Core / fenced shares: leave.")
    if state == "LATE":
        return (f"You hold {held_qty:g}: chart leans "
                f"{'DOWN' if side == 'PUT' else 'UP'} but {_used(g('Saty_Used'))}% "
                f"of the month's ATR is used — "
                + ("a trim now is late; the 61.8% level "
                   f"{g('Saty_618_Dn')} is close." if side == "PUT"
                   else "don't add here; it's a trim zone if it stalls."))
    if side == "PUT" and state == "EXTENDED":
        return (f"You hold {held_qty:g}: already past the 61.8% down level — "
                f"the drop is mostly done; trimming here is late.")
    if side == "CALL" and state == "READY":
        return (f"You hold {held_qty:g}: CALL READY — a place to add or buy back "
                f"shares, stop on a daily close below {g('Saty_PC')}.")
    if side == "CALL" and state == "EXTENDED":
        return (f"You hold {held_qty:g}: past 61.8% up — a trim zone, not an add "
                f"zone (next: ±1 ATR {g('Saty_Full_Up')}).")
    return ""
