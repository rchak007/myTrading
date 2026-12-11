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
PULLBACK_TOL_ATR = 0.10      # as saty_engine
OPTION_STOP = 0.50           # as saty_engine: -50% on the option
TARGET_DELTA = 0.50          # ATM, as the 0DTE bot's nearest strike
DTE_LO, DTE_HI = 30, 45
DTE_WIDE = (21, 60)          # if nothing liquid in 30-45

COLS = ["Saty_State", "Saty_Side", "Saty_Close", "Saty_PC", "Saty_ATR",
        "Saty_Trig_Up", "Saty_Trig_Dn", "Saty_618_Up", "Saty_618_Dn",
        "Saty_Full_Up", "Saty_Full_Dn", "Saty_EMA8", "Saty_Why", "Saty_Asof"]


def _bars(df: pd.DataFrame) -> list[dict]:
    return [{"t": pd.Timestamp(i).to_pydatetime(), "high": float(r["High"]),
             "low": float(r["Low"]), "close": float(r["Close"])}
            for i, r in df.iterrows()]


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
    out = {"Saty_Close": round(c, 2), "Saty_PC": round(pc, 2),
           "Saty_ATR": round(atr, 2),
           "Saty_Trig_Up": round(L["trigger"][0], 2),
           "Saty_Trig_Dn": round(L["trigger"][1], 2),
           "Saty_618_Up": round(L["mid"][0], 2),
           "Saty_618_Dn": round(L["mid"][1], 2),
           "Saty_Full_Up": round(L["full"][0], 2),
           "Saty_Full_Dn": round(L["full"][1], 2),
           "Saty_EMA8": round(rib["ema8"], 2),
           "Saty_Asof": str(last["t"].date()), "Saty_Side": ""}

    if L["trigger"][1] <= c <= L["trigger"][0]:
        out.update(Saty_State="WAIT",
                   Saty_Why=f"inside the trigger box "
                            f"({L['trigger'][1]:.2f} – {L['trigger'][0]:.2f})")
        return out

    side = "CALL" if c > L["trigger"][0] else "PUT"
    up = side == "CALL"
    out["Saty_Side"] = side
    trig = L["trigger"][0 if up else 1]
    word = "above" if up else "below"

    if (c >= L["mid"][0]) if up else (c <= L["mid"][1]):
        out.update(Saty_State="EXTENDED",
                   Saty_Why=f"closed {c:.2f}, already past 61.8% "
                            f"({L['mid'][0 if up else 1]:.2f}) — don't chase")
        return out

    stacked = rib["stable_bull"] if up else rib["stable_bear"]
    fanned = abs(rib["spread"]) >= FAN_MIN_ATR * atr
    if not (stacked and fanned):
        why = []
        if not stacked:
            why.append(f"ribbon not stacked {'up' if up else 'down'} for 3 days")
        if not fanned:
            why.append(f"ribbon flat ({abs(rib['spread']):.2f} < "
                       f"{FAN_MIN_ATR * atr:.2f})")
        out.update(Saty_State="TRIGGER",
                   Saty_Why=f"closed {word} {side.lower()} trigger {trig:.2f}, "
                            f"but {' and '.join(why)} — chop, no trade")
        return out

    tol = PULLBACK_TOL_ATR * atr
    ema8 = rib["ema8"]
    touched = (lo <= ema8 + tol) if up else (hi >= ema8 - tol)
    holds = (c > trig) if up else (c < trig)
    if touched and holds:
        out.update(Saty_State="READY",
                   Saty_Why=f"closed {c:.2f} {word} trigger {trig:.2f}, ribbon "
                            f"stacked {'up' if up else 'down'}, today dipped to "
                            f"the 8 EMA {ema8:.2f} and held")
    else:
        out.update(Saty_State="SETUP",
                   Saty_Why=f"closed {word} trigger {trig:.2f}, ribbon stacked "
                            f"— wait for a daily bar that dips to the 8 EMA "
                            f"{ema8:.2f} (±{tol:.2f}) and still closes {word} "
                            f"{trig:.2f}. Don't chase")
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


def compute_table(tickers, log=print, client=None) -> pd.DataFrame:
    data = fetch_daily_many(tickers, log=log, client=client)
    rows = []
    for t, df in data.items():
        try:
            r = evaluate(df)
        except Exception as e:                          # noqa: BLE001
            log(f"  SATY: {t} failed ({e})")
            continue
        if r:
            rows.append({"Ticker": t, **r})
    return pd.DataFrame(rows, columns=["Ticker"] + COLS)


def attach_saty_columns(df: pd.DataFrame, tickers, log_fn=print, client=None):
    """Merge the SATY columns onto the signals table (jobStocksSignals)."""
    if "Ticker" not in df.columns:
        return df, "SATY skipped: no Ticker column"
    tab = compute_table(tickers, log=log_fn, client=client)
    if tab.empty:
        return df, "SATY skipped: nothing computed"
    df = df.drop(columns=[c for c in COLS if c in df.columns])
    df = df.merge(tab, on="Ticker", how="left")
    n = tab["Saty_State"].value_counts().to_dict()
    return df, "SATY swing: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items()))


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


EMOJI = {"READY": "🟢", "SETUP": "🟡", "EXTENDED": "🟠", "TRIGGER": "⚪",
         "WAIT": "⚪"}


def dashboard_lines(row, option: dict | None = None,
                    option_note: str = "") -> list[str]:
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
        f"{g('Saty_Full_Up')} / {g('Saty_Full_Dn')}")
    if state == "READY":
        up = side == "CALL"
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
