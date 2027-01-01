#!/usr/bin/env python3
"""
saty_crypto.py
==============
Saty ATR Levels, MULTIDAY mode, on a Hyperliquid perp. Paper here; live in
saty_crypto_live.py (OFF unless armed).

User, 2026-12-31: "Ok let's do multi day with 1 hr chart" for VIRTUAL-USDC on
Hyperliquid, "both 1X long or short", "Replace PUT to short 1x & Call to long
1x, & take profit at each fib level". Later a verb switches the Base VIRTUAL
bot (bots/bot.py) over to this one. THIS FILE PLACES NO ORDERS: it reads
Hyperliquid's PUBLIC candles. Real orders are saty_crypto_live.py, OFF unless
armed (crypto_saty live_on); it copies the paper position after each run.

THE RULES (Saty Multiday = weekly ATR on a 1-hour chart, V16/V24; the crypto
clock and the one-for-one mapping are OUR FRAMING):
  Levels   weekly ATR(14) on last week's close. A crypto week runs Monday
           00:00 UTC (4 PM PT Sunday) to the next; Hyperliquid's daily bars
           start at 00:00 UTC, weekends are real sessions.
  Entry    a 1-hour CLOSE past the trigger (23.6%) with the Pivot Ribbon
           stacked that way for 3 bars (close >= 8 >= 21 >= 48 EMA, or the
           mirror) and not already at 61.8%. LONG for the CALL side, SHORT
           for the PUT side, 1x, $NOTIONAL paper.
           Re-arms after a close back inside the trigger box.
  Exits    THIRDS, like the SPX bots: 1/3 at 50%, 1/3 at 61.8%, the runner
           at +/-1 ATR. The only stop: a 1-hour close through the 48 EMA.
           A new week = new levels: anything open is closed at the new
           week's first bar (our choice; Multiday holds are 1-2 days).
  Costs    taker fee FEE per side. Funding is NOT counted (logged as a gap).

Run once an hour by the ops poller (remote_ops.saty_crypto_autostart); each
run processes every closed 1-hour bar since the last one, so a missed hour
is caught up. Off switch: the `disabled` file (verb crypto_saty off).
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saty_levels as sl                                   # noqa: E402

UTC = timezone.utc
PT = ZoneInfo("America/Los_Angeles")
COIN = os.getenv("SATY_CRYPTO_COIN", "VIRTUAL")
NOTIONAL = float(os.getenv("SATY_CRYPTO_NOTIONAL", "1000"))
FEE = float(os.getenv("SATY_CRYPTO_FEE", "0.00045"))       # Hyperliquid base taker
MODE = "multiday"
HL_INFO = "https://api.hyperliquid.xyz/info"
STATE_BASE = Path(os.getenv("MYTRADING_STATE_DIR",
                            Path.home() / ".local" / "state" / "myTrading"))
STATE_DIR = STATE_BASE / f"saty-crypto-{COIN.lower()}"
UNITS = 3                                                  # thirds
COINS = ("VIRTUAL", "BTC", "ETH", "ZEC")                   # user 2026-12-31: + BTC, ETH, ZEC


def configure(coin: str):
    """One process per coin: its own state folder, journal tab and emails."""
    global COIN, STATE_DIR
    COIN = coin.upper()
    STATE_DIR = STATE_BASE / f"saty-crypto-{COIN.lower()}"
PLAN = ["half", "mid"]                                     # 50%, 61.8%; runner at full
NAMES = {"trigger": "trigger 23.6%", "half": "50%", "mid": "61.8%", "full": "1 ATR"}


# ── data ───────────────────────────────────────────────────────────────────
def _post(body: dict) -> list:
    req = urllib.request.Request(HL_INFO, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def candles(coin: str, interval: str, days: int, now: datetime, post=_post) -> list[dict]:
    """CLOSED Hyperliquid candles, oldest first: t = open time (UTC)."""
    end = int(now.timestamp() * 1000)
    raw = post({"type": "candleSnapshot", "req": {
        "coin": coin, "interval": interval,
        "startTime": end - days * 86_400_000, "endTime": end}})
    out = []
    for c in raw:
        if int(c["T"]) >= end:                             # still forming
            continue
        out.append({"t": datetime.fromtimestamp(int(c["t"]) / 1000, UTC),
                    "open": float(c["o"]), "high": float(c["h"]),
                    "low": float(c["l"]), "close": float(c["c"])})
    return out


def week_key(t: datetime) -> str:
    y, w, _ = t.astimezone(UTC).isocalendar()
    return f"{y}-W{w:02d}"


def week_levels(daily: list[dict], t: datetime) -> dict | None:
    """Weekly ATR levels for the week that contains t (anchored on the
    previous completed week)."""
    lv = sl.atr_levels([b for b in daily if b["t"] < t], mode=MODE,
                       asof=t.astimezone(UTC).date(), weekends=True)
    if lv:
        lv["week"] = week_key(t)
    return lv


# ── state ──────────────────────────────────────────────────────────────────
def load_state() -> dict:
    try:
        return json.loads((STATE_DIR / "state.json").read_text())
    except (OSError, ValueError):
        return {}


def save_state(s: dict):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_DIR / "state.tmp"
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(STATE_DIR / "state.json")


def _pnl(pos: dict, px: float, units: int) -> float:
    q = pos["qty"] / UNITS * units
    gross = (px - pos["entry"]) * q if pos["side"] == "LONG" else (pos["entry"] - px) * q
    return gross - FEE * px * q


# ── the rules ──────────────────────────────────────────────────────────────
def on_bar(s: dict, bar: dict, closes: list[float], lv: dict) -> list[dict]:
    """One CLOSED 1-hour bar. `closes` ends with this bar's close. Mutates s;
    returns events {kind, side, price, units, pnl, text}."""
    ev: list[dict] = []
    L = lv["levels"]
    wk = lv["week"]
    px = bar["close"]
    if s.get("week") != wk:
        pos = s.get("pos")
        if pos:
            p = _pnl(pos, bar["open"], pos["left"])
            pos["realized"] += p
            ev.append({"kind": "EXIT", "side": pos["side"], "price": bar["open"],
                       "units": pos["left"], "pnl": round(pos["realized"], 2),
                       "text": f"new week {wk}: closed the rest at the open "
                               f"{bar['open']:.6g} (new levels)"})
            s.setdefault("closed", []).append(_close(pos, bar, "WEEK RESET"))
            s["pos"] = None
        s.update(week=wk, armed={"LONG": True, "SHORT": True})
        ev.append({"kind": "LEVELS", "text": _levels_text(lv)})
    rib = sl.ribbon(closes)
    pos = s.get("pos")
    if pos:
        up = pos["side"] == "LONG"
        k = 0 if up else 1
        reach = bar["high"] if up else bar["low"]
        hit = (lambda lvl: reach >= L[lvl][0]) if up else (lambda lvl: reach <= L[lvl][1])
        while pos["sold_i"] < len(PLAN) and pos["left"] > 1 and hit(PLAN[pos["sold_i"]]):
            lvl = PLAN[pos["sold_i"]]
            at = L[lvl][k]
            p = _pnl(pos, at, 1)
            pos["realized"] += p
            pos["left"] -= 1
            pos["sold_i"] += 1
            ev.append({"kind": "SOLD", "side": pos["side"], "price": at, "units": 1,
                       "pnl": round(p, 2),
                       "text": f"sold 1/3 at {NAMES[lvl]} {at:.6g}"})
        how = None
        if hit("full"):
            how, at = "+1 ATR target" if up else "-1 ATR target", L["full"][k]
        elif rib and ((up and px < rib["ema48"]) or (not up and px > rib["ema48"])):
            how, at = "1-hour close through the 48 EMA", px
        if how:
            p = _pnl(pos, at, pos["left"])
            pos["realized"] += p
            ev.append({"kind": "EXIT", "side": pos["side"], "price": at,
                       "units": pos["left"], "pnl": round(pos["realized"], 2),
                       "text": f"{how}: sold the last {pos['left']}/3 at {at:.6g}"})
            s.setdefault("closed", []).append(_close(pos, bar, how))
            s["pos"] = None
        return ev
    # flat
    tu, td = L["trigger"]
    if td <= px <= tu:
        s["armed"] = {"LONG": True, "SHORT": True}
        return ev
    if rib is None:
        return ev
    side = None
    if px > tu and px < L["mid"][0] and rib["bull"] and rib["stable_bull"]:
        side = "LONG"
    elif px < td and px > L["mid"][1] and rib["bear"] and rib["stable_bear"]:
        side = "SHORT"
    if side and s.get("armed", {}).get(side, True):
        s.setdefault("armed", {})[side] = False
        s["pos"] = {"side": side, "entry": px, "qty": NOTIONAL / px,
                    "at": bar["t"].isoformat(), "week": wk, "left": UNITS, "sold_i": 0,
                    "realized": -FEE * NOTIONAL}
        ev.append({"kind": "ENTRY", "side": side, "price": px, "units": UNITS, "pnl": "",
                   "text": f"{side} 1x ${NOTIONAL:,.0f} at {px:.6g}: 1-hour close past the "
                           f"{'CALL' if side == 'LONG' else 'PUT'} trigger "
                           f"{(tu if side == 'LONG' else td):.6g}, ribbon stacked 3 bars "
                           f"(8 {rib['ema8']:.6g} / 21 {rib['ema21']:.6g} / 48 "
                           f"{rib['ema48']:.6g}). Stop: a close through the 48 EMA."})
    return ev


def _close(pos: dict, bar: dict, how: str) -> dict:
    return {"side": pos["side"], "entry": pos["entry"], "at": pos["at"],
            "out": bar["t"].isoformat(), "how": how, "pnl": round(pos["realized"], 2)}


def _levels_text(lv: dict) -> str:
    L = lv["levels"]
    return (f"{COIN} week {lv['week']} (Multiday): prev week close {lv['prev_close']:.6g}, "
            f"weekly ATR {lv['atr']:.6g}. LONG trigger {L['trigger'][0]:.6g} | 50% "
            f"{L['half'][0]:.6g} | 61.8% {L['mid'][0]:.6g} | +1 ATR {L['full'][0]:.6g}. "
            f"SHORT trigger {L['trigger'][1]:.6g} | 50% {L['half'][1]:.6g} | 61.8% "
            f"{L['mid'][1]:.6g} | -1 ATR {L['full'][1]:.6g}")


# ── one run ────────────────────────────────────────────────────────────────
def run(now: datetime | None = None, post=_post, journal=None, mail=None,
        log=print, live=None) -> list[dict]:
    now = now or datetime.now(UTC)
    if (STATE_DIR / "disabled").exists():
        log("OFF (crypto_saty on to start)")
        return []
    s = load_state()
    hourly = candles(COIN, "1h", 12, now, post)
    # ALL the daily history: Wilder's ATR seeds on the first 14 weeks, so a
    # short history gives a different number (VIRTUAL 2026-12-31: 200 days
    # 0.1065, 600 days 0.1198, all 751 days 0.1203).
    daily = candles(COIN, "1d", 2000, now, post)
    if len(hourly) < 60 or len(daily) < 120:
        log(f"not enough bars yet: {len(hourly)} hourly, {len(daily)} daily")
        return []
    last = s.get("last_bar")
    new = [i for i, b in enumerate(hourly) if last is None or b["t"].isoformat() > last]
    if last is None:
        new = new[-1:]                                     # first run: start now
    out, cache = [], {}
    for i in new:
        b = hourly[i]
        wk = week_key(b["t"])
        if wk not in cache:
            cache[wk] = week_levels(daily, b["t"])
        lv = cache[wk]
        if not lv:
            log(f"no weekly levels for {wk}")
            continue
        ev = on_bar(s, b, [x["close"] for x in hourly[:i + 1]], lv)
        s["last_bar"] = b["t"].isoformat()
        rib = sl.ribbon([x["close"] for x in hourly[:i + 1]])
        _journal_bar(journal, b, s, rib, lv)
        for e in ev:
            e["t"] = b["t"]
            log(f"{b['t']:%Y-%m-%d %H:%M} UTC {e['kind']}: {e['text']}")
            _journal_event(journal, e)
        out += ev
    save_state(s)
    live_lines: list[str] = []
    import saty_crypto_live as scl
    if scl.armed(STATE_DIR):
        try:
            cfg = scl.load_config(COIN)
            hl = live or scl.HL(cfg)
            live_lines = scl.reconcile(s, hourly[-1]["t"].isoformat(), COIN, hl,
                                       STATE_DIR, cfg, log=log)
        except Exception as e:                           # noqa: BLE001
            live_lines = [f"LIVE ERROR: {type(e).__name__}: {e}"]
            log(live_lines[0])
        for line in live_lines:
            if journal is not None:
                journal.row(tab(), _row(hourly[-1]["t"], "LIVE", detail=line))
    if journal is not None:
        n = journal.flush()
        log(f"journal: {n} rows")
    if (out or live_lines) and mail is not None:
        mail(s, out, live_lines)
    log(f"done: {len(new)} bar(s), {len(out)} event(s), position "
        f"{(s.get('pos') or {}).get('side', 'none')}")
    return out


# ── journal + mail ─────────────────────────────────────────────────────────
def tab() -> str:
    return f"CRYPTO {COIN} {datetime.now(UTC):%Y-%m}"


def _row(t: datetime, event, price="", side="", units="", pnl="", detail=""):
    return [t.strftime("%Y-%m-%d"), t.astimezone(PT).strftime("%m-%d %H:%M"),
            t.strftime("%H:%M"), event, round(price, 5) if price != "" else "",
            side, units, pnl, detail]


def _journal_bar(j, b, s, rib, lv):
    if j is None:
        return
    pos = s.get("pos")
    st = ("no ribbon" if rib is None else
          "stacked bull" if rib["bull"] else "stacked bear" if rib["bear"] else "mixed")
    j.row(tab(), _row(b["t"], "1h", b["close"], (pos or {}).get("side", ""),
                      (pos or {}).get("left", ""), "",
                      f"H {b['high']:.6g} L {b['low']:.6g}; ribbon {st}"
                      + (f", 48 EMA {rib['ema48']:.6g}" if rib else "")))


def _journal_event(j, e):
    if j is not None:
        j.row(tab(), _row(e["t"], e["kind"], e.get("price", ""), e.get("side", ""),
                          e.get("units", ""), e.get("pnl", ""), e["text"]))


def send_mail(s: dict, events: list[dict], live_lines: list[str] | None = None):
    import saty_mail
    import saty_crypto_live as scl
    is_live = scl.armed(STATE_DIR)
    wk = s.get("week", "")
    first = s.get("thread_week") != wk
    if first:
        s["thread_week"], s["thread"] = wk, saty_mail.new_thread_id()
    lines = [f"{e['t'].astimezone(PT):%a %m-%d %H:%M} PT ({e['t']:%H:%M} UTC) "
             f"{e['kind']}: {e['text']}" + (f"  P&L ${e['pnl']}" if e.get("pnl") != ""
                                             and e.get("pnl") is not None else "")
             for e in events]
    done = s.get("closed", [])
    wk_pnl = sum(c["pnl"] for c in done if week_key(datetime.fromisoformat(c["at"])) == wk)
    if live_lines:
        lines += [""] + live_lines
    lines += ["", f"Closed this week: {sum(1 for c in done if week_key(datetime.fromisoformat(c['at'])) == wk)}"
              f" trade(s), P&L ${wk_pnl:,.2f} (fees in, funding not counted)",
              f"All closed paper trades: {len(done)}, P&L ${sum(c['pnl'] for c in done):,.2f}",
              "", ("LIVE: real 1x orders on Hyperliquid follow the paper trade (sized by the "
                   "perps account value). " if is_live else "PAPER ONLY: no orders. ")
              + f"Saty Multiday (weekly ATR, 1-hour chart) on Hyperliquid {COIN} perp; "
              f"paper P&L on 1x ${NOTIONAL:,.0f}."]
    saty_mail.send(f"[from SATY TRADING - {COIN} MULTIDAY {'LIVE' if is_live else 'PAPER'}] week {wk}",
                   "\n".join(lines), thread_id=s["thread"], first=first)
    save_state(s)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--coin", default=COIN, choices=COINS)
    configure(ap.parse_args().coin)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    j = None
    try:
        import saty_journal
        j = saty_journal.Journal(f"CRYPTO {COIN}")
    except Exception as e:                               # noqa: BLE001
        print(f"journal off: {type(e).__name__}: {e}")
    print(f"=== {datetime.now(PT):%Y-%m-%d %H:%M} PT ===")
    run(journal=j, mail=send_mail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
