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
  Exits    QUARTERS (user 2027-01-01): 1/4 at 50%, 1/4 at 61.8%, 1/4 at
           +/-1 ATR; the last 1/4 is a RUNNER with no target. The only stop:
           a 1-hour close through the 48 EMA (it moves with the EMA every
           hour and sells everything still open). Positions opened before
           this change keep their 3 parts (pos["units"] missing = 3).
           A new week brings new levels but does NOT close an open trade
           (user 2027-01-01): it keeps the levels of the week it started
           in (pos["levels"]) and runs until the 48 EMA stop.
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
UNITS = 4                                                  # quarters (was thirds until 2027-01-01)
COINS = ("VIRTUAL", "BTC", "ETH", "ZEC")                   # user 2026-12-31: + BTC, ETH, ZEC


def configure(coin: str):
    """One process per coin: its own state folder, journal tab and emails."""
    global COIN, STATE_DIR
    COIN = coin.upper()
    STATE_DIR = STATE_BASE / f"saty-crypto-{COIN.lower()}"
PLAN = ["half", "mid", "full"]                             # 50%, 61.8%, 1 ATR; the last part runs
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


def _trade_levels(L: dict) -> dict:
    """The levels a trade sells at, kept with the trade so it can carry into a new week."""
    return {k: list(L[k]) for k in PLAN}


def parts(pos: dict) -> int:
    """How many parts this position was split into (3 before 2027-01-01, then 4)."""
    return int(pos.get("units", 3))


def _pnl(pos: dict, px: float, units: int) -> float:
    q = pos["qty"] / parts(pos) * units
    gross = (px - pos["entry"]) * q if pos["side"] == "LONG" else (pos["entry"] - px) * q
    return gross - FEE * px * q


def recross(s: dict, hourly: list[dict]) -> str | None:
    """The newest bar's time if the signal ALREADY holds a side (entered on an
    earlier bar) and this bar closed past that side's trigger again after the
    bar before closed back inside the box. Live uses it to join a signal it
    wasn't in (for example one that started before live was armed)."""
    pos, L = s.get("pos"), s.get("lv") or {}
    if not pos or len(hourly) < 2 or "trigger_dn" not in L:
        return None
    t = hourly[-1]["t"].isoformat()
    if pos.get("at") == t:
        return None                                      # a fresh entry, not a re-cross
    prev, now = hourly[-2]["close"], hourly[-1]["close"]
    if pos["side"] == "SHORT" and prev >= L["trigger_dn"] > now:
        return t
    if pos["side"] == "LONG" and prev <= L["trigger_up"] < now:
        return t
    return None


# ── the rules ──────────────────────────────────────────────────────────────
def on_bar(s: dict, bar: dict, closes: list[float], lv: dict) -> list[dict]:
    """One CLOSED 1-hour bar. `closes` ends with this bar's close. Mutates s;
    returns events {kind, side, price, units, pnl, text}."""
    ev: list[dict] = []
    L = lv["levels"]
    wk = lv["week"]
    px = bar["close"]
    pos = s.get("pos")
    if pos and "levels" not in pos and pos.get("week") == s.get("week") == wk:
        pos["levels"] = _trade_levels(L)                 # a trade saved before 2027-01-01
    if s.get("week") != wk:
        s.update(week=wk, armed={"LONG": True, "SHORT": True})
        ev.append({"kind": "LEVELS", "text": _levels_text(lv)})
        if pos:
            ev.append({"kind": "LEVELS", "text": f"the open {pos['side']} carries into {wk}: it "
                       f"keeps the levels of the week it started in and runs to the 48 EMA stop"})
    rib = sl.ribbon(closes)
    if pos:
        L = pos.get("levels") or L                       # the trade's own week's levels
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
                       "text": f"sold 1/{parts(pos)} at {NAMES[lvl]} {at:.6g}"
                               + (" - the rest is the runner (48 EMA stop)" if pos["left"] == 1 else "")})
        how = None
        if rib and ((up and px < rib["ema48"]) or (not up and px > rib["ema48"])):
            how, at = "1-hour close through the 48 EMA", px
        if how:
            p = _pnl(pos, at, pos["left"])
            pos["realized"] += p
            ev.append({"kind": "EXIT", "side": pos["side"], "price": at,
                       "units": pos["left"], "pnl": round(pos["realized"], 2),
                       "text": f"{how}: sold the last {pos['left']}/{parts(pos)} at {at:.6g}"})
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
                    "at": bar["t"].isoformat(), "week": wk, "units": UNITS, "left": UNITS, "sold_i": 0,
                    "realized": -FEE * NOTIONAL, "levels": _trade_levels(L)}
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
    if hourly:
        s["last_close"] = hourly[-1]["close"]
        lv = cache.get(week_key(hourly[-1]["t"])) or week_levels(daily, hourly[-1]["t"])
        if lv:
            L = lv["levels"]
            s["lv"] = {"trigger_up": L["trigger"][0], "trigger_dn": L["trigger"][1],
                       "full_up": L["full"][0], "full_dn": L["full"][1],
                       "prev_close": lv["prev_close"], "atr": lv["atr"]}
        s["recross"] = recross(s, hourly)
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
    """Queue this coin's news for the ONE combined email (digest). User
    2026-12-31: "I want 1 email ... nice summarized formats"."""
    box = _read_json(STATE_DIR / "outbox.json") or []
    box += [{"t": e["t"].isoformat(), "kind": e["kind"], "side": e.get("side", ""),
             "price": e.get("price", ""), "pnl": e.get("pnl", ""), "text": e["text"]}
            for e in events]
    box += [{"t": datetime.now(UTC).isoformat(timespec="seconds"), "kind": "LIVE",
             "text": x} for x in (live_lines or [])]
    _write_json(STATE_DIR / "outbox.json", box[-200:])


def _read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _write_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(p)


DAILY_HOUR_PT = 6                  # the daily summary, even with no news


def coin_view(coin: str, base: Path | None = None) -> dict:
    """Everything the email shows for one coin, from its files."""
    import saty_crypto_live as scl
    d = (base or STATE_BASE) / f"saty-crypto-{coin.lower()}"
    st = _read_json(d / "state.json") or {}
    lt = _read_json(d / "live.json") or {}
    armed = scl.armed(d)
    closed_live = [c for c in lt.get("closed", []) if c.get("pnl") is not None]
    wk = st.get("week", "")
    def in_week(c):
        try:
            return week_key(datetime.fromisoformat(c.get("out") or "")) == wk
        except ValueError:
            return False
    if armed:
        done = closed_live
    else:
        done = st.get("closed", [])
    return {"coin": coin, "live": armed, "week": wk, "price": st.get("last_close"),
            "lv": st.get("lv") or {}, "signal": st.get("pos"), "live_open": lt.get("open"),
            "week_pnl": round(sum(c["pnl"] for c in done if in_week(c)), 2),
            "week_n": sum(1 for c in done if in_week(c)),
            "all_pnl": round(sum(c["pnl"] for c in done), 2), "all_n": len(done),
            "wins": sum(1 for c in done if c["pnl"] > 0),
            "news": _read_json(d / "outbox.json") or [], "dir": d}


def _fmt(x) -> str:
    return f"{x:.6g}" if isinstance(x, (int, float)) else "-"


def _money(x) -> str:
    return f"${x:+,.2f}" if isinstance(x, (int, float)) else "-"


def _news_text(v: dict, n: dict) -> str:
    t = n.get("text", "")
    if v["live"]:                  # live coins: no paper-size wording
        t = t.replace(f"1x ${NOTIONAL:,.0f} ", "").replace(f" 1x ${NOTIONAL:,.0f}", "")
    return t


def render_digest(views: list[dict], now: datetime) -> tuple[str, str, str]:
    """(subject, text, html) for the one combined crypto email."""
    import html as H
    live = [v for v in views if v["live"]]
    other = [v for v in views if not v["live"]]
    wk = next((v["week"] for v in views if v["week"]), week_key(now))
    subject = f"[from SATY TRADING - CRYPTO LIVE] week {wk}"
    green, red, grey = "#137333", "#b3261e", "#5f6368"
    def col(x):
        return green if isinstance(x, (int, float)) and x > 0 else (
            red if isinstance(x, (int, float)) and x < 0 else grey)
    def pos_txt(v):
        lo = v["live_open"]
        if lo:
            return f"<b>{lo['side']}</b> {lo['sz']} ({lo.get('units', 3) - lo['sold']}/{lo.get('units', 3)} left)"
        return "flat"
    def sig_txt(v):
        p = v["signal"]
        return (f"{p['side']} from {_fmt(p['entry'])}, {p['left']}/{parts(p)} left" if p else "flat")
    def lv_txt(v):
        L = v["lv"]
        if not L:
            return "-"
        return (f"▲ {_fmt(L.get('trigger_up'))} → +1 ATR {_fmt(L.get('full_up'))}<br>"
                f"▼ {_fmt(L.get('trigger_dn'))} → −1 ATR {_fmt(L.get('full_dn'))}")
    th = ('style="text-align:left;padding:6px 8px;background:#263445;color:#fff;'
          'font-size:13px"')
    td = 'style="padding:6px 8px;border-bottom:1px solid #e0e0e0;font-size:13px;vertical-align:top"'
    rows = []
    for v in live:
        rows.append(
            f"<tr><td {td}><b>{v['coin']}</b></td><td {td}>{_fmt(v['price'])}</td>"
            f"<td {td}>{pos_txt(v)}</td><td {td}>{sig_txt(v)}</td><td {td}>{lv_txt(v)}</td>"
            f"<td {td} align=right><span style=\"color:{col(v['week_pnl'])}\"><b>"
            f"{_money(v['week_pnl'])}</b></span> ({v['week_n']})</td>"
            f"<td {td} align=right><span style=\"color:{col(v['all_pnl'])}\"><b>"
            f"{_money(v['all_pnl'])}</b></span> ({v['wins']}/{v['all_n']} won)</td></tr>")
    tot_w = sum(v["week_pnl"] for v in live)
    tot_a = sum(v["all_pnl"] for v in live)
    table = (f"<table style=\"border-collapse:collapse;font-family:Arial,sans-serif\">"
             f"<tr><th {th}>Coin</th><th {th}>Price</th><th {th}>LIVE position</th>"
             f"<th {th}>Bot signal</th><th {th}>This week's levels</th>"
             f"<th {th}>Week P&amp;L (trades)</th><th {th}>All LIVE P&amp;L</th></tr>"
             + "".join(rows) +
             f"<tr><td {td}><b>TOTAL</b></td><td {td}></td><td {td}></td><td {td}></td>"
             f"<td {td}></td><td {td} align=right><b style=\"color:{col(tot_w)}\">"
             f"{_money(tot_w)}</b></td><td {td} align=right><b style=\"color:{col(tot_a)}\">"
             f"{_money(tot_a)}</b></td></tr></table>")
    news = []
    for v in live:
        items = v["news"]
        if not items:
            continue
        li = "".join(
            f"<li><span style=\"color:{grey}\">"
            f"{datetime.fromisoformat(n['t']).astimezone(PT):%a %H:%M} PT</span> "
            f"<b>{H.escape(n['kind'])}</b> {H.escape(_news_text(v, n))}</li>"
            for n in items if n["kind"] != "LEVELS")
        lvls = [n for n in items if n["kind"] == "LEVELS"]
        if lvls:
            li += f"<li><b>NEW WEEK</b> {H.escape(_news_text(v, lvls[-1]))}</li>"
        news.append(f"<h3 style=\"margin:14px 0 4px;font-family:Arial\">{v['coin']}</h3>"
                    f"<ul style=\"margin:0;font-family:Arial;font-size:13px\">{li}</ul>")
    not_live = ""
    if other:
        not_live = ("<p style=\"font-family:Arial;font-size:12px;color:#5f6368\">Not live yet "
                    "(signal only): " + "; ".join(
                        f"{v['coin']} {sig_txt(v)}, paper {_money(v['all_pnl'])}" for v in other)
                    + "</p>")
    html = (f"<div style=\"font-family:Arial,sans-serif\"><h2 style=\"margin:0 0 6px\">"
            f"SATY crypto — LIVE on Hyperliquid</h2>"
            f"<p style=\"margin:0 0 10px;color:{grey};font-size:12px\">{now.astimezone(PT):%a %b %d, %I:%M %p} PT · "
            f"week {wk} (Monday 00:00 UTC = Sunday 4 PM PT) · 1x, weekly ATR levels, 1-hour bars</p>"
            + table + ("<h3 style=\"font-family:Arial;margin:16px 0 0\">What happened</h3>"
                       + "".join(news) if news else
                       "<p style=\"font-family:Arial;font-size:13px\">No trades since the last email.</p>")
            + not_live +
            "<p style=\"font-family:Arial;font-size:11px;color:#5f6368\">P&amp;L is from the real "
            "fills, fees in, funding not counted. Each trade: 1/4 sold at 50%, 1/4 at 61.8%, 1/4 at "
            "±1 ATR; the last 1/4 runs until a 1-hour close through the 48 EMA (it carries into a new week). Every trade is "
            "also in SATY-CRYPTO-TRADES.</p></div>")
    text = [f"SATY crypto LIVE - week {wk}", ""]
    for v in live:
        text.append(f"{v['coin']}: price {_fmt(v['price'])}, LIVE "
                    f"{pos_txt(v).replace('<b>', '').replace('</b>', '')}, signal {sig_txt(v)}, "
                    f"week {_money(v['week_pnl'])} ({v['week_n']}), all {_money(v['all_pnl'])}")
    text.append(f"TOTAL: week {_money(tot_w)}, all {_money(tot_a)}")
    for v in live:
        for n in v["news"]:
            text.append(f"  {v['coin']} {n['kind']}: {_news_text(v, n)}")
    return subject, "\n".join(text), html


def digest(now: datetime | None = None, send=None, log=print, base: Path | None = None,
           coins=COINS) -> bool:
    """ONE email for all coins: when a live coin has news, plus a summary each
    morning at 6 AM PT. Sent mail clears the outboxes."""
    now = now or datetime.now(UTC)
    if send is None:
        import saty_mail
        send = saty_mail.send
    base = base or STATE_BASE
    dfile = base / "saty-crypto-digest.json"
    dg = _read_json(dfile) or {}
    views = [coin_view(c, base) for c in coins]
    live = [v for v in views if v["live"]]
    if not live:
        for v in views:                                  # nobody live: nothing to send
            (v["dir"] / "outbox.json").unlink(missing_ok=True)
        return False
    today = now.astimezone(PT).strftime("%Y-%m-%d")
    daily = now.astimezone(PT).hour >= DAILY_HOUR_PT and dg.get("daily") != today
    if not any(v["news"] for v in live) and not daily:
        return False
    subject, text, html = render_digest(views, now)
    wk = subject.rsplit(" ", 1)[-1]
    import saty_mail
    first = dg.get("week") != wk
    if first:
        dg["week"], dg["thread"] = wk, saty_mail.new_thread_id()
    ok = send(subject, text, html=html, thread_id=dg["thread"], first=first)
    if ok:
        for v in views:
            (v["dir"] / "outbox.json").unlink(missing_ok=True)
        if daily:
            dg["daily"] = today
    elif first:
        dg.pop("week", None)
    _write_json(dfile, dg)
    log(f"digest: {'sent' if ok else 'NOT sent'} ({sum(len(v['news']) for v in live)} item(s))")
    return bool(ok)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--coin", default=COIN, choices=COINS)
    ap.add_argument("--digest", action="store_true", help="send the one combined email")
    a = ap.parse_args()
    if a.digest:
        digest()
        return 0
    configure(a.coin)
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
