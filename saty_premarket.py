#!/usr/bin/env python3
"""
saty_premarket.py — the overnight / pre-market read before the open, at Saty's time.

Chakravarti, 2026-12-24: *"pretty soon we need that for the preparation,
like for the pre-market preparation. We need to know what's going on ...
run something pre-market to see if by then the extended for the night at
least is given, and then in the pre-market we keep running and get the live
bars."*

Saty makes his SPY plan at about 8:10-8:15 AM ET (5:10-5:15 AM PT) on the
SPY 10-minute WITH extended hours (Video 19), and said of the overnight
read: "SPY 24H or ES is fine. I use SPY." (Discord, 2026-12-15).

WHAT SCHWAB GIVES (tests on Pi 1, 2026-12-15 and 12-23):
    /ES price history   LIVE all night, 18:00 ET -> now            -> primary
    SPY price history   only 16:00-20:00 and 07:00-09:30 ET, and the night in
                        progress is not published until it ends
    SPY live quote      live all night; night_sampler.py stores it every
                        5 min as hourly high/low/close                -> SPY 24H
So this reads all three, says how far each one reaches (the last bar's time
vs now: the "is it there yet?" check you asked for), and converts the
overnight high / low to SPX points:
    /ES  -> SPX: minus the basis at yesterday's 4 PM close (ES - SPX)
    SPY  -> SPX: times the SPX / SPY close ratio

THEN, against today's Day levels (yesterday's SPX close and daily ATR): where
the pre-market sits (inside the trigger box, past a trigger, past the Golden
Gate) and the two sides of a plan the way Saty draws them (V19): the level
to break each way and the next targets. LOG ONLY: it changes nothing the
bots do (our framing until the user decides).

WHEN: the ops poller runs it twice each weekday, 05:15 and 06:15 PT (8:15
and 9:15 ET, the second after the 8:30 ET news), and the `saty_premarket`
verb runs it on demand. Read-only: price history and quotes, no orders.

WHERE IT GOES (2026-12-24, user: "instead of email ... put it in the Saty
bot journal ... create an extra tab"): SATY-BOT-JOURNAL, no email.
    NIGHT YYYY-MM   one row per completed hour per source (/ES, SPY history,
                    SPY 24H samples): OHLC in its own price and in SPX points.
                    Each hour is written once (the 6:15 run adds the new ones).
    PRE YYYY-MM     the read: where the pre-market sits, both sides of the plan.
--email also mails the SATY list.

    .venv/bin/python saty_premarket.py            # run now -> journal
    .venv/bin/python saty_premarket.py --email    # ... and email it
    .venv/bin/python saty_premarket.py --print    # run now, print only
"""
from __future__ import annotations

import sys
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ET = ZoneInfo("America/New_York")
PT = ZoneInfo("America/Los_Angeles")
CLOSE, OPEN = dtime(16, 0), dtime(9, 30)
RUN_AT_PT = ("05:15", "06:15")           # 8:15 ET (Saty's plan) and 9:15 ET
ES = "/ES"


def _f(x, nd=2):
    return "—" if x is None else f"{x:,.{nd}f}"


def target_day(now: datetime):
    """The session this night leads into: today before the 4 PM ET close, else
    the next weekday (2026-12-28: an evening run read LAST night, Thu -> Mon)."""
    d = now.astimezone(ET).date()
    if now.astimezone(ET).time() >= CLOSE or d.weekday() >= 5:
        d += timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)
    return d


def window(bars: list[dict], prev_day, day) -> list[dict]:
    """Bars from yesterday's 16:00 ET up to today's 09:30 ET."""
    return [b for b in bars
            if (b["t"].date() == prev_day and b["t"].time() >= CLOSE)
            or (prev_day < b["t"].date() < day)
            or (b["t"].date() == day and b["t"].time() < OPEN)]


def coverage(bars: list[dict], now: datetime, bar_min: int) -> dict:
    """First / last bar, minutes behind now, and the hours covered (ET)."""
    if not bars:
        return {"n": 0}
    last_end = bars[-1]["t"] + timedelta(minutes=bar_min)
    hours = sorted({b["t"].strftime("%H") for b in bars})
    return {"n": len(bars), "first": bars[0]["t"], "last": bars[-1]["t"],
            "lag_min": max(0, int((now - last_end).total_seconds() // 60)),
            "hours": hours,
            "high": max(b["high"] for b in bars), "low": min(b["low"] for b in bars),
            "last_px": bars[-1]["close"]}


def es_basis(es: list[dict], spx_close: float, prev_day) -> float | None:
    """ES - SPX at yesterday's 4 PM: the last ES bar that STARTS before 16:00."""
    before = [b for b in es if b["t"].date() == prev_day and b["t"].time() < CLOSE]
    return (before[-1]["close"] - spx_close) if before else None


def night_samples(symbol: str, prev_day, day) -> list[dict]:
    """night_sampler.py's hourly SPY bars for the night (ET hour starts)."""
    try:
        import saty_swing as ss
        f = ss.CACHE_DIR / "night" / f"{symbol}.json"
        out = []
        for k, v in sorted(ss._night_load(f).items()):
            t = datetime.fromisoformat(k)
            t = t.astimezone(ET) if t.tzinfo else t.replace(tzinfo=ET)
            out.append({"t": t, "high": v["h"], "low": v["l"], "close": v["c"]})
        return window(out, prev_day, day)
    except Exception:                                    # noqa: BLE001
        return []


def hourly(bars: list[dict], now: datetime) -> list[dict]:
    """Roll bars up into ET clock hours; only hours that have ENDED."""
    out: dict = {}
    for b in bars:
        h = b["t"].replace(minute=0, second=0, microsecond=0)
        if h + timedelta(hours=1) > now:
            continue
        o = out.get(h)
        if o is None:
            out[h] = {"t": h, "open": b.get("open", b["close"]), "high": b["high"],
                      "low": b["low"], "close": b["close"], "n": 1}
        else:
            o.update(high=max(o["high"], b["high"]), low=min(o["low"], b["low"]),
                     close=b["close"], n=o["n"] + 1)
    return [out[k] for k in sorted(out)]


def where(px: float, lv: dict) -> str:
    """Where a price sits on today's Day levels."""
    L, pc = lv["levels"], lv["prev_close"]
    order = [("full", "+1 ATR"), ("786", "+78.6%"), ("mid", "+61.8% Golden Fib"),
             ("half", "+50%"), ("gg", "+38.2% Golden Gate"), ("trigger", "the CALL trigger")]
    for k, name in order:
        if px >= L[k][0]:
            return f"above {name} ({_f(L[k][0])})"
    for k, name in reversed(order):
        nm = name.replace("+", "−").replace("CALL", "PUT")
        if px <= L[k][1]:
            return f"below {nm} ({_f(L[k][1])})"
    side = "above" if px >= pc else "below"
    return (f"inside the trigger box ({_f(L['trigger'][1])} – {_f(L['trigger'][0])}), "
            f"{side} the previous close {_f(pc)}")


def ladder(lv: dict) -> list[tuple[str, float]]:
    """Every Day level with the previous close, low to high."""
    L, pc = lv["levels"], lv["prev_close"]
    names = {"trigger": "trigger", "gg": "38.2%", "half": "50%", "mid": "61.8%",
             "786": "78.6%", "full": "1 ATR"}
    out = [("previous close", pc)]
    for k, n in names.items():
        out.append((("CALL " + n) if k == "trigger" else ("+" + n), L[k][0]))
        out.append((("PUT " + n) if k == "trigger" else ("−" + n), L[k][1]))
    return sorted(out, key=lambda x: x[1])


def plan(px: float, lv: dict) -> list[str]:
    """Both sides, Saty-style (V19): the nearest level each way is the one to
    break and hold; the next levels are the targets. Past the CALL trigger,
    that makes 38.2% the upside break and the trigger the downside one, as in
    his 417C / 414P plan."""
    lad = ladder(lv)
    up = [x for x in lad if x[1] > px]
    dn = [x for x in reversed(lad) if x[1] < px]
    out = []
    for word, side in (("UP", up), ("DOWN", dn)):
        if not side:
            out.append(f"{word}: past ±1 ATR already: extensions only, no plan level.")
            continue
        tg = ", ".join(f"{n} {_f(v)}" for n, v in side[1:4]) or "extensions"
        out.append(f"{word}: break and hold {side[0][0]} {_f(side[0][1])} -> targets {tg}")
    out.append("Stop and reverse (Saty, V19): if the other side's level breaks, "
               "cut and take the other side. (Log only: the bots don't do this yet.)")
    return out


def read(mkt=None, now: datetime | None = None, log=print) -> dict:
    """Everything above as a dict plus text lines. Never raises."""
    import saty_bot as sb
    now = now or datetime.now(ET)
    day = target_day(now)
    out = {"at": now, "day": day, "lines": [], "ok": False}
    try:
        log("step: Schwab client")
        mkt = mkt or sb.Market()
        log("step: daily map (SPX, VIX)")
        lv, vix, last_day = sb.build_map(mkt, day)
        if not lv:
            out["lines"].append("Could not build today's map (no SPX daily bars).")
            return out
        prev = last_day
        spx_close = lv["prev_close"]
        log("step: /ES 5-min bars")
        es_all = mkt.candles(ES, minutes=5, days=5, ext=True)
        es = window(es_all, prev, day)
        basis = es_basis(es_all, spx_close, prev)
        log("step: SPY 1-min bars")
        spy = window(mkt.candles("SPY", minutes=1, days=5, ext=True), prev, day)
        spy_d = [b for b in mkt.candles("SPY", minutes=None, days=0) if b["t"].date() <= prev]
        ratio = (spx_close / spy_d[-1]["close"]) if spy_d else None
        log("step: SPY 24H samples")
        samples = night_samples("SPY", prev, day)
        ce, cs, cn = coverage(es, now, 5), coverage(spy, now, 1), coverage(samples, now, 60)
        L = out["lines"]
        L.append(f"{day:%a %b %d} Day levels: prev close {_f(spx_close)} ({prev:%a %b %d}), "
                 f"ATR {_f(lv['atr'])}. CALL trigger {_f(lv['levels']['trigger'][0])}, "
                 f"PUT trigger {_f(lv['levels']['trigger'][1])}. VIX {_f(vix)}.")
        L.append("")
        L.append("WHAT SCHWAB HAS (since yesterday 4 PM ET):")

        def src(name, c, conv, unit):
            if not c.get("n"):
                return f"  {name}: NOTHING for the night yet."
            hi, lo, last = (conv(c["high"]), conv(c["low"]), conv(c["last_px"])) \
                if conv else (None, None, None)
            return (f"  {name}: {c['n']} {unit} bars, {c['first']:%a %H:%M} → "
                    f"{c['last']:%a %H:%M} ET ({c['lag_min']} min behind now); hours "
                    f"{','.join(c['hours'])}. In SPX points: high {_f(hi)}, low {_f(lo)}, "
                    f"last {_f(last)}.")
        L.append(src("/ES futures", ce, (lambda x: x - basis) if basis is not None else None,
                     "5-min") + (f" (basis ES−SPX {_f(basis)})" if basis is not None else
                                 " (no 4 PM basis: can't convert)"))
        L.append(src("SPY history", cs, (lambda x: x * ratio) if ratio else None, "1-min"))
        L.append(src("SPY 24H samples (night_sampler)", cn,
                     (lambda x: x * ratio) if ratio else None, "1-hour"))
        # The best live read: /ES first, else SPY. (Our framing: Saty himself uses SPY 24H
        # and says ES is fine; we prefer /ES because Schwab's SPY night has gaps and bad ticks.)
        px = None
        if ce.get("n") and basis is not None:
            px, from_ = ce["last_px"] - basis, "/ES"
            hi, lo = ce["high"] - basis, ce["low"] - basis
        elif cs.get("n") and ratio:
            px, from_ = cs["last_px"] * ratio, "SPY"
            hi, lo = cs["high"] * ratio, cs["low"] * ratio
        if px is None:
            L.append("")
            L.append("No overnight price to read yet.")
            return out
        out.update(px=px, src=from_, on_high=hi, on_low=lo, basis=basis, vix=vix,
                   es=ce, spy=cs, samples=cn, ok=True)
        conv_es = (lambda x: x - basis) if basis is not None else None
        conv_spy = (lambda x: x * ratio) if ratio else None
        out["hours"] = ([("/ES", h, conv_es) for h in hourly(es, now)]
                        + [("SPY history", h, conv_spy) for h in hourly(spy, now)]
                        + [("SPY 24H samples", h, conv_spy) for h in samples
                           if h["t"] + timedelta(hours=1) <= now])
        L.append("")
        L.append(f"PRE-MARKET (from {from_}): SPX ≈ {_f(px)}, {where(px, lv)}. "
                 f"Overnight high {_f(hi)} (supply), low {_f(lo)} (demand).")
        L.append("PLAN, both sides (log only, our framing of Saty's V19 method):")
        L += ["  " + x for x in plan(px, lv)]
        # Saty's PREP for the 3m+Prep paper bot (saty_prep.py, 2026-12-28)
        try:
            import saty_prep
            prep = saty_prep.read(mkt, now, day)
            prep.update(px=round(px, 2), src=from_, on_high=round(hi, 2),
                        on_low=round(lo, 2), where=where(px, lv))
            out["prep"] = prep
            L += saty_prep.lines(prep)
        except Exception as e:                           # noqa: BLE001
            L.append(f"PREP: failed ({type(e).__name__}: {e})")
    except Exception as e:                               # noqa: BLE001
        out["lines"].append(f"Pre-market read failed: {type(e).__name__}: {e}")
        log(f"premarket read failed: {type(e).__name__}: {e}")
    return out


def written_path(day) -> Path:
    import saty_bot as sb
    return sb.STATE_BASE / "saty-pre" / f"night-written-{day.isoformat()}.json"


def night_rows(r: dict, done: set) -> list[list]:
    """NIGHT rows for hours not written yet (keys added to `done`)."""
    rows = []
    for src, h, conv in r.get("hours") or []:
        key = f"{src}|{h['t'].isoformat()}"
        if key in done:
            continue
        done.add(key)
        c = conv or (lambda x: "")
        rnd = lambda x: round(x, 2) if isinstance(x, float) else x
        # 24H samples have no open (2026-12-28: KeyError 'open' lost the whole write)
        px = [h.get(k) for k in ("open", "high", "low", "close")]
        rows.append([h["t"].date().isoformat(), h["t"].strftime("%H:00"),
                     h["t"].astimezone(PT).strftime("%H:00"), src,
                     *[rnd(x) if x is not None else "" for x in px],
                     *[rnd(c(x)) if x is not None else "" for x in px],
                     h.get("n", "")])
    return rows


def send(r: dict, log=print, email: bool = False) -> bool:
    """Write the journal's NIGHT and PRE tabs (and email, if asked)."""
    import json
    now = r["at"]
    pt = now.astimezone(PT)
    ok = False
    if email:
        try:
            import saty_mail
            ok = saty_mail.send(f"[SATY PRE-MARKET] {pt:%a %b %d} {pt:%I:%M %p} PT",
                                "\n".join(r["lines"]), log=log)
        except Exception as e:                           # noqa: BLE001
            log(f"premarket email failed: {type(e).__name__}: {e}")
    try:
        import saty_journal
        j = saty_journal.Journal("PRE", log=log)
        if j.on:
            wp = written_path(r.get("day") or now.date())
            try:
                done = set(json.loads(wp.read_text()))
            except (OSError, ValueError):
                done = set()
            rows = night_rows(r, done)
            for row in rows:
                j.row(f"NIGHT {now:%Y-%m}", row)
            if r.get("ok"):
                j.add(now, "PRE-MARKET", spx=r["px"],
                      detail=(f"from {r['src']}; overnight high {_f(r['on_high'])}, "
                              f"low {_f(r['on_low'])}; /ES {r['es'].get('n', 0)} bars "
                              f"({r['es'].get('lag_min', '—')} min behind), SPY "
                              f"{r['spy'].get('n', 0)} bars, SPY 24H "
                              f"{r['samples'].get('n', 0)} hours"))
            else:                       # 2026-12-28: a failed read wrote nothing at all
                for line in r["lines"] or ["Pre-market read failed (no detail)"]:
                    j.add(now, "ERROR", detail=line.strip())
            for line in r["lines"] if r.get("ok") else []:
                if line.strip().startswith(("PRE-MARKET", "UP:", "DOWN:", "No ", "PREP")):
                    j.add(now, "PLAN" if "UP:" in line or "DOWN:" in line else
                          "PREP" if line.strip().startswith("PREP") else "NOTE",
                          detail=line.strip())
            n = j.flush()
            if not j.pending.get(f"NIGHT {now:%Y-%m}"):      # written: remember
                wp.parent.mkdir(parents=True, exist_ok=True)
                wp.write_text(json.dumps(sorted(done)))
            ok = n > 0                       # True only when rows really landed
            log(f"journal: {n} rows written")
        else:
            log("journal is off (no saty_journal_id yet): nothing written")
    except Exception as e:                               # noqa: BLE001
        log(f"premarket journal failed: {type(e).__name__}: {e}")
    return ok


def main(argv=None) -> int:
    import faulthandler
    import signal
    faulthandler.enable()                       # a crash prints its traceback
    try:                                        # a timeout kill prints where it hung
        faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    except (AttributeError, ValueError):
        pass
    argv = argv or sys.argv[1:]
    print(f"started {datetime.now(PT):%Y-%m-%d %H:%M:%S} PT", flush=True)
    r = read(log=lambda m: print(m, flush=True))
    print("\n".join(r["lines"]))
    if "--print" not in argv:
        if r.get("prep"):                       # for the 3m+Prep paper bot
            try:
                import saty_prep
                print(f"prep saved: {saty_prep.save(r['prep'])}", flush=True)
            except Exception as e:              # noqa: BLE001
                print(f"prep save failed: {type(e).__name__}: {e}", flush=True)
        print("step: writing SATY-BOT-JOURNAL (NIGHT + PRE)", flush=True)
        wrote = send(r, email="--email" in argv)
        print(f"journal written: {wrote}", flush=True)
    print(f"finished {datetime.now(PT):%H:%M:%S} PT", flush=True)
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
