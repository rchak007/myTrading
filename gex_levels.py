#!/usr/bin/env python3
"""
gex_levels.py
=============
GEX (gamma exposure) by strike, from Schwab's option chain. READ-ONLY and
INFORMATIONAL: it is not part of the SATY bots and no rule uses it (user,
2026-12-17: "I'll see how it is and then verify with someone else who's
using it").

WHAT IT ESTIMATES. Market makers ("dealers") hedge the options they hold.
The usual free, naive model (the one most public GEX charts use) assumes
dealers are LONG the calls and SHORT the puts the public holds, so:

    GEX per strike ($ per 1% move) = gamma x open interest x 100 x S^2 x 0.01
    calls count +, puts count -

  * Positive total  -> dealer hedging leans against moves (calmer, "pinned").
  * Negative total  -> hedging chases moves (bigger swings).
  * Gamma flip      -> the SPX price where the total would cross zero
                       (gammas recomputed with Black-Scholes at each price,
                       using each contract's own implied vol from Schwab).
  * Call wall / put wall -> the strikes with the most call / put gamma.

KNOWN LIMITS (why paid services differ):
  * Open interest is last night's. Today's 0DTE buying and selling - a big
    share of SPX - is not in it.
  * "Dealers long calls, short puts" is an assumption; it is often wrong.
  * Rate and dividends are taken as 0 for the flip calculation.

    .venv/bin/python gex_levels.py            # $SPX, expiries in the next 30 days
    .venv/bin/python gex_levels.py SPY 14     # SPY, next 14 days
"""
from __future__ import annotations

import math
import sys
from datetime import date, datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
MIN_T = 1.0 / (365 * 24)            # never less than one hour to expiry


# ───────────────────────────────────────────────────────── pure maths
def bs_gamma(S: float, K: float, T: float, iv: float) -> float:
    """Black-Scholes gamma, r = q = 0. iv as a fraction (0.18)."""
    if S <= 0 or K <= 0 or T <= 0 or iv <= 0:
        return 0.0
    sd = iv * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * iv * iv * T) / sd
    return math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) / (S * sd)


def years_to_expiry(expiry: str, now: datetime) -> float:
    """Years from `now` to 4:00 PM ET on the expiry date, at least 1 hour."""
    end = datetime.combine(date.fromisoformat(expiry), dtime(16, 0), ET)
    return max((end - now).total_seconds() / (365 * 24 * 3600), MIN_T)


def _usable(c: dict) -> bool:
    return (c.get("strike") or 0) > 0 and (c.get("oi") or 0) > 0


def gex_by_strike(contracts, spot: float) -> dict:
    """{strike: {"call","put","net"}} in $ per 1% move, Schwab's own gammas."""
    out: dict = {}
    for c in contracts:
        if not _usable(c) or not c.get("gamma"):
            continue
        g = c["gamma"] * c["oi"] * 100 * spot * spot * 0.01
        row = out.setdefault(float(c["strike"]), {"call": 0.0, "put": 0.0})
        if c["right"] == "C":
            row["call"] += g
        else:
            row["put"] -= g
    for row in out.values():
        row["net"] = row["call"] + row["put"]
    return out


def total_gex_at(contracts, S: float, now: datetime) -> float:
    """Total GEX if the underlying were at S (gammas recomputed)."""
    tot = 0.0
    for c in contracts:
        if not _usable(c) or not c.get("iv"):
            continue
        g = bs_gamma(S, float(c["strike"]), years_to_expiry(c["expiry"], now),
                     c["iv"] / 100.0)
        g *= c["oi"] * 100 * S * S * 0.01
        tot += g if c["right"] == "C" else -g
    return tot


def gamma_flip(contracts, spot: float, now: datetime, *, span: float = 0.08,
               steps: int = 80) -> float | None:
    """Price nearest spot where total GEX changes sign, or None."""
    lo, hi = spot * (1 - span), spot * (1 + span)
    xs = [lo + (hi - lo) * i / steps for i in range(steps + 1)]
    ys = [total_gex_at(contracts, x, now) for x in xs]
    best = None
    for i in range(steps):
        a, b = ys[i], ys[i + 1]
        if a == 0 or (a < 0) != (b < 0):
            x = xs[i] if a == b else xs[i] + (xs[i + 1] - xs[i]) * a / (a - b)
            if best is None or abs(x - spot) < abs(best - spot):
                best = x
    return best


def summary(contracts, spot: float, now: datetime) -> dict:
    by = gex_by_strike(contracts, spot)
    total = sum(r["net"] for r in by.values())
    today = now.date().isoformat()
    zero = gex_by_strike([c for c in contracts if c["expiry"] == today], spot)
    return {
        "spot": spot,
        "by_strike": by,
        "total": total,
        "total_0dte": sum(r["net"] for r in zero.values()),
        "flip": gamma_flip(contracts, spot, now),
        "call_wall": max(by, key=lambda k: by[k]["call"]) if by else None,
        "put_wall": min(by, key=lambda k: by[k]["put"]) if by else None,
        "expiries": sorted({c["expiry"] for c in contracts if _usable(c)}),
    }


def _b(x: float) -> str:
    return f"{'+' if x >= 0 else '-'}${abs(x) / 1e9:.2f}B"


def report(sym: str, s: dict, *, top: int = 12) -> str:
    """Text table. The summary comes LAST: the ops sheet keeps the tail."""
    by, spot = s["by_strike"], s["spot"]
    lines = [f"Top {top} strikes by size of net GEX (dollars per 1% move):",
             f"{'strike':>8} {'calls':>9} {'puts':>9} {'net':>9}"]
    for k in sorted(sorted(by, key=lambda k: -abs(by[k]["net"]))[:top]):
        r = by[k]
        mark = "  <- spot" if abs(k - spot) == min(abs(x - spot) for x in by) else ""
        lines.append(f"{k:>8.0f} {_b(r['call']):>9} {_b(r['put']):>9} "
                     f"{_b(r['net']):>9}{mark}")
    exp = s["expiries"]
    regime = ("POSITIVE - dealer hedging tends to calm moves / pin strikes"
              if s["total"] >= 0 else
              "NEGATIVE - dealer hedging tends to make moves bigger")
    flip = s["flip"]
    side = ("" if flip is None else
            f" (spot is {'ABOVE' if spot >= flip else 'BELOW'} it)")
    lines += [
        "",
        f"GEX (gamma exposure) - {sym} - naive estimate, informational only",
        f"Spot {spot:.2f} | expiries {exp[0] if exp else '-'} to "
        f"{exp[-1] if exp else '-'} ({len(exp)})",
        f"Total net GEX : {_b(s['total'])} per 1% move -> {regime}",
        f"  of it 0DTE  : {_b(s['total_0dte'])}",
        f"Gamma flip    : {('%.0f' % flip) if flip else 'not found within 8%'}{side}",
        f"Call wall     : {s['call_wall']:.0f}" if s["call_wall"] else "Call wall: -",
        f"Put wall      : {s['put_wall']:.0f}" if s["put_wall"] else "Put wall: -",
        "Limits: open interest is last night's (today's 0DTE trades not in it);",
        "assumes dealers long calls / short puts. Paid services model flow.",
    ]
    return "\n".join(lines)


# ───────────────────────────────────────────────────────── Schwab
def fetch(sym: str, days: int, strikes: int) -> dict:
    """One chain call. A strike window keeps the SPX response small enough
    for Schwab to answer (all strikes x 20+ daily expiries is huge)."""
    import jobStocksSignals as job
    import option_chain as oc
    from stocks_orders import _raw_client
    raw = _raw_client(job.get_schwab_client())
    frm = date.today()
    kw = dict(contractType="ALL", strikeCount=strikes,
              includeUnderlyingQuote=True, fromDate=frm.isoformat(),
              toDate=(frm + timedelta(days=days)).isoformat())
    last = None
    for name in ("option_chains", "option_chain", "optionChains", "chains"):
        fn = getattr(raw, name, None)
        if not callable(fn):
            continue
        for attempt in range(3):
            try:
                r = fn(sym, **kw)
                body = r.json() if hasattr(r, "json") else r
                chain = oc.parse_chain(body or {})
                if chain["contracts"] and chain["price"]:
                    return chain
                last = f"empty chain (status {(body or {}).get('status')})"
            except Exception as e:                       # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
            import time
            time.sleep(3)
        break
    raise SystemExit(f"Schwab option chain for {sym} failed: {last}")


def main(argv) -> int:
    try:
        from pathlib import Path
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass
    sym = (argv[0] if argv else "SPX").upper()
    if sym in ("SPX", "SPXW", "NDX", "RUT", "VIX"):
        sym = "$" + sym
    days = int(argv[1]) if len(argv) > 1 else 30
    strikes = 160 if sym.startswith("$") else 80
    chain = fetch(sym, days, strikes)
    now = datetime.now(ET)
    s = summary(chain["contracts"], float(chain["price"]), now)
    print(f"{len(chain['contracts'])} contracts from Schwab at "
          f"{now:%Y-%m-%d %H:%M} ET\n")
    print(report(sym.lstrip("$"), s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
