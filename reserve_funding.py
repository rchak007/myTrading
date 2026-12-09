#!/usr/bin/env python3
"""
reserve_funding.py
==================
Spend a ticker's reserve when part of it is PARKED in another stock.

Chakravarti, 2026-12-08: *"i need to lets say buy after HH HL for VST but i
have SPY parked and some cash too. So then we need to sell SPY first and then
wait for that to complete and then with all the cash trigger BUY of VST ...
I also want to say buy with 50% of parked/cash or $ amount specified - so then
dont buy all reserved. Also use cash first and then SPY parked."*

THE RESERVE IS CASH + PARCELS. Buying the vehicle (SPY) is a SKIP_BUY in the
reserve ledger - SPY is not fenced - so VST's balance keeps the money that went
into SPY. The real cash part is therefore

    cash = reserve balance - what the parked shares COST

Cost is the parcel's Cash_At_Park when `park` recorded one, otherwise today's
price (the best estimate we have). So DO NOT `withdraw` the parked amount by
hand any more: it would be subtracted twice and the bot would under-spend.

THE PLAN, when a BUY row fires with Qty RESERVE / 50% / $600:
    total   = cash + parked shares at today's price
    budget  = total, or that % of it, or the $ amount (refused above total)
    budget <= cash   buy now from cash; the parked shares are not touched
    otherwise        sell just enough WHOLE parked shares to cover the gap,
                     wait for that sale to FILL, unpark them, then buy with
                     min(budget, the cash that is now really there)

After the sale the reserve is ADJUSTED by proceeds - cost, so a SPY gain or
loss while parked lands in VST's reserve, which is whose money it was.

Pure where it can be; the two writers (record, settle) are idempotent by Ref.
"""
from __future__ import annotations

import csv
import fcntl
import math
import os
import re
from datetime import datetime
from pathlib import Path

import parked

STATE_DIR = Path(os.environ.get(
    "MYTRADING_STATE_DIR", Path.home() / ".local" / "state" / "myTrading"))
FUNDING_PATH = STATE_DIR / "funding.csv"
COLS = ["ts", "parent_row_id", "fund_row_id", "acct", "owner", "vehicle",
        "qty", "est_price", "cost", "budget", "cash_before", "note"]

_EPS = 1e-6
RE_PCT = re.compile(r"^(\d+(?:\.\d+)?)\s*%$")


class FundingError(ValueError):
    """The reserve cannot pay for this buy. Say why; never guess."""


def pct_of(qty) -> float | None:
    """'50%' -> 50.0, anything else -> None."""
    m = RE_PCT.match(str(qty or "").strip())
    return float(m.group(1)) if m else None


# ---------------------------------------------------------------- parcels
def parcel_cost(account, owner, vehicle, price, path: Path | None = None) -> float:
    """What the still-parked shares cost, average-cost style. A PARK with no
    Cash_At_Park is valued at `price` (today's)."""
    path = path or parked.PARKED_PATH
    a, o, v = parked.acct(account), parked.tkr(owner), parked.tkr(vehicle)
    qty = cost = 0.0
    for r in parked.read_log(path):
        if (parked.acct(r.get("Account")), parked.tkr(r.get("Owner")),
                parked.tkr(r.get("Vehicle"))) != (a, o, v):
            continue
        try:
            q = float(r.get("Qty") or 0)
        except (TypeError, ValueError):
            continue
        ev = str(r.get("Event", "")).strip().upper()
        if ev == "PARK":
            try:
                c = float(r.get("Cash_At_Park") or "")
            except (TypeError, ValueError):
                c = q * float(price or 0)
            qty, cost = qty + q, cost + c
        elif ev == "UNPARK" and qty > _EPS:
            cost -= cost * min(q, qty) / qty
            qty -= q
    return max(cost, 0.0) if qty > _EPS else 0.0


def parcels(account, owner, prices: dict, path: Path | None = None) -> list[dict]:
    """Every vehicle this owner's reserve is sitting in, valued now."""
    path = path or parked.PARKED_PATH
    a, o = parked.acct(account), parked.tkr(owner)
    out = []
    for (pa, po, v), q in sorted(parked.fold(path).items()):
        if pa != a or po != o or q <= _EPS:
            continue
        px = prices.get(v)
        if not px or px <= 0:
            raise FundingError(f"no price for {v}, so the parked {q:g} {v} "
                               f"cannot be valued")
        out.append({"vehicle": v, "qty": q, "price": float(px),
                    "value": q * float(px),
                    "cost": parcel_cost(a, o, v, px, path)})
    return out


def owner_vehicles(account, owner, path: Path | None = None) -> list[str]:
    a, o = parked.acct(account), parked.tkr(owner)
    return sorted({v for (pa, po, v), q in parked.fold(path or parked.PARKED_PATH).items()
                   if pa == a and po == o and q > _EPS})


def cash_part(balance: float, held: list[dict]) -> float:
    return max(0.0, float(balance or 0) - sum(p["cost"] for p in held))


# ------------------------------------------------------------------- plan
def plan(qty_spec, balance: float, held: list[dict]) -> dict:
    """Cash first, then the fewest whole parked shares that cover the rest.

    Returns {budget, cash, total, sells: [{vehicle, shares, price, cost}],
    note}. Raises FundingError when the reserve cannot do what was asked.
    """
    cash = cash_part(balance, held)
    value = sum(p["value"] for p in held)
    total = cash + value
    spec = str(qty_spec or "").strip().upper()
    pct = pct_of(spec)
    if spec == "RESERVE":
        budget, what = total, "all of the reserve"
    elif pct is not None:
        budget, what = total * pct / 100.0, f"{pct:g}% of the reserve"
    elif spec.startswith("$"):
        budget = float(spec[1:].replace(",", ""))
        what = f"${budget:,.2f}"
        if budget > total + 0.01:
            raise FundingError(
                f"{what} is more than the whole reserve (${cash:,.2f} cash + "
                f"${value:,.2f} parked = ${total:,.2f})")
    else:
        raise FundingError(f"Qty {qty_spec!r} is not RESERVE, N% or $amount")
    if budget <= 0:
        raise FundingError(f"the reserve is empty (${total:,.2f})")

    need = budget - cash
    sells = []
    if need > 0.005:
        for p in sorted(held, key=lambda x: -x["value"]):
            whole = math.floor(p["qty"] + 1e-9)
            if whole <= 0:
                continue
            take = min(whole, math.ceil(need / p["price"] - 1e-9))
            if take <= 0:
                continue
            sells.append({"vehicle": p["vehicle"], "shares": take,
                          "price": p["price"],
                          "cost": round(p["cost"] * take / p["qty"], 2)})
            need -= take * p["price"]
            if need <= 0.005:
                break
        if need > 0.005:
            budget -= need          # fractional parcels cannot be sold whole
    sold = " + ".join(f"sell {s['shares']} {s['vehicle']} (~${s['shares'] * s['price']:,.2f})"
                      for s in sells)
    note = (f"{what} = ${budget:,.2f} · cash ${cash:,.2f} first"
            + (f", then {sold}" if sells else ", no parked shares needed"))
    return {"budget": round(budget, 2), "cash": round(cash, 2),
            "total": round(total, 2), "sells": sells, "note": note}


# ------------------------------------------------------- funding records
def record(parent_row_id, fund_row_id, acct, owner, sell: dict, budget,
           cash_before, note="", path: Path | None = None) -> None:
    path = path or FUNDING_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            w = csv.DictWriter(fh, fieldnames=COLS)
            if new:
                w.writeheader()
            w.writerow({"ts": datetime.now().isoformat(timespec="seconds"),
                        "parent_row_id": parent_row_id,
                        "fund_row_id": fund_row_id, "acct": acct,
                        "owner": owner, "vehicle": sell["vehicle"],
                        "qty": sell["shares"], "est_price": sell["price"],
                        "cost": sell["cost"], "budget": budget,
                        "cash_before": cash_before, "note": note})
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def read_plan(parent_row_id, path: Path | None = None) -> dict | None:
    path = path or FUNDING_PATH
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r.get("parent_row_id") == parent_row_id]
    if not rows:
        return None
    return {"budget": float(rows[-1]["budget"]), "acct": rows[0]["acct"],
            "owner": rows[0]["owner"],
            "sells": [{"fund_row_id": r["fund_row_id"], "vehicle": r["vehicle"],
                       "qty": float(r["qty"]), "est_price": float(r["est_price"]),
                       "cost": float(r["cost"])} for r in rows]}


_RE_QTY = re.compile(r"([\d.]+) share\(s\)")
_RE_PX = re.compile(r"@ ([\d,]+(?:\.\d+)?)")


def fill_from_note(note: str) -> tuple[float, float | None]:
    """(qty, price) out of order_reconcile's 'Schwab says FILLED · 1 share(s)
    @ 722.1234'. (0, None) when it says nothing."""
    q = _RE_QTY.search(note or "")
    p = _RE_PX.search(note or "")
    return (float(q.group(1)) if q else 0.0,
            float(p.group(1).replace(",", "")) if p else None)


def settle(plan_: dict, fills: dict, *, parked_path: Path | None = None,
           ledger_path=None, log=print) -> list[str]:
    """For each sale that filled: unpark what sold and move the gain or loss
    into the owner's reserve. Safe to call every cycle - keyed on the fund
    row id in both ledgers."""
    import cash_reserve as cr
    parked_path = parked_path or parked.PARKED_PATH
    ledger_path = ledger_path or cr.LEDGER_PATH
    done = {r.get("Ref") for r in parked.read_log(parked_path)}
    seen = cr.seen_refs(ledger_path=ledger_path)
    out = []
    a, o = plan_["acct"], plan_["owner"]
    for s in plan_["sells"]:
        fid = s["fund_row_id"]
        q, px = fills.get(fid, (0.0, None))
        if q <= 0:
            continue
        q = min(q, s["qty"])
        px = px or s["est_price"]
        if fid not in done:
            left = parked.outstanding(a, o, s["vehicle"], parked_path)
            q_un = min(q, left)
            if q_un > _EPS:
                parked.unpark(a, o, s["vehicle"], q_un, ref=fid,
                              reason=f"sold to fund {o} ({fid})",
                              path=parked_path, log=log)
            out.append(f"unparked {q_un:g} {s['vehicle']}")
        ref = f"fund:{fid}"
        adj = round(q * px - s["cost"] * q / s["qty"], 2)
        if ref not in seen and abs(adj) >= 0.01:
            cr.append_events([cr._event_row(
                a, o, "ADJUST", adj, ref=ref, source="job",
                reason=(f"{s['vehicle']} parked for {o} sold at {px:,.2f}: "
                        f"{'gain' if adj > 0 else 'loss'} while parked"))],
                ledger_path, log)
            out.append(f"reserve {'+' if adj > 0 else '-'}${abs(adj):,.2f} "
                       f"({s['vehicle']} {'gain' if adj > 0 else 'loss'})")
    return out
