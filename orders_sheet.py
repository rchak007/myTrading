#!/usr/bin/env python3
"""
orders_sheet.py
===============
Writes the Pi-1-owned tabs of myTrading-ORDERS-pi1: Positions, Cash, and the
status header block on Orders.

Phase 1 of Documentation/system/ordersSheetDesign-9-18-26.md. It places no orders and
touches no human-owned column. The worst it can do is write a wrong number into
a cell.

DESIGN — same injection contract as stocks_cash.py / stocks_orders.py. This
module owns *only* sheet composition. Everything shared is injected:

    Schwab client  -> jobStocksSignals.get_schwab_client()
    open orders    -> stocks_orders.build_orders_table()
    cash           -> stocks_cash.build_cash_table()
    prices         -> the merged signals frame
    log()          -> jobStocksSignals.log

The one thing it resolves itself is the spreadsheet, from GSHEET_ORDERS_ID and
REMOTE_OPS_CREDS — same as remote_ops.py, and for the same reason: the caller
has no business knowing about Sheets.

WHY IT RE-FETCHES POSITIONS
    jobStocksSignals.fetch_schwab_holdings() groups by Ticker and drops the
    account, and never captures averagePrice. Both are required here — coverage
    is meaningless without the account, see below — so this module extracts its
    own rows from the same fetch_positions() payload. One extra call per cycle.

WHY COVERAGE IS PER ACCOUNT
    A stop resting in ...431 protects only the shares in ...431. Rolling
    Has_Stop up across accounts would report a position as protected while half
    of it is naked — not a less precise answer, a false one. So the flags are
    computed per (ticker, account) and left blank on TOTAL rows.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

POSITIONS_COLS = [
    "Ticker", "Acct", "Qty", "Avg_Cost", "Market_Value", "Unrealized_PL",
    "Has_Stop", "Has_Trim", "Has_Dip", "Has_Breakout",
    "Fenced", "Seed_Reserved", "Borrowed", "Owed", "Updated",
]
CASH_COLS = [
    "Acct", "Nickname", "Cash", "Cash_In_Open_Orders", "Cash_After_Open_Orders",
    "Seed_Reserved", "Free_To_Deploy", "Updated",
]

TOTAL = "TOTAL"
YES, NO, BLANK = "Y", "N", ""
# Arranged, but weaker than YES. A sheet intent fires only on a completed daily
# CLOSE and only if Pi 1 is alive, where a resting Schwab order fires the
# instant price touches the level. Worth seeing as a distinct state rather than
# flattening both into "covered".
PENDING = "P"


# ───────────────────────────────────────────────────────────── helpers
def _num(v, default=None):
    try:
        if v is None or v == "" or (isinstance(v, float) and pd.isna(v)):
            return default
        return float(str(v).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return default


def acct_key(a) -> str:
    """Last 3 digits, matching cash_reserve.acct_key and stocks_cash._mask."""
    s = str(a or "").strip().lstrip(".")
    return s[-3:] if len(s) >= 3 else s


def _trading_state() -> str:
    """What the order engine will actually do, for the header block.

    This said "reporting only — phase 1, nothing is placed" long after the
    engine could place orders, which is exactly the kind of stale reassurance a
    status line must never give. Derived now, not asserted.
    """
    if Path("/etc/myTrading/TRADING_DISABLED").exists():
        return "⛔ DISABLED (kill switch file present)"
    if os.getenv("ORDER_ENGINE_LIVE", "0") == "1":
        return ("🔴 LIVE — close-triggered rows WILL be placed at Schwab "
                "(GTC LIMIT + extended hours, submitted the session after "
                "the trigger)")
    return ("DRY RUN — rows are validated and previewed, nothing is placed. "
            "Set ORDER_ENGINE_LIVE=1 in .env to arm.")


def _now() -> str:
    """Pacific, explicitly — the Pi's own clock may be on UTC, and LAST POLL
    is read against market hours. Falls back to local time if the tz database
    is missing rather than failing the write."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/Los_Angeles")).strftime(
            "%Y-%m-%d %H:%M:%S %Z")
    except Exception:
        return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


# ───────────────────────────────────────────────────── positions fetch
OPT_MULTIPLIER = 100          # shares per contract


def parse_option(sym: str, inst: dict | None = None) -> dict | None:
    """Underlying, expiry, strike and right from an OCC symbol.

    Schwab's own fields are preferred where present; the symbol is parsed only
    as a fallback, because the OCC layout is fixed but the API's field names
    have changed under this project five times already.

        TSLA  261030C00445000
        └root┘└YYMMDD┘│└strike×1000┘
                      └ C or P
    """
    inst = inst or {}
    s = str(sym or "").strip()
    out = {"symbol": s,
           "underlying": str(inst.get("underlyingSymbol") or "").upper(),
           "right": str(inst.get("putCall") or "")[:1].upper(),
           "expiry": "", "strike": None}
    if len(s) >= 21 and s[12] in ("C", "P"):
        out["underlying"] = out["underlying"] or s[:6].strip().upper()
        out["expiry"] = f"20{s[6:8]}-{s[8:10]}-{s[10:12]}"
        out["right"] = out["right"] or s[12]
        try:
            out["strike"] = int(s[13:21]) / 1000.0
        except ValueError:
            pass
    if not out["underlying"] or out["right"] not in ("C", "P"):
        return None
    return out


def fetch_positions_detailed(client_wrapper, log=print,
                             with_options=False) -> pd.DataFrame:
    """
    One row per (ticker, account), with cost basis — what the aggregated
    fetch_schwab_holdings() throws away.

    COLLATERAL AND SELLABLE. A short call ties up 100 shares per contract. The
    sheet used to report every share as free, so a covered call was invisible
    while still spoken for — and the OVERSELL guard, which reads these same
    rows, would have waved through a sale that broke the call. `Sellable` is
    what you can actually sell; `Qty` is what you own.

    Short PUTS tie up cash, not shares, so they do not reduce Sellable. They
    are still returned for display — the obligation is real, it is just a
    different pocket.

    `with_options=True` also returns the option rows, for the Dashboard.
    """
    cols = ["Ticker", "Acct", "Qty", "Avg_Cost", "Market_Value", "Unrealized_PL",
            "Collateral", "Sellable"]
    try:
        data = client_wrapper.fetch_positions()
    except Exception as e:
        log(f"⚠️  positions fetch failed: {e}")
        return pd.DataFrame(columns=cols)

    rows, options, collateral = [], [], {}
    for acct in data or []:
        sa = acct.get("securitiesAccount", {}) or {}
        acct_no = acct_key(sa.get("accountNumber"))
        for pos in sa.get("positions", []) or []:
            inst = pos.get("instrument", {}) or {}
            sym = inst.get("symbol")
            if not sym:
                continue
            asset = inst.get("assetType")
            long_q = _num(pos.get("longQuantity"), 0.0) or 0.0
            short_q = _num(pos.get("shortQuantity"), 0.0) or 0.0
            qty = long_q - short_q
            if abs(qty) < 1e-9:
                continue
            mv = _num(pos.get("marketValue"), 0.0) or 0.0
            avg = _num(pos.get("averagePrice"), 0.0) or 0.0

            if asset == "OPTION":
                o = parse_option(sym, inst)
                if not o:
                    log(f"⚠️  option {sym} could not be parsed — not counted "
                        f"as collateral. Check it by hand.")
                    continue
                mult = _num(pos.get("optionMultiplier"), OPT_MULTIPLIER) or OPT_MULTIPLIER
                # ONLY A SHORT CALL TIES UP SHARES. A short put is secured by
                # cash and a long option obligates nothing, so neither may
                # reduce what is sellable.
                if short_q > 0 and o["right"] == "C":
                    collateral[(acct_no, o["underlying"])] = (
                        collateral.get((acct_no, o["underlying"]), 0.0)
                        + short_q * mult)
                options.append({**o, "Acct": acct_no, "Qty": round(qty, 4),
                                "Multiplier": mult, "Market_Value": round(mv, 2),
                                "Avg_Cost": round(avg, 4),
                                "Shares_Tied": round(short_q * mult, 0)
                                if (short_q and o["right"] == "C") else 0,
                                "Cash_Tied": round(short_q * mult * o["strike"], 2)
                                if (short_q and o["right"] == "P" and o["strike"])
                                else 0})
                continue

            if asset not in ("EQUITY", "COLLECTIVE_INVESTMENT", "ETF"):
                continue
            upl = _num(pos.get("longOpenProfitLoss"))
            if upl is None:
                upl = mv - (avg * qty)
            rows.append({"Ticker": sym.upper(), "Acct": acct_no, "Qty": round(qty, 4),
                         "Avg_Cost": round(avg, 4), "Market_Value": round(mv, 2),
                         "Unrealized_PL": round(upl, 2)})

    # Applied AFTER the loop: a short call can appear before its underlying in
    # the payload, so netting as we go would miss it.
    for r in rows:
        tied = collateral.get((r["Acct"], r["Ticker"]), 0.0)
        r["Collateral"] = round(tied, 4)
        r["Sellable"] = round(max(r["Qty"] - tied, 0.0), 4)

    df = pd.DataFrame(rows, columns=cols)
    tied_pairs = {k for k, v in collateral.items() if v}
    log(f"Positions: {len(df)} (ticker, account) rows across "
        f"{df['Acct'].nunique() if not df.empty else 0} accounts"
        + (f" · {len(options)} option(s), {len(tied_pairs)} pair(s) with "
           f"shares tied up" if options else ""))
    # A short call with no shares behind it is NAKED, and in an IRA that should
    # not be possible — so say it loudly rather than letting Sellable clamp
    # quietly to zero.
    held = {(r["Acct"], r["Ticker"]): r["Qty"] for r in rows}
    for (a, t), tied in collateral.items():
        if tied > held.get((a, t), 0.0) + 1e-6:
            log(f"🔴 {t} {a}: short call(s) tie up {tied:g} shares but only "
                f"{held.get((a, t), 0.0):g} are held — that call is not fully "
                f"covered.")
    return (df, options) if with_options else df


# ────────────────────────────────────────────────────── coverage flags
def _classify(side: str, px: float, price: float, direction: str = "") -> str:
    """Which coverage slot a leg fills.

    TWO SOURCES, TWO RULES, because they carry different information.

    A RESTING SCHWAB ORDER has no direction field. A SELL at 480 is a stop or
    a trim depending only on which side of the current price it sits — which
    is why this cannot be read off the order type alone. Same rule as
    sell_guard.py.

    A SHEET INTENT states its direction outright in `Close_Is`, and that is
    the truth regardless of where the trigger price happens to sit. "BUY if it
    CLOSES BELOW 400" is a dip buy even when 400 is above today's price —
    which is exactly the case the price rule got wrong: TSLA at 357.68 with a
    BUY/BELOW/400 intent was reported as Has_Breakout, when buying weakness is
    the opposite of buying strength.
    """
    is_sell = str(side).upper().startswith("SELL")
    d = str(direction or "").strip().upper()
    if d in ("ABOVE", "BELOW"):
        below = d == "BELOW"
        return ("Has_Stop" if below else "Has_Trim") if is_sell else \
               ("Has_Dip" if below else "Has_Breakout")
    if is_sell:
        return "Has_Stop" if px < price else "Has_Trim"
    return "Has_Dip" if px <= price else "Has_Breakout"


def coverage_for(ticker: str, acct: str, price: float | None,
                 orders_df: pd.DataFrame | None,
                 intents_df: pd.DataFrame | None = None,
                 held_qty: float | None = None,
                 options: list | None = None) -> dict:
    """
    Which of the four protective/entry orders exist for this pair.

    TWO SOURCES, DELIBERATELY DISTINGUISHED:
        Y  a live order resting at Schwab. Fires the moment price touches it,
           and keeps working if every machine here is off.
        P  an intent typed into the Orders tab. Fires only on a completed
           DAILY CLOSE, and only if Pi 1 is alive to notice.
        N  nothing at all.

    Both are arranged protection and both belong on the Dashboard, but calling
    them the same thing would overstate the second. A `P` stop does not protect
    against an intraday collapse; that is the trade you accept when the
    condition is "closes below" rather than "touches".

    Y wins where both exist — the stronger claim is the true one.
    """
    out = {"Has_Stop": NO, "Has_Trim": NO, "Has_Dip": NO, "Has_Breakout": NO}
    if not price:
        return {k: BLANK for k in out}

    # Weaker source first, so a resting Schwab order overwrites a sheet intent
    # for the same slot rather than the other way round.
    for df, mark, pxcols in ((intents_df, PENDING, ("Trigger_Price",)),
                             (orders_df, YES, ("Stop_Price", "Limit_Price"))):
        if df is None or getattr(df, "empty", True):
            continue
        m = (df["Ticker"].astype(str).str.upper() == ticker)
        if "Account" in df.columns:
            m &= df["Account"].map(acct_key) == acct
        for _, o in df[m].iterrows():
            px = next((_num(o.get(c)) for c in pxcols if _num(o.get(c))), None)
            if not px:
                continue

            # A SELL intent for more shares than are held would be refused by
            # the engine as OVERSELL. Counting it as protection would be the
            # worst kind of wrong: the Dashboard saying covered about the one
            # order that cannot run. Only checked for sheet intents — a
            # resting Schwab order already exists, so the broker has accepted
            # its size.
            if (mark == PENDING and held_qty is not None
                    and str(o.get("Side", "")).upper().startswith("SELL")):
                want = _num(o.get("Qty"))
                if want and want > held_qty + 1e-6:
                    continue

            slot = _classify(o.get("Side", ""), px, price,
                             o.get("Close_Is", ""))
            if out[slot] != YES:            # never downgrade Y to P
                out[slot] = mark

    # A SHORT CALL IS A TRIM. If it is assigned the shares go at the strike,
    # which is exactly what a resting sell above the price does — so it is
    # dishonest to show Has_Trim = N beside one. Counted as Y: the obligation
    # sits at the broker and holds whether or not anything here is running.
    #
    # A short PUT is not a dip buy in the same way. Assignment is not optional
    # and the price is fixed at the strike, so it is deliberately NOT folded
    # into Has_Dip — it would read as arranged accumulation when it is really
    # an obligation. It shows in the ORDERS list instead.
    for o in (options or []):
        if (str(o.get("underlying", "")).upper() == ticker
                and str(o.get("Acct", "")) == acct
                and o.get("right") == "C" and (o.get("Qty") or 0) < 0):
            out["Has_Trim"] = YES
    return out


# ──────────────────────────────────────────────────── positions table
def _bo(table, acct, ticker, idx):
    """One side of the borrow pair for a (account, ticker), blank when zero."""
    v = (table or {}).get((acct_key(acct), str(ticker).strip().upper()))
    if not v or abs(v[idx]) < 0.005:
        return ""
    return round(v[idx], 2)


def _sum_bo(table, accts, ticker, idx):
    """The same across every account holding a ticker, for the TOTAL row."""
    vals = [_num(_bo(table, a, ticker, idx), 0.0) or 0.0 for a in accts]
    tot = round(sum(vals), 2)
    return tot if abs(tot) >= 0.005 else ""


def build_positions_table(positions_df, signals_df=None, orders_df=None,
                          reserves=None, intents_df=None, fenced=None,
                          log=print, options=None,
                          borrow_owe=None) -> pd.DataFrame:
    """
    Per (ticker, account), plus a TOTAL row for any ticker held in more than
    one account. Avg_Cost on a TOTAL row is QUANTITY-WEIGHTED — a mean of the
    per-account averages is wrong whenever the accounts hold different sizes,
    and wrong in a way that still looks plausible.
    """
    if positions_df is None or positions_df.empty:
        return pd.DataFrame(columns=POSITIONS_COLS)

    prices = {}
    if signals_df is not None and not getattr(signals_df, "empty", True):
        pcol = next((c for c in ("Current Price", "Last Close", "Price")
                     if c in signals_df.columns), None)
        if pcol:
            prices = {str(t).upper(): _num(p)
                      for t, p in zip(signals_df["Ticker"], signals_df[pcol])}

    reserves = reserves or {}
    borrow_owe = borrow_owe or {}
    fenced = fenced or set()
    stamp = _now()

    # A fenced pair holding CASH but no shares still needs a row. Once a
    # position is fully sold Schwab stops reporting it, so the block would
    # vanish — taking the reserve with it, at exactly the moment you most want
    # to know the money is still earmarked for that ticker.
    #
    # Injected into positions_df rather than appended to the output, so the
    # TOTAL-row logic and ordering below treat it like any other row. Appending
    # afterwards left a two-row ticker with no TOTAL while every other
    # multi-account ticker had one.
    held = {(str(r["Acct"]), str(r["Ticker"]).upper())
            for _, r in positions_df.iterrows()}
    def _ghost(a, t):
        return {"Ticker": t, "Acct": a, "Qty": 0.0, "Avg_Cost": 0.0,
                "Market_Value": 0.0, "Unrealized_PL": 0.0}

    ghosts = [_ghost(a, t) for (a, t), amt in sorted(reserves.items())
              if (a, t) not in held and _num(amt)]
    seen = held | {(g["Acct"], g["Ticker"]) for g in ghosts}

    # AN OPEN ORDER ALSO NEEDS A BLOCK, even with nothing held. Chakravarti,
    # 2026-10-14, on ARM and AAOI: *"i dont hold anything so its not showing
    # on Dashboard. but i need you to show that since order is there."*
    #
    # He is right, and a resting BUY is the case that matters most: the cash
    # is already committed, the order can fill at any moment, and the ticker
    # was invisible on the one page meant to show everything. Qty 0 is honest
    # — it says the order exists and the position does not.
    order_only = []
    if orders_df is not None and not getattr(orders_df, "empty", True):
        try:
            from stocks_orders import OPEN_STATUSES
            od = orders_df
            if "Status" in od.columns:
                od = od[od["Status"].astype(str).str.upper().isin(OPEN_STATUSES)]
            for a, t in {(acct_key(r.get("Account")),
                          str(r.get("Ticker") or "").strip().upper())
                         for _, r in od.iterrows()}:
                if a and t and (a, t) not in seen:
                    order_only.append(_ghost(a, t))
                    seen.add((a, t))
        except Exception as e:
            # Never let this cost the whole table. A missing block is a
            # smaller failure than no Dashboard.
            log(f"⚠️  could not add order-only tickers: {e}")

    if ghosts or order_only:
        positions_df = pd.concat(
            [positions_df, pd.DataFrame(ghosts + order_only)],
            ignore_index=True)
        if ghosts:
            log(f"{len(ghosts)} fenced pair(s) with cash but no position: "
                + ", ".join(f"{g['Acct']}/{g['Ticker']}" for g in ghosts))
        if order_only:
            log(f"{len(order_only)} ticker(s) with an open order but no "
                f"position: "
                + ", ".join(f"{g['Acct']}/{g['Ticker']}" for g in order_only))
    out = []

    for ticker in sorted(positions_df["Ticker"].unique()):
        grp = positions_df[positions_df["Ticker"] == ticker].sort_values("Acct")
        px = prices.get(ticker)
        for _, r in grp.iterrows():
            qty = _num(r["Qty"]) or 0.0
            if abs(qty) < 1e-9:
                # Cash-only row: the reserve survived a full exit. There is no
                # position, so "unprotected" is meaningless — blank, like a
                # TOTAL row, rather than an N that would paint yellow and
                # inflate the unprotected count.
                flags = {k: BLANK for k in
                         ("Has_Stop", "Has_Trim", "Has_Dip", "Has_Breakout")}
            else:
                # held_qty is SELLABLE where we have it: a sell for shares
                # backing a covered call cannot run, and counting it as
                # protection is the exact failure these flags keep having.
                sellable = _num(r.get("Sellable"))
                flags = coverage_for(ticker, r["Acct"], px, orders_df,
                                     intents_df,
                                     held_qty=sellable if sellable is not None else qty,
                                     options=options)
            out.append({
                "Ticker": ticker, "Acct": r["Acct"], "Qty": r["Qty"],
                "Avg_Cost": r["Avg_Cost"], "Market_Value": r["Market_Value"],
                "Unrealized_PL": r["Unrealized_PL"], **flags,
                "Fenced": "🔒" if (str(r["Acct"]), ticker) in fenced else "",
                "Seed_Reserved": reserves.get((r["Acct"], ticker), ""),
                "Borrowed": _bo(borrow_owe, r["Acct"], ticker, 0),
                "Owed": _bo(borrow_owe, r["Acct"], ticker, 1),
                "Updated": stamp,
            })

        if len(grp) > 1:
            qty = grp["Qty"].sum()
            wavg = (grp["Qty"] * grp["Avg_Cost"]).sum() / qty if qty else 0.0
            seeds = [_num(reserves.get((a, ticker)), 0.0) or 0.0 for a in grp["Acct"]]
            out.append({
                "Ticker": ticker, "Acct": TOTAL, "Qty": round(qty, 4),
                "Avg_Cost": round(wavg, 4),
                "Market_Value": round(grp["Market_Value"].sum(), 2),
                "Unrealized_PL": round(grp["Unrealized_PL"].sum(), 2),
                # Blank, not N: coverage is per account and has no honest
                # aggregate value.
                "Has_Stop": BLANK, "Has_Trim": BLANK,
                "Has_Dip": BLANK, "Has_Breakout": BLANK,
                # Blank for the same reason the coverage flags are: fencing is
                # per (ticker, account) and a roll-up would assert something
                # about accounts it cannot see.
                "Fenced": BLANK,
                "Seed_Reserved": round(sum(seeds), 2) if any(seeds) else "",
                # These DO roll up, unlike coverage and fencing: borrowed and
                # owed are plain dollar amounts, and the total across accounts
                # is exactly the number you want before paying one back.
                "Borrowed": _sum_bo(borrow_owe, grp["Acct"], ticker, 0),
                "Owed": _sum_bo(borrow_owe, grp["Acct"], ticker, 1),
                "Updated": stamp,
            })

    df = pd.DataFrame(out, columns=POSITIONS_COLS)
    bare = df[(df["Acct"] != TOTAL) & (df["Has_Stop"] == NO)]   # P counts as covered
    # Unique tickers, not rows — a ticker held in three accounts is one
    # problem listed three times, and the header line counts uniques too.
    names = sorted(bare["Ticker"].unique())
    if names:
        shown = ", ".join(names[:12]) + (" …" if len(names) > 12 else "")
        log(f"⚠️  {len(names)} ticker(s) unprotected in {len(bare)} (ticker, account) "
            f"row(s): {shown}")
    return df


# ───────────────────────────────────────────────────────── cash table
def build_cash_rows(cash_df, reserves=None, log=print,
                    open_buys=None) -> pd.DataFrame:
    """Free_To_Deploy = Cash_After_Open_Orders − seed reserved for that account."""
    if cash_df is None or getattr(cash_df, "empty", True):
        return pd.DataFrame(columns=CASH_COLS)

    # FLOOR EACH TICKER AT ZERO. A negative reserve is not negative reserved
    # cash — there is no such thing. It means a buy overdrew what was set
    # aside, and the ledger recorded the overdraft (Status BREACH).
    #
    # Summed raw, that overdraft SUBTRACTS from the account's reserved total
    # and so ADDS to Free_To_Deploy — the cash was really spent at Schwab, and
    # the phantom negative handed it straight back. 171 on 2026-10-13: SNDK
    # -2,970.94, SKHY -921.17, CBRS -1,476.90 made Free_To_Deploy read
    # $7,580.71 when the honest figure was $2,211.70.
    #
    # The per-ticker number stays negative wherever it is DISPLAYED. That is
    # the breach, and hiding it would be the worse bug. It just must not be
    # spendable.
    # ...AND NET A RESTING BUY AGAINST THE SEED THAT FUNDS IT.
    #
    # Cash_In_Open_Orders already removes a resting buy from spendable cash.
    # Subtracting the seed on top counts the same dollars twice: 171/PLTR was
    # seeded $816 with a $815 buy resting against it — $1,631 of commitment
    # for $816 of money. 922 read "over-fenced -$146.28" entirely from this;
    # the honest figure was +$2,303.72.
    #
    # Per ticker the commitment is max(seed, open_buys), not the sum, which is
    # seed + open - min(seed, open). `max` is also right when the buy EXCEEDS
    # the seed: the excess genuinely comes from free cash and stays counted.
    #
    # Still debited on FILL, never on placement. Until it fills the money is
    # yours and the order can be cancelled — the seed is spoken for, not gone.
    overlap = {}
    for (a, t), amt in (open_buys or {}).items():
        seed_bal = max(_num((reserves or {}).get((a, t)), 0.0) or 0.0, 0.0)
        if seed_bal > 0:
            overlap[a] = overlap.get(a, 0.0) + min(seed_bal,
                                                   _num(amt, 0.0) or 0.0)

    per_acct = {}
    for (a, _t), amt in (reserves or {}).items():
        per_acct[a] = per_acct.get(a, 0.0) + max(_num(amt, 0.0) or 0.0, 0.0)

    stamp, out = _now(), []
    for _, r in cash_df.iterrows():
        # Test the RAW value before masking. build_cash_table() appends a TOTAL
        # row, and acct_key("TOTAL") is "TAL" — which matches nothing, so the
        # total was counted as a seventh account and Free_To_Deploy came out
        # exactly doubled.
        raw = str(r.get("Account") or "").strip().upper()
        if not raw or raw == TOTAL:
            continue
        a = acct_key(raw)
        if not a:
            continue
        after = _num(r.get("Cash_After_Open_Orders"), 0.0) or 0.0
        seed = round(per_acct.get(a, 0.0), 2)
        dbl = round(overlap.get(a, 0.0), 2)
        free = round(after - seed + dbl, 2)
        if dbl:
            log(f"   {a}: ${dbl:,.2f} of resting BUYs is funded by the seed — "
                f"counted once, not twice")
        if free < 0:
            # Nothing validates a seed against real cash (PROJECT_PLAN §2), so
            # this is where over-fencing first becomes visible. Say it out loud
            # rather than leaving a negative number in a cell nobody scrolls to.
            log(f"⚠️  {a} is over-fenced: ${seed:,.2f} reserved against "
                f"${after:,.2f} available — short ${abs(free):,.2f}")
        out.append({
            "Acct": a, "Nickname": r.get("Nickname", ""),
            "Cash": _num(r.get("Cash"), 0.0),
            "Cash_In_Open_Orders": _num(r.get("Cash_In_Open_Orders"), 0.0),
            "Cash_After_Open_Orders": after,
            "Seed_Reserved": seed,
            "Free_To_Deploy": free,
            "Updated": stamp,
        })
    return pd.DataFrame(out, columns=CASH_COLS)


# ──────────────────────────────────────────────────────── sheet write
def _open_book():
    from google.oauth2.service_account import Credentials
    import gspread

    sid = os.getenv("GSHEET_ORDERS_ID", "")
    creds = os.getenv("REMOTE_OPS_CREDS",
                      os.getenv("GSHEET_CREDS", "/etc/myTrading/gsheets-ops.json"))
    if not sid:
        raise RuntimeError("GSHEET_ORDERS_ID is not set")
    if not Path(creds).exists():
        raise RuntimeError(f"service-account key not found at {creds}")
    return gspread.authorize(
        Credentials.from_service_account_file(creds, scopes=SCOPES)
    ).open_by_key(sid)


def load_reserves(log=print) -> dict:
    """{(acct_last3, TICKER): reserved_cash} folded from cash_reserve's ledger.

    Fail-soft on purpose. A missing ledger, an unimportable module or a bad row
    must cost the Seed_Reserved column, never the whole sheet write — positions
    and coverage flags are the part you cannot get anywhere else.

    Pairs folding to zero (a closed or fully deployed reserve) are dropped, so
    the column shows blank rather than a misleading $0.00 next to a ticker that
    has no reserve at all.
    """
    try:
        import cash_reserve
    except Exception as e:
        log(f"⚠️  cash_reserve unavailable — Seed_Reserved left blank: {e}")
        return {}

    try:
        folded = cash_reserve.fold_balances()
    except Exception as e:
        log(f"⚠️  could not fold the reserve ledger — Seed_Reserved blank: {e}")
        return {}

    if folded is None or folded.empty:
        return {}

    out = {}
    for _, r in folded.iterrows():
        amt = float(r["Reserved_Cash"])
        if abs(amt) < 0.005:                 # closed, or spent down to nothing
            continue
        out[(acct_key(r["Account"]), str(r["Ticker"]).strip().upper())] = amt

    if out:
        log(f"Reserves loaded: {len(out)} fenced pair(s) · "
            f"${sum(out.values()):,.2f} reserved")
    return out


def load_borrow_owe(log=print) -> dict:
    """{(acct_last3, TICKER): (borrowed, owed)} — what is out on loan, what is owed.

    Same fail-soft contract as load_reserves(): these two columns are a
    memory aid, and losing them must never cost the positions table.

    Zeroes are dropped so the cells stay blank. Chakravarti's call, and the
    right one — a column of $0.00 next to 60 tickers hides the two that
    actually have a balance.
    """
    try:
        import cash_reserve
        folded = cash_reserve.fold_balances()
    except Exception as e:                      # noqa: BLE001
        log(f"⚠️  Borrowed/Owed left blank: {e}")
        return {}

    if folded is None or folded.empty:
        return {}
    if "Borrowed" not in folded.columns:        # ledger folded by an older build
        return {}

    out = {}
    for _, r in folded.iterrows():
        b, o = float(r.get("Borrowed", 0) or 0), float(r.get("Owed", 0) or 0)
        if abs(b) < 0.005 and abs(o) < 0.005:
            continue
        out[(acct_key(r["Account"]), str(r["Ticker"]).strip().upper())] = (b, o)

    if out:
        tb = sum(b for b, _ in out.values())
        to = sum(o for _, o in out.values())
        log(f"Borrow ledger: ${tb:,.2f} out on loan · ${to:,.2f} owed "
            f"across {len(out)} pair(s)")
    return out


def _extract_price(entry):
    """Thin wrapper so a missing schwab_quotes cannot break the sheet write."""
    try:
        from schwab_quotes import extract_price
        return extract_price(entry)
    except Exception:
        return None, None


import orders_columns as oco                            # noqa: E402

ORDERS_DATA_START = oco.DATA_START_ROW
INTENT_COLS = oco.HUMAN


def read_intents(book, log=print) -> pd.DataFrame:
    """Live intents typed into the Orders tab, shaped for coverage_for().

    An intent you have typed IS arranged protection, even though no order
    exists at Schwab yet — so the Dashboard must count it, or it reports a
    position as naked while a sell for it sits right there in the sheet.

    Only rows that could still act are returned. A row already filled,
    cancelled, expired or voided is history and protects nothing.
    """
    cols = ["Ticker", "Account", "Side", "Close_Is", "Trigger_Price", "Qty",
            "Row_ID", "Status"]
    try:
        ws = book.worksheet("Orders")
        values = ws.get_all_values()
    except Exception as e:
        log(f"⚠️  could not read the Orders tab — sheet intents ignored: {e}")
        return pd.DataFrame(columns=cols)

    # BLOCKED belongs here too. The engine has REFUSED the row — a cap, a cash
    # shortfall, a bad account — so it cannot execute and must not read as
    # protection. It is recoverable rather than terminal, so it returns to
    # counting the moment the block clears; it just may not claim coverage
    # while it stands.
    #
    # SUBMITTED is terminal HERE even though the engine keeps it live: the
    # intent has done its job and handed off to Schwab. If that order is still
    # resting, orders_df reports it as Y — a stronger and truer claim. If it
    # filled, there is nothing left to protect anything. Counting the spent
    # intent as P instead left TSLA claiming coverage from a BUY that filled
    # on 2026-09-29 and no longer exists.
    dead = {"FILLED", "CANCELLED", "EXPIRED", "VOID", "REJECTED", "BLOCKED",
            "SUBMITTED"}
    # BY NAME, not by position. `Status` used to be read as cells[11] —
    # correct until a column is inserted, and then it reads Notes and every
    # spent row counts as live protection.
    try:
        layout = oco.Columns(values[oco.HEADER_ROW - 1]
                             if len(values) >= oco.HEADER_ROW else [])
        gone = layout.missing(["Ticker", "Side", "Status"])
        if gone:
            log(f"⚠️  Orders header is missing {', '.join(gone)} — sheet "
                f"intents ignored rather than guessed at")
            return pd.DataFrame(columns=cols)
    except Exception as e:
        log(f"⚠️  could not read the Orders header ({e}) — intents ignored")
        return pd.DataFrame(columns=cols)

    rows = []
    for i, raw in enumerate(values, start=1):
        if i < ORDERS_DATA_START:
            continue
        rec = {c: layout.get(raw, c) for c in INTENT_COLS if c in layout}
        if not rec.get("Ticker") or not rec.get("Side"):
            continue
        status = layout.get(raw, "Status").upper()
        if status in dead:
            continue
        trig = _num(rec["Trigger_Price"])
        if not trig:
            continue
        rows.append({"Ticker": rec["Ticker"].upper(),
                     "Account": acct_key(rec["Acct"]),
                     "Side": rec["Side"].upper(),
                     # Close_Is is the whole reason an intent can be
                     # classified honestly — without it coverage has to guess
                     # from the price, and guesses wrong whenever the trigger
                     # sits on the far side of today's quote.
                     "Close_Is": rec["Close_Is"].upper(),
                     "Trigger_Price": trig,
                     "Qty": _num(rec["Qty"]),
                     "Row_ID": rec["Row_ID"],
                     "Status": status})

    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        log(f"Sheet intents: {len(df)} live row(s) in the Orders tab")
    return df


# THE NOTES TAB. Chakravarti, 2026-12-04: "i created a notes tab ... you check
# the ticker there, and place the 1st 2-3 lines with semi-colon on the NOTES
# line. I will just add notes in the tab directly." Typed by hand, so it is
# READ here and never written. Module state rather than a build_dashboard
# argument because three tabs (Dashboard, REST-DASHBOARD, CRYPTO) are built
# from it and every one should show the same notes.
NOTES_TAB = os.getenv("GSHEET_NOTES_TAB", "NOTES")
NOTES_SHOWN = 3
_SHEET_NOTES: dict[str, list[tuple[str, str]]] = {}

# SATY: no option lookups since 2026-12-12 (Chakravarti: "i dont need any
# options related data").


def parse_sheet_notes(values) -> dict[str, list[tuple[str, str]]]:
    """{TICKER: [(date, text), ...]} from the tab's raw values, in tab order.

    Columns are found by header name (TICKER / Date / NOTES, any case), falling
    back to A / B / C, so inserting a column later does not silently shift
    what is read. Rows without a ticker or without text are skipped.
    """
    if not values:
        return {}
    hdr = [str(h).strip().upper() for h in values[0]]

    def col(name, default):
        return hdr.index(name) if name in hdr else default

    it, idt, inote = col("TICKER", 0), col("DATE", 1), col("NOTES", 2)
    out: dict[str, list[tuple[str, str]]] = {}
    for row in values[1:]:
        cell = lambda i: str(row[i]).strip() if i < len(row) else ""  # noqa: E731
        t, text = cell(it).upper(), cell(inote)
        if t and text:
            out.setdefault(t, []).append((cell(idt), text))
    return out


def load_sheet_notes(book, log=print) -> dict:
    """Read the NOTES tab into _SHEET_NOTES. Fail-soft: no tab, no notes."""
    global _SHEET_NOTES
    try:
        values = book.worksheet(NOTES_TAB).get_all_values()
        _SHEET_NOTES = parse_sheet_notes(values)
        log(f"NOTES tab: {sum(map(len, _SHEET_NOTES.values()))} note(s) "
            f"on {len(_SHEET_NOTES)} ticker(s)")
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  could not read the '{NOTES_TAB}' tab — no sheet notes: {e}")
        _SHEET_NOTES = {}
    return _SHEET_NOTES


def load_fenced(log=print) -> set:
    """{(acct_last3, TICKER)} for every ACTIVE reserve, funded or not.

    Distinct from load_reserves(), which returns balances and drops anything
    folding to zero. A pair fenced by `fence` has a zero balance BY DESIGN —
    the money is still in the shares — so it would be invisible there while
    being exactly what the Dashboard needs to show. Fenced-ness is a property
    of the config, not of the balance.
    """
    try:
        import cash_reserve
        cfg = cash_reserve.read_config(log=lambda *a, **k: None)
        if cfg is None or cfg.empty:
            return set()
        live = cfg[cfg["Active"].astype(bool)] if "Active" in cfg.columns else cfg
        return {(str(r["Account"]).strip(), str(r["Ticker"]).strip().upper())
                for _, r in live.iterrows()}
    except Exception as e:
        log(f"⚠️  could not read the reserve config — Fenced left blank: {e}")
        return set()


def _scrub(v):
    """NaN/NaT/None -> "". NumPy scalars -> plain Python. Everything else
    passes through.

    pd.isna() raises on a list or array rather than returning a scalar, so the
    guard is not decoration — it keeps a stray sequence from taking the whole
    write down.

    THE NUMPY COERCION IS NOT COSMETIC. json cannot serialise np.int64, and
    gspread serialises the whole payload in one call — so ONE such cell makes
    the ENTIRE write raise. 2026-10-16: the new INDICATORS section read
    Score_30 and Volume straight off the signals DataFrame, which holds numpy
    dtypes, and seven np.int64 cells in one ticker took down the whole
    Dashboard write. The tab came back formatted and completely empty.
    """
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    item = getattr(v, "item", None)       # np.int64 / np.float64 / np.bool_
    if callable(item) and getattr(v, "ndim", None) == 0:
        try:
            return item()
        except Exception:
            return str(v)
    return v


def _loans(acct):
    """Outstanding borrow/owe lines for one account, with the counterparty.

    A loan whose borrower is not written down cannot be settled back to the
    right place, so the Reason recorded at `borrow` time is carried through
    to here and shown beside the amount. Fail-soft: the ledger lives on
    Pi 1, and a reader that cannot reach it must cost this block and
    nothing else.
    """
    out = []
    try:
        import cash_reserve as cr
        led = cr.read_ledger()
        if led is None or getattr(led, "empty", True):
            return out
        led = led[led["Account"].astype(str).str.strip() == str(acct)]
        for tkr, grp in led.groupby("Ticker"):
            for kind, evt in (("Borrowed", "BORROW"), ("Owed", "OWE")):
                amt = cr.outstanding(acct, str(tkr), kind)
                if not amt or abs(amt) < 0.005:
                    continue
                why = [str(x) for x in
                       grp[grp["Event"] == evt]["Reason"].tolist() if str(x).strip()]
                out.append((str(tkr), round(float(amt), 2),
                            f"{kind.upper()} — " + (why[-1] if why else
                                                    "counterparty not recorded")))
    except Exception:                                    # noqa: BLE001
        pass
    return sorted(out)


def cash_extras(cash, reserves=None, open_buys=None):
    """The TOTAL line and the seed breakdown, as raw rows for below the table.

    NOT PART OF THE DATAFRAME, on purpose. build_cash_rows() returns one row
    per account and several callers sum that frame — a TOTAL row inside it
    would be added to its own components. That has already happened once
    here: the upstream cash table carries a TOTAL whose acct_key is "TAL",
    which matched nothing, counted as a seventh account, and doubled
    Free_To_Deploy. So the totals are built at WRITE time and never travel.

    The breakdown answers the question the negative cell raises and cannot
    itself answer: Chakravarti, 2026-11-02, looking at 431 at -$1,657.13 —
    *"can you identify why i am negative? I need to know which stocks are
    booked"*. The per-account figure says an account is over-fenced; only
    the per-ticker list says what to unfence.
    """
    rows = [[""] * len(CASH_COLS)]
    if cash is None or getattr(cash, "empty", True):
        return []

    total = [""] * len(CASH_COLS)
    total[0] = TOTAL
    for i, c in enumerate(("Cash", "Cash_In_Open_Orders",
                           "Cash_After_Open_Orders", "Seed_Reserved",
                           "Free_To_Deploy"), start=2):
        total[i] = round(float(cash[c].sum()), 2)
    rows.append(total)

    # Per (account, ticker). Floored at zero for the ACCOUNT total the same
    # way build_cash_rows floors it — a breach is not spendable cash — but
    # shown raw per ticker, because the negative IS the breach and hiding it
    # would be the worse bug.
    by_acct = {}
    for (a, t), amt in (reserves or {}).items():
        by_acct.setdefault(str(a), []).append((str(t), _num(amt, 0.0) or 0.0))
    if not by_acct:
        return rows

    rows.append([""] * len(CASH_COLS))
    head = [""] * len(CASH_COLS)
    head[0] = "SEED DETAIL"
    head[1] = "which tickers hold each account's reserve"
    rows.append(head)
    hdr = [""] * len(CASH_COLS)
    hdr[0], hdr[1], hdr[5], hdr[6] = "Acct", "Ticker", "Seed_Reserved", "Note"
    rows.append(hdr)

    avail = {str(r["Acct"]): float(r["Cash_After_Open_Orders"])
             for _, r in cash.iterrows()}
    for a in sorted(by_acct):
        items = sorted(by_acct[a], key=lambda x: -x[1])
        booked = sum(max(v, 0.0) for _, v in items)
        for t, v in items:
            if abs(v) < 0.005:
                continue
            r = [""] * len(CASH_COLS)
            r[0], r[1], r[5] = a, t, round(v, 2)
            if v < 0:
                r[6] = "BREACH — bought past the reserve"
            rows.append(r)
        for t, amt, note in _loans(a):
            r = [""] * len(CASH_COLS)
            r[0], r[1], r[5], r[6] = a, t, amt, note
            rows.append(r)
        sub = [""] * len(CASH_COLS)
        short = round(booked - avail.get(a, 0.0), 2)
        sub[0], sub[1], sub[5] = a, "— reserved —", round(booked, 2)
        sub[6] = (f"SHORT ${short:,.2f} against ${avail.get(a, 0.0):,.2f} free"
                  if short > 0.005 else
                  f"covered by ${avail.get(a, 0.0):,.2f} free")
        rows.append(sub)
        rows.append([""] * len(CASH_COLS))
    return rows


def _put(ws, df, cols, log, extras=None):
    """Write a frame under its header, optionally with trailing raw rows.

    `extras` are written below the data and are NOT part of the frame, so
    nothing that sums the frame can pick them up. See cash_extras().
    """
    ws.batch_clear([f"A2:{chr(64 + len(cols))}1000"])
    if df is None or df.empty:
        return 0
    body = [[_scrub(v) for v in row] for row in df[cols].values.tolist()]
    n = len(body)
    for row in (extras or []):
        body.append([_scrub(v) for v in row][:len(cols)])
    ws.update(values=body, range_name=f"A2:{chr(64 + len(cols))}{len(body) + 1}")
    return n


# Live_Price and Day_% sit next to Avg_Cost on purpose: paid / now / today's
# move reads left to right. Both are filled by orders_sheet_prices.py on its own
# faster schedule, so they are written blank here rather than with a stale value.
POS_HDR = ["Ticker", "Acct", "Qty", "Avg_Cost", "Live_Price", "Day_%",
           "Market_Value", "Unrealized_PL",
           "Has_Stop", "Has_Trim", "Has_Dip", "Has_Breakout",
           # Fenced sits beside Seed_Reserved because they answer the same
           # question from two sides: whether the capital is earmarked, and how
           # much of it is currently cash rather than shares.
           # Borrowed = taken OUT of this ticker's reserve and owed back to it.
           # Owed = this ticker was bought with money belonging elsewhere.
           # Two sides of the same habit, deliberately not linked to each other.
           "Fenced", "Seed_Reserved", "Borrowed", "Owed"]
# Column letters within a block (column A is the ticker label, so POS_HDR
# starts at B). orders_sheet_prices.py writes into these two.
COL_LIVE_PRICE = "F"
COL_DAY_PCT = "G"


def _last_col() -> str:
    """Rightmost column letter of a dashboard block.

    Derived, not hardcoded: adding Live_Price and Day_% moved it from L to N,
    and three separate range strings said "L".
    """
    n, s = DASH_WIDTH, ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s
ORD_HDR = ["Acct", "Side", "Type", "Qty", "Limit_Price", "Stop_Price",
           "Status", "Entered", "Order_ID"]
DASH_WIDTH = 1 + len(POS_HDR)          # column A holds the ticker label
REST_TAB = os.getenv("GSHEET_REST_DASHBOARD_TAB", "REST-DASHBOARD")
CRYPTO_TAB = os.getenv("GSHEET_CRYPTO_TAB", "CRYPTO")

# What renders on the CRYPTO tab. ORACLE and FINANCIALS are left off because
# they are SEC-filing machinery — EDGAR has no 10-K for a Bittensor subnet, so
# both would render empty or, worse, wrong.
#
# SUBNET is the replacement for FINANCIALS, added 2026-11-15: the on-chain
# figures off taostats. It appears on the five subnet alphas and on TAO
# itself, and silently on nothing else.
#
# FIB added 2026-11-23. Every name on this tab is priced by Yahoo through
# jobStocksSignals, so the Fib_* columns are already computed for it.
CRYPTO_SECTIONS = {"INDICATORS", "RECOMMENDED", "SUBNET", "FIB"}


def _chitra_line(ticker, chitra_rows, quotes):
    """One CHITRA row for a block, or None. Degrades silently.

    Her account is an addition to the picture, never a prerequisite for it, so
    a bad row must cost her line and nothing else.
    """
    try:
        from chitra import dashboard_row
        return dashboard_row(ticker, chitra_rows, quotes, _extract_price,
                             DASH_WIDTH)
    except Exception:
        return None


def _parked_lines(ticker, width, positions=None):
    """PARKED / RESERVED lines for a block. Degrades silently.

    Two sides of the same parcel, and the ticker appears on whichever side
    it is on:

      owner    PARKED    2.1 QQQ          its reserve is sitting in QQQ
      vehicle  RESERVED  2.1 for NEE      and how many shares are free

    Outside the TOTAL, like the Chitra and Hyperliquid lines: parked QQQ
    shares are not a NEE position, and adding them to NEE's share count
    would be nonsense. They belong in NEE's block because that is where
    the decision about NEE gets made.
    """
    try:
        import parked as pk
    except Exception:                                   # noqa: BLE001
        return []
    t = str(ticker).upper()
    out = []
    try:
        fold = pk.fold()
        for (a, owner, vehicle), qty in sorted(fold.items()):
            if qty <= 0:
                continue
            if owner == t:
                row = [""] * width
                row[1:4] = [t, "PARKED", round(qty, 4)]
                row[9] = f"{qty:g} {vehicle} held for {t} in {a}"
                out.append(row)
            elif vehicle == t:
                held = None
                if positions is not None:
                    hit = positions[(positions["Ticker"] == t)
                                    & (positions["Acct"] == a)]
                    if not hit.empty:
                        held = _num(hit.iloc[0].get("Qty"), None)
                free = (held - pk.owed_qty(a, t)) if held is not None else None
                row = [""] * width
                row[1:4] = [t, "RESERVED", round(qty, 4)]
                row[9] = (f"{qty:g} held for {owner} in {a}"
                          + (f" · {free:g} of {held:g} free to sell"
                             if free is not None else ""))
                out.append(row)
    except Exception:                                   # noqa: BLE001
        return []
    return out


def _parked_values(row, me, pos_row, quotes, col_of):
    """Fill a PARKED row in place with what the parcel is worth now and how
    much of the reserve is still cash. User, 2026-12-08: "I need to know for
    PBLS what is parked value in SPY and the difference part which is in
    Cash ... use current SPY price".

      Live_Price / Day_%   the VEHICLE's (SPY's), not the owner's. The price
                           refresher keeps it live (it reads the vehicle from
                           the note).
      Market_Value         = Qty x Live_Price, a formula, so it moves with SPY
      Seed_Reserved        = the owner's Seed_Reserved on its own row in the
                           same account MINUS Market_Value: the cash part.

    The reserve ledger is not debited when the vehicle is bought (parked
    reserves Phase 1b), so Seed_Reserved on the owner row is cash + vehicle
    together, at what was reserved. Degrades to the note alone.
    """
    try:
        acct = str(row[9]).rsplit(" in ", 1)[-1].strip()
        vehicle = str(row[9]).split()[1].upper()
        px, pct = _extract_price((quotes or {}).get(vehicle)) if quotes else (None, None)
        q, p, mv, sr = (col_of("Qty"), col_of("Live_Price"),
                        col_of("Market_Value"), col_of("Seed_Reserved"))
        idx = {f: POS_HDR.index(f) + 1 for f in
               ("Live_Price", "Day_%", "Market_Value", "Seed_Reserved")}
        row[idx["Live_Price"]] = px if px is not None else ""
        row[idx["Day_%"]] = round(pct, 2) if pct is not None else ""
        row[idx["Market_Value"]] = f"=IFERROR(ROUND({q}{me}*{p}{me},2),\"\")"
        owner_row = pos_row.get(acct)
        if owner_row:
            row[idx["Seed_Reserved"]] = (
                f"=IF({sr}{owner_row}=\"\",\"\",IFERROR(ROUND("
                f"{sr}{owner_row}-{mv}{me},2),\"\"))")
            row[9] += (f" · Market_Value = {vehicle} value now · "
                       f"Seed_Reserved here = cash part")
    except Exception:                                   # noqa: BLE001
        pass


def _hyper_lines(ticker, index, width):
    """hyp-xxxx line(s) for a block. Degrades silently, like Chitra's."""
    if not index:
        return []
    try:
        import hyperliquid
        return hyperliquid.dashboard_rows(ticker, index, width)
    except Exception:                                   # noqa: BLE001
        return []


def _earnings_tickers(signals_df, held: set) -> list:
    """Held tickers with earnings inside the alert window, sorted.

    Degrades to [] on anything unexpected: a formatting nicety must never be
    the reason the Dashboard fails to write.
    """
    if signals_df is None or getattr(signals_df, "empty", True):
        return []
    try:
        from core.recommend import earnings_soon
        return sorted({str(r["Ticker"]).upper() for _, r in signals_df.iterrows()
                       if str(r.get("Ticker", "")).upper() in held
                       and earnings_soon(r)})
    except Exception:
        return []


def _rec_for(ticker, price, signals_df, is_fenced):
    """(Rec, signals row) for one ticker, or (None, None).

    Computed BEFORE the position rows are written, because the yellow N
    highlight now depends on whether a level exists: flagging Has_Breakout on
    61 of 65 rows when the model recommends one on six of them is not a
    warning, it is wallpaper.
    """
    if signals_df is None or getattr(signals_df, "empty", True):
        return None, None
    try:
        from core.recommend import recommend_row
    except Exception:
        return None, None
    m = signals_df[signals_df["Ticker"].astype(str).str.upper() == ticker]
    if m.empty:
        return None, None
    row0 = m.iloc[0]
    return recommend_row(row0, fenced=is_fenced, price=price), row0


# INDICATORS — everything jobStocksSignals computes, per ticker.
# Chakravarti, 2026-10-16: *"create another section called Indicators ... so
# just put everything from the JobStocksSignal that we currently have"*.
#
# Grouped rather than dumped. 57 columns in one row is a thing nobody reads;
# five labelled groups of related fields is something you can scan. Each
# group renders as a header line of names and a line of values, the same
# shape the RECOMMENDED block already uses.
#
# Names on the LEFT of each pair are the CSV's own column names, not
# prettified ones — so a number on the Dashboard can be traced straight back
# to stocks_signals.csv without a translation table.
IND_GROUPS = [
    ("RATING", [("Benter", "Benter_Rating"), ("Band", "Benter_Band"),
                ("Gap_%", "Benter_Gap_%"), ("Score_W", "Score_Weighted"),
                ("Regime_Action", "Regime_Action"), ("Macro", "Macro_Regime"),
                ("Signal", "SIGNAL-Super-MOST-ADXR"),
                ("Sell_Order", "SELL_ORDER"), ("Earnings", "Earnings_Alert"),
                ("Mkt_Cap_M", "Market_Cap_M")]),
    ("TREND", [("Supertrend", "Supertrend"), ("ST_Sig", "Supertrend Signal"),
               ("MOST_MA", "MOST MA"), ("MOST_Line", "MOST Line"),
               ("MOST_Sig", "MOST Signal"), ("ADXR", "ADXR State"),
               ("ADXR_Sig", "ADXR Signal"), ("ST+Vol", "Supertrend+Vol Signal"),
               ("Combined", "Combined Signal"), ("Full", "Full Combined")]),
    ("LEVELS", [("ATH", "ATH"), ("ATH_Dist_%", "ATH_Dist_Pct"),
                ("MRC_Zone", "MRC_Zone"), ("MRC_Dist_%", "MRC_Dist_Pct"),
                ("MRC_R2", "MRC_R2"), ("MRC_R1", "MRC_R1"),
                ("MRC_Mean", "MRC_Mean"), ("MRC_S1", "MRC_S1"),
                ("MRC_S2", "MRC_S2"), ("RSI", "RSI")]),
    ("STRUCTURE", [("Regime", "Regime"), ("Structure", "Structure"),
                   ("Last_Label", "Last_Label"),
                   ("At", "Last_Label_Price"),
                   ("Confirmed", "Last_Label_Confirmed"),
                   ("Prev", "Prev_Label"), ("Prev_At", "Prev_Label_Price"),
                   ("Support", "Nearest_Support"),
                   ("Resistance", "Nearest_Resistance"),
                   ("Bars_Flip", "Bars_Since_Flip")]),
    ("MOMENTUM", [("ATR", "ATR"), ("RET30_%", "%RET30"), ("RET60_%", "%RET60"),
                  ("RET90_%", "%RET90"), ("RET120_%", "%RET120"),
                  ("Score30", "Score_30"), ("Score60", "Score_60"),
                  ("Score90", "Score_90"), ("Score120", "Score_120"),
                  ("Volume", "Volume")]),
]


def _ind_rows(ticker, signals_df, width):
    """[[label, name...], [.., value..]] x group, for one ticker.

    [] when the ticker has no signals row — an empty section says nothing a
    reader would mistake for a reading of zero.

    A field the CSV does not carry is SKIPPED rather than shown blank, so the
    section shrinks honestly as columns come and go instead of growing a rail
    of empties nobody can tell from a real zero.
    """
    if signals_df is None or getattr(signals_df, "empty", True):
        return []
    try:
        hit = signals_df[signals_df["Ticker"].astype(str).str.upper()
                         == str(ticker).upper()]
        if hit.empty:
            return []
        row = hit.iloc[0]
    except Exception:
        return []

    out = []
    for label, fields in IND_GROUPS:
        pairs = [(lbl, row.get(col)) for lbl, col in fields
                 if col in signals_df.columns]
        pairs = [(lbl, v) for lbl, v in pairs
                 if v is not None and str(v).strip() not in ("", "nan", "None")]
        if not pairs:
            continue
        head = ["", label] + [lbl for lbl, _ in pairs]
        vals = ["", ""] + [v for _, v in pairs]
        out.append(head[:width] + [""] * max(0, width - len(head)))
        out.append(vals[:width] + [""] * max(0, width - len(vals)))
    return out


def _oracle_rows(ticker, price, width):
    """[[label, name...], [.., value..]] x group for the ORACLE section.

    Same shape as _ind_rows so the two sections read alike, and fail-soft for
    the same reason: the value is confluence beside Chakravarti's own read,
    never a trade trigger, so a missing cache costs a section and nothing
    else.
    """
    try:
        import oracle_value
        groups = oracle_value.panel_for_sheet(ticker, price)
    except Exception:                                   # noqa: BLE001
        return []

    out = []
    for label, names, vals in groups:
        head = ["", label] + list(names)
        line = ["", ""] + ["" if v is None else v for v in vals]
        out.append(head[:width] + [""] * max(0, width - len(head)))
        out.append(line[:width] + [""] * max(0, width - len(line)))
    return out


def _fib_rows(ticker, price, signals_df, width):
    """(label_row, rows, action) for the FIB section, or (None, [], "").

    Chakravarti, 2026-11-22, drawing a green bar under MOMENTUM: *"build some
    FIB series - based on current situation ... if its time to sell or buy -
    Make the highlighted row RED or GREEN - if neutral keep blue"*.

    The anchors and levels come from fib.py via the signals CSV; only the
    verdict is worked out HERE, against the live price, so the colour moves
    with the market between signal runs instead of lagging a day.
    """
    if signals_df is None or getattr(signals_df, "empty", True) \
            or "Fib_A" not in signals_df.columns:
        return None, [], ""
    try:
        import fib
        hit = signals_df[signals_df["Ticker"].astype(str).str.upper()
                         == str(ticker).upper()]
        if hit.empty or pd.isna(pd.to_numeric(hit.iloc[0].get("Fib_A"),
                                               errors="coerce")):
            return None, [], ""
        f = hit.iloc[0]
        p = price
        if p is None:
            for col in ("Current Price", "Last Close", "Close"):
                v = pd.to_numeric(f.get(col), errors="coerce")
                if pd.notna(v):
                    p = float(v)
                    break
        action, why = fib.classify(f, p)
        tag = {"BUY": "🟢 BUY ZONE", "TRIM": "🔴 TRIM ZONE",
               "HOLD": "🔵 HOLD", "FAILED": "🔵 FIB FAILED"}.get(action, "")

        def v(c):
            x = f.get(c)
            return "" if x is None or str(x) in ("nan", "None") else x

        A, B = float(f["Fib_A"]), float(f["Fib_B"])
        depth = (round((B - float(p)) / (B - A) * 100, 1)
                 if p is not None and B > A else "")
        # Laid out 2026-12-07: "make it easier for me to see the ABC and how
        # the levels" are made. One anchors row with A, B and C, then each
        # ladder with its own formula in the label cell of its value row:
        #   BUY  = B - ratio x (B-A)      retracement, uses A and B only
        #   TRIM = C + ratio x (B-A)      extension, measured up from C
        # When there is no real pullback yet fib.py measures the extension
        # from A with the prior swing's size; the formula then says so.
        import math
        swing = round(B - A, 2)
        how = str(v("Fib_Ext_From"))

        def num(c):
            try:
                x = float(f.get(c))
                return x if math.isfinite(x) else None
            except (TypeError, ValueError):
                return None

        e1, e2 = num("Fib_E1272"), num("Fib_E1618")
        size = round((e2 - e1) / (1.618 - 1.272), 2) if e1 and e2 else None
        if how == "C":
            trim_formula = f"= C + r × {swing:,.2f}"
        elif size is not None:
            trim_formula = (f"= A + r × {swing:,.2f}" if abs(size - swing) < 0.05
                            else f"= A + r × {size:,.2f} (prior swing)")
        else:
            trim_formula = ""
        has_c = v("Fib_C") != ""
        groups = [
            ("ANCHORS", ["A = Low", "A Date", "B = High", "B Date",
                         "C = Pullback", "C Date", "Swing B−A", "Price now",
                         "Retraced %"],
             [v("Fib_A"), v("Fib_A_Date"), v("Fib_B"), v("Fib_B_Date"),
              v("Fib_C") if has_c else "none yet",
              v("Fib_C_Date") if has_c else "",
              swing, round(float(p), 2) if p is not None else "", depth],
             ""),
            ("BUY  retrace", ["0.382 (10%)", "0.5 (25%)", "0.618 (50%)",
                              "0.786 (75%)", "1.0 = A (100%)"],
             [v("Fib_382"), v("Fib_500"), v("Fib_618"), v("Fib_786"),
              v("Fib_1000")],
             f"= B − r × {swing:,.2f}"),
            ("TRIM  extension", ["1.272 (10%)", "1.618 (25%)", "2.0 (35%)",
                                 "2.618 (50%)"],
             [v("Fib_E1272"), v("Fib_E1618"), v("Fib_E2000"), v("Fib_E2618")],
             trim_formula),
        ]
        rows = []
        for label, names, vals, formula in groups:
            head = ["", label] + names
            line = ["", formula] + vals
            rows.append(head[:width] + [""] * max(0, width - len(head)))
            rows.append(line[:width] + [""] * max(0, width - len(line)))
        label_row = ["", "FIB", tag, why]
        return label_row, rows, action
    except Exception:                                   # noqa: BLE001
        return None, [], ""


def _financial_rows(ticker, width):
    """(rows, verdict, why, peg_col). Fail-soft like the ORACLE block above.

    `peg_col` is the column letter holding PEG on its value row, so the
    painter can colour that one cell when PEG is under 1 — he asked for
    orange there specifically, and it is the single most quoted "growth is
    cheap" marker on the sheet.
    """
    try:
        import oracle_value
        groups = oracle_value.financial_rows(ticker)
        verdict, why = oracle_value.verdict(ticker)
    except Exception:                                   # noqa: BLE001
        return [], "", "", None
    out, peg_col = [], None
    for label, names, vals in groups:
        head = ["", label] + list(names)
        line = ["", ""] + ["" if v is None else v for v in vals]
        if "PEG" in names:
            try:
                peg = float(vals[names.index("PEG")])
                if 0 < peg < 1:
                    peg_col = chr(65 + 2 + names.index("PEG"))
            except (TypeError, ValueError):
                pass
        out.append(head[:width] + [""] * max(0, width - len(head)))
        out.append(line[:width] + [""] * max(0, width - len(line)))
    return out, verdict, why, peg_col


def _subnet_rows(ticker, width, tao_usd=None):
    """(rows, note) for the SUBNET section. Fail-soft like ORACLE above.

    The subnet answer to FINANCIALS. A stock block gets PE and PEG off EDGAR;
    a Bittensor subnet has no filing, so what stands in for fundamentals is
    the on-chain figures — what the chain pays the subnet, how much alpha
    exists to dilute you, and who is actually registered on it.

    No verdict, unlike FINANCIALS. The judgement that matters on a subnet is
    revenue against emissions, and revenue is self-reported off chain —
    taostats does not carry it and neither does the chain. A verdict here
    would be a confident-looking number resting on nothing, which is exactly
    the failure he already warned about on StockOracle.

    ([], "") for every non-subnet ticker, so the stock Dashboard carries this
    call for free: the netuid lookup misses and no HTTP happens.
    """
    try:
        import taostats
        if not taostats.is_subnet_ticker(ticker):
            return [], ""
        groups, note = taostats.subnet_rows(ticker, tao_usd=tao_usd,
                                            log=lambda *_: None)
    except Exception:                                   # noqa: BLE001
        return [], ""
    out = []
    for label, names, vals in groups:
        head = ["", label] + list(names)
        line = ["", ""] + ["" if v is None else v for v in vals]
        out.append(head[:width] + [""] * max(0, width - len(head)))
        out.append(line[:width] + [""] * max(0, width - len(line)))
    return out, note


def _tao_usd(signals_df):
    """TAO in dollars, off the signals row the tab already computed.

    Deliberately NOT a taostats price call. The subnet prices come back in
    TAO, so something has to convert them, and using the same Yahoo close the
    INDICATORS section is built from keeps one price on the tab instead of
    two that disagree by a dollar. It also costs no HTTP.
    """
    if signals_df is None or getattr(signals_df, "empty", True):
        return None
    try:
        hit = signals_df[signals_df["Ticker"].astype(str).str.upper()
                         == "TAO22974-USD"]
        if hit.empty:
            return None
        for col in ("Current Price", "Last Close", "Close", "Price"):
            if col in signals_df.columns:
                v = _num(hit.iloc[0].get(col))
                if v:
                    return v
    except Exception:                                   # noqa: BLE001
        return None
    return None


def _rec_rows(ticker, price, signals_df, is_fenced, pos_width,
              rec=None, row0=None):
    """The two RECOMMENDED lines for one block: headers, then levels.

    Returns [] when there is nothing honest to say — no signals row, no ATR,
    or no level that survived its gates. An empty rail is better than a rail
    of dashes, and far better than a rail of zeros.

    The levels are a property of the STOCK, so there is one pair per block
    rather than one per account — unlike the coverage flags beside them, which
    are per (ticker, account) because an order exists in exactly one account.
    """
    try:
        from core.recommend import (earnings_soon, TIER1, TIER2, TIER3,
                                    ALL_LEVELS)
    except Exception:
        return []
    if rec is None:
        rec, row0 = _rec_for(ticker, price, signals_df, is_fenced)
    if rec is None or row0 is None:
        return []
    if all(getattr(rec, f) is None for f in ALL_LEVELS):
        return []

    atr = _num(row0.get("ATR"))
    note = (f"ATR {atr:,.2f} ({100 * atr / price:.1f}%)" if atr >= 1
            else f"ATR {atr:.4f} ({100 * atr / price:.1f}%)") if atr and price else ""
    # The basis rides in the label column rather than on its own line. Without
    # it the numbers are unfalsifiable — you cannot tell a structural stop from
    # a volatility fallback, and the two deserve different confidence.
    note = " · ".join(x for x in (note, rec.basis_summary()) if x)
    if earnings_soon(row0):
        # Earnings is the one event that defeats a close-confirmed stop: the
        # gap happens before any close can confirm anything.
        note += "  ⚠️ EARNINGS SOON — a gap jumps the close-confirmed stop"

    # Columns J..M, matching Has_Stop..Has_Breakout exactly above them: the
    # flag says whether an order EXISTS, the level says where one WOULD go.
    at = POS_HDR.index("Has_Stop") + 1          # +1 for the column-A spacer

    def line(label, vals):
        row = [""] * pos_width
        row[1] = label
        row[at:at + 4] = ["—" if v is None else v for v in vals]
        return row

    # ORACLEVALUE MOVED OUT OF THIS ROW on 2026-11-01. It lived at column I
    # for a day, but these four columns are ACTIONABLE LEVELS — where a stop
    # or a bid goes — and a fair value is context, not a level you can place
    # an order at. Crowding it in also left no room for the things that say
    # how far to trust it. It is now its own ORACLE section; see
    # _oracle_rows().

    # Each row says what SIZE it means, because the numbers alone do not. The
    # stop column reads top-to-bottom as a scale-out and the last rung is a
    # full exit, not another third — that asymmetry is the whole point and it
    # has to be legible without the docs.
    out = [line("RECOMMENDED", list(TIER1)),
           line("① ⅓ out · ⅓ trim · first bid  ·  " + note, rec.tier(TIER1))]
    # Tiers 2 and 3 only when they carry something. A block that is one level
    # deep should not grow two rows of dashes to say so.
    for which, label in (
            (TIER2, "② another ⅓ out (close-confirmed) · ⅓ trim · deeper bid"),
            (TIER3, "③ ALL OUT — hard stop, rests at Schwab, touch · final ⅓ trim")):
        if any(v is not None for v in rec.tier(which)):
            out.append(line(label, rec.tier(which)))
    return out


def _beth_tickers(log=print, name="BETH_FUNDS") -> set:
    """BETH_FUNDS (or another list, by `name`) out of app.py, read as SOURCE
    rather than imported.

    `import app` pulls in schwabdev and a Streamlit page — far too much to drag
    into a sheet writer, and it would fail outright anywhere those are absent.
    Parsing the literal list is the same trick benter_targets.py uses on
    STOCK_TICKERS, and it cannot execute anything.

    Returns an empty set on any trouble: a missing tag is cosmetic, while an
    exception here would cost the whole Dashboard.
    """
    try:
        import ast
        tree = ast.parse((Path(__file__).resolve().parent / "app.py").read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    getattr(t, "id", "") == name for t in node.targets):
                return {str(e.value).upper() for e in node.value.elts
                        if isinstance(e, ast.Constant)}
    except Exception as e:                      # noqa: BLE001
        log(f"⚠️  could not read {name} from app.py: {e}")
    return set()


def _signal_row(ticker, signals_df) -> dict:
    if signals_df is None or "Ticker" not in getattr(signals_df, "columns", []):
        return {}
    hit = signals_df[signals_df["Ticker"].astype(str).str.upper()
                     == str(ticker).upper()]
    return hit.iloc[0].to_dict() if len(hit) else {}


def _saty_rows(add, marks, ticker, signals_df, grp, mode="swing") -> None:
    """One mode's SATY section of a ticker block. Never raises."""
    import saty_swing
    label = saty_swing.MODE_INFO[mode]["label"]
    try:
        row = _signal_row(ticker, signals_df)
        lines = saty_swing.dashboard_lines(row, mode)
        held = 0.0
        try:
            g2 = grp[grp["Acct"] != TOTAL]
            held = float(pd.to_numeric(g2["Qty"], errors="coerce").fillna(0).sum())
        except Exception:                                # noqa: BLE001
            pass
        hint = saty_swing.holding_hint(row, held, mode)
        if hint:
            lines.append(hint)
        first = add(["", label, lines[0]])
        marks["label"].append(first)
        for ln in lines[1:]:
            add(["", "", ln])
    except Exception as e:                               # noqa: BLE001
        add(["", label, f"— unavailable ({type(e).__name__}) —"])


def _ttm_row(add, marks, ticker, signals_df, mode="swing") -> None:
    """One TTM SQUEEZE line for a mode; the text cells painted by state."""
    import saty_swing
    import ttm_squeeze
    info = saty_swing.MODE_INFO[mode]
    try:
        row = _signal_row(ticker, signals_df)
        line = saty_swing.ttm_line(row, mode)
        if not line:
            return                       # no bars (e.g. no Schwab symbol)
        r = add(["", f"TTM SQUEEZE · {info['short']}", line])
        marks["label"].append(r)
        marks[ttm_squeeze.highlight_from_row(row, info["ttm"])].append(r)
    except Exception as e:                               # noqa: BLE001
        add(["", f"TTM SQUEEZE · {info['short']}", f"— unavailable ({type(e).__name__}) —"])


def build_dashboard(positions: pd.DataFrame, orders_df=None,
                    quotes: dict | None = None,
                    fenced: set | None = None,
                    signals_df=None, chitra_rows=None,
                    intents_df=None, options=None,
                    token_status=None, hyper=None,
                    only=None, title="DASHBOARD",
                    sections=None) -> tuple[list, dict]:
    """
    One block per ticker: the positions mini-table, then the live Schwab orders
    for that ticker.

    Read-only by construction. Nothing typed by a human lives here, which is the
    whole reason it can be regenerated wholesale every cycle without a merge
    step — and without any risk of eating an intent.

    Returns (rows, marks) where marks records which row numbers are ticker
    headers / section labels / column headers, so formatting can be applied in
    one batch afterwards.

    `sections` limits which blocks render, by name: POSITIONS, RECOMMENDED,
    ORDERS, INDICATORS, FIB, SUBNET, ORACLE, FINANCIALS. None means all of them,
    which is every existing caller — the Dashboard and REST-DASHBOARD are
    unchanged (SUBNET renders only on Bittensor tickers, so asking for it
    everywhere costs the stock tabs nothing).

    Added 2026-11-15 for the CRYPTO tab, where Chakravarti asked for *"the
    INDICATORS section on this. we dont need other sections. Also do the
    RECOMMENDED dip, trim etc too. So only those 2 sections."* The ticker
    header always renders regardless — it is the block's title, not a
    section, and dropping it would leave unlabelled slabs of numbers.
    """
    def want(name: str) -> bool:
        return sections is None or name in sections
    rows: list[list] = []
    # "warn" holds individual A1 refs to paint yellow — a missing stop or a
    # missing trim on a position actually held. The point is discipline: an
    # unprotected holding should be impossible to scroll past.
    marks = {"ticker": [], "label": [], "header": [], "title": [],
             "warn": [], "rec": [], "warn_row": [], "chitra": [],
             "intent": [], "option": [], "ind": [], "beth": [],
             "note": [], "fin_good": [], "fin_bad": [], "fin_neutral": [],
             "peg": [], "fib_buy": [], "fib_trim": [], "fib_hold": [],
             "formula": [], "ttm_on": [], "ttm_bull": [], "ttm_bear": [],
             "ttm_off": []}

    # Which (acct, ticker) have a resting BUY — so a seed waiting to be spent
    # by one can be painted yellow rather than looking freely available.
    try:
        from stocks_cash import open_buy_cash_by_ticker
        open_buys = open_buy_cash_by_ticker(orders_df, log=lambda *_: None)
    except Exception:
        open_buys = {}                 # cosmetic only: never block the write

    def col_of(field: str) -> str:
        """Column letter for a POS_HDR field. Derived, because these shift:
        Live_Price, Day_% and Fenced have each been inserted since."""
        return chr(ord("B") + POS_HDR.index(field))

    def add(vals):
        # Scrub NaN the way _put() does. Google's API rejects the entire
        # batch on a single non-compliant float, so one NaN in one order leg
        # silently blanks the whole tab. Order legs are full of them: a stop
        # order has no Limit_Price, a limit order has no Stop_Price.
        clean = [_scrub(v) for v in vals]
        rows.append(clean + [""] * (DASH_WIDTH - len(clean)))
        return len(rows)                      # 1-based row number

    # Fetched once for the whole sheet, not per block — three HTTP calls,
    # not three per ticker.
    # Which tickers actually got a block, so a perp in a name held ONLY on
    # Hyperliquid can be listed rather than vanishing.
    rendered = set()
    hyper_index = {}
    if hyper:
        try:
            import hyperliquid
            hyper_index = hyperliquid.by_ticker(hyper)
        except Exception:                               # noqa: BLE001
            hyper_index = {}

    n_tickers = positions.loc[positions["Acct"] != TOTAL, "Ticker"].nunique()
    # THE TOKEN DEADLINE BELONGS WHERE HE LOOKS. It was already computed and
    # written — to the Orders tab, A1:B6 — but Chakravarti reads the
    # Dashboard, asked "can you add info when Schwab token expires??" while
    # looking straight at a header that did not carry it. A status nobody
    # sees is not a status. Column L, clear of the prices stamp in H.
    title_row = [title, f"updated {_now()}"] + [""] * (DASH_WIDTH - 2)
    tok = token_status or {}
    if tok:
        days = tok.get("days_left")
        title_row[11] = (f"Schwab token {tok.get('state', 'UNKNOWN')}"
                         f" — expires {tok.get('expires', '?')}"
                         + (f" ({days}d)" if days is not None else ""))
    marks["title"].append(add(title_row))
    # The subtitle describes sections that may not be on this tab. On a tab
    # rendering a subset, count the tickers ACTUALLY shown — positions is
    # empty for a watchlist-only tab, and "0 ticker(s)" above twelve blocks
    # of numbers reads as a failed write.
    shown_n = len(only) if only is not None else n_tickers
    if sections is not None:
        add(["", f"{shown_n} ticker(s) · read-only, regenerated every cycle · "
                 f"sections: {', '.join(sorted(sections))}"])
    else:
        add(["", f"{shown_n} ticker(s) · read-only, regenerated every cycle · "
                 f"ORDERS shows live Schwab orders AND the Orders-tab intents "
                 f"waiting on a close (Type 'CLOSE BELOW/ABOVE', Entered "
                 f"'sheet') · a YELLOW Seed_Reserved means a resting BUY is "
                 f"waiting to spend it — see that ticker's ORDERS block just "
                 f"below. Still reserved, not yet spent: it is debited when "
                 f"the order FILLS."])

    # EARNINGS, up top as well as per block. Buried in a block it is found
    # only by someone already scrolled to that ticker — and the whole point is
    # to be seen before deciding anything.
    held = set(positions.loc[positions["Acct"] != TOTAL, "Ticker"].astype(str))
    due = _earnings_tickers(signals_df, held)
    if due:
        marks["warn_row"].append(
            add(["", f"⚠️  EARNINGS SOON in {len(due)} held name(s): "
                     f"{', '.join(due)} — a gap jumps a close-confirmed stop, "
                     f"and the hard stop is what actually catches it"]))
    add([])

    # Biggest holdings first, by TOTAL market value across every account —
    # alphabetical put a $30 position above a $107,000 one. Ties and
    # unparseable values fall back to the ticker so the order stays stable
    # between runs rather than shuffling.
    real = positions[positions["Acct"] != TOTAL]
    size = (real.assign(_mv=pd.to_numeric(real["Market_Value"], errors="coerce")
                        .fillna(0.0))
                .groupby("Ticker")["_mv"].sum())
    order = sorted(positions["Ticker"].unique(),
                   key=lambda t: (-float(size.get(t, 0.0)), t))

    # BETH'S LIST, WHETHER OR NOT IT IS OWNED.
    #
    # Chakravarti, 2026-10-21: the Dashboard only ever showed tickers he holds
    # or has an order on, so the names he is WATCHING had no block — no
    # indicators, no recommended levels, nothing to decide from. A watchlist
    # you cannot see is not a watchlist.
    #
    # They go on the END rather than interleaved. The sort is by market value
    # descending, so a zero-value name would land at the bottom anyway; naming
    # it explicitly means it stays there if the sort ever changes.
    # print, not log: build_dashboard takes no logger, and this is the one
    # line that says how many watchlist blocks got appended.
    # Sticky notes, folded once rather than per ticker — 60 blocks would
    # otherwise re-read and re-fold the same file 60 times.
    try:
        import ticker_notes
        notes = ticker_notes.current()
    except Exception as e:                      # noqa: BLE001
        print(f"⚠️  ticker notes unavailable: {e}")
        notes = {}

    try:
        import ticker_notes
        seen = ticker_notes.attended()
    except Exception:                                   # noqa: BLE001
        seen = {}

    # DUE DATES, folded once like the notes above rather than per ticker.
    # The DUE tab answers "what is overdue across the universe"; this puts the
    # same answer where the decision is actually made — beside the position,
    # the recommendations and the resting orders for that one name.
    try:
        import ticker_notes
        due_by_ticker = ticker_notes.due_dates()
    except Exception:                                   # noqa: BLE001
        due_by_ticker = {}

    # TAO in dollars, once for the whole sheet. Subnet alpha prices come off
    # the chain denominated in TAO, so every SUBNET block needs this one
    # number and none of them should look it up for itself.
    tao_usd = _tao_usd(signals_df) if (sections is None
                                       or "SUBNET" in sections) else None

    beth = _beth_tickers()
    # IO-FUND tag: on the I/O Fund list but NOT on Beth's (Chakravarti,
    # 2026-12-05). BETH wins where a name is on both.
    io_fund = _beth_tickers(name="IO_FUND", log=lambda *_: None) - beth
    # Unheld IO-FUND names get a block too, not just Beth's (Chakravarti,
    # 2026-12-09: "i need them on dashboard even if i have 0 qty"). Before
    # this they fell through to REST-DASHBOARD and the tag never showed.
    watch_only = sorted((beth | io_fund) - set(str(t).upper() for t in order))
    if watch_only:
        print(f"{len(watch_only)} Beth / IO-FUND ticker(s) not held, listed "
              f"as watchlist: {', '.join(watch_only)}")

    # `only` renders EXACTLY these tickers and nothing else — the mechanism
    # behind REST-DASHBOARD. Every one of them is unheld by construction, so
    # they take the same path a Beth watchlist name already took: a block
    # with no position rows, carrying indicators, levels, ORACLE and
    # FINANCIALS. Nothing new had to be invented for it.
    if only is not None:
        order, watch_only = [], [str(t).upper() for t in only]

    fenced = fenced or set()
    for ticker in list(order) + watch_only:
        grp = positions[positions["Ticker"] == ticker]
        # Emptied rather than branched around, so the holdings loop below
        # simply iterates nothing instead of needing a guard of its own.
        if not want("POSITIONS"):
            grp = grp.iloc[0:0]

        # Fill the price columns here rather than leaving them blank for
        # orders_sheet_prices.py. The job already holds the quotes, and a
        # rebuild that blanks them leaves the tab priceless until the next
        # updater tick — which, with no cron yet, meant indefinitely.
        px = pct = None
        if quotes:
            entry = quotes.get(ticker) or quotes.get(ticker.upper())
            if entry:
                px, pct = _extract_price(entry)

        is_fenced = any(t == ticker for _acct, t in fenced)
        rec, rec_row0 = _rec_for(ticker, px, signals_df, is_fenced)

        # The BETH tag sits in column C, beside the POSITIONS label, so it
        # reads at a glance while scrolling without costing a row.
        on_beth = str(ticker).upper() in beth
        on_io = str(ticker).upper() in io_fund
        # LAST ATTENDED sits in column D, beside the BETH tag. The value of
        # it is comparative — across 140 blocks you are scanning for the
        # ones with no date or an old one, which is why the age in days is
        # shown rather than only the date.
        att = seen.get(str(ticker).upper(), "")
        if att:
            try:
                from datetime import date as _d
                y, m, dd = (int(x) for x in att.split("-"))
                age = (_d.today() - _d(y, m, dd)).days
                att = f"✓ {att}" + (f" ({age}d ago)" if age else " (today)")
            except Exception:                           # noqa: BLE001
                att = f"✓ {att}"
        # DUE sits in column G, clear of the ATTENDED text in D which runs
        # long enough to spill across E and F. It is written for EVERY block,
        # dated or not — see due_tag().
        hdr_row = add([ticker, "POSITIONS" if want("POSITIONS") else "",
                       "BETH" if on_beth else ("IO-FUND" if on_io else ""),
                       att, "", "",
                       due_tag(due_by_ticker.get(str(ticker).upper(), ""))])
        marks["ticker"].append(hdr_row)
        if on_beth or on_io:
            marks["beth"].append(hdr_row)
        # Notes used to sit here, above the numbers. Chakravarti moved them to
        # their own NOTES section just above ORDERS on 2026-12-04 — see below.

        if want("POSITIONS"):
            marks["header"].append(add([""] + POS_HDR))

            # A watchlist name has no rows here. Say so, rather than leaving a
            # bare header — an empty table under a header reads as a broken
            # write.
            if grp.empty:
                add(["", ticker, "—", 0, "", px if px is not None else "",
                     round(pct, 2) if pct is not None else "", 0, 0])

        pos_row = {}                       # acct -> sheet row, for PARKED formulas
        for _, r in grp.iterrows():
            pos_row[str(r["Acct"]).strip()] = len(rows) + 1
            add(["", r["Ticker"], r["Acct"], r["Qty"], r["Avg_Cost"],
                 px if px is not None else "",
                 round(pct, 2) if pct is not None else "",
                 r["Market_Value"], r["Unrealized_PL"], r["Has_Stop"],
                 r["Has_Trim"], r["Has_Dip"], r["Has_Breakout"],
                 "🔒" if (str(r["Acct"]), ticker) in fenced else "",
                 r["Seed_Reserved"],
                 r.get("Borrowed", ""), r.get("Owed", "")])
            # Flag only real (ticker, account) rows. A TOTAL row carries BLANK
            # rather than N — coverage has no honest aggregate — so it is
            # skipped here without needing a special case.
            # Has_Stop and Has_Trim are DISCIPLINE: you hold it, it should be
            # managed, and N is a gap whatever the model thinks. Has_Dip and
            # Has_Breakout are OPTIONAL — not bidding is a choice — so they
            # flag only where a level actually exists to act on. Measured
            # 2026-10-06: flagging all four painted 217 of 260 cells.
            for field in ("Has_Stop", "Has_Trim"):
                if str(r.get(field, "")).strip().upper() == NO:   # P is arranged
                    marks["warn"].append(f"{col_of(field)}{len(rows)}")
            for field, lvl in (("Has_Dip", "Rec_Dip"),
                               ("Has_Breakout", "Rec_Breakout")):
                if (str(r.get(field, "")).strip().upper() == NO
                        and rec is not None and getattr(rec, lvl) is not None):
                    marks["warn"].append(f"{col_of(field)}{len(rows)}")

            # SEED SPOKEN FOR BY A RESTING ORDER. Yellow says the reserve is
            # not freely available: a BUY is sitting at Schwab waiting to
            # spend it, and it is listed in this ticker's own ORDERS block
            # directly below. Chakravarti's ask, 2026-10-13.
            #
            # Not the same as "spent". It is debited on FILL, never on
            # placement — until then the money is still his and the order can
            # be cancelled.
            if (_num(r.get("Seed_Reserved"), 0.0) or 0.0) > 0 and \
                    open_buys.get((str(r["Acct"]).strip()[-3:], ticker)):
                marks["warn"].append(f"{col_of('Seed_Reserved')}{len(rows)}")

        # CHITRA sits with the holdings but outside them: injected at RENDER
        # time, after the TOTAL row is already computed, so her shares can
        # never reach his totals, the market-value sort, coverage, the reserve
        # ledger or the order engine.
        if chitra_rows and want("POSITIONS"):
            crow = _chitra_line(ticker, chitra_rows, quotes)
            if crow:
                marks["chitra"].append(add(crow))

        # HYPERLIQUID sits here for the same structural reason as Chitra and
        # a different substantive one: her money is not his, these perps ARE
        # his but are not shares. Leverage, funding and a liquidation price
        # do not belong in a column of share counts, so they stay outside the
        # TOTAL — while sitting inside the block, because long NVDA at Schwab
        # and 2x long NVDA here is ONE exposure and seeing it in two places
        # is how it gets missed.
        rendered.add(str(ticker).upper())
        if want("POSITIONS"):
            for prow in _parked_lines(ticker, DASH_WIDTH, positions):
                if prow[2] == "PARKED":
                    _parked_values(prow, len(rows) + 1, pos_row, quotes, col_of)
                    marks["formula"].append(len(rows) + 1)
                marks["chitra"].append(add(prow))
            for hrow in _hyper_lines(ticker, hyper_index, DASH_WIDTH):
                marks["chitra"].append(add(hrow))

        # RECOMMENDED levels, between the holdings and the live orders —
        # deliberately adjacent to both, because the question they answer is
        # "the flag says N; N compared to what?"
        #
        # Fenced if ANY account fences this ticker. Fencing is per (ticker,
        # account) but these levels are a property of the stock, and a holding
        # fenced anywhere is one being held as core somewhere.
        rec_lines = _rec_rows(ticker, px, signals_df, is_fenced, DASH_WIDTH,
                              rec=rec, row0=rec_row0) if want("RECOMMENDED") else []
        if rec_lines:
            first = add(rec_lines[0])
            for extra in rec_lines[1:]:
                add(extra)
            # (first_row, how_many) so the painter colours the whole block —
            # the tiers vary in number, so a fixed 2-row span would either
            # miss a row or bleed onto the spacer below it.
            marks["rec"].append((first, len(rec_lines)))

        # NOTES, just above ORDERS. Chakravarti, 2026-12-04: "create a row
        # called NOTES - maybe place right before the ORDERS row ... NOTE
        # acct, ticker and actual text". One row per dated fragment: Date ·
        # Acct · Note, the text spilling right across the empty cells. The
        # label row is written even with no notes (Dashboard tabs only), so
        # there is always a visible place for one; a tab without ORDERS shows
        # the section only when a note actually exists.
        #
        # Changed the same day: the notes are typed straight into the NOTES
        # tab (TICKER · Date · NOTES), and this line shows the first
        # NOTES_SHOWN of that ticker's rows there, "; "-joined, then any older
        # `note`-verb notes. Read once per cycle by load_sheet_notes().
        tk = str(ticker).upper()
        my_notes = list(_SHEET_NOTES.get(tk, [])) + \
            [(d, t) for d, t in notes.get(tk, [])]
        if my_notes or want("ORDERS"):
            add([])
            shown = my_notes[:NOTES_SHOWN]
            line = "; ".join(f"{d} {t}".strip() for d, t in shown)
            more = len(my_notes) - len(shown)
            if more > 0:
                line += f"   (+{more} more on the NOTES tab)"
            r = add(["", "NOTES", line or "— none —"])
            marks["label"].append(r)
            if shown:
                marks["note"].append(r)

        # SATY, between NOTES and ORDERS (Chakravarti, 2026-12-10). Swing
        # mode on the daily chart: CALL / PUT state, and for READY names the
        # ~0.50 delta 30-45 day contract with the 0DTE playbook's stops.
        # Main Dashboard only (`only` is None) — REST-DASHBOARD and CRYPTO
        # are not his trading universe for this.
        #
        # 2026-12-12: all three modes, each followed by its TTM Squeeze, on
        # the Dashboard AND REST-DASHBOARD ("SATY-MULTI-DAY ... have TTD
        # Squeeze row for MULTI DAY, Then SATY-SWING followed by TTD Squeeze
        # for swing. etc."; "yes REST should get all too"). Not on CRYPTO:
        # its sections exclude SATY.
        if want("SATY"):
            import saty_swing
            add([])
            for mode in saty_swing.MODES:
                _saty_rows(add, marks, ticker, signals_df, grp, mode)
                _ttm_row(add, marks, ticker, signals_df, mode)

        # ORDERS. Skipped entirely on a tab that has no brokerage side to
        # it — the CRYPTO tab holds subnet alpha in a Bittensor wallet, and
        # "— no open orders —" under every block would be noise asserting
        # the absence of something that could never have been there.
        if want("ORDERS"):
            add([])
            marks["label"].append(add(["", "ORDERS"]))
            marks["header"].append(add([""] + ORD_HDR))

            legs = pd.DataFrame()
            if orders_df is not None and not getattr(orders_df, "empty", True):
                legs = orders_df[orders_df["Ticker"].astype(str).str.upper() == ticker]
            for _, o in legs.iterrows():
                add(["", acct_key(o.get("Account")), o.get("Side", ""),
                     o.get("Order_Type", ""), o.get("Remaining_QTY", o.get("QTY", "")),
                     o.get("Limit_Price", ""), o.get("Stop_Price", ""),
                     o.get("Status", ""), str(o.get("Entered_Time", ""))[:16],
                     o.get("Order_ID", "")])

            # SHEET INTENTS, under the resting orders. Without them a block could
            # say Has_Stop = P and then show nothing at all underneath, which is
            # the Dashboard asserting protection it never points at.
            #
            # Same columns, deliberately. Trigger_Price goes in Stop_Price because
            # both mean the same thing — the price that ACTIVATES the order — and
            # Limit_Price stays blank because the engine derives the limit from
            # the live market at submit time, not from anything typed here.
            wait = pd.DataFrame()
            if intents_df is not None and not getattr(intents_df, "empty", True):
                wait = intents_df[intents_df["Ticker"].astype(str).str.upper() == ticker]
            for _, o in wait.iterrows():
                marks["intent"].append(add(
                    ["", o.get("Account", ""), o.get("Side", ""),
                     # The mechanism is the one thing that must not be mistaken: a
                     # CLOSE trigger cannot be hit by a wick, and does nothing at
                     # all while Pi 1 is down.
                     f"CLOSE {o.get('Close_Is', '')}".strip(),
                     o.get("Qty", ""), "", o.get("Trigger_Price", ""),
                     o.get("Status", "") or "waiting", "sheet",
                     o.get("Row_ID", "")]))

            # OPTION POSITIONS, in the same list. A covered call is an obligation
            # to deliver shares at the strike — functionally a resting trim — so
            # burying it on another tab is how 100 shares end up double-promised.
            opt_legs = [o for o in (options or [])
                        if str(o.get("underlying", "")).upper() == ticker]
            for o in sorted(opt_legs, key=lambda x: (x.get("expiry") or "",
                                                     x.get("strike") or 0)):
                short = (o.get("Qty") or 0) < 0
                kind = {"C": "CALL", "P": "PUT"}.get(o.get("right"), "?")
                tied = o.get("Shares_Tied") or 0
                marks["option"].append(add(
                    ["", o.get("Acct", ""), "SHORT" if short else "LONG",
                     f"{kind} {o.get('expiry', '')}",
                     abs(o.get("Qty") or 0), "", o.get("strike", ""),
                     (f"{tied:g} shares tied" if tied else
                      (f"${o['Cash_Tied']:,.0f} cash tied" if o.get("Cash_Tied")
                       else "open")),
                     "option", o.get("symbol", "")]))

            if legs.empty and wait.empty and not opt_legs:
                add(["", "— no open orders —"])

        # INDICATORS, after the orders. Everything jobStocksSignals computed
        # for this ticker, grouped so it can be read rather than dumped as a
        # 57-column wall.
        ind_lines = _ind_rows(ticker, signals_df, DASH_WIDTH) \
            if want("INDICATORS") else []
        if ind_lines:
            add([])
            marks["label"].append(add(["", "INDICATORS"]))
            for i, line in enumerate(ind_lines):
                r = add(line)
                # Even rows are the field NAMES, odd are the values — the
                # names get the header tint so the pairs stay legible.
                (marks["header"] if i % 2 == 0 else marks["ind"]).append(r)

        # FIB, directly under INDICATORS — where he drew the green bar. The
        # label row carries the verdict and is the one painted: green in a
        # buy zone, red in a trim zone, blue otherwise. Rendered only where
        # the signals CSV carries Fib_* columns, so the CRYPTO tab (whose
        # sections exclude it) and an old CSV are both untouched.
        fib_label, fib_lines, fib_action = _fib_rows(
            ticker, px, signals_df, DASH_WIDTH) if want("FIB") else (None, [], "")
        if fib_label:
            add([])
            r = add(fib_label)
            marks[{"BUY": "fib_buy", "TRIM": "fib_trim"}.get(
                fib_action, "fib_hold")].append(r)
            for i, line in enumerate(fib_lines):
                r = add(line)
                (marks["header"] if i % 2 == 0 else marks["ind"]).append(r)

        # SUBNET, directly under INDICATORS and in FINANCIALS' slot — the
        # on-chain fundamentals for a Bittensor subnet alpha. Renders on
        # exactly the six tickers taostats.TICKER_NETUID knows and nothing
        # else, so the stock Dashboard is untouched.
        sn_lines, sn_note = _subnet_rows(ticker, DASH_WIDTH, tao_usd) \
            if want("SUBNET") else ([], "")
        if sn_lines:
            add([])
            # The age rides in the label row. A cached on-chain figure that
            # cannot say how old it is would be indistinguishable from a live
            # one, and this section refreshes once a day by design.
            marks["label"].append(add(["", "SUBNET", sn_note]))
            for i, line in enumerate(sn_lines):
                r = add(line)
                (marks["header"] if i % 2 == 0 else marks["ind"]).append(r)

        # ORACLE, its own section rather than one cell in RECOMMENDED.
        # Chakravarti uses it as confluence alongside his own read, not as a
        # trade trigger, so it gets room to show its working — the value, the
        # six-factor panel, and how much history the anchor rests on.
        orc_lines = _oracle_rows(ticker, px, DASH_WIDTH) \
            if want("ORACLE") else []
        if orc_lines:
            add([])
            marks["label"].append(add(["", "ORACLE"]))
            for i, line in enumerate(orc_lines):
                r = add(line)
                (marks["header"] if i % 2 == 0 else marks["ind"]).append(r)

        # FINANCIALS, directly under ORACLE. He asked for PE and PEG to
        # start with and said plainly it is meant to grow: "slowly i want
        # to build some more fundamental analysis". Separate from ORACLE
        # because these are raw reported figures, not a model's output,
        # and the difference matters when one of them looks wrong.
        fin_lines, fin_verdict, fin_why, peg_col = _financial_rows(
            ticker, DASH_WIDTH) if want("FINANCIALS") else ([], "", "", None)
        if fin_lines:
            add([])
            hdr = ["", "FINANCIALS"]
            if fin_verdict:
                hdr += [fin_verdict, fin_why]
            r = add(hdr)
            # The verdict colours the LABEL, not every cell: one strong
            # claim in one place, with its reasons beside it, rather than a
            # wash of colour that makes each figure look judged.
            marks[{"GOOD": "fin_good", "BAD": "fin_bad",
                   "NEUTRAL": "fin_neutral"}.get(fin_verdict, "label")
                  ].append(r)
            for i, line in enumerate(fin_lines):
                r = add(line)
                (marks["header"] if i % 2 == 0 else marks["ind"]).append(r)
                if peg_col and i % 2 == 1:
                    marks["peg"].append(f"{peg_col}{r}")
        add([])
        add([])

    # The wallet summary, once, at the foot. The per-ticker lines above say
    # what is held; this says what each wallet is worth, how levered it is,
    # and whether there is any room left — none of which belongs on a row
    # about one ticker.
    if hyper:
        try:
            import hyperliquid
            srows = hyperliquid.summary_rows(hyper, DASH_WIDTH,
                                             shown=rendered)
            for i, line in enumerate(srows):
                r = add(line)
                if i == 0:
                    marks["label"].append(r)
                elif i == 1:
                    marks["header"].append(r)
        except Exception as e:                          # noqa: BLE001
            # NOT a bare pass. A silent swallow here hid a KeyError during
            # development and the section simply never appeared, with
            # nothing anywhere to say why — the same failure shape this
            # module keeps getting bitten by.
            rows.append([f"⚠️  Hyperliquid summary failed: "
                         f"{type(e).__name__}: {e}"]
                        + [""] * (DASH_WIDTH - 1))

    return rows, marks


# Chakravarti's saved TradingView layout — it already carries his indicators,
# so the link only has to hand it a symbol. Override if the layout changes.
TV_CHART = os.getenv("TRADINGVIEW_CHART", "ajSFidjP")


def _tv_url(ticker: str) -> str:
    """No exchange prefix on purpose.

    The obvious form is NASDAQ:AEHR, but these holdings span NASDAQ, NYSE and
    NYSE Arca (IBIT, ARKB, HODL...), and a hardcoded prefix breaks every ticker
    that is not on that exchange. A bare symbol lets TradingView resolve the
    primary listing itself.
    """
    return f"https://www.tradingview.com/chart/{TV_CHART}/?symbol={ticker}"


def _link_tickers(ws, rows, marks, log):
    """Turn each block's ticker label into a TradingView hyperlink.

    Written separately from the bulk update, and only over the ticker cells,
    because a formula needs USER_ENTERED while the data wants RAW — sending the
    whole table as USER_ENTERED would let Sheets reinterpret values it has no
    business touching, such as an order's Entered timestamp becoming a date.

    Best-effort, like _paint: a link is a convenience, the data is not.
    """
    try:
        payload = []
        for r in marks.get("ticker", []):
            t = str(rows[r - 1][0]).strip()
            if not t:
                continue
            payload.append({"range": f"A{r}",
                            "values": [[f'=HYPERLINK("{_tv_url(t)}","{t}")']]})
        if payload:
            ws.batch_update(payload, value_input_option="USER_ENTERED")
            log(f"Dashboard: {len(payload)} ticker(s) linked to TradingView")
    except Exception as e:
        log(f"⚠️  dashboard TradingView links skipped (data is fine): {e}")


def _paint(ws, marks, log):
    """Cosmetics. Best-effort — never let a formatting call lose the data."""
    cyan_link = {"backgroundColor": {"red": 0.80, "green": 0.95, "blue": 1.0},
                 "textFormat": {"bold": True, "underline": True,
                                "foregroundColor": {"red": 0.05, "green": 0.25,
                                                    "blue": 0.75}}}
    bold = {"textFormat": {"bold": True}}
    yellow = {"backgroundColor": {"red": 1.0, "green": 0.95, "blue": 0.60},
              "textFormat": {"bold": True}}
    title = {"backgroundColor": {"red": 0.20, "green": 0.25, "blue": 0.35},
             "textFormat": {"bold": True, "fontSize": 12,
                            "foregroundColor": {"red": 1.0, "green": 1.0, "blue": 1.0}}}
    plain = {"backgroundColor": {"red": 1.0, "green": 1.0, "blue": 1.0},
             # `italic` must be reset here too, not just set below. Blocks are
             # ordered by market value and move between runs, so any attribute
             # this reset forgets ends up on an unrelated row next cycle —
             # which is how last run's yellow landed on this run's Y cells.
             "textFormat": {"bold": False, "underline": False, "italic": False,
                            "fontSize": 10,
                            "foregroundColor": {"red": 0.0, "green": 0.0,
                                                "blue": 0.0}}}
    try:
        # WIPE FORMATTING FIRST. ws.clear() removes VALUES ONLY — formatting
        # survives it. Because the blocks are ordered by market value they move
        # between runs, so last run's yellow ended up on this run's Y cells,
        # TOTAL rows and blank spacers. Every paint below must therefore be
        # absolute, never additive.
        #
        # Deliberately wider than the data: a shorter table this cycle would
        # otherwise leave the tail of a longer one still coloured.
        ws.format(f"A1:{_last_col()}1000", plain)

        if marks.get("title"):
            ws.format([f"A{r}:{_last_col()}{r}" for r in marks["title"]], title)
        if marks["ticker"]:
            # Column A only. The ticker is the thing worth spotting while
            # scrolling; the "POSITIONS" label beside it is just furniture.
            ws.format([f"A{r}" for r in marks["ticker"]], cyan_link)
        if marks["label"]:
            ws.format([f"B{r}" for r in marks["label"]], yellow)
        if marks.get("note"):
            # Warm paper, italic. Distinct from every machine-generated
            # colour on the tab, because this is the one line a human wrote.
            ws.format([f"C{r}:{_last_col()}{r}" for r in marks["note"]],
                      {"backgroundColor": {"red": 1.0, "green": 0.98,
                                           "blue": 0.88},
                       "textFormat": {"italic": True,
                                      "foregroundColor": {"red": 0.35,
                                                          "green": 0.28,
                                                          "blue": 0.0}}})
        if marks.get("beth"):
            # The cyan Chakravarti used by hand on SNDK — same shade as the
            # ticker link so the two read as one header rather than competing.
            ws.format([f"C{r}" for r in marks["beth"]],
                      {"backgroundColor": {"red": 0.47, "green": 0.90,
                                           "blue": 0.90},
                       "textFormat": {"bold": True,
                                      "foregroundColor": {"red": 0.0,
                                                          "green": 0.20,
                                                          "blue": 0.35}}})

        # FINANCIALS verdict and the PEG cell. His colours, 2026-11-09:
        # green when the financials look really good, red when bad, blue
        # when neutral, and orange on PEG below 1.
        for key, rgb in (("fin_good", (0.72, 0.93, 0.72)),
                         ("fin_bad", (0.98, 0.76, 0.76)),
                         ("fin_neutral", (0.78, 0.87, 0.98))):
            if marks.get(key):
                ws.format([f"B{r}:{_last_col()}{r}" for r in marks[key]],
                          {"backgroundColor": dict(zip(
                               ("red", "green", "blue"), rgb)),
                           "textFormat": {"bold": True}})
        # FIB verdict — the whole row, A to the last column, the way he drew
        # it. Same three shades as the FINANCIALS verdict so green / red /
        # blue mean the same thing everywhere on the tab.
        for key, rgb in (("fib_buy", (0.72, 0.93, 0.72)),
                         ("fib_trim", (0.98, 0.76, 0.76)),
                         ("fib_hold", (0.78, 0.87, 0.98))):
            if marks.get(key):
                ws.format([f"A{r}:{_last_col()}{r}" for r in marks[key]],
                          {"backgroundColor": dict(zip(
                               ("red", "green", "blue"), rgb)),
                           "textFormat": {"bold": True}})
        # TTM SQUEEZE, C to the last column (B keeps the yellow label).
        # Orange = red dots, squeeze building; green / red = fired up / down
        # in the last 8 bars; faint grey = nothing going on.
        for key, rgb in (("ttm_on", (1.0, 0.80, 0.55)),
                         ("ttm_bull", (0.72, 0.93, 0.72)),
                         ("ttm_bear", (0.98, 0.76, 0.76)),
                         ("ttm_off", (0.96, 0.96, 0.98))):
            if marks.get(key):
                ws.format([f"C{r}:{_last_col()}{r}" for r in marks[key]],
                          {"backgroundColor": dict(zip(
                               ("red", "green", "blue"), rgb)),
                           "textFormat": {"bold": key != "ttm_off"}})
        if marks.get("peg"):
            ws.format(marks["peg"],
                      {"backgroundColor": {"red": 0.98, "green": 0.65,
                                           "blue": 0.25},
                       "textFormat": {"bold": True}})

        if marks["header"]:
            ws.format([f"B{r}:{_last_col()}{r}" for r in marks["header"]], bold)
        if marks.get("warn_row"):
            ws.format([f"A{r}:{_last_col()}{r}" for r in marks["warn_row"]],
                      {"backgroundColor": {"red": 1.0, "green": 0.90, "blue": 0.80},
                       "textFormat": {"bold": True,
                                      "foregroundColor": {"red": 0.60, "green": 0.15,
                                                          "blue": 0.0}}})
        if marks.get("ind"):
            # Faint grey. Indicators are reference, not something to act on —
            # they should read as background behind the orders above them,
            # not compete with the yellow warnings for attention.
            ws.format([f"B{r}:{_last_col()}{r}" for r in marks["ind"]],
                      {"backgroundColor": {"red": 0.96, "green": 0.96,
                                           "blue": 0.98}})
        if marks.get("option"):
            # Amber: an obligation, not an order you placed and can simply
            # cancel. A short call will be exercised against you if it is in
            # the money, whatever anything here thinks.
            ws.format([f"B{r}:{_last_col()}{r}" for r in marks["option"]],
                      {"backgroundColor": {"red": 1.0, "green": 0.93, "blue": 0.80}})
        if marks.get("intent"):
            # Mint, distinct from the resting Schwab orders beside them. These
            # fire only on a completed daily CLOSE and only while Pi 1 is
            # alive, which is a materially weaker claim than an order sitting
            # at the broker — so they must not look identical to one.
            ws.format([f"B{r}:{_last_col()}{r}" for r in marks["intent"]],
                      {"backgroundColor": {"red": 0.89, "green": 0.96, "blue": 0.91}})
        if marks.get("chitra"):
            # Lavender, distinct from every other colour on the tab. Her rows
            # sit inside his blocks and must never be mistaken for his.
            ws.format([f"B{r}:{_last_col()}{r}" for r in marks["chitra"]],
                      {"backgroundColor": {"red": 0.93, "green": 0.90, "blue": 0.98}})
        if marks.get("rec"):
            # Grey and italic, NOT the yellow used for ORDERS/labels. These are
            # advisory levels, not state — and nothing on this tab should look
            # like a resting order unless it is one.
            ws.format([f"B{r}:{_last_col()}{r + n - 1}" for r, n in marks["rec"]],
                      {"backgroundColor": {"red": 0.94, "green": 0.94, "blue": 0.96},
                       "textFormat": {"italic": True,
                                      "foregroundColor": {"red": 0.30, "green": 0.30,
                                                          "blue": 0.40}}})
        if marks.get("warn"):
            ws.format(marks["warn"], {
                "backgroundColor": {"red": 1.0, "green": 0.92, "blue": 0.45},
                "textFormat": {"bold": True,
                               "foregroundColor": {"red": 0.45, "green": 0.25,
                                                   "blue": 0.0}}})
            log(f"Dashboard: {len(marks['warn'])} unprotected cell(s) flagged")
    except Exception as e:
        log(f"⚠️  dashboard formatting skipped (data is fine): {e}")


def _app_list(name: str) -> list:
    """A list literal from app.py by AST — same approach as oracle_value.

    Parsed rather than imported: app.py is a Streamlit module and importing
    it drags in the whole UI, which is neither available nor wanted on Pi 1.
    """
    import ast
    tree = ast.parse((Path(__file__).resolve().parent / "app.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == name for t in node.targets):
            return [str(e.value).upper() for e in node.value.elts
                    if isinstance(e, ast.Constant)]
    return []


def all_tickers() -> list:
    """STOCK_TICKERS from app.py."""
    return _app_list("STOCK_TICKERS")


def crypto_tickers() -> list:
    """CRYPTO_DASHBOARD from app.py — the CRYPTO tab's universe."""
    return _app_list("CRYPTO_DASHBOARD")


DUE_TAB = os.getenv("GSHEET_DUE_TAB", "DUE")
DUE_HDR = ["Ticker", "Due", "Days", "State", "Where", "Held",
           "Last_Attended", "Note"]


def _due_sort_key(days):
    """Past due first, then undated, then the rest — Chakravarti's order.

    (bucket, tiebreak). The undated bucket sits in the MIDDLE deliberately:
    a ticker with no due date is not a ticker with nothing to do, it is one
    you have never decided about, and burying those under six months of
    future dates is how they stay undecided.

    Within past-due, the most overdue leads. Within future, the soonest.
    """
    if days is None:
        return (1, 0)
    if days < 0:
        return (0, days)            # -30 before -2
    return (2, days)                # today, then tomorrow, ...


def due_state(days) -> str:
    """How many days out a due date is, in words. "" when it is unset.

    ONE function because this wording appears twice: on the DUE tab, which
    sorts the whole universe by it, and on each Dashboard ticker block, which
    shows it in place. Two copies would drift, and the day they disagreed the
    tab you happened to be looking at would decide what you believed.
    """
    if days is None:
        return ""
    if days < 0:
        return f"🔴 PAST DUE {-days}d"
    if days == 0:
        return "🟠 DUE TODAY"
    if days <= 7:
        return f"🟡 in {days}d"
    return f"in {days}d"


def due_tag(iso, today=None) -> str:
    """The Dashboard's due cell: "DUE 2026-12-10 · in 22d", or "DUE —".

    THE BLANK CASE IS THE POINT. Chakravarti, 2026-11-18: "include DUE blank
    for ones that are blank too". A block with no due date and a block where
    the label was simply not written look identical if the label is omitted,
    and the first needs a decision while the second is a bug. Printing "DUE —"
    on every block makes the universe scannable for what has never been dated.
    """
    from datetime import date as _date
    today = today or _date.today()
    if not iso:
        return "DUE —"
    try:
        y, m, d = (int(x) for x in str(iso).split("-"))
        days = (_date(y, m, d) - today).days
    except Exception:                                   # noqa: BLE001
        return f"DUE {iso}"
    state = due_state(days)
    return f"DUE {iso} · {state}" if state else f"DUE {iso}"


def due_rows(book_tickers, held, log=print, notes_path=None) -> tuple[list, dict]:
    """(rows, marks) for the DUE tab. Pure — no sheet access, so it is testable.

    `notes_path` overrides where the ledger is read from. It exists for the
    tests: ticker_notes binds its default path at import, so pointing the
    module global somewhere else after the fact does nothing, and a test that
    appeared to use a temp file would silently read the real one.
    """
    try:
        import ticker_notes
        kw = {"path": notes_path} if notes_path else {}
        due = ticker_notes.due_dates(**kw)
        seen = ticker_notes.attended(**kw)
        notes = ticker_notes.current(**kw)
    except Exception as e:                              # noqa: BLE001
        log(f"⚠️  DUE: ticker notes unavailable: {e}")
        due, seen, notes = {}, {}, {}

    from datetime import date as _date
    today = _date.today()

    def days_for(iso):
        try:
            y, m, d = (int(x) for x in iso.split("-"))
            return (_date(y, m, d) - today).days
        except Exception:                               # noqa: BLE001
            return None

    items = []
    for t, where in sorted(book_tickers.items()):
        iso = due.get(t, "")
        days = days_for(iso) if iso else None
        state = due_state(days)
        att = seen.get(t, "")
        if att:
            try:
                y, m, d = (int(x) for x in att.split("-"))
                age = (today - _date(y, m, d)).days
                att = f"{att} ({age}d ago)" if age else f"{att} (today)"
            except Exception:                           # noqa: BLE001
                pass
        frag = notes.get(t) or []
        note = "  ·  ".join(txt for _when, txt in frag)[:300]
        items.append((_due_sort_key(days), t, iso, days, state, where,
                      "✓" if t in held else "", att, note))

    items.sort(key=lambda x: (x[0], x[1]))

    marks = {"title": [], "header": [], "overdue": [], "today": [],
             "undated": [], "label": []}
    rows = []

    def add(vals):
        rows.append([_scrub(v) for v in vals]
                    + [""] * (len(DUE_HDR) - len(vals)))
        return len(rows)

    n_over = sum(1 for i in items if i[3] is not None and i[3] < 0)
    n_none = sum(1 for i in items if i[3] is None)
    marks["title"].append(add([
        DUE_TAB, f"updated {_now()}"]))
    add(["", f"{len(items)} ticker(s) across Dashboard, REST-DASHBOARD and "
             f"CRYPTO · {n_over} past due · {n_none} with no date · "
             f"read-only, regenerated every cycle"])
    add([])
    marks["header"].append(add(DUE_HDR))

    bucket = None
    for key, t, iso, days, state, where, held_mark, att, note in items:
        if key[0] != bucket:
            bucket = key[0]
            label = {0: "PAST DUE", 1: "NO DATE SET",
                     2: "UPCOMING"}[bucket]
            marks["label"].append(add(["", f"— {label} —"]))
        r = add([t, iso, "" if days is None else days, state, where,
                 held_mark, att, note])
        if days is None:
            marks["undated"].append(r)
        elif days < 0:
            marks["overdue"].append(r)
        elif days == 0:
            marks["today"].append(r)
    return rows, marks



def _write_then_trim(ws, rows) -> None:
    """Overwrite from A1, then clear only the rows below the new end.

    Clearing the whole tab FIRST meant a failed write left it blank — the
    DUE tab was found that way 2026-12-09. Rows are padded to full width so
    a shorter new row still overwrites the old row's trailing cells.
    """
    body = [list(r) + [""] * (DASH_WIDTH - len(r)) for r in rows]
    ws.update(values=body, range_name=f"A1:{_last_col()}{len(body)}",
              value_input_option="USER_ENTERED")
    if ws.row_count > len(body):
        ws.batch_clear([f"A{len(body) + 1}:{_last_col()}{ws.row_count}"])

def write_due_tab(book, positions, log=print, **kw) -> int:
    """DUE: every ticker on the three dashboards, ordered by what is overdue.

    Chakravarti, 2026-11-16: *"i want all tickers from DASHBOARD,
    RESTDASHBOARD and CRYPTO to show here. With due dates. Show past due
    first and empty next and then rest."*

    One tab for "what needs a decision", across a universe spread over three
    tabs that are each ordered by something else entirely. Nothing here is
    typed by a human — the dates come from the notes ledger via the `due`
    verb — so it can be regenerated wholesale like every other tab.
    """
    try:
        ws = book.worksheet(DUE_TAB)
    except Exception:                                    # noqa: BLE001
        log(f"DUE: no '{DUE_TAB}' tab — skipping")
        return 0

    held = set()
    try:
        held = set(positions.loc[positions["Acct"] != TOTAL,
                                 "Ticker"].astype(str).str.upper())
    except Exception:                                    # noqa: BLE001
        pass

    # WHERE each ticker is rendered, so a name can be found again. Built in
    # reverse precedence: Dashboard wins over REST-DASHBOARD for a held name,
    # because that is the tab it actually appears on.
    where: dict[str, str] = {}
    for t in crypto_tickers():
        where[str(t).upper()] = "CRYPTO"
    for t in all_tickers():
        where.setdefault(str(t).upper(), "REST-DASHBOARD")
    try:
        for t in (_beth_tickers(log=lambda *_: None)
                  | _beth_tickers(name="IO_FUND", log=lambda *_: None)):
            where[str(t).upper()] = "DASHBOARD"
    except Exception:                                    # noqa: BLE001
        pass
    for t in held:
        where[t] = "DASHBOARD"
    # A ticker with a due date but no longer in any list still has to appear,
    # or clearing it would be impossible from the tab that reports it.
    try:
        import ticker_notes
        for t in ticker_notes.due_dates():
            where.setdefault(t, "(not listed)")
    except Exception:                                    # noqa: BLE001
        pass

    if not where:
        log("DUE: no tickers to list — skipping")
        return 0

    rows, marks = due_rows(where, held, log=log)
    need = len(rows) + 30
    if int(getattr(ws, "row_count", 0) or 0) < need:
        ws.resize(rows=need)
    last = chr(ord("A") + len(DUE_HDR) - 1)
    # WRITE FIRST, THEN CLEAR ONLY WHAT IS BELOW. It used to clear the whole
    # tab and then write; 2026-12-09 the write failed after the clear and
    # Chakravarti found DUE blank ("My due tab has gone blank??"). Now a
    # failed write leaves the previous cycle's list in place, and the clear
    # can only ever remove rows past the new end.
    ws.update(values=rows, range_name=f"A1:{last}{len(rows)}",
              value_input_option="USER_ENTERED")
    if ws.row_count > len(rows):
        ws.batch_clear([f"A{len(rows) + 1}:{last}{ws.row_count}"])
    _paint_due(ws, marks, last, log)
    log(f"DUE: {len(where)} ticker(s)")
    return len(where)


def _paint_due(ws, marks, last_col, log=print) -> None:
    """Colour the DUE tab. Cosmetic — never let it cost the write."""
    try:
        fmts = [
            ("title", {"textFormat": {"bold": True, "fontSize": 12}}),
            ("header", {"textFormat": {"bold": True},
                        "backgroundColor": {"red": .85, "green": .87, "blue": .92}}),
            ("label", {"textFormat": {"bold": True, "italic": True},
                       "backgroundColor": {"red": .93, "green": .93, "blue": .93}}),
            ("overdue", {"backgroundColor": {"red": 1.0, "green": .80, "blue": .80}}),
            ("today", {"backgroundColor": {"red": 1.0, "green": .92, "blue": .75}}),
            ("undated", {"backgroundColor": {"red": .95, "green": .95, "blue": .95}}),
        ]
        for name, fmt in fmts:
            spans = [f"A{r}:{last_col}{r}" for r in marks.get(name, [])]
            if spans:
                ws.format(spans, fmt)
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  DUE: could not paint ({e})")


SATY_TAB = os.getenv("GSHEET_SATY_TAB", "SATY-Trades")
SATY_CRYPTO_TAB = os.getenv("GSHEET_SATY_CRYPTO_TAB", "SATY-Crypto")
# 2026-12-12 to 12-24 the block started at row 52 (rows 1-51 were his notes).
# 2026-12-24 he moved his notes elsewhere: *"first top summary section 1 line
# per ticker"* — A:D sorted by MULTI-DAY strength, E:H by SWING, I:L by
# POSITION; ticker cell "ARM-18" when held. Then a blank row, then the
# detailed block (A:D) as before. So the tab is written from row 1 now.
SATY_ROW0 = 1
SATY_LAST = "Z"              # clear A1:Z — a stale wider layout must not linger
SATY_COLS = 12               # A:L, the three summary tables
SATY_ORDER = {"READY": 0, "SETUP": 1, "LATE": 2, "EXTENDED": 3, "TRIGGER": 4,
              "WAIT": 5}


def build_saty_trades(tickers, signals_df, positions=None, updated="",
                      crypto=False) -> list[list]:
    """The detail block of SATY-Trades / SATY-Crypto (below the summary): [TICKER, MD, SW, POS].

    One ticker per block, the same ticker across all three columns. Sorted
    by the MULTI-DAY read: a CALL / PUT READY there first (his choice), then
    the rest by MULTI-DAY state. No blank rows between tickers.
    """
    import saty_swing
    modes = saty_swing.MODES
    src = "Yahoo bars" if crypto else "Schwab bars"
    rows = [["TICKER"] + [f"{saty_swing.MODE_INFO[m]['label']} · "
                          f"{saty_swing.MODE_INFO[m]['bar']} bars" for m in modes]]
    rows[0][1] += f"  ({src}" + (f" · updated {updated}" if updated else "") + ")"
    if signals_df is None or "Ticker" not in getattr(signals_df, "columns", []):
        rows.append(["", "— no SATY read this cycle —", "", ""])
        return rows
    held = _held_by_ticker(positions)
    want = {str(t).upper() for t in tickers}
    sig = signals_df[signals_df["Ticker"].astype(str).str.upper().isin(want)]
    recs = []
    for _, r in sig.iterrows():
        row = r.to_dict()
        if not any(saty_swing.state_of(row, m) for m in modes):
            continue
        md = saty_swing.state_of(row, "multiday")
        recs.append((SATY_ORDER.get(md, 9), str(row["Ticker"]).upper(), row))
    recs.sort(key=lambda x: (x[0], x[1]))
    if not any(o == 0 for o, _, _ in recs):
        rows.append(["", "No CALL / PUT is READY on MULTI-DAY now.", "", ""])
    divided = False
    for o, t, row in recs:
        if o > 0 and not divided and any(x == 0 for x, _, _ in recs):
            rows.append(["— NOT READY —", "(on MULTI-DAY)", "", ""])
            divided = True
        cols = []
        for m in modes:
            lines = saty_swing.dashboard_lines(row, m, crypto=crypto)
            hint = saty_swing.holding_hint(row, float(held.get(t, 0) or 0), m)
            if hint:
                lines.append(hint)
            sq = saty_swing.ttm_line(row, m)
            lines.append(f"TTM {saty_swing.MODE_INFO[m]['short']}: {sq}" if sq
                         else "TTM: —")
            # 2026-12-20: two combined verdicts (our framing, not Saty's yet)
            c1 = saty_swing.combo_line(row, m)
            if c1:
                lines.append(f"COMBINED (ATR + Ribbon + PO): {c1}")
                c2 = saty_swing.combo_ttm_line(row, m)
                if c2:
                    lines.append(f"COMBINED + TTM: {c2}")
            cols.append(lines)
        for k in range(max(len(c) for c in cols)):
            rows.append([t if k == 0 else ""] + [c[k] if k < len(c) else "" for c in cols])
    have = {t for _, t, _ in recs}
    short = sorted(want - have)
    if short:
        rows.append(["— NO READ —", "no bars or not enough history: "
                     + ", ".join(short), "", ""])
    return rows


def _held_by_ticker(positions) -> dict:
    try:
        p = positions[positions["Acct"] != TOTAL]
        q = pd.to_numeric(p["Qty"], errors="coerce").fillna(0)
        return q.groupby(p["Ticker"].astype(str).str.upper()).sum().to_dict()
    except Exception:                                    # noqa: BLE001
        return {}


def _ticker_qty(t: str, held: dict, crypto: bool) -> str:
    """ "ARM-18" when shares are held, else "ARM". Crypto: ticker only."""
    q = float(held.get(t, 0) or 0)
    if crypto or abs(q) < 1e-9:
        return t
    return f"{t}-{int(q) if abs(q - round(q)) < 1e-9 else round(q, 1)}"


def _summary_cell(row, mode, crypto=False) -> str:
    """All three reads for one mode in one cell: state, COMBINED, + TTM."""
    import saty_swing
    if not saty_swing.state_of(row, mode):
        return "— no read —"
    import re
    head = saty_swing.dashboard_lines(row, mode, crypto=crypto)[0].split("  ·  ")[0]

    def short(text):        # verdict + its first clause; numbers stay in the details
        text = text.replace(" · TTM: no read", " · TTM no read")
        h, _, tail = text.partition(" — ")
        h = re.split(r": |; |\. ", h)[0]
        tail = re.split(r": |; |\. | \(", tail)[0].rstrip(".")
        return f"{h} — {tail}" if tail and len(tail) <= 60 else h

    out = [head]
    c1 = saty_swing.combo_line(row, mode)
    if c1:
        out.append("COMBINED: " + short(c1))
    c2 = saty_swing.combo_ttm_line(row, mode)
    if c2:
        out.append("+ TTM: " + short(c2))
    return "\n".join(out)


SATY_MODE_NOTE = {"multiday": "1-2 day swings · pairs with 10-min and hourly",
                  "swing": "1-3 weeks · pairs with 30-min and daily",
                  "position": "weeks to months · daily"}


def build_saty_summary(tickers, signals_df, positions=None, crypto=False) -> list[list]:
    """Rows 1..N+1: header, then one row per ticker, SATY_COLS wide.

    Three tables side by side, the same columns in each (ticker, MULTI-DAY,
    SWING, POSITION) — only the row order differs: A:D by MULTI-DAY
    strength, E:H by SWING, I:L by POSITION. Order = saty_swing.sort_key:
    READY first, then SETUP, then the rest; within each, strength (1 = all
    4 agree ... 13 = no read; our framing); ties by ticker.
    """
    import saty_swing
    modes = saty_swing.MODES
    if signals_df is None or "Ticker" not in getattr(signals_df, "columns", []):
        return []
    held = _held_by_ticker(positions)
    want = {str(t).upper() for t in tickers}
    sig = signals_df[signals_df["Ticker"].astype(str).str.upper().isin(want)]
    recs = []
    for _, r in sig.iterrows():
        row = r.to_dict()
        if not any(saty_swing.state_of(row, m) for m in modes):
            continue
        t = str(row["Ticker"]).upper()
        recs.append({"t": t, "name": _ticker_qty(t, held, crypto),
                     "rank": {m: saty_swing.sort_key(row, m) for m in modes},
                     "cells": [_summary_cell(row, m, crypto) for m in modes]})
    if not recs:
        return []
    head = []
    for sort_m in modes:
        head.append(f"TICKER (by {saty_swing.MODE_INFO[sort_m]['label'][5:]} strength)")
        for m in modes:
            i = saty_swing.MODE_INFO[m]
            head.append(f"{i['label']} · {i['bar']} — {SATY_MODE_NOTE[m]}")
    rows = [head]
    tables = [sorted(recs, key=lambda x, m=m: (x["rank"][m], x["t"])) for m in modes]
    for k in range(len(recs)):
        line = []
        for tb in tables:
            line += [tb[k]["name"]] + tb[k]["cells"]
        rows.append(line)
    return rows


def build_saty_tab(tickers, signals_df, positions=None, updated="",
                   crypto=False) -> list[list]:
    """The whole tab from row 1: the summary, a blank row, the detail block."""
    summ = build_saty_summary(tickers, signals_df, positions, crypto=crypto)
    det = build_saty_trades(tickers, signals_df, positions, updated, crypto=crypto)
    rows = summ + ([[""]] if summ else []) + det
    return [list(r) + [""] * (SATY_COLS - len(r)) for r in rows]


SHEETS_QUOTA_WAIT = 65       # seconds; the write quota is per minute
SHEETS_QUOTA_TRIES = 4


def _quota_retry(fn, *a, log=print, what="write", sleep=None, **kw):
    """Call a Sheets write; on 429 (write quota per minute) wait and retry.

    2026-12-13: SATY-Trades and SATY-Crypto were skipped two runs in a row
    with "[429] Quota exceeded ... Write requests per minute per user": the
    Dashboard + REST-DASHBOARD (now with 6 SATY/TTM rows per ticker) had used
    the minute's quota just before. Waiting a minute is all it takes.
    """
    import time
    sleep = sleep or time.sleep
    for k in range(SHEETS_QUOTA_TRIES):
        try:
            return fn(*a, **kw)
        except Exception as e:                           # noqa: BLE001
            msg = str(e)
            if ("429" not in msg and "Quota exceeded" not in msg) \
                    or k == SHEETS_QUOTA_TRIES - 1:
                raise
            log(f"  {what}: Sheets write quota hit — waiting "
                f"{SHEETS_QUOTA_WAIT}s, then retry {k + 1}/{SHEETS_QUOTA_TRIES - 1}")
            sleep(SHEETS_QUOTA_WAIT)


def write_saty_trades(book, tickers, signals_df, positions=None, log=print,
                      updated="", tab=None, crypto=False, sleep=None) -> int:
    """Write build_saty_tab() from A1 down: the summary, then the details."""
    tab = tab or SATY_TAB
    q = (lambda fn, *a, **kw: _quota_retry(fn, *a, log=log, what=tab, sleep=sleep, **kw))
    try:
        ws = q(book.worksheet, tab)
    except Exception as e:                               # noqa: BLE001
        if "429" in str(e) or "Quota" in str(e):
            raise
        log(f"{tab}: no such tab — skipping")
        return 0
    rows = build_saty_tab(tickers, signals_df, positions, updated, crypto=crypto)
    need = SATY_ROW0 + len(rows) + 20
    if int(getattr(ws, "row_count", 0) or 0) < need:
        q(ws.resize, rows=need)
    end = max(need, int(getattr(ws, "row_count", 0) or 0))
    # Clear only as wide as the tab really is: a clear past the grid's last
    # column ("exceeds grid limits") failed the whole write once he deleted
    # the old G:Z block's columns (2026-12-13). We need A:L for the summary.
    ncol = int(getattr(ws, "col_count", 0) or 0)
    if ncol and ncol < SATY_COLS:
        q(ws.resize, cols=SATY_COLS)
        ncol = SATY_COLS
    last = SATY_LAST if not ncol or ncol >= 26 else chr(ord("A") + ncol - 1)
    q(ws.batch_clear, [f"A{SATY_ROW0}:{last}{end}"])
    q(ws.update, values=rows, range_name=f"A{SATY_ROW0}", value_input_option="RAW")
    n = max(0, len(build_saty_summary(tickers, signals_df, positions, crypto=crypto)) - 1)
    log(f"{tab}: {n} ticker(s) — summary rows 1-{n + 1} (A:L), details below")
    return n


def write_rest_dashboard(book, positions, shown, log=print, **kw) -> int:
    """REST-DASHBOARD: every ticker in app.py that the Dashboard does not show.

    Chakravarti, 2026-11-10: *"i added a sheet called REST-DASHBOARD; here i
    want same as Dashboard from rest of the tickers in App.py tickers list."*

    The main Dashboard shows what he HOLDS plus the Beth watchlist — about
    fifty names. The other ninety are tracked by the signals job, scored by
    Benter, valued weekly, and had nowhere to be read. The same block
    renderer does the work; only the ticker list differs.

    `shown` is what the Dashboard already rendered, passed in rather than
    recomputed — deriving it twice is how the two tabs would quietly start
    disagreeing about which names are covered.
    """
    # Crypto is excluded explicitly. It lives in app.py like everything else,
    # so without this it would satisfy "every ticker not on the Dashboard"
    # and land on REST-DASHBOARD as well as its own tab — rendered with
    # ORACLE and FINANCIALS sections that mean nothing for a subnet alpha.
    skip = {str(x).upper() for x in (shown or [])} | set(crypto_tickers())
    rest = [t for t in all_tickers() if t not in skip]
    if not rest:
        log("REST-DASHBOARD: every ticker is already on the Dashboard")
        return 0
    try:
        ws = book.worksheet(REST_TAB)
    except Exception:                                    # noqa: BLE001
        log(f"REST-DASHBOARD: no '{REST_TAB}' tab — skipping")
        return 0

    rows, marks = build_dashboard(positions, quotes=kw.get("quotes"),
                                  signals_df=kw.get("signals_df"),
                                  intents_df=kw.get("intents_df"),
                                  options=kw.get("options"),
                                  hyper=kw.get("hyper"),
                                  only=rest, title=REST_TAB)
    # Same growth rule as the Dashboard: a write past the end TRUNCATES
    # rather than failing, leaving the tab stopped partway through a ticker
    # with nothing to say why.
    need = len(rows) + 50
    if int(getattr(ws, "row_count", 0) or 0) < need:
        ws.resize(rows=need)
    _write_then_trim(ws, rows)
    _paint(ws, marks, log)
    log(f"REST-DASHBOARD: {len(rest)} ticker(s) not on the Dashboard")
    return len(rest)


def write_crypto_dashboard(book, positions, log=print, **kw) -> int:
    """CRYPTO: the CRYPTO_DASHBOARD list, INDICATORS and RECOMMENDED only.

    Chakravarti, 2026-11-15: *"lets do the INDICATORS section on this. we
    dont need other sections. Also do the RECOMMENDED dip, trim etc too. So
    only those 2 sections."*

    Every name here is priced by Yahoo exactly like a stock — Bittensor
    subnet alphas included, which Yahoo carries as SN<netuid>-USD from
    CoinMarketCap — so jobStocksSignals computes the full indicator set for
    them and this tab is a pure rendering concern. No crypto price feed, no
    second signals pipeline, nothing to keep in step.
    """
    tickers = crypto_tickers()
    if not tickers:
        log("CRYPTO: no CRYPTO_DASHBOARD list in app.py — skipping")
        return 0
    try:
        ws = book.worksheet(CRYPTO_TAB)
    except Exception:                                    # noqa: BLE001
        log(f"CRYPTO: no '{CRYPTO_TAB}' tab — skipping")
        return 0

    # A ticker with no signals row renders as a bare header and nothing else,
    # which reads as a broken write rather than "Yahoo had no data". Said
    # plainly in the log instead, naming the symbol so it can be fixed.
    sig = kw.get("signals_df")
    if sig is not None and not getattr(sig, "empty", True):
        have = set(sig["Ticker"].astype(str).str.upper())
        missing = [t for t in tickers if t not in have]
        if missing:
            log(f"CRYPTO: no signals for {', '.join(missing)} — check the "
                f"symbol resolves on Yahoo (yf.Ticker(sym).history())")

    rows, marks = build_dashboard(positions, quotes=kw.get("quotes"),
                                  signals_df=sig,
                                  only=tickers, title=CRYPTO_TAB,
                                  sections=CRYPTO_SECTIONS)
    need = len(rows) + 50
    if int(getattr(ws, "row_count", 0) or 0) < need:
        ws.resize(rows=need)
    _write_then_trim(ws, rows)
    _paint(ws, marks, log)
    log(f"CRYPTO: {len(tickers)} ticker(s)")
    return len(tickers)


SATY_INPUTS = Path(os.getenv("MYTRADING_STATE_DIR",
                             Path.home() / ".local" / "state" / "myTrading")) / "saty-trades-inputs.json"


def save_saty_inputs(tickers, positions, log=print, path: Path | None = None) -> None:
    """What the stocks job wrote SATY-Trades for (tickers + held qty), so the
    overnight hourly run (saty_trades_sheets.py) can write the same tab
    without positions. Never raises."""
    import json
    path = path or SATY_INPUTS
    try:
        held = {}
        if positions is not None and len(positions):
            p = positions[positions["Acct"] != TOTAL]
            q = pd.to_numeric(p["Qty"], errors="coerce").fillna(0)
            held = {k: float(v) for k, v in
                    q.groupby(p["Ticker"].astype(str).str.upper()).sum().items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"saved": datetime.now().isoformat(),
                                    "tickers": sorted(str(t).upper() for t in tickers),
                                    "held": held}))
    except Exception as e:                               # noqa: BLE001
        log(f"  SATY-Trades inputs not saved ({type(e).__name__})")


def write_saty_crypto(book, log=print) -> bool:
    """SATY-Crypto: the SATY-Trades read and layout (summary A:L from row 1, details below) for every
    crypto name in app.py, CRYPTO_DASHBOARD plus the bots' CRYPTO_TICKERS.

    Chakravarti, 2026-12-11. Prices from Yahoo, as the CRYPTO tab. Called by
    write_orders_sheet (weekdays, stocks job) and crypto_sheets.py (hourly,
    24/7). Never raises: a failure costs this tab only.
    """
    try:
        import saty_swing
        from zoneinfo import ZoneInfo
        coins = sorted(set(crypto_tickers()) | set(_app_list("CRYPTO_TICKERS")))
        ctab = saty_swing.compute_crypto_table(coins, log=log)
        upd = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%a %b %d %I:%M %p PT")
        write_saty_trades(book, coins, ctab, None, log=log, updated=upd,
                          tab=SATY_CRYPTO_TAB, crypto=True)
        return True
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  SATY-Crypto skipped ({type(e).__name__}: {e})")
        return False


def write_dashboard(book, positions: pd.DataFrame, orders_df=None,
                    quotes: dict | None = None, fenced: set | None = None,
                    log=print, signals_df=None, chitra_rows=None,
                    intents_df=None, options=None, token_status=None,
                    hyper=None) -> int:
    if positions is None or positions.empty:
        return 0
    try:
        ws = book.worksheet("Dashboard")
    except Exception:
        ws = book.add_worksheet(title="Dashboard", rows=1000, cols=DASH_WIDTH + 2)

    rows, marks = build_dashboard(positions, orders_df, quotes, fenced,
                                  signals_df, chitra_rows, intents_df, options,
                                  token_status=token_status, hyper=hyper)

    # GROW THE TAB BEFORE WRITING. It is created with 1000 rows, and the
    # INDICATORS section added ~10 rows per ticker — 1,350 across the list —
    # which puts the Dashboard well past that. A write past the end does not
    # fail cleanly; it truncates, and the tab simply stops partway through a
    # ticker with nothing saying why. Exactly the History tab's bug, found
    # before it shipped this time.
    #
    # Only ever grows. Shrinking would discard rows on a short read.
    need = len(rows) + 50
    was = int(getattr(ws, "row_count", 0) or 0)
    if was < need:
        # NOT swallowed. The update below writes a range that depends on this
        # having worked; logging a failure and carrying on would just produce
        # "exceeds grid limits" one line later, having already cleared.
        ws.resize(rows=need)
        log(f"Dashboard grown to {need} rows")

    # WRITE FIRST, CLEAR THE TAIL AFTER. Never the other way round.
    #
    # It used to be ws.clear() then ws.update(). clear() removes values and
    # leaves formatting, so when the update raised — a single np.int64 in the
    # new INDICATORS section was enough, 2026-10-16 — the Dashboard was left
    # fully formatted and completely EMPTY, which reads as "the system wrote
    # nothing" rather than "the write failed".
    #
    # Writing over the top is non-destructive: a failure here leaves the
    # PREVIOUS Dashboard standing, which is stale but true. Only once the new
    # content is safely in place is the leftover tail of a longer previous
    # render removed.
    ws.update(values=rows, range_name=f"A1:{_last_col()}{len(rows)}")
    if was > len(rows):
        try:
            ws.batch_clear([f"A{len(rows) + 1}:{_last_col()}{was}"])
        except Exception as e:
            log(f"⚠️  could not clear the Dashboard tail: {e}")
    ws.freeze(rows=0)
    _link_tickers(ws, rows, marks, log)
    _write_formulas(ws, rows, marks, log)
    _paint(ws, marks, log)          # after the links, so the cyan survives
    return len(marks["ticker"])


def formula_cells(rows, marks) -> list[dict]:
    """The "=..." cells on the rows marked "formula", as batch_update ranges.
    The bulk write is RAW, which leaves a formula as visible text (2026-12-08,
    the PARKED row showed "=IFERROR(ROUND(..." instead of SPY's value)."""
    from gspread.utils import rowcol_to_a1
    out = []
    for r in marks.get("formula", []):
        for c, v in enumerate(rows[r - 1]):
            if isinstance(v, str) and v.startswith("="):
                out.append({"range": rowcol_to_a1(r, c + 1), "values": [[v]]})
    return out


def _write_formulas(ws, rows, marks, log):
    """Rewrite formula cells USER_ENTERED so Sheets evaluates them, like
    _link_tickers. Best-effort: the data row is already in place."""
    try:
        payload = formula_cells(rows, marks)
        if payload:
            ws.batch_update(payload, value_input_option="USER_ENTERED")
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  dashboard formulas left as text: {e}")


def write_orders_sheet(*, client_wrapper, signals_df=None, orders_df=None,
                       cash_df=None, reserves=None, token_status=None,
                       positions_raw=None, quotes=None, log=print) -> None:
    """
    Refresh Positions, Cash and the header block. Never touches columns A-K of
    Orders — those are the human's.
    """
    book = _open_book()

    # Caller may inject reserves (tests, or a future caller that already has
    # them); otherwise read the ledger, which is the authority.
    if reserves is None:
        reserves = load_reserves(log=log)

    # Caller may have fetched positions already (the reserves step needs the
    # same frame); one Schwab round-trip is worth avoiding.
    opts = []
    if positions_raw is not None:
        pos_raw = positions_raw          # injected: no options to go with it
    else:
        pos_raw, opts = fetch_positions_detailed(client_wrapper, log=log,
                                                 with_options=True)
    intents = read_intents(book, log=log)
    load_sheet_notes(book, log=log)
    fenced = load_fenced(log=log)
    if fenced:
        log(f"Fenced pairs: {len(fenced)}")
    positions = build_positions_table(pos_raw, signals_df, orders_df, reserves,
                                      intents_df=intents, fenced=fenced, log=log,
                                      options=opts,
                                      borrow_owe=load_borrow_owe(log=log))
    # Resting BUYs keyed by (acct, ticker), on the same basis stocks_cash uses
    # for Cash_In_Open_Orders — so the netting cancels exactly.
    try:
        from stocks_cash import open_buy_cash_by_ticker
        open_buys = open_buy_cash_by_ticker(orders_df, log=log)
    except Exception as e:
        log(f"⚠️  could not key open BUYs by ticker ({e}) — seed netting skipped")
        open_buys = {}
    cash = build_cash_rows(cash_df, reserves, log=log, open_buys=open_buys)

    n_pos = _put(book.worksheet("Positions"), positions, POSITIONS_COLS, log)
    n_cash = _put(book.worksheet("Cash"), cash, CASH_COLS, log,
                  extras=cash_extras(cash, reserves, open_buys))
    # Chitra's account: her own tab, plus a CHITRA line in any block whose
    # ticker she shares. Wrapped because it is an addition to the picture and
    # must never be the reason the rest of the write fails.
    chitra_rows = []
    try:
        import chitra
        chitra_rows = chitra.load(log=log)
        if chitra_rows:
            chitra.write_tab(book, quotes, _extract_price,
                             signals_df=signals_df, log=log)
    except Exception as e:
        log(f"⚠️  Chitra tab skipped (everything else is fine): {e}")

    # HISTORY — every executed trade, from BOTH sources. Fetched here rather
    # than reusing the reserve step's fills because that runs after this one,
    # and a history that is always one cycle stale is a history you stop
    # trusting. One extra transactions call per cycle.
    try:
        import trade_history
        from cash_reserve import fetch_fills
        trade_history.record(fetch_fills(client_wrapper, days_back=7,
                                         log=lambda *a: None), log=log)
        trade_history.write_tab(book, log=log)
    except Exception as e:
        log(f"⚠️  History tab skipped (everything else is fine): {e}")

    # HYPERLIQUID, once per run. Read-only and keyless, but it is a network
    # call to a third party, so a slow or dead endpoint must cost the block
    # and nothing else — the sheet has to write with or without it.
    hyper = []
    try:
        import hyperliquid
        hyper = hyperliquid.fetch(log=log)
        live = sum(len(a["positions"]) for a in hyper)
        bad = [a["label"] for a in hyper if a["error"]]
        log(f"Hyperliquid: {live} position(s) across "
            f"{len(hyper) - len(bad)} wallet(s)"
            + (f" · unreachable: {', '.join(bad)}" if bad else ""))
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  Hyperliquid skipped ({type(e).__name__}: {e})")

    try:
        dash_t = set(positions.loc[positions["Acct"] != TOTAL,
                                   "Ticker"].astype(str).str.upper())
        dash_t |= _beth_tickers(log=lambda *_: None)
        dash_t |= _beth_tickers(name="IO_FUND", log=lambda *_: None)
    except Exception as e:                               # noqa: BLE001
        dash_t = set()
        log(f"⚠️  SATY ticker list skipped: {e}")

    n_dash = write_dashboard(book, positions, orders_df, quotes, fenced,
                             log=log, signals_df=signals_df,
                             chitra_rows=chitra_rows, intents_df=intents,
                             options=opts, token_status=token_status,
                             hyper=hyper)

    # REST-DASHBOARD. Wrapped because it is an ADDITION to the picture: a
    # second tab failing must never cost the Dashboard, the Positions tab or
    # the cash tables that were written above it.
    try:
        shown = set(positions.loc[positions["Acct"] != TOTAL,
                                  "Ticker"].astype(str).str.upper())
        shown |= _beth_tickers(log=lambda *_: None)
        shown |= _beth_tickers(name="IO_FUND", log=lambda *_: None)
        write_rest_dashboard(book, positions, shown, log=log, quotes=quotes,
                             signals_df=signals_df, intents_df=intents,
                             options=opts, hyper=hyper)
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  REST-DASHBOARD skipped ({type(e).__name__}: {e})")

    # CRYPTO, wrapped for the same reason and independently of REST-DASHBOARD
    # — one bad symbol in CRYPTO_DASHBOARD must not take the other tab down
    # with it.
    try:
        write_crypto_dashboard(book, positions, log=log, quotes=quotes,
                               signals_df=signals_df)
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  CRYPTO skipped ({type(e).__name__}: {e})")

    # SATY-Trades, wrapped like the others. Same tickers as the Dashboard's
    # SATY section (held + BETH + IO-FUND).
    try:
        from zoneinfo import ZoneInfo
        upd = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%a %b %d %I:%M %p PT")
        write_saty_trades(book, dash_t, signals_df, positions, log=log,
                          updated=upd)
        save_saty_inputs(dash_t, positions, log=log)
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  SATY-Trades skipped ({type(e).__name__}: {e})")

    # SATY-Crypto. Also written hourly 24/7 by crypto_sheets.py.
    write_saty_crypto(book, log=log)

    # DUE, wrapped independently for the same reason as the two above.
    try:
        write_due_tab(book, positions, log=log)
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  DUE skipped ({type(e).__name__}: {e})")

    # OPTIONS. Wrapped like the rest, and last, because it is the only tab
    # that makes its own network calls (one option chain per underlying) —
    # a slow or throttled market-data endpoint must cost this tab and
    # nothing that was written above it.
    try:
        import options_sheet
        options_sheet.write_tab(book, positions, opts, client_wrapper, log=log)
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  OPTIONS skipped ({type(e).__name__}: {e})")

    # ---- header block. LAST POLL is the health check: if this stops moving,
    # ---- whatever runs this module has died.
    free = cash["Free_To_Deploy"].sum() if not cash.empty else 0.0
    naked = positions[(positions["Acct"] != TOTAL)
                      & (positions["Has_Stop"] == NO)]["Ticker"].nunique()
    pend = positions[(positions["Acct"] != TOTAL)
                     & (positions["Has_Stop"] == PENDING)]["Ticker"].nunique()

    over = (cash[cash["Free_To_Deploy"] < 0]["Acct"].tolist()
            if not cash.empty else [])
    seeded_total = cash["Seed_Reserved"].sum() if not cash.empty else 0.0

    alerts = []
    if naked:
        alerts.append(f"{naked} holding(s) with no protective stop")
    if pend:
        alerts.append(f"{pend} relying on a CLOSE-triggered stop (no intraday "
                      f"protection)")
    if over:
        alerts.append(f"OVER-FENCED: {', '.join(over)} reserved beyond cash")

    tok = token_status or {}
    state = str(tok.get("state", "UNKNOWN"))
    days = tok.get("days_left")
    tok_line = (f"{state} — expires {tok.get('expires', '?')}"
                + (f" ({days} days)" if days is not None else ""))
    ok = state == "OK"

    header = [
        ["SYSTEM STATUS", "OK" if ok else f"ACTION REQUIRED — SCHWAB TOKEN {state}"],
        ["SCHWAB TOKEN", tok_line],
        ["LAST POLL", _now()],
        ["TRADING", _trading_state()],
        ["FREE TO DEPLOY", f"${free:,.2f} across {len(cash)} account(s)"
                           + (f" · ${seeded_total:,.2f} seed-reserved"
                              if seeded_total else "")],
        ["ALERTS", " · ".join(alerts) if alerts else "none"],
    ]
    book.worksheet("Orders").update(values=header, range_name="A1:B6")

    log(f"Orders sheet updated: {n_pos} position row(s), {n_cash} cash row(s), "
        f"{n_dash} dashboard block(s), free ${free:,.2f}, {naked} unprotected")
