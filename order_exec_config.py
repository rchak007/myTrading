#!/usr/bin/env python3
"""
order_exec_config.py
====================
What the order engine will and will not do.

DOLLAR CAPS ARE OFF by default — Chakravarti's call, 2026-09-26. The limits
that matter here are the account's own and are enforced in
order_engine.check_guards: a sell cannot exceed the shares held, a buy cannot
exceed the free cash. Those scale with the portfolio and catch a mis-typed
quantity regardless of its dollar value, which a fixed ceiling does not.

Everything here is CODE, not anything the sheet can reach, so a cap can never
be raised by editing a spreadsheet. Several values read an env var, which means
a ceiling can be imposed for a while — during a change, say — without editing
code.
"""
from __future__ import annotations

import os
from pathlib import Path

# ─────────────────────────────────────────────────────── kill switch
# Presence of this file blocks every submission. Removing it resumes on the
# next cycle. Nothing else is needed for the panic case.
KILL_SWITCH = Path(os.getenv("TRADING_DISABLED_FILE",
                             "/etc/myTrading/TRADING_DISABLED"))

# Master arm. False means evaluate, log, write the sheet — and never call
# Schwab. Flip only after a full cycle of dry runs reads correctly.
LIVE_TRADING = os.getenv("ORDER_ENGINE_LIVE", "0") == "1"

# ─────────────────────────────────────────────────────── caps
# OFF by default, at Chakravarti's request 2026-09-26. A fixed dollar ceiling
# would block legitimate trades in a portfolio this size, and it is not what
# actually catches a mis-typed cell.
#
# The real limits are the account's own, enforced in order_engine.check_guards
# and impossible to exceed:
#     a SELL cannot exceed the shares actually held in that account
#     a BUY cannot exceed that account's free cash
# Those scale with the portfolio and catch "1000 instead of 100" regardless of
# the dollar amount, which a fixed ceiling does not.
#
# The machinery stays wired so a ceiling can be imposed from .env at any time
# without a code change — e.g. while testing something new:
#     MAX_NOTIONAL_PER_ORDER=250
MAX_NOTIONAL_PER_ORDER = float(os.getenv("MAX_NOTIONAL_PER_ORDER", "inf"))
MAX_NOTIONAL_PER_DAY = float(os.getenv("MAX_NOTIONAL_PER_DAY", "inf"))

# The one cap kept, because it catches something no other guard does: a RUNAWAY
# LOOP — the engine re-firing because of a bug rather than a typo. Position and
# cash guards cannot see that; every individual order looks perfectly sane.
#
# 15 is far above a normal day, so hitting it means something is wrong rather
# than that you were busy. It does not fail quietly: WARN_SUBMISSIONS_PER_DAY
# logs loudly on the way up, and the cap itself says plainly how to raise it.
MAX_SUBMISSIONS_PER_DAY = int(os.getenv("MAX_SUBMISSIONS_PER_DAY", "15"))

# Start warning here, well before the cap, so a busy day is visible in the log
# before it becomes a blocked order.
WARN_SUBMISSIONS_PER_DAY = int(os.getenv("WARN_SUBMISSIONS_PER_DAY", "8"))

# Not a money limit — a sanity stop. If the sheet ever holds this many intent
# rows something has gone wrong with it (a formula filled down, a bad paste),
# and the engine should stop rather than work through them. Generous on
# purpose: it should never fire during normal use.
MAX_ARMED_ROWS = int(os.getenv("MAX_ARMED_ROWS", "200"))

# Six months, Chakravarti's call. A blank Expires_On still means "no expiry",
# so this only bounds a date typed deliberately — it is there to catch 2099 as
# a typo, not to force short-dated intents.
MAX_EXPIRY_DAYS = int(os.getenv("MAX_EXPIRY_DAYS", "180"))

# Superseded 2026-09-28: every order is GOOD_TILL_CANCEL, and GTC requires a
# LIMIT, so market orders are not expressible here at all. Kept as False rather
# than deleted because order_engine still reads it, and because the reasoning
# is worth not relearning.
#
# To exit regardless of price, do not reach for a market order — set the limit
# well THROUGH the market. Such an order is marketable: it fills immediately at
# the best available price AND puts a floor under a bad fill, which a market
# order does not.
ALLOW_MARKET_ORDERS = False
WARN_MARKET_BUY = False

# Which trading sessions an order is allowed to work in. Schwab's enum:
#
#   NORMAL     regular hours only (9:30-16:00 ET)
#   AM / PM    pre-market only / after-hours only
#   SEAMLESS   pre-market + regular + after-hours  ← the UI's "+ extended hours"
#
# SEAMLESS since 2026-10-09, Chakravarti's call, and he is right. The engine
# triggers on a DAILY CLOSE, so submission almost always lands after 16:00 ET.
# Under NORMAL that order does nothing until the next morning — the EOSE sell
# on 2026-10-09 submitted at 13:3x PDT and sat there overnight, which is
# exactly the move the stop was supposed to get ahead of. An overnight gap
# down is the specific risk a close-triggered stop exists to avoid, and NORMAL
# guarantees you eat it.
#
# The earlier reasoning — "no reason to reach into pre-market where spreads are
# worst" — was wrong about the risk. Wide spreads only cost you if you cross
# them, and EVERY order this engine places is a LIMIT (see ALLOW_MARKET_ORDERS
# above). A limit does not pay the spread; it fills at the price asked or not
# at all. The cost of a thin book is therefore "no fill", which is precisely
# the state NORMAL leaves you in anyway.
#
# This also happens to be required rather than optional: Schwab does not
# accept market orders in extended hours. Since nothing here is a market
# order, the constraint costs nothing.
ORDER_SESSION = os.getenv("ORDER_SESSION", "SEAMLESS")

# How far THROUGH the quote a derived limit is placed: buy above the ask, sell
# below the bid. Enough that a tick of movement between building the order and
# Schwab receiving it does not leave it resting, small enough to be noise on
# any liquid name. Only used when Limit_Price is left blank.
LIMIT_BUFFER_PCT = float(os.getenv("LIMIT_BUFFER_PCT", "0.25"))

# No longer enforced. Under DAY orders a limit sitting away from the market
# meant "this can never fill"; under GOOD_TILL_CANCEL it is the normal case and
# frequently the whole point — "when TSLA closes below 400, rest a buy at 300"
# is a coherent instruction, and blocking it would be second-guessing a
# deliberate one. Retained for reference only.
GAP_THROUGH_PCT = 5.0

# Schwab's close and our own signals CSV must agree within this, or we do not
# trust either enough to trade on. Disagreement means one source is stale.
PRICE_DISAGREEMENT_PCT = 2.0

# ─────────────────────────────────────────────────────── allowlists
# Empty ACCOUNTS means "none" — fail closed. Fill it in deliberately with the
# accounts you have CONFIRMED accept order placement through the developer app.
# Several of the custodial/PCRA accounts may not.
ACCOUNT_ALLOWLIST: set[str] = set(
    a.strip() for a in os.getenv("ORDER_ACCOUNT_ALLOWLIST", "").split(",")
    if a.strip())

# Empty TICKERS means "any ticker you hold or watch" — see order_engine, which
# still requires the symbol to be in STOCK_TICKERS. Narrow this while testing.
TICKER_ALLOWLIST: set[str] = set(
    t.strip().upper() for t in os.getenv("ORDER_TICKER_ALLOWLIST", "").split(",")
    if t.strip())

# ─────────────────────────────────────────────────────── timing
# US equities close 13:00 PT. Evaluating before the bar is final reads a
# partial candle; 15 minutes lets the data source settle.
EVALUATE_AFTER_PT = (13, 15)

# ─────────────────────────────────────────────────────── state
STATE_DIR = Path(os.getenv("REMOTE_OPS_STATE",
                           Path.home() / ".local" / "state" / "myTrading"))
LEDGER = STATE_DIR / "order_ledger.csv"       # append-only, the real record
AUDIT = STATE_DIR / "order_audit.log"         # one JSON object per line

# States a row can hold. Terminal ones are never re-evaluated.
# FUNDING (2026-12-08): a BUY fired, and the engine is selling shares parked
# for it before buying. Live: an edit to the row VOIDs it like any other.
LIVE_STATES = {"ARMED", "TRIGGERED", "SUBMITTED", "BLOCKED", "FUNDING"}
TERMINAL_STATES = {"FILLED", "CANCELLED", "EXPIRED", "VOID", "REJECTED"}


def kill_switch_on() -> bool:
    return KILL_SWITCH.exists()


def summary() -> str:
    """What the engine will and will not do, in one block. Printed on every
    run so a surprising cap is visible before it bites, not after."""
    mode = "🔴 LIVE — orders WILL be placed" if LIVE_TRADING else \
           "🟢 DRY RUN — nothing will be submitted"
    ks = " · ⛔ KILL SWITCH IS ON" if kill_switch_on() else ""
    def _cap(v, money=True):
        if v == float("inf") or v >= 10**9:
            return "no limit"
        return f"${v:,.2f}" if money else f"{v:g}"

    return (
        f"{mode}{ks}\n"
        f"  per order   {_cap(MAX_NOTIONAL_PER_ORDER)}\n"
        f"  per day     {_cap(MAX_NOTIONAL_PER_DAY)}, max "
        f"{MAX_SUBMISSIONS_PER_DAY} submissions "
        f"(warn from {WARN_SUBMISSIONS_PER_DAY})\n"
        f"  real limit  shares held (sells) · free cash (buys)\n"
        f"  accounts    {sorted(ACCOUNT_ALLOWLIST) or 'NONE — every row will be blocked'}\n"
        f"  tickers     {sorted(TICKER_ALLOWLIST) or 'any in STOCK_TICKERS'}\n"
        f"  market ord  {'allowed' if ALLOW_MARKET_ORDERS else 'refused'}"
    )
