# Cash-secured puts — rules by ticker

Written 2026-11-30. Companion to reminder cards 13 (`13-cash-secured-puts.png`)
and 14 (`14-csp-by-ticker.png`). Mirror image of `COVERED-CALLS-BY-TICKER.md`.

## The rules (card 13, all tickers)

- **Which stocks:** only names you'd happily own **more** of at that strike.
  Set the full cash aside (strike × 100). No margin. Do the business check
  first (FINANCIALS verdict on the Dashboard).
- **When:** after a **red day or dip**, when puts pay the most. Never sell one
  that expires after **earnings**. If the structure is broken and the stock is
  a falling knife, skip it.
- **Strike:** **at or below the next Fib BUY level** (0.5 / 0.618 on the
  Dashboard FIB row) or a support level. Never above where you'd add anyway.
  Your real cost if assigned = strike − premium.
- **Size:** number of contracts = the Fib ladder **tranche** for that rung,
  not all your idle cash. Keep powder for the deeper rungs (0.786, 1.0).
- **Manage:** close at 80–90% of the premium captured. Assigned? Good, that's
  the buy you wanted. Don't roll down for a debit. If it gapped far below the
  strike, do a thesis check before doing anything else.
- **Expect:** a sold put has the **same downside as owning the stock** (minus
  the premium), and the upside is only the premium. In a crash you get
  assigned at the strike, far above the market price. 1.0 is not a floor.
- **The wheel:** assigned shares → sell covered calls above your cost (card 11).

## By ticker (measured 2026-11-30, one year of daily prices)

| Ticker | Price | Volatility (60 days / 1 year) | Days moving more than 8% | Cash per put (≈ price × 100) | Next earnings |
|---|---:|---:|---:|---:|---|
| NVDA | 153 | 77% / 50% | 4  | ~$15k | late Feb 2027 (Nov 17 just passed) |
| MRVL | 145 | 100% / 88% | 30 | ~$14k | **2026-12-01 (tomorrow)** |
| SKHY | 127 | 94% / 104% | 18 (100 days of history) | ~$13k | 2027-01-27 |
| SPCX | 138 | 62% / 80% | 12 (IPO 2026-06-12) | ~$14k | 2027-02-09 |
| ANT  | 106 | ~149% (7 days only) | 3 | ~$11k | unknown, check |

| Group | Tickers | Max delta | Expiry |
|---|---|---:|---|
| Normal  | NVDA | 0.20–0.25 | 7–14 days |
| Wild    | MRVL, SKHY, SPCX | 0.15 | 7 days max |
| New IPO | ANT | 0.10 | 7 days max, 1 put at most until a base forms |

**Why puts allow a higher delta than calls on the same stock:** with a put
you're *hoping* to be assigned, since assignment is your dip buy. With a
covered call, assignment is the outcome you're trying to avoid. So NVDA gets
0.20–0.25 here against 0.15 for calls.

**Notes:**
- **NVDA:** its 60-day volatility (77%) is well above its 1-year (50%)
  because of the drop from ~$239. Puts are richer than usual right now, which
  is good for selling, but keep the strike at a Fib level, not just at delta.
- **MRVL reports 2026-12-01.** Don't have a put open across it unless you'd
  happily own it after a 20–30% gap down.
- **SKHY** (the SK Hynix ADR) has only ~100 days of history; its Fib ladder
  and verdicts rest on thin data.
- **SPCX, ANT:** never across the **lock-up expiry** (SPCX around
  early-to-mid Dec 2026, ANT around May 2027). ANT options may be thin for a
  while; check the bid-ask spread before selling.

Re-run the numbers every few months. A wild name can calm down and change
groups.
