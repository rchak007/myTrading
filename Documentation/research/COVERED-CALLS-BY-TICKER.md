# Covered calls — rules by ticker

Written 2026-11-28. Companion to reminder card 11 (`reminder_notes/11-covered-calls.png`).

**Card 11 applies to every ticker.** Those rules are: non-core shares only;
sell after green days and skip deep-red days; never sell a call that expires
after earnings; strike above cost basis, the old high and the Fib TRIM level;
close at 90%; let a gap go rather than roll for a big debit.

**What changes per ticker is how wild it is.** A wild stock pays fat premiums
at a low delta and gaps through strikes often. A calm one pays little and
rarely gaps. So only the **delta** and the **expiry** change between groups.

Measured 2026-11-28 from one year of daily prices:

| Ticker | Price | Volatility (last 60 days / 1 year) | Days moving more than 8% in a year | Next earnings |
|---|---:|---:|---:|---|
| SPY  | 728 | 20% / 15%  | 0  | none |
| GOOG | 272 | 38% / 33%  | 2  | 2027-02-03 |
| IBIT | 34  | 41% / 45%  | 2  | none (tracks BTC) |
| TSLA | 400 | 54% / 48%  | 4  | 2027-01-27 |
| MSTR | 82  | 87% / 82%  | 27 | 2027-02-04 |
| SNDK | 94  | 95% / 111% | 53 | 2027-02-15 |
| CBRS | 94  | 99% / 115% | 37 | check (recent IPO, cached date is stale) |
| CRWV | 44  | 115% / 102% | 40 | check |

---

## Group 1 — CALM: SPY

- **Delta:** 0.15 (up to 0.20 is acceptable; it rarely gaps).
- **Expiry:** **14–30 days.** Weekly SPY premium is too thin to be worth it.
- **Watch:** Fed meeting and CPI days instead of earnings. Be aware of them;
  you don't need to skip them.

## Group 2 — NORMAL: GOOG, IBIT, TSLA

- **Delta:** **0.15** max for GOOG and IBIT, **0.12–0.15** for TSLA (the
  jumpiest of the three).
- **Expiry:** **7–14 days.**
- **IBIT:** it has no earnings, but Bitcoin trades all weekend. Monday can
  open with a gap from a weekend move, so prefer expiries that don't hold a
  near-the-money call over a weekend.
- **TSLA:** besides earnings, the delivery numbers (early Jan, Apr, Jul, Oct)
  and big product or robotaxi events move it. Treat those days like earnings.

## Group 3 — WILD: MSTR, SNDK, CBRS, CRWV

These four moved more than 8% in a single day **27 to 53 times** last year.
That's roughly one big jump every week or two.

- **Delta:** **0.10 max.** The premium is still fat at 0.10 because the
  volatility is so high. Don't reach for 0.15 just because the money looks good.
- **Expiry:** **7 days, no longer.** Shorter means less time for a big jump.
- **Strike:** the "above the Fib TRIM level / old high" rule matters most
  here. A 0.10 call on SNDK can still be 20%+ above the price; check it isn't
  below a level you'd hate to sell at.
- **If it gaps past the strike:** **let the shares go.** Rolling a 20–30% gap
  on these is very expensive. Re-enter with cash-secured puts or the Fib dip
  ladder.
- **MSTR:** it moves like leveraged Bitcoin, so weekend BTC moves hit it at
  Monday's open, like IBIT but about twice as hard.
- **CBRS, CRWV:** recent listings with short histories. Look up the next
  earnings date before every sale (the cache is stale or empty for both).
  Also watch for **lock-up expiries**, when insiders become free to sell.
- **Size:** if one of these is a big share of the portfolio, sell calls on
  fewer contracts than you could. One bad gap on all of it costs a lot.

---

## One-line version

| Group | Tickers | Max delta | Expiry |
|---|---|---:|---|
| Calm   | SPY | 0.15–0.20 | 14–30 days |
| Normal | GOOG, IBIT, TSLA | 0.15 (TSLA 0.12–0.15) | 7–14 days |
| Wild   | MSTR, SNDK, CBRS, CRWV, SPCX, ANT | **0.10** | **7 days** |

**SPCX and ANT** (added 2026-11-28, planned 100 shares each) are WILD:
SPCX ~80% volatility since its 2026-06-12 IPO, ANT listed 2026-11-19. Both
are new listings, so check earnings and the **lock-up expiry** (usually ~180
days after the IPO: SPCX around early-to-mid Dec 2026, ANT around May 2027)
before every sale. Don't sell a call that expires across the lock-up date.
