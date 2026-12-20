# Options on Multi-day / Swing / Position signals — expiry, strike, stop

For when a SATY-Trades signal is traded with an option instead of the stock.
**General rules of thumb, not Saty's rules:** his written rules cover only
0DTE (Zero Days To Expiration). The expiry question is open for him
(SATY-OPEN-ITEMS.md). December 2026.

## 1. Which expiry

Rule of thumb: an expiry about **2–3× longer than you expect to hold**. That
leaves time for the move, and time decay (theta) per day stays small.

| Mode | Chart bars | Expected hold | Expiry |
|---|---|---|---|
| **Multi-day** | 1-hour | 1–2 days | **1–2 weeks out** (the weekly after this one) |
| **Swing** | 4-hour | 1–3 weeks | **30–45 days out** (the monthly) |
| **Position** | daily | weeks to months | **60–120+ days out** (quarterly or longer) |

Too short: if the move takes longer than planned, the option loses value to
time decay even when the direction is right. Longer-dated options decay slower
and track the stock more closely.

## 2. Which strike

Saty picks out-of-the-money strikes **near a level** (12/14 example):

- **CALL:** a strike near the **next level up**, e.g. the 61.8% up level.
- **PUT:** a strike near the **next level down**, e.g. the 61.8% down level.

Further out-of-the-money is cheaper but needs a bigger move. Check the
bid/ask spread: on a thin stock it can cost more than the move earns.

## 3. The stop goes on the STOCK's price, not the option's

The sheet's stop is a **close back through the anchor** (the period's
close shown on the "Levels: anchor …" line), on the mode's bars. Exit on
that, however the option's price looks.

- **CALL:** stop = the stock closes **below** the anchor.
- **PUT:** stop = the stock closes **above** the anchor.

### Setting it in thinkorswim (desktop) — a conditional order

1. Create the closing order for the option (**Sell to Close**).
2. Click the **gear icon** on the order line → **Order Rules**.
3. **Submit at specified market condition** → set the symbol to the
   **stock** (e.g. NVDA), not the option.
4. Condition: for a **PUT**, `Last ≥ stop price`; for a **CALL**,
   `Last ≤ stop price`.
5. Order type: a **limit** a little under the option's bid, not a plain
   market order (option spreads can be wide).
6. Time in force: **GTC (Good Till Cancelled)** so it stays overnight.

The Schwab phone app usually can't make orders that trigger on another
symbol, so use thinkorswim on the desktop.

### Touch vs close

A conditional order fires the moment the stock **touches** the price. The
method's stop is a **close**, so an intraday spike can stop you out even
though the bar closes back on your side.

| Choice | How | Trade-off |
|---|---|---|
| **A. Alert + act at the close** | thinkorswim price alert on the stock at the stop; if it's still past the level near the close, sell | Matches the method exactly; you must act yourself |
| **B. Conditional a little past the level** | trigger ~0.25 ATR (Average True Range) beyond the anchor | Automatic; fewer false stops |
| **C. Conditional at the level** | trigger right at the anchor | Simplest; most false stops |

While learning, **A** is closest to the method; **B** is the hands-off version.

## 4. Before acting the next morning

Signals settle after the close (1:00 PM PT; daily bars count from 1:15 PM PT).
Check the open before entering:

- Gapped past 61.8% → it's a don't-chase now; skip.
- Gapped through the stop level → the setup is broken; skip.
- Opens near the close → the plan stands.

Crypto trades 24/7, so its evening read can go stale by morning.

## 5. Stocks instead (the current plan)

Buying or selling the stock (or a short hedge with an inverse ETF) uses the
same signal and the same stop, without expiry or time decay. Leveraged
inverse ETFs (2x / 3x) lose value over time: short hedges only, and go by
the signal on the stock being hedged, not on the ETF.
