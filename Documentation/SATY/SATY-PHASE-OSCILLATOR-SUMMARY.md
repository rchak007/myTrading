# Saty Phase Oscillator — summary

Study notes from Saty's video and our chart readings (META, ANT, SPCX),
December 2026. These are **notes, not bot rules**: nothing here changes the
SATY bots until Saty gives his verdict (see SATY-OPEN-ITEMS.md). Full detail
lives in SATY-KNOWLEDGE.md, "From his videos".

How it joins up with ATR Levels and the Pivot Ribbon:
SATY-ATR-PIVOT-OSCILLATOR.md.

## What it measures

How far price is from the **21 EMA (Exponential Moving Average)**, measured in
**ATR (Average True Range)** units, smoothed. It does **not** use volume.
Price staying close to the 21 EMA = little push; far away = strong push.

Saty built it as **one indicator in place of four**: Keltner Channels, the
TTM (Trade The Markets) Squeeze, RSI (Relative Strength Index) zones and
MACD (Moving Average Convergence Divergence).

## The checklist — three questions

| Ask | Look at | Answer |
|---|---|---|
| **1. Is anything happening?** | Is it magenta? | Yes → **wait**. No → question 2. |
| **2. Which way, and how strong?** | Colour, distance from 0 | Green and rising = strong up. Red and falling = strong down. Near ±61.8 or beyond = **stretched, don't chase**. |
| **3. Is it getting tired?** | Divergence | Price makes a new high but the oscillator doesn't → move weakening → **tighten the stop**. |

Everything else is detail behind these three questions.

## The concepts behind it

| Concept | Meaning |
|---|---|
| **Zones** | ±23.6 normal move, ±61.8 stretched, ±100 extreme. |
| **Colour** | Green at or above 0, red below 0, magenta while compression is on (style setting "Compression Color" → "Classic"; the default "Clean" shows grey). |
| **Compression (magenta)** | Price coiling in a tight range. A bigger move (expansion) usually follows. Wait for the breakout and follow its colour. |
| **Bearish divergence** | Uptrend: price makes a **higher high**, oscillator a **lower high** (META 4h). |
| **Bullish divergence** | Downtrend: price makes a **lower low**, oscillator a **higher low** (red candles in Saty's video). |
| **Divergence is a clue** | Not a buy or sell signal; trends can run on through it. |
| **Yellow dots** | The line **leaving** a zone — an early hint the move is cooling. |
| **Exhaustion** | Judge push by push: each push travels less, candles shrink, a sharp move turns steady, price hugs the 21 EMA. |
| **Capitulation** | The opposite: one big, sharp, panicky final move, often near ±100. |
| **Two kinds of chop** | **Tight chop** = magenta, breakout coming. **Wide chop** = oscillator flipping green/red around 0, ribbon twisting, no magenta. Both mean wait. |
| **Clues → confirmation → entry** | Divergence or compression is the clue; a 21 EMA break or colour flip is the confirmation; then enter with a stop. |
| **Stops with divergence** | If the stop sits at the 48 EMA and divergence shows, tighten to the 21 EMA or trim. |
| **Strength readings** | ANT pinned near +100 = strong momentum, not a sell by itself. SPCX = slight divergence forming, not exhaustion. |

## RSI reference (background)

Over 70 overbought, under 30 oversold (80 / 20 for stricter readings).
Uptrends usually keep RSI between 40 and 80; downtrends between 20 and 60.

## How to learn it

In layers: colour + magenta first, then "don't chase beyond ±61.8", then
divergence once you've seen it on a few charts.
