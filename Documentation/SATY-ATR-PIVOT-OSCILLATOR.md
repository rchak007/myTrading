# ATR Levels + Pivot Ribbon + Phase Oscillator — how they fit together

Study notes, December 2026. **Our framing, not Saty's rules yet.** Steps 1, 2
and 4 below are what the SATY bots already check. Step 3 and the divergence
part of step 5 are our way of joining the pieces; they stay as notes until
Saty teaches how he combines them (see SATY-OPEN-ITEMS.md).

Oscillator detail: SATY-PHASE-OSCILLATOR-SUMMARY.md. Levels and ribbon
detail: SATY-KNOWLEDGE.md.

## Three tools, three questions

| Tool | Question it answers | What you read |
|---|---|---|
| **ATR Levels** | **Where** is a move meaningful? | The map. Between the two triggers (±23.6%) = the box = wait. A **close** past a trigger starts a setup. The Golden Gate (38.2%) often runs on to 61.8%, the target area. |
| **Pivot Ribbon** (8 / 13 / 21 / 48 EMAs) | **Which way** is the trend, and is it real? | Stacked and fanned with your direction = trend. Pinched or twisting = chop, even past a trigger. |
| **Phase Oscillator** | **How strong** is the move, and is it tiring? | Magenta = wait. Beyond ±61.8 = don't chase. Divergence = tighten the stop. |

## In order, on a chart

1. **Levels:** has a bar closed past a trigger? No → wait in the box.
2. **Ribbon:** stacked and fanned the same way? No → chop, wait.
3. **Oscillator:** magenta → wait for the breakout. Already beyond ±61.8 →
   don't chase; wait for a pullback to the 8 EMA.
4. **Enter on the pullback** to the 8 EMA; stop = a close through the 48 EMA.
5. **In the trade:** oscillator divergence, or price nearing the 61.8% level
   → tighten the stop to the 21 EMA or take profit.

## Same numbers, different meanings

| | ATR Levels | Oscillator zones |
|---|---|---|
| 23.6 / 61.8 / 100 are | % of the **daily** ATR from **yesterday's close** | distance from the **21 EMA**, in ATR units, on **the chart you're viewing** |
| On the chart | fixed price lines | move with price |

## Open questions for Saty

- Does he filter entries by the oscillator (e.g. no new trade beyond ±61.8)?
- Does divergence make him trim, or raise the stop to the 21 EMA?
- Which timeframe's oscillator does he read for 0DTE (Zero Days To Expiration) trades?

## Adding the TTM Squeeze (the 4th tool)

The **TTM (Trade The Markets) Squeeze** answers one more question:
**is energy stored, and has it been released?**

| TTM shows | Meaning | How it adds to the 3-tool verdict |
|---|---|---|
| **Red dots** (squeeze ON) | Bollinger Bands inside the Keltner Channels: price coiled | Same idea as magenta on the oscillator. With a READY: energy stored, a fire could add push. With a WAIT: watch which way the histogram leans. |
| **Green dot after red** (FIRED) | The coil released; a move usually runs 5–8 bars | Fired **with** the trade + momentum building = the strongest case (all 4 agree). Fired while still in the box = **watch** for a trigger close that way. |
| **Histogram colour** | aqua = bull building, dark aqua = bull fading, pink = bear building, dark magenta = bear fading | Against the trade → smaller size. Fading with the trade → take-profit zone, don't add. |

How we already use it: the SPX bot uses the squeeze **for size only, not as a
gate** (squeeze on our side → bigger size). The combined line follows the same
idea: TTM changes **conviction and size**, never turns a WAIT into a trade.

## On the SATY-Trades / SATY-Crypto sheets (since 2026-12-20)

Each mode column (Multi-day 1h · Swing 4h · Position daily) ends with two lines:

1. **COMBINED (ATR + Ribbon + PO):** one verdict from steps 1–5 above:
   🟢 READY (all 3 agree) · 🟡 SETUP / CAUTION (divergence, stretched beyond
   ±61.8, or PO colour not confirming) · 🟠 LATE / DON'T CHASE · ⚪ WAIT (box,
   compression) / NO TRADE (chop).
2. **COMBINED + TTM:** the same verdict with the squeeze: 🟢🟢 STRONG (all 4
   agree) · READY + squeeze ON · smaller size (momentum against) · fading
   (take-profit zone) · 👀 WATCH (fired while still in the box).

Divergence on the sheet is detected by code (the latest push's high/low vs the
previous swing high/low, with the PO at each). Saty reads it by eye, so treat
the code's call as a hint and check the chart.
