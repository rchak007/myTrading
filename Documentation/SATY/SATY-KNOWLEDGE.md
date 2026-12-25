# SATY — what we have learned so far

A living notebook: the Saty method, how our bots and sheet tabs use it, how to
read it on TradingView, and the general trading ideas that came up while
learning. Started 2026-12-11. Times are **PT first** (market is ET).

> Education only. The SPX bots are **paper**. Nothing here is advice.

---

## 1. The idea in one paragraph

Saty draws **ATR levels** around an anchor price (yesterday's close for a day
trade, last month's close for a swing). A **close past the 23.6% level (the
trigger)** says a move has started. The **Pivot Ribbon** (EMAs) must agree:
stacked in the trade's direction and fanned out, not flat. Then you **wait
for a pullback** to the 8 EMA instead of chasing, enter, take profit at the
**61.8% level** and the **full ATR**, and stop out if price closes back
through the anchor. Skip the day when most of the ATR is already used.

---

## 2. The indicators

### Saty ATR Levels
Levels = anchor ± ATR × Fib. The anchor is the **previous period's close**.

| Level | Fib | Meaning |
|---|---|---|
| Trigger | 23.6% | A **close** past it starts a CALL / PUT setup |
| Golden Gate | 38.2% | Gate opens; Saty: reaching it often leads on to 61.8% |
| Mid | 61.8% | First real target / "extended" — don't start new trades past it |
| Full | 100% (±1 ATR) | Second target |
| Extensions | 123.6%, 161.8%… | Rare, trend days |

Between the two triggers = **the box** = WAIT.

**"Range is N% of ATR"** in the table = how much of the expected move the
current period has already used (high − low ÷ ATR). Over 70% → late.

### Trading Type (mode) ↔ chart timeframe

| Mode | ATR of | Anchor | Use on chart | Our layout |
|---|---|---|---|---|
| Day | daily bars | yesterday's close | 1 / 3 / 10 min, up to 1 h max | SPX bots (3m, 10m) |
| Multiday | weekly | last week's close | 1 h | SATY-MULTI-DAY |
| Swing | monthly | last month's close | 4 h / 1 D | SwingTrading / Swing-SATY |
| Position | quarterly | last quarter's close | 1 D / 1 W | SatyPosition |

Levels for a mode stay fixed for the whole period (all day / week / month).

**Levels come from the MODE, the ribbon from the CHART.** Changing 3-min to
10-min in Day mode does not move a single ATR level (same prior close, same
daily ATR). It does change the ribbon, because EMAs count bars: on 3-min the
8 EMA ≈ 24 minutes, on 10-min ≈ 80 minutes. Trigger closes, the pullback to
the 8 EMA and the bar-close stop all follow the chart too. That is why our
3-min and 10-min SPX bots share levels but can trade differently on the same
day.

**Intraday = up to 1-hour charts** (Saty, as Chakravarti understood it,
2026-12-13). In Day mode go no higher than 1 h: a 4 h or daily chart has
1–2 bars per session, so the ribbon barely moves and a trigger close can
come after the day's move is over.

### Saty Pivot Ribbon Pro (8 / 13 / 21 / 48, plus 200)
Data-window names: **Fast EMA = 8**, **Pullback Overlap = 13**, **Pivot EMA =
21**, **Slow EMA = 48**, **Long-term = 200**. Conviction EMAs = 13 / 48 (the
arrows when they cross mark a trend change).

- **Stacked (CALL):** close ≥ 8 ≥ 21 ≥ 48. **PUT:** close ≤ 8 ≤ 21 ≤ 48.
  Our rule: stacked on **3 bars in a row**.
- **Fanned:** distance 8↔48 is meaningful (we use ≥ 3% of ATR). A flat,
  pinched ribbon = chop, even if price is past a trigger.
- Clouds green/teal = bullish order, red/orange = bearish.

### Saty Phase Oscillator
Price distance from the 21 EMA, scaled by ATR. Zones ±23.6 / ±61.8 / ±100.
Past ±61.8 = stretched; near 0 = at the pivot. Good for "am I chasing?".

### Others on his charts
- **Saty Volume Stack** — buy vs sell volume per bar.
- **Squeeze Pro** (John Carter's TTM Squeeze Pro) — volatility compression
  (dots) and momentum histogram; a "fired" squeeze often starts a move.
- **RSI** — not core to the method.
- **Time Warp** (playbook p. 24) — trade 3-min candles with the 10-min ribbon.
  Not used by our bots.

---

## 3. SPX 0DTE recipe (playbook v7) and what our bot does

| Step | Rule | Our bot |
|---|---|---|
| 1–3 | Pre-market map, ATR levels, news check (FOMC/CPI/jobs…) | ✓ |
| 4 | Watch from 9:45 ET (6:45 PT) | ✓ first entry 9:45 ET |
| 5 | A bar **closes** past the trigger | ✓ (10-min and 3-min bots) |
| 6 | Ribbon stacked with the trade | ✓ 3 bars |
| 7 | Ribbon fanned | ✓ ≥ 3% of ATR (loose) |
| 8 | Under 70% of ATR used (p. 16) | ✓ counts the whole day's range |
| 9 | Risk rules: max 2 trades, stop after 2 losses | OFF while paper trading (2026-12-14); put back before live — SATY-OPEN-ITEMS.md |
| 10 | SPY volume agrees | logged only |
| 11 | **Pullback** to the 8 EMA, still past the trigger | ✓ enters on the live **touch** (±10% ATR) — no close needed (changed 2026-12-10) |
| 12 | Stop: option −50% OR a close back through the anchor | **changed 2026-12-15:** technical stop — a bar close through the 48 EMA (or back through prev close); no option −% stop (Discord answer, Saty to confirm) |
| 12b | Lower-high exit (Saty, 12/14 reply) | **built 2026-12-15:** 1st lower high → sell half + stop to breakeven on SPX; 2nd → out (mirror for puts) |
| — | No new entries after 15:00 ET (12:00 PT) | ✓ |
| — | Strike: nearest ATM, today's expiry | ✓ |
| 10b | TTM Squeeze at the trigger | **sizes only**: on our side → 4 contracts, else 2 (2026-12-12) |
| 14 | Size | 2 contracts; 4 on a good squeeze; VIX/news halves it |
| 17 | Trim half at 61.8% | ✓ sells half; the rest are runners |
| 18 | Runner | stop only rises: option keeps 50% of best gain (70% after 78.6%), SPX back to 38.2% (61.8% after 78.6%), or a close through the 21 EMA; sell the rest at ±1 ATR |

The PDF requires a **close** only for the trigger and the stop — not for the
pullback. p. 24 also allows a pullback to the 8–13 or 21 EMA (we use 8 only).

---

## 4. The sheet tabs

| Tab | What | Bars from |
|---|---|---|
| Dashboard + REST-DASHBOARD | SATY-MULTI-DAY (1h bars), SATY-SWING (4h bars since 2026-12-20; 1h from 12-16, daily before), SATY-POSITION (daily since 2026-12-20; was weekly), each followed by its TTM SQUEEZE row (orange = squeeze on, green/red = fired up/down) | Schwab |
| **SATY-Trades** | From row 1 (2026-12-24): a summary, one row per ticker — A:D sorted by MULTI-DAY strength, E:H by SWING, I:L by POSITION (ticker shown as ARM-18 when held; crypto without qty); each cell = state + COMBINED + TTM. Strength: 1 STRONG (all 4 agree) … 13 no read (our framing). Then a blank row and the detail block: A = ticker, B = MULTI-DAY, C = SWING, D = POSITION | Schwab |
| **SATY-Crypto** | Same layout for every crypto name in app.py | Yahoo (UTC days, 1h bars) |

No option contracts are shown any more (2026-12-12: not trading these as options).
Levels per mode: MULTI-DAY = last week's close ± weekly ATR, SWING = last month's
close ± monthly ATR, POSITION = last quarter's close ± quarterly ATR.

States, best first: **READY** (trigger + stacked + fanned + dipped to the 8 EMA
and held) → **SETUP** (waiting for the pullback) → **LATE** (would be
READY/SETUP but > 70% of the month's ATR used) → **EXTENDED** (past 61.8%) →
**TRIGGER** (past trigger but ribbon disagrees = chop) → **WAIT** (in the box).

A PUT read on a stock you own is a **chart warning** (trim / temporary exit of
non-core shares), never an order.

---

## 5. Reading it on TradingView

- **Data Window** (right panel) shows every EMA value for the bar under the
  mouse — hover the last 3 bars to check "stacked".
- **Status line** settings can print indicator values on the chart.
- **Layouts** save symbol + timeframe + indicators + settings. **Indicator
  templates** save only indicators. Layouts are enough; templates are optional.
- **SATY Check** (our Pine script, appendix A): prints Stacked 3/3, Fan %,
  ATR used %, Verdict. **Set its ATR mode to match the layout** — it does not
  read Saty's setting (Day / Multiday / Swing / Position).
- **Log vs linear:** doesn't change any value or signal. Use linear for
  Day/Multiday/Swing so ATR levels look evenly spaced; log for multi-year or
  crypto charts.
- **$NaN in ATR Levels** = not enough history for that mode (e.g. a new IPO in
  Multiday needs 14+ weeks).
- **Ripster EMA clouds** are a different ribbon (5/12, 34/50 …); same spirit,
  different lengths. Don't mix them with Saty's rules.

---

## 6. Things we saw in Saty's trades

- **Dec 10 (SPX):** his arrows marked entries that our 70% rule skips — the
  opening whipsaw had already used ~62% of the ATR by 9:45. Open question:
  does his 70% count the whole day's range?
- **Dec 10 ATR:** his ToS showed ATR 116.67; Yahoo/TradingView 124.14; Schwab
  119.5. Different feeds, different ATRs — levels shift a few points.
- **Dec 11 (SPX):** "wow bought VWAP" at 7:13 AM PT — SPX dipped to ~7,029,
  reclaimed VWAP (~7,047) and bounced; ran to ~7,094 by 7:55. He held the
  7075 call (≈ the call trigger 7,077.61) up ~40%. He entered **before** the
  trigger close, off VWAP. Our 10-min bot skipped (48 EMA still above price).
- His watch-list pairs a call and a put at the strikes nearest the two
  triggers (Dec 11: C7075 / P7015 vs triggers 7,077.61 / 7,015.53).
- **QQQ swing put example (video):** pullback into the cloud, entry as it
  leaves the cloud, first tranche taken quickly near 61.8%.

### Weekly SPX read, 12/13/26 (Discord #analysis › SPX) — decoded

Chart: **SPX daily**, ATR Levels in **Position mode** — anchor = last
quarter's close **7651.54**, **quarterly ATR 596.07**, "Quarterly Range 161%
ATR" (this quarter has already moved 1.6× its normal range: very
stretched). Every line on his chart is anchor ± fraction × 596.07 (checked):

| Line | Level | Fraction |
|---|---|---|
| 7879.24 / 7792.21 | GG / trigger up | +38.2% / +23.6% |
| **7651.54** | prior quarter close (anchor) | 0 |
| 7510.87 | put trigger | −23.6% |
| 7423.84 | GG down (≈ his "7420-30 structural high") | −38.2% |
| 7183.03 | | −78.6% |
| **7055.47** | **−1 quarterly ATR — his "7055 key pivot"** | −100% |
| 6914.80 | extension | −123.6% |
| **6827.77** | extension (his "6825") | −138.2% |
| 6757.44 | extension | −150% |
| 6687.10 | extension (inside the March gap) | −161.8% |

Also on the chart (his own lines, not ATR math): 7200 (lost last week,
needed back for any recovery), **6970.11** structural low, 6882.66 demand
zone, **6845.50 yearly pivot** (2025 close), **"March gap" 6618.26–6740.28**.
The gap itself is between **Apr 7 and Apr 8, 2026** (checked on daily bars:
Apr 7 high 6618.26, Apr 8 low 6740.28 — his exact numbers). He calls it the
"March gap", likely because it is the breakaway gap out of the March
selloff (low 6316.91 on Mar 30). Chakravarti asked him in the Discord.
Phase Oscillator (daily) **−54.61**, red, heading toward −61.8.

**His read, step by step**
1. SPX lost 7200 and fell to the **−1 quarterly ATR (7055)** — a full
   quarter's expected move down. It held there last week, but weakly.
2. **7200 is the first hurdle up.** Without reclaiming it, no real recovery.
3. **Daily PO is bearish and heading to the bottom of its range** (near
   −61.8 = accumulation). He watches for **divergence**: price making a
   lower low while the PO makes a higher low = selling losing steam.
4. **The bullish structure is "fragile":** the 6970.11 low vs. the
   7420-30 high. Holding above 6970 keeps it alive.
5. **If 6970 / the demand zone breaks:** next the yearly pivot 6845.50,
   then the March gap.
6. **Under 6825 (−138.2%) a "momentum GG downside" opens:** the Golden
   Gate idea applied to the extension ladder — losing −138.2% tends to run
   to −161.8% (6687), which sits **inside the March gap**.
7. **At the gap he expects a big rally:** buyers want that obvious level,
   and shorts take profit there.

**Follow-up in the thread (12/13/26, 5:36–6:02 PM):**
- GB: *"If we reach 6825, it would create an H pattern on daily. Wouldn't
  that be bearish?"*
- Saty: *"Or a sweep double bottom that rips face. Let's see if we get there
  first. No point in worrying about it now."* … *"Far more likely unless
  something is really wrong. Right now we're just pricing in 3 potential rate
  hikes not accounted for."* (confirmed: hikes, not cuts)

Decoded with the daily bars: first low **Nov 20, 6882.66**; higher low
**Nov 25, 6970.11**; bounce high **Dec 2, 7427.36** (his 7420-30 structural
high). 6825 would undercut the Nov 20 low.
- **H pattern (GB's bearish read):** drop → bounce → second drop that breaks
  the first low = continuation down.
- **Sweep double bottom (Saty's read, "far more likely"):** price dips just
  *under* the Nov 20 low (6882.66) — a **sweep** of the stops parked there
  (same idea as LBAF) — then reverses hard. **"Rips face"** = a violent rally
  that squeezes the shorts who sold the breakdown.
- **Why he leans that way:** the drop is explained by the market repricing
  ~3 rate hikes it hadn't expected — a known, priced-in cause, not a crisis.
  Only "something really wrong" would turn it into the H breakdown.
- **"No point in worrying about it now":** decide at the level, not before.

**Lessons:** (a) Position mode on a daily chart is how he frames the big
picture; (b) the ATR ladder continues past ±1 ATR (123.6 / 138.2 / 161.8 …)
and the GG rule applies there too; (c) levels are combined with structure
(swing highs/lows), the yearly pivot and gaps; (d) PO divergence near the
range bottom is his "selling is tiring" signal.

### Questions to ask him
1. Does "70% of ATR used" count the opening range, or only from 9:45 ET / only
   in the trade's direction?
2. Is a VWAP reclaim a valid pullback entry before the trigger closes?
3. Minimum fan he wants (ours is a loose 3% of ATR)?
4. Does he still use OptionsDepth, and how?
5. ~~What is "LB"?~~ Answered: the Leaderboard (§9). Still to learn from the
   videos: where he sees the LB and contract VWAP and which tool shows the
   GEX nodes. Divergence is measured on the **Phase Oscillator** — his SPX
   note of 12/13/26: *"Daily PO momentum is bearish and trending back toward
   the bottom of the range. I'm going to monitor for divergence."*
   Python port: `phase_oscillator.py` (not wired in yet).

---

## 7. Glossary

| Term | Meaning |
|---|---|
| 0DTE | Option expiring today |
| Commons | Common stock — plain shares, not options |
| PDC | Previous day's close (Day-mode anchor) |
| VWAP | Volume-weighted average price for the day — "fair price"; often support/resistance intraday |
| TICK ($TICK) | NYSE upticks − downticks right now; ±1000 = program buying/selling; staying one side = trend day |
| ADD ($ADD) | Advancers − decliners for the day |
| VOLD | Up volume − down volume |
| TRIN | Arms index: advance/decline ratio ÷ up/down volume ratio (< 1 bullish) |
| VIX | Implied volatility of SPX options; usually moves opposite SPX |
| VIX divergence | SPX makes a new high but VIX doesn't make a new low (or vice versa) — move may be weak |
| 2 PM liquidation | Common sharp move around 2 PM ET (11 AM PT) |
| MOC | Market-on-close orders, 3:50 ET (12:50 PT) imbalance |
| GEX / gamma | Dealer gamma exposure by strike — "walls" and "magnets" |
| OD / VolSignals / SpotGamma / Volland / Heatseeker / MenthorQ / GEXBot | Dealer-positioning tools (heatmaps of gamma/charm by strike) |
| Unusual Whales / Cheddar Flow / FlowAlgo | Options-flow tools (big trades as they print) |
| Delta | How much the option moves per $1 in the stock (ATM ≈ 0.50) |
| Theta | Time decay per day — brutal on 0DTE in the afternoon |
| IV crush | Option price drop after an event (earnings, FOMC) as IV falls |
| Tranche | A slice of a position — trim one at the first target, let the rest run |
| EOD | End of day — the last hour of the session, 12–1 PM PT (3–4 PM ET) |
| Power hour | Same last hour; usually the most volatile of the afternoon |
| LB (Leaderboard) | Saty: the top 10 SPX 0DTE contracts by volume today (§9) |
| Contract VWAP | The average price paid today for one option contract; above it = its holders are in profit |
| Shakeout ("shaken") | A move against a crowded position that forces holders out before the real move |
| Max pain | The price where the most option holders' contracts expire worthless |
| Negative gamma | Dealers hedge WITH the move — moves speed up; positive gamma damps them |
| Eye of Sauron | Saty: a big negative-gamma node — magnet first, then a violent repellent |
| Divergence | Price makes a new high/low but momentum doesn't — the move is tiring |
| Compression | Price coiling in a tight range (pinched ribbon / squeeze) before a break |

### Saty Discord vocabulary (Chakravarti's list, 2026-12-13)

Entries marked **(our guess)** were blank or uncertain on his list —
confirm in the Discord / videos.

**Price levels & ranges**

| Term | Meaning |
|---|---|
| OR | Opening range — the high/low of the first minutes of the session |
| ORB | Opening range breakout — trading the break out of the OR |
| IB | Initial Balance — the high/low of the first 15/30/60 min of the session |
| PDC | Previous day close (Day-mode anchor) |
| PDH / PDL | Previous day high / low |
| YDH / YDL | Yesterday's daily high / low (same as PDH / PDL) |
| HOD / LOD | High / low of day |
| LWH / LWL | Last week high / low |
| PMH / PML | Previous month high / low |
| TQO ("TOO" on his list) | This quarter's open (our guess: TQO is the usual spelling) |
| TQL | This quarter's low |
| ATH | All-time high |
| S/R | Support / resistance |
| GG | Golden Gate (Saty) — the zone between the 38.2% and 61.8% levels; reaching 38.2% "opens the gate" toward 61.8% |
| ATR | Average TRUE Range (his list said "trading" range) — Saty's levels are built on it |

**Volume / market profile**

| Term | Meaning |
|---|---|
| VPOC | Volume point of control — the price with the most volume traded |
| NPOC | Naked POC — a prior session's POC that price has not revisited yet; often acts as a magnet |
| VAL | Value area low — bottom of the range holding ~70% of the volume (VAH = top) |
| PD Array | Price split into premium (expensive, upper half) and discount (cheap, lower half) zones |
| OB | Order block — a zone where big orders were placed; price often reacts there again |
| BOS | Break of structure — price breaks a prior swing high/low, signalling a trend change or continuation |

**Setups & patterns**

| Term | Meaning |
|---|---|
| PA | Price action |
| TA | Technical analysis |
| FBD | Failed breakdown — price tries to break down, fails → often a buy-the-dip / reversal |
| LBAF | Look Below And Fail — price dips under a key level to grab stops, then reclaims it fast; the breakdown was a fakeout (bullish) |
| LAAF | Look Above And Fail — the bearish twin: pokes above resistance, grabs liquidity, fails back below |
| IHS | Inverse head and shoulders (bullish reversal pattern) |
| Covering candle | Big candle from profit-taking that doesn't break the previous low/high |
| VOMY | "Vomit dolphin" (Saty) — a bearish ribbon flip/flush pattern (our guess on the exact rule; he has an indicator by this name) |
| iVOMY | Inverse vomit dolphin — the bullish version |
| TGIF | Friday strategy on the wicks of the weekly candle |
| GBO | Green by open |
| MOMO | Momentum stocks — in a strong bullish uptrend |
| Sweep | Price pokes just past an obvious high/low to trigger the stops parked there, then reverses |
| Sweep double bottom | A second low that briefly undercuts the first (the sweep), then rallies — bullish |
| Rips face | A violent rally (or drop) that squeezes everyone positioned the other way |
| H pattern | Drop → bounce → second drop through the first low — bearish continuation |
| PO | Phase Oscillator (Saty's indicator) — not "previous open" in his context |
| SL | Stop loss |

**Orders & option strategies**

| Term | Meaning |
|---|---|
| BTO / BTC | Buy to open / buy to close |
| STO / STC ("SLO / SLC" on his list) | Sell to open / sell to close |
| PCS | Put credit spread |
| IC | Iron condor |
| MOC | Market-on-close orders; the imbalance is published 3:50 ET (12:50 PT) |

**Market internals, indexes & data**

| Term | Meaning |
|---|---|
| $ADD | NYSE advancers − decliners (+ = broad buying) |
| VOLD | NYSE up volume − down volume |
| RTY | Russell 2000 index futures (small caps) |
| MMs | Market makers |
| RTH / ETH | Regular / extended trading hours |
| CPI / PPI | Consumer / producer price index (inflation reports) |
| NFP | Non-farm payrolls (monthly jobs report) |
| TACO | "Trump Always Chickens Out" — news-driven dips that get bought back |
| EOD | End of day |
| LB | Leaderboard (Saty, §9) |

**Discord chat**

| Term | Meaning |
|---|---|
| SMH | Shaking my head |
| AT | Active trader |
| GLHF | Good luck, have fun |
| YRMB | You're right, my bad |
| LFG | "Let's f—ing go" — excitement on a winner |
| OFC | "Of course" (our guess) |
| GF | Unknown — maybe "good fill" (our guess; ask) |
| GFT | Unknown — ask in the Discord |

---

## 8. Important trading concepts worth knowing (suggested)

1. **Risk per trade, not per idea.** Decide the dollar loss before entering
   (e.g. 0.5–1% of the account). Size = that loss ÷ distance to the stop.
2. **R-multiples.** Measure results in units of risk (1R = what you planned to
   lose). A +2R winner and a −1R loser is a good trade pair even at 40% wins.
3. **Max loss per day.** Two losses and stop (the bot's rule) — protects you
   from revenge trading.
4. **Don't chase.** Past 61.8% or > 70% ATR used, the easy money is gone.
   Wait for the pullback or skip.
5. **Trend day vs range day.** Identify early: TICK holding one side, price
   above VWAP all morning, ribbon fanned = trend. Range day: fade extremes or
   sit out. Most losses come from trend rules on a range day.
6. **Event days.** FOMC, CPI, jobs: levels get blown through, IV crushes after.
   Smaller size or sit out until the event passes.
7. **Liquidity.** Wide bid/ask spreads are a hidden cost; on 0DTE use SPX/SPY,
   limit orders at the mid.
8. **Scale out.** Take the first tranche at the first target, move the stop to
   break-even, let the rest run to the full ATR.
9. **Journal every trade.** Setup, entry reason, exit reason, R result,
   screenshot. Patterns in your own mistakes are the biggest edge.
10. **Paper first, then small.** Our bots stay paper until the rules prove out
    over many days; then real money starts at 1 contract.

---

## 9. EOD (end-of-day) SPX 0DTE — Saty's Discord notes

Posted by Saty in his Discord; saved 2026-12-13 for learning only, nothing is
built on it.

**What EOD means.** Buying SPX 0DTE options in roughly the **last hour** of
the session — about 12:00–1:00 PM PT (3:00–4:00 PM ET) — on options that
expire at the close.

- **Cheap:** almost no time value left; an OTM contract may cost $0.50–$2.00
  instead of $10+.
- **Violent:** a 10–15 pt SPX move in the last 30 minutes can turn $1 into
  $5–$10, or into $0. Hence the 100–500% wins, and the total losses.
- **Special time of day:** fund rebalancing, MOC orders (3:50 ET / 12:50 PT)
  and market-maker hedging cause sudden, sharp moves.

Think of it as a **planned lottery ticket**, not a normal trade.

### His points, explained

1. **"Size for risk. No stop."** Assume the whole premium can go to zero and
   buy only what you are fine losing completely. A stop is pointless in the
   last hour: the option can swing 50% in seconds, and the stop just sells
   right before a bounce. If losing the full premium would hurt, don't take it.
2. **"Only a small portion of the day's profits."** Make money on normal
   trades first; risk only a slice of that profit on EOD. If it goes to zero
   you are still green — "zero pressure, you win the day no matter what".
3. **"Limit orders, never market"** (unless getting out fast). Spreads widen
   and prices jump near the close; a market order can fill far worse than the
   price you saw. On a $1 option a 20-cent bad fill = 20% gone at the start.
   Some brokers (Schwab, IBKR, Fidelity) handle market orders better than
   others.
4. **"Set take-profit ahead of time with a bracket order."** Decide exits
   before entering — there is no time to think once it moves. His example,
   with 4 contracts bought at $1.00 ($400):

   | Sell | When | Price | Effect |
   |---|---|---|---|
   | 2 (half) | +100% | $2.00 | $400 back — the rest is a "free trade" |
   | 1 | +200% | $3.00 | Locks profit |
   | 1 | > +200% | runner | The lottery part |

   Alternative he gives: 2/3 at +50% (covers most of the cost sooner).
5. **"Don't size up thinking it's easy."** Several 100% losses in a row will
   wreck an account faster than anything you have seen.
6. **"Give it 30 days at minimum to study."** Learn: **LB** (= the
   Leaderboard, see "EOD cheat sheet" below), **good EOD setups** (his levels + ribbon in the last hour),
   **GEX** (dealer gamma exposure: can pin price near a strike or speed moves
   up; needs a GEX tool). Sit and watch before trading it.
7. **"If you're unprofitable during the day, don't trade EOD."** Regular
   trading is the "cash cow". EOD is optional extra paid for out of profits;
   it can warp progress on the main goal.

### EOD cheat sheet (Saty, Discord, 7/1/26, 2:58 PM)

His own framing: *"I owe you a deeper dive … quick EOD cheat sheet
thoughts."* And when asked for more: *"Start with the videos. LB + GEX is
EOD and first you need basics."* Chakravarti will watch the videos and add
what they say. **Interpretations marked (our reading) are ours, not his,
until the videos confirm them.**

**Verbatim**

> **Leaderboard (LB)**
> - Which contract(s) look most likely to get "shaken" before EOD (i.e. top
>   10 in volume, usually in profit relative to contract VWAP, but not a
>   requirement and needs to have holders shaken before continuation in
>   that direction or a reversal). This can lead to good power hour trades.
> - Last 10 minutes, which contract(s) look like they create the spot or
>   range that causes max pain for all contract holders ITM on the LB.
>
> **Setups**
> - 1m divergence, 3m divergence, 1m compression, 3m compression
> - short-term demand/supply s/r reversals (often in coordination with LB
>   shakeouts above and also can line up with key GEX levels)
> - "Eye of Sauron" BIG negative gamma node that can act as a magnet and
>   then often violent repellent of price action.

**Step by step**

1. **The Leaderboard (LB)** = the **top 10 SPX 0DTE contracts by volume**
   today — where the crowd is. Each contract has its own **contract VWAP** =
   the average price people paid for it today. Option price above its VWAP
   → most holders of that contract are **in profit**.
2. **"Shaken"** — before price continues in that direction (or reverses),
   the market tends to push the crowded contract **against** its holders
   first, so they panic-sell / get stopped out. Only after the crowd is
   flushed does the real move come. (Our reading: a crowded, profitable
   contract = lots of people with something to lose = fuel for a flush.)
3. **Power hour trade** (the last hour, 12–1 PM PT): spot which LB contract
   is likely to be shaken, wait for the shakeout, then trade the move that
   follows — continuation or reversal.
4. **Last 10 minutes** (12:50–1:00 PM PT): look for the SPX price or range
   that would cause **max pain** for the people holding in-the-money
   contracts on the LB — i.e. where SPX would have to finish to make the
   most of those contracts expire worthless or barely worth anything.
   Price often drifts toward that spot into the close. (Our reading.)

**The setups**

5. **1m / 3m divergence** — price makes a new high (or low) on the 1- or
   3-minute chart, but momentum doesn't (our reading: most likely his Phase
   Oscillator; to confirm in the videos). The push is running out of steam
   → reversal risk.
6. **1m / 3m compression** — price coiling in a tight range (ribbon pinched,
   Phase Oscillator compression / TTM-style squeeze). Compression tends to
   end with a sharp break; in the last hour that break can be large.
7. **Short-term demand/supply S/R reversals** — a nearby support
   (demand) or resistance (supply) zone where price has turned before.
   Strongest when it lines up with an LB shakeout (the flush runs into the
   zone and turns) and/or a key GEX level.
8. **"Eye of Sauron"** — a **big negative-gamma node**: a strike where
   dealers are heavily short gamma. Negative gamma means dealers must
   hedge **with** the move (buy as price rises, sell as it falls), which
   speeds moves up. Price is first **pulled toward** that strike (magnet),
   then often **thrown away from it violently** (repellent). Needs a GEX
   tool to see it.

**What he says to learn first:** the basics — the videos, then LB and GEX.
Neither is something our bots can see today (no leaderboard or GEX feed).

### Compared with our SPX paper bot

| | Our bot | His EOD style |
|---|---|---|
| Time | Opens early, no new entries late, flat by 3:55 ET | Last hour only |
| Stop | technical: close through the 48 EMA (was −50% until 2026-12-15) | None — risk is controlled by SIZE |
| Exits | Half at 61.8%, runner on a rising stop | Bracket: half at +100%, then +200% and a runner |
| Premium | Normal | Cheap, near expiry |

Two different games: the bot is the daytime "bread and butter"; EOD is an
add-on only once daytime trading is consistently profitable.

Possible later (not built): the bot could log, paper only, what an EOD
trade would have done each day, to study it before ever trying it.

---

## Daily notes

Saty's day-by-day notes and replies (with his screenshots) are kept OUT of
this public repo: Google Drive `myDev/myTrading/SATY/NOTES/`, and a local
copy on Pi 2 in `~/SATY-NOTES/<date>/`. Only the distilled lessons for the
bot go here and in SATY-OPEN-ITEMS.md.

### From his videos (being watched; screenshots not filed yet)
**"Precision Scalping SPX: Scalp Levels with 1m + 3m Time Warp on thinkorswim"**
1. **He also charts the option itself, not only SPX.** His chart symbol
   `.SPXW230127P4075 10 D 1m` = SPX weekly Put, strike 4075, expiring
   1/27/23, 1-minute candles. The price axis is the premium ($0–6.75), and
   the volume is in contracts.
2. **What 0DTE premium can do late in the day:** that put sat at $0.15 around
   3:35 PM ET (12:35 PM PT), then SPX dropped into the close and it ran to
   about $6.50 (≈40×). He talks about entering "reasonably at 75 cents", so
   he reads the entry price off the option's chart.
3. **How to open one:** in thinkorswim, type the option symbol
   (`.SPXW<yymmdd><C|P><strike>`) in a chart, or right-click a strike in the
   option chain → chart. Expired contracts can still be charted there.
4. **Bot:** it decides only from the SPX chart and uses the option's live
   quote just for paper fills and P&L. Schwab's API probably has no
   past option candles (not tested). Nothing built: wait until his lessons
   show when the option chart drives a decision (see playbook p.40).

**"Saty Phase Oscillator — Putting it all Together"** (first notes; full
breakdown to come)
1. **Divergence = price and the Phase Oscillator (PO) disagree.**
   - *Bullish:* price makes a **lower low**, the PO makes a **higher low**.
     His example: the bottom after the October downtrend, where the second
     dip (red candles) went deeper but the PO didn't. Sellers made a new low
     with less force; it was less stretched from the 21 EMA (Exponential
     Moving Average), in ATR (Average True Range) units, so the drop was
     running out of push. The ribbon then flipped green and the uptrend began.
   - *Bearish:* price makes a **higher high**, the PO makes a **lower high**.
     On his chart each one came before a pullback.
2. **A warning, not an entry.** Trends can diverge for a while. Wait for price
   to confirm: the ribbon flips, price takes back the 21 EMA, or the PO
   climbs back out of the ±61.8 zone (the boxes on his PO seem to mark those
   turns).
3. **Bot:** `phase_oscillator.py` (a port of his Pine script, 12/13) logs the
   PO value and zone as context only. No divergence check and no rule; wait
   for his full breakdown.

**Why the PO can make a higher low while price makes a lower low.** No
volume is involved. PO = (close − 21 EMA) / (3 × ATR) × 100, smoothed over 3
bars, so it measures how stretched the close is from its average, in
normal-range units. A lower low can read higher because (a) the 21 EMA has
moved down closer to price, (b) ATR has widened in the selloff, or (c) the
new low was a wick or a one-bar poke (closes only, smoothed). Example:
close 100 / EMA 110 / ATR 3 → −111; close 98 / EMA 104 / ATR 3.5 → −57.

**One indicator in place of four (his words, roughly).** From his script:
| On the PO | How it's computed | Classic tool it replaces |
|---|---|---|
| The line | (close − 21 EMA) / (3 × ATR) | Keltner Channels |
| Grey = compression → expansion | Bollinger (±2 stdev) vs an ATR band round the 21 EMA | Bollinger/Keltner squeeze (TTM) |
| Zones ±23.6 / ±61.8 / ±100 | fixed Fib levels | RSI overbought/oversold (70/30 ≈ ±61.8, 80/20 ≈ ±100) |
| Green / red | close above / below the 21 EMA | MACD cross |
| Divergence | read by eye (not marked) | RSI / MACD divergence |
| Yellow dots | the line LEAVING a zone (back under +61.8 / +100, back over −61.8 / −100) | mean-reversion signal: the stretch is ending |
RSI for reference: 70 / 30 standard (80 / 20 strict); in uptrends it ranges
about 40–80, in downtrends about 20–60; "overbought" is not a sell.

**Reading momentum (our study session, 12/20, not yet from Saty):**
- *Momentum* = how strongly price moves. *Exhaustion* = the move running out
  of push. Judge it **push by push (legs), not candle by candle**: each new
  low lower by less (−10, −6, −2), taking longer, less stretched (PO
  divergence), wicks at the low, volume drying up or huge with no progress.
  Steady vs sharp isn't the test; a steady slide can be a healthy trend, and
  a final sharp flush that snaps back is *capitulation*.
- **Clues → confirmation → entry with a stop.** Confirmation = a higher low,
  a break of the last bounce high, the ribbon flipping, price taking back the
  21 EMA, or the PO leaving the ±61.8 zone.
- **Sequence at a top:** new price high with a lower PO high (warning) →
  price stalls and falls → loses the 21 EMA / ribbon flips (confirmation).
  The flip comes after the high, not at it.
- **What the PO adds when you already wait for the 21 EMA:**
  1. Tells you whether a 21 EMA break matters: without divergence it is
     often a pullback to buy; after divergence it is more likely a real turn.
  2. An early warning to act on what you hold: don't add or chase at the
     high, tighten the stop, take some profit, sell a covered call.
  3. **Don't chase:** above +61.8 (or below −61.8 for shorts) price is
     stretched; a poor place to start a trade even without divergence.
  4. Grey = compression = wait (his "10m compression", 12/16).
- **Stops with divergence (user's own trades):** with no divergence, keep
  the 48 EMA stop and let it breathe. With divergence, a 48 EMA stop gives
  back a lot: sell part, move the stop up to the 21 EMA, or exit. The middle
  path is to sell part and raise the stop on the rest.
- **Example, META 4h (12/20):** late September to mid-October, price made a
  higher high while the PO made a lower high (≈+140 → ≈+80), it failed again
  mid-October, then the ribbon flipped red and META fell into November.
  December looks similar but unconfirmed (PO peaks ≈90–100 → 82.79, ribbon
  still bull 3/3): a "watch it", not a sell.

### Lessons from 12/16/26 (his #notes; he didn't trade — thinkorswim was down)
1. **10-min = the filter, 3-min = the entry.** "Sideways and choppy in 10m
   compression" = wait; "if you get 10m expansion below [PDC]" = go. The
   3-min chart is where he scalps ("nice scalps down and up on 3m").
2. **Levels have roles:** long trigger = support; Golden Gate (38.2%) = first
   resistance; overnight high = the next. PDC (Previous Day Close) = pivot:
   lose it with 10-min expansion → target the overnight low.
3. **If-then, not prediction:** condition + target, then wait for the chart.
4. **Choppy day = sit out;** come back for power hour (last hour, 3-4 PM ET).
5. His chart: SPY, 10-min, 24-hour data (matches "SPY 24H or ES is fine").

### Lessons from 12/14/26 (his reply to our 3-min paper trade + his #notes)
1. Our pullback entry (9:51 ET) was "acceptable", but on a short leash: it
   had to make a higher high over the opening drive.
2. Exits are structural: 1st lower high → stop to breakeven and/or scale;
   2nd lower high → out. On 12/14 that exits ~SPX 7112–7114 (~10:10 ET)
   instead of our 7104 stop.
3. Don't buy far above the ribbon (a 3-min evening star at the top of the
   drive was the warning).
4. A very large 3-min Phase Oscillator reading (well above +100) usually
   leads to a deeper pullback, to the 13–21 EMA zone, not the 8.
5. Context the bot doesn't have yet: overnight supply / overnight pivot
   (SPY with extended hours), prior day's high/low, pre-market support,
   VWAP, the hourly 21 EMA, the Multiday trigger, VIX against a key level.
6. He scales out at resistance (GG open, prior day's high, overnight
   supply), not only at 61.8%.
7. Mean reversion is its own setup: 3-min PO extreme at resistance, wait
   for the 1-min ribbon to roll over, target VWAP / the ribbon.
8. Pre-market he names one call and one put strike (12/14: 7140c near the
   61.8% target, 7040p near the put trigger) and two if-then scenarios.
9. His thinkorswim shows Daily ATR 128.95 on 12/14, same as TradingView,
   so the bot's 122.51 is the outlier (see the Day ATR open item).

---

## Appendix A — SATY Check v2 (TradingView Pine script)

Paste into Pine Editor → Save → Add to chart. Set **ATR mode** per layout.
v2 (2026-12-12): judges the last **closed** bar (no intraday flicker), checks
the trigger and the 61.8% limit, marks every new setup with ▲ CALL / ▼ PUT so
a morning setup is still visible in the afternoon, and adds a "Last setup" row.
The box alone only ever answers "is there a setup **now**".
A marker = setup ARMED; the entry is still the pullback to the 8 EMA.
2026-12-15: **Long-term** mode added (yearly ATR, like Saty's ATR Levels).
It needs 15+ yearly bars; on newer tickers (e.g. ENS, listed 2021) the table
says so instead of showing NaN — Saty's own indicator shows NaN there too.

```pine
//@version=5
indicator("SATY Check v2 - stack / fan / ATR used / setups", overlay = true)
mode    = input.string("Day", "ATR mode", options = ["Day", "Multiday", "Swing", "Position", "Long-term"])
minFan  = input.float(3.0,  "Min fan (% of ATR)")
maxUsed = input.float(70.0, "Max ATR used (%)")
tz      = input.string("America/Los_Angeles", "Time zone for 'Last setup'")
tf = mode == "Day" ? "D" : mode == "Multiday" ? "W" : mode == "Swing" ? "M" : mode == "Position" ? "3M" : "12M"

atr = request.security(syminfo.tickerid, tf, ta.atr(14)[1], lookahead = barmerge.lookahead_on)
pc  = request.security(syminfo.tickerid, tf, close[1],      lookahead = barmerge.lookahead_on)
trigUp = pc + 0.236 * atr
trigDn = pc - 0.236 * atr
midUp  = pc + 0.618 * atr
midDn  = pc - 0.618 * atr

e8  = ta.ema(close, 8)
e21 = ta.ema(close, 21)
e48 = ta.ema(close, 48)
bullN = math.sum(close >= e8 and e8 >= e21 and e21 >= e48 ? 1 : 0, 3)
bearN = math.sum(close <= e8 and e8 <= e21 and e21 <= e48 ? 1 : 0, 3)
fan   = math.abs(e8 - e48) / atr * 100

var float ph = na
var float pl = na
if timeframe.change(tf)
    ph := high
    pl := low
else
    ph := math.max(nz(ph, high), high)
    pl := math.min(nz(pl, low), low)
used = (ph - pl) / atr * 100

callSetup = close > trigUp and close < midUp and bullN == 3 and fan >= minFan and used <= maxUsed
putSetup  = close < trigDn and close > midDn and bearN == 3 and fan >= minFan and used <= maxUsed
newCall = barstate.isconfirmed and callSetup and not callSetup[1]
newPut  = barstate.isconfirmed and putSetup  and not putSetup[1]
plotshape(newCall, "CALL setup", shape.triangleup,   location.belowbar, color.green, size = size.tiny, text = "CALL")
plotshape(newPut,  "PUT setup",  shape.triangledown, location.abovebar, color.red,   size = size.tiny, text = "PUT")

var int    lastT    = na
var string lastSide = ""
if timeframe.change(tf)
    lastT := na
    lastSide := ""
if newCall or newPut
    lastT := time
    lastSide := newCall ? "CALL" : "PUT"

i = barstate.isrealtime and not barstate.isconfirmed ? 1 : 0
var table t = table.new(position.bottom_right, 2, 5, border_width = 1)
if barstate.islast and na(atr)
    table.cell(t, 0, 0, "ATR (" + mode + ")", text_color = color.white, bgcolor = color.gray)
    table.cell(t, 1, 0, "not enough history (needs 15 " + (mode == "Long-term" ? "years" : "periods") + ")", text_color = color.white, bgcolor = color.orange)
else if barstate.islast
    sideNow = callSetup[i] ? "CALL OK" : putSetup[i] ? "PUT OK" : "NO SETUP"
    table.cell(t, 0, 0, "Stacked (3 bars)", text_color = color.white, bgcolor = color.gray)
    table.cell(t, 1, 0, "Bull " + str.tostring(bullN[i]) + "/3  Bear " + str.tostring(bearN[i]) + "/3", text_color = color.white, bgcolor = (bullN[i] == 3 or bearN[i] == 3) ? color.green : color.red)
    table.cell(t, 0, 1, "Fan 8↔48", text_color = color.white, bgcolor = color.gray)
    table.cell(t, 1, 1, str.tostring(fan[i], "#.0") + "% of ATR", text_color = color.white, bgcolor = fan[i] >= minFan ? color.green : color.red)
    table.cell(t, 0, 2, "ATR used (" + mode + ")", text_color = color.white, bgcolor = color.gray)
    table.cell(t, 1, 2, str.tostring(used, "#") + "%", text_color = color.white, bgcolor = used <= maxUsed ? color.green : color.red)
    table.cell(t, 0, 3, "Verdict (last closed bar)", text_color = color.white, bgcolor = color.gray)
    table.cell(t, 1, 3, sideNow, text_color = color.white, bgcolor = sideNow == "NO SETUP" ? color.red : color.green)
    table.cell(t, 0, 4, "Last setup", text_color = color.white, bgcolor = color.gray)
    table.cell(t, 1, 4, na(lastT) ? "none this period" : lastSide + " " + str.format_time(lastT, mode == "Day" ? "HH:mm" : mode == "Long-term" ? "MMM dd yyyy" : "MMM dd", tz), text_color = color.white, bgcolor = na(lastT) ? color.gray : (lastSide == "CALL" ? color.green : color.red))
```

## Appendix B — where it lives in the code

| File | Role |
|---|---|
| `saty_levels.py` | ATR levels (all modes) and the ribbon |
| `saty_engine.py` | The 0DTE step machine (steps 1–12) |
| `saty_bot.py` | Live paper bots, `--bar 10` / `--bar 3` / `--bar 3 --warp 10` (Time Warp: 3-min candles, 10-min ribbon, since 2026-12-16), Schwab data |
| `saty_replay.py` | Replay a past day through the same engine |
| `saty_swing.py` | Swing read for Dashboard / SATY-Trades / SATY-Crypto |
| `orders_sheet.py` | Writes the tabs |
