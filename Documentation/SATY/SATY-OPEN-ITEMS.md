# SATY — open items

Saty-method items only: the SPX 0DTE paper bots (`saty_bot.py`,
`saty_engine.py`), the swing read (`saty_swing.py`, SATY-Trades / SATY-Crypto
tabs) and things to ask the mentor. Everything else is in
`PROJECT_PLAN.md`. Knowledge / glossary: `SATY-KNOWLEDGE.md`.
Moved out of PROJECT_PLAN.md §11 on 2026-12-11 (*"keep Saty open items
separately ... so I can ask only Saty ones"*).

## Rule-source open items

The bot (`saty_bot.py`, `saty_engine.py`) is meant to follow
`SPX_0DTE_Playbook_v7.pdf` and the separate Notes PDF. These are the rules it
runs where the Playbook is silent or says something different. Raised
2026-12-07: *"as long as the time stop is part of what was originally given in
the pdf"* → *"keep that as open items"*.

### ❓ ASK SATY — Multiday on regular-hours or 23/5 bars? (raised 2026-12-22)
Our framing until he answers: SATY-Trades' MULTI-DAY now reads **23/5 clock-hour
bars** (pre-market, regular, after-hours, overnight 20:00–04:00 ET) and anchors on
**last week's last extended-hours price** (Friday ~20:00 ET), weekly ATR unchanged.
Chakravarti: "we are doing multi-day so actual ATR is 7 days at a time. so i feel
its ok to take extended hrs." Swing / Position / Day and the SPX bots stay on
regular hours. Ask Saty: does he read Multiday (and the ribbon on it) with
extended hours on, and is his weekly anchor the 16:00 or the extended close?
Switch back: `SATY_MULTIDAY_EXT=0` in Pi 1's `.env`.
Related: on 2026-12-15 he said of the overnight read "SPY 24H or ES is fine.
I use SPY." (see the ES item below), so he does read SPY with 24H on for the
overnight; still ask whether his Multiday ribbon is on 24H too.
**Half answered 2026-12-23 by Saty's YouTube "Precision Levels, Extensions and
Modes" (Jan 2023)**: "Multiday mode is weekly levels ... good for one or two day
swings. Pairs super well with the 10 minute to the hourly. **I use the 30 minute
with extended hours on.**" So extended hours ON is his own setting, and our hourly
bars are inside his range. Still to ask: is the weekly anchor the 16:00 close or
the last extended-hours print?

### 💡 LEARN / IDEA — how far must SPY move for a 0DTE option to double? (raised 2026-12-23)
A Discord member (not Saty) explained that a near-the-money SPY 0DTE call bought for, say,
$0.50 "can double if SPY just goes to" the strike + $0.50. Later he
added: when SPY first got there it *didn't* double, "because it took too long and
theta got some of the value". Asked how he knew: "you posted your entry price, so
it was easy to guess from there". The math behind it (our framing, standard
option pricing, not a Saty rule):
- A 0DTE option at the money is **almost all time value**. Once it's in the money,
  every $1 SPY is above the strike is $1 of **intrinsic value** (per share; ×100
  per contract).
- So a call bought for P with SPY near strike K is worth about **P (what's left
  of the time value) + (SPY − K)**. With P = $0.50, SPY at K + 0.50 gives
  ≈ $0.50 intrinsic + leftover time value ≈ **double, if it gets there fast**.
- **Theta** (time decay) eats the time value all day, fastest in the last hours.
  If the move takes an hour, the time-value part may be half gone, so the same
  SPY price pays less. That's what happened here.
- Quick rule of thumb: an at-the-money option moves about **$0.50 per $1 of
  SPY** (delta ≈ 0.5), rising towards $1 per $1 as it goes deeper in the money.
Idea for the bot (our framing, not built): on each HOLDING line, show the **SPY
price where the live option ≈ doubles** and the SPY price at the bot's 61.8%
target (SPX level ÷ the SPX/SPY ratio), plus the time value left. Then a manual
early exit can be weighed against the bot's target. Also a Video 10 question
(strike selection with ATR Levels).

### 💡 IDEA — low-VIX days: 1-min 21 EMA pullback for call scalps (raised 2026-12-23) — ANALYSE FIRST
From a Discord member, not Saty: "for a low vix low vol day the 1m21 pullback is a
good entry for call scalps ... see how for many candles the price just rides on
1m ema21 up." But "for big trendy days this won't work: price would either be
crossing the 1m21 like crazy or just rip far away". To analyse: on recent low-VIX
days, how many 1-min candles rode the 1-min 21 EMA, vs our 3-min 8 EMA pullback
entry. That needs a way to tell a low-VIX day from a trend day before choosing
the entry (VIX level, VIX vs its open, the expected move). Not a Saty rule.

### ❓ OPEN — time stop (step 19)
The bot exits a trade that is not trimmed and not in profit **60 minutes** after
entry (`TIME_STOP_MIN = 60`). This is **not in the Playbook**. It comes from the
Notes PDF only (§12, time decay): *"Use a time stop: if the trade hasn't worked
in 30–60 minutes, get out."* Decide: keep it at 60, tighten to 30, or remove it
and rely on the technical stop (48 EMA close; the −50% stop was replaced 2026-12-15) and 3:55 flat.

### ❓ OPEN — pullback depth (step 11)
**Changed 2026-12-10** (*"pullback is just to 8 EMA .. & not close"*): while
ARMED, the bot enters on the live SPX **touch** of the last closed bar's 8 EMA
(±10% of ATR, ~13 SPX pts), still past the trigger and short of 61.8% — no
bar close needed. The bar-close wick check stays only as a safety net.
Still open, all the bot's own guesses:
1. **Tolerance**: the ±10% ATR zone is not in the PDF.
2. **Which line**: the Playbook says *"the 8–13 or 21 EMA"* (p. 24) and
   *"the 10-min 21 EMA"* (p. 37). We use the 8 only (#2 "ignore for now").
3. **No floor**: nothing checks that the 21 still holds.
Ask the mentor: which EMA does he wait for, and does price have to hold the 21?

### ❓ OPEN — "fanned, not twisting" in numbers (step 7)
The Playbook says *"A wide, fanned ribbon. Thin and twisting means stay out"*
(p. 24) and gives no numbers. The Notes say *"Judgment rules ('fanned ribbon',
'clean pullback') need exact numbers first."* The bot uses: stacked for
**3 bars** and an 8-to-34 EMA gap of at least **3% of ATR**. Both are the bot's
own numbers and need review.

### ❓ OPEN — TradingView SPX data is 10 minutes delayed
Seen 2026-12-07: TradingView shows *"SPX data is delayed by 10 minutes …
please buy the real-time data package"* (S&P Indices). **The bot is not
affected**: it reads SPX and SPXW quotes from Schwab in real time. It matters
for whoever watches the chart live. On 10-min bars the delay is one full bar,
so a trigger or stop shows up one bar late. The cousin suggested buying the
package; Chakravarti will confirm with him. Options:
- buy TradingView's S&P Indices real-time package (check the current price
  in TradingView's market-data settings);
- watch SPX on thinkorswim (real-time for Schwab account holders, and where
  SPXW trades anyway);
- watch SPY on TradingView (usually real-time with no extra fee; SPX ≈ SPY × 10).

Same day, the TradingView Saty ATR table matched the bot exactly (Calls >
7,327.89, Puts < 7,266.25, ±1 ATR 7,427.68 / 7,166.46, ATR 130.61). The
levels cross-check is done.

### ✅ BUILT 2026-12-16 — Time Warp as a 3rd paper bot (3-min candles, 10-min ribbon)
User, after Saty's Pivot Ribbon video: *"add a 3rd bot that uses 3m candles but
10m pivot ribbon ... Eventually we will turn off 2 of them"*. Saty's own method
(video + playbook p.24-25 + his 12/16 notes), so no new rules: `saty_bot.py
--bar 3 --warp 10`. 3-min close for the trigger / pullback touch / stops; the
ribbon (stacked, fanned, 8 EMA pullback line, 48 EMA stop, 21 EMA runner exit)
from the last COMPLETED 10-min bars, checked against the 3-min close.
Ops key `tw` (saty_status tw, saty_off tw, tail_log satytw ...).
**Next:** run all three side by side 2-4 weeks (trades-only emails), keep the
best, turn two off. Video notes: Drive VIDEOS/time-warp.

#### (history) Time Warp shadow log idea (3-minute pullback entries)
Playbook p.24–25: Saty's go-to day-trade setup is 3-minute candles with the
10-minute ribbon ("Time Warp"). The bot sees only 10-minute bars, so a quick
dip to the 8 EMA inside one 10-min bar is invisible to it. On 2026-12-07 the
PUT ran to 61.8% with no 10-min pullback; a 3-min one may have come and gone.
**Proposal: log only.** On each CONFIRMED setup, note whether a 3-min bar
pulled back to the (10-min) 8 EMA and closed past the trigger, when, and the
option mid at that moment. Don't trade on it. After 30 setups, compare
catch-rate and entry price with the 10-min rule. Value judged medium–high.

### ❓ OPEN — 0DTE volume leaderboard (mentor USES it, confirmed 2026-12-08)
Playbook p.33–34: thinkorswim's 10 busiest 0DTE SPX contracts, read against
support/resistance (calls spiking at support = possible turn up; at resistance
= likely exit; puts the mirror). Warning on p.33: *"Busy ≠ profitable."* Schwab's
option chain reports volume for each contract, so the bot can build it itself.
**Proposal: log only.** At each trigger, record the top 5 by volume and whether
calls or puts dominate. Context, not a rule. Value judged low–medium.

**Ask the mentor:** does he use it to pick the strike (trade the busiest),
the side (heavy puts = lean puts), or only as a read on support/resistance?
That decides whether it stays log-only or becomes a rule.

### ❓ OPEN — SATY run stats to a Google Sheets tab (so Pi 2 can see them)
Asked 2026-12-08. Today Pi 2 can't see how the bot is running; every check
needs a `saty_status` ops round trip or a Pi 1 one-liner.
**Proposal:** Pi 1 (which has the sheet write credential) writes a `SATY_LIVE`
tab every 10 minutes, after each closed bar:
- one row per 10-min bar, the same columns as `bars-YYYY-MM-DD.csv`
  (time, OHLC, 8/13/21/48 EMA, ribbon, fan, ATR used, phase, decision), plus
  the date;
- a status block at the top: running yes/no, phase, steps, trades, open
  paper P&L, last email time, today's map (prev close, ATR, triggers);
- **keep 7 days, delete older rows** on each write, so the tab stays small;
- never write recipient addresses or secrets to the tab (the repo and sheet
  are not the place for them).
Pi 2 reads it with the existing read-only sheet credential. Log only; a sheet
write failure must never stop the bot.

**Update 2026-12-13:** Saty's own EOD cheat sheet defines **LB = Leaderboard**:
the top 10 0DTE contracts by volume, read against each contract's VWAP, for
"shakeouts" before power hour and max pain in the last 10 minutes (see
SATY-KNOWLEDGE.md §9). Schwab's chain has volume per contract but **no
contract VWAP** (it can only be approximated by polling). He says "LB + GEX
is EOD and first you need basics" — **parked until the videos are done.**

### ❓ OPEN — Phase Oscillator (mentor USES it, confirmed 2026-12-08)
**Update 2026-12-13:** ported from his Pine v6 script →
`phase_oscillator.py` (+ `test_phase_oscillator.py`), **not wired into
anything** ("you can wait on how to use it"). His 12/13/26 SPX note uses it
for **divergence** ("Daily PO momentum is bearish ... I'm going to monitor
for divergence").
The mentor's group uses Saty's Phase Oscillator as well. The bot does not
compute it. The Playbook is lukewarm: p.28 (own data, 7,638 bars) "leaving a
zone" dots were right 42% of the time, *"worse than a coin flip"*, and p.17
shows it only as context (near +100 = stretched). The page the user was sent
(SPX Saty Live, 2026-12-08) also shows Phase ("109 · strong up, flat").
**Proposal: log only first.** Port the oscillator from Saty's Pine script
(get the script from the user), add `phase` and its zone to the bar CSV and
to steps 6-7, and compare after 30 trades.
**Ask the mentor:** what does he do with it - skip entries when it is
stretched (near +/-100)? exit when it leaves the extreme zone (yellow dots)?
or just context?

### ✅ DONE 2026-12-12 — 1 contract can't be trimmed at 61.8% (seen 2026-12-11, 3-min bot)
**Decided (user, 2026-12-12): option (a), plus squeeze sizing and a rising
runner stop.** 2 contracts by default; 4 when the TTM Squeeze at the trigger
is on our side (fired ≤5 bars ago or 3+ red dots, histogram building our
way). Half sold at 61.8%; the runner(s) keep 50% of the option's best gain
(70% after 78.6%), exit on SPX back to 38.2% (61.8% after 78.6%) or a close
through the 21 EMA, and sell at ±1 ATR. Replay of Dec 11 (3-min, live levels
pinned, estimated option prices): old rules +$424, new rules +$3,730.
**Still to watch:** whether 4 lots on a squeeze actually earn more over 30
trades, and whether the 50% trail is too tight on choppy days.

Original note:

First live paper trade: CALL 7085 bought 7:54 AM PT at $22.10. **61.8% hit at
8:33 AM PT with the option at $47.05 (+113%)**. The Playbook trims half there;
with 1 contract the bot can't halve, so it only moved the stop to entry and
ran. The runner exit (3-min close through the 21 EMA) came at 8:48 AM PT at
$25.80: **+$370 (+17%)** — most of the +113% was given back.
Options: (a) paper size 2 contracts so the trim really happens; (b) with 1
contract, sell it all at 61.8%; (c) keep as is (stop at entry, ride to ±1
ATR). Decide after a few more trades; replay can compare (a)/(b)/(c) on past
days. Ask the mentor what he does with a single contract.

### ❓ OPEN — how does Saty move his stop on the runner? (raised 2026-12-12)
The user will find out what Saty actually does and confirm. Until then the bot
uses our own ratchet (option keeps 50% / 70% of its best gain, SPX ladder
38.2% → 61.8%, 21 EMA close). When he answers, compare his method with ours on
the logged paper trades and switch if it does better. Same question for his
initial stop (option −50% vs a level-based stop).

### ❓ OPEN — market internals: TICK, ADD, VOLD, TRIN, VIX (raised 2026-12-11)
Asked 2026-12-11: *"put these TICK ADD ETC in open items later we will look
at these & refine them"*. Saty lists them among the most important market
indicators. The bots read none of them today (VIX only for the open map).
What each is (see `Documentation/SATY/SATY-KNOWLEDGE.md` §7):
- **$TICK**: NYSE upticks − downticks right now. ±1000 = program buying/selling;
  staying one side of 0 = trend day; −1000 into the close = MOC selling.
- **$ADD**: advancers − decliners for the day (breadth).
- **$VOLD**: up volume − down volume.
- **$TRIN**: Arms index (< 1 bullish, > 1 bearish).
- **VIX vs SPX divergence**: SPX new high without a VIX new low (or reverse).
**Open questions:** can Schwab's quote API return `$TICK`, `$ADD`, `$VOLD`,
`$TRIN` (thinkorswim has them; the API is unverified)? If not, which source?
**Proposal: log only first.** Record each internal at every trigger and entry
(e.g. "TICK holding > 0 for 30 min", "ADD +1,200") in the bar CSV and email,
then after 30 setups check whether "internals agree" would have filtered the
losers. Candidate rule later: skip a CALL when TICK is pinned below 0 / ADD
negative (and the mirror for PUTs).

### ❓ OPEN — end-of-day TICK and MOC selling (raised 2026-12-11)
Heard from Saty's group too: a **$TICK of −1,000 into the close** is usually
**market-on-close (MOC)** selling — funds closing out at about **12:50 PM PT
(3:50 ET)** when the MOC imbalances print. Useful to know the close may be
weak; it is **not** a signal for the next day.
Relevance to the bot: it is flat by 12:55 PM PT (3:55 ET) and takes no new
entries after 12:00 PM PT (15:00 ET), so it mostly matters for an open trade
in the last hour. **Proposal: log only.** Record TICK and the published MOC
imbalance (if a source exists — Schwab API unverified) from 3:45 ET, and
note whether exiting before 3:50 ET on a heavy sell imbalance would have
helped an open CALL. Ask the mentor how he uses it (exit earlier? avoid
holding calls into 3:50?).

### 💡 IDEA — VWAP as a second pullback line (raised 2026-12-11)
Seen 2026-12-11: Saty *"wow bought VWAP"* at 7:13 AM PT — SPX dipped to
~7,029, reclaimed VWAP (~7,047) and ran to ~7,094; he held the 7075 call
before the call trigger closed. Our 10-min bot skipped (48 EMA above price).
**Proposal:** compute VWAP in the replay, test "touch the 8 EMA **or** VWAP"
on past days before touching the live bots. Ask him whether a VWAP reclaim is
a valid entry before the trigger close.

### 💡 IDEA — dealer positioning / GEX walls (raised 2026-12-11)
Tools in Saty's chat: OptionsDepth (OD), VolSignals, SpotGamma, Volland,
Heatseeker, MenthorQ, GEXBot — all paid. A free rough version: open interest
by strike from the Schwab SPXW chain we already pull ("walls" near the
targets). Log only, if ever.

### 💡 IDEA — Saty's 12/14 lessons for the bot (raised 2026-12-15) — DON'T BUILD YET
From his reply to our paper trade (details: SATY-KNOWLEDGE.md "Lessons from
12/14/26"). Candidate rules, user to choose:
1. **Lower-high exit**: after entry, track swing highs (calls; lows for
   puts). 1st lower high → stop to breakeven / sell half; 2nd → exit.
2. **Higher-high requirement**: a pullback entry must make a new high over
   the opening drive, or it is cut early.
3. **PO extreme → deeper pullback**: if the 3-min PO went well above +100
   (below −100 for puts), wait for the 13–21 EMA zone, not the 8.
4. **Context lines in the emails** (log only first): overnight high/low
   (SPY extended hours), prior day's high/low, VWAP, hourly 21 EMA,
   Multiday trigger, VIX vs a key level.
5. **Scale at resistance** (prior day's high, overnight supply) as well as
   61.8%.
Already done from this day: technical 48 EMA stop (2026-12-15).
**Built 2026-12-15:** #1 lower-high exit (`LOWER_HIGH_EXIT`, swing = bar high
above both neighbours, vs the day's extreme before entry; 1st = sell half +
SPX breakeven stop, 2nd = out) and #4 context lines, log only (overnight /
pre-market high-low from SPY extended hours, prior day high-low, VWAP from
SPY, VIX vs its open, 3-min PO) in the open "Context" step, at entry and in
Holding lines. 12/14 replay on Yahoo 1-min data: exit 10:09 ET ≈ SPX 7110
instead of 10:14 ≈ 7104. Not built yet: H21 / Multiday trigger context, #2
short-leash timer, #3 PO-extreme entry, #5 scale at resistance, Phase C/E.

### ✅ DECIDED 2026-12-16 — lower-high exit switched OFF (`LOWER_HIGH_EXIT = False`)
User: *"SATY is the bible. Unless our coding is off"* — no new rules on the
fly. Our coding WAS off vs his 12/14 words: (1) "short leash **on this one**"
was about one extended entry, we applied it to every trade; (2) his
reference is the **opening drive** high, ours was the day's high before entry
(12/16 12:06 ET: the entry bar's own high, 6,943.79); (3) any 3-bar wiggle
counted as a lower high (12/16: 6,937.16 vs 6,935.16 / 6,935.73). 12/16 CALL
6940: −$565 at 12:27 ET, then SPX rallied to 6,953 by 12:48 with the 48 EMA
never closed through. Stops now = Saty's general rule: 3-min/10-min close
through the 48 EMA, or back through prev close; 61.8% trim; time stop.
The code and its tests stay (switched on inside the tests) for when his
lessons define the short leash and a lower high. Options 1-4 below are moot.

#### (history) the breakeven stop fired at a loss (seen 2026-12-15, 3-min bot)
Two of three PUTs were closed by the lower-high rule (#1 above) at a loss,
while the 48 EMA technical stop was never hit and SPX later fell ~25 pts
below both entries:

| Trade (ET) | Entry SPX | Exit | P&L | 48 EMA hit? |
|---|---|---|---|---|
| 6955P 10:48 | 6,955.17 | 1st higher low 6,957.46 at 11:21 → "breakeven" at once, SPX 6,967.75 | −$795 | No (max close 6,972.88 vs EMA ~6,978) |
| 6950P 11:42 | 6,947.89 | 1st higher low 6,946.29 at 11:48 → "breakeven" at once, SPX 6,954.76 | −$395 | No (max close 6,963 vs EMA ~6,971) |
| 6955P 12:03 | 6,954.25 | lower lows → held | in profit ~25 pts by 12:57 | — |

**Flaw:** a swing is confirmed one bar late; by then SPX was already past
entry, so "stop to breakeven" = sell now at a loss. With 1 contract (half
size, PPI day) there is no half to sell, so the whole position went.
On 12/14 the same rule saved ~$1,000. One day each — not enough to judge.

**Options (user to choose; suggested 1 + 3):**
1. Move to breakeven only if SPX is still on the profitable side of entry.
2. Only the 2nd lower high counts; the 1st is just logged.
3. Arm the lower-high rule only after the trade has made progress (e.g.
   reached Golden Gate); before that only the 48 EMA / prev-close stops.
4. Keep as is, collect more days.
(Hand check: 1 or 2 alone would not have changed 12/15 — the 2nd higher
low came ~11:33 and ~12:03 ET at about the same loss. 3 would have kept
both trades.)

### 🔍 RUN — does Schwab give ES (S&P 500 futures) overnight bars? (raised 2026-12-15)
Saty's overnight supply / demand / pivot is the full overnight session.
Schwab's SPY extended hours cover only 4-8 PM and 7-9:30 AM ET, so the
bot's "overnight" high/low is really the pre-market. ES trades ~6 PM-5 PM.
- **Pi 1:** `cd ~/github/myTrading && git pull && .venv/bin/python saty_es_check.py 2026-12-15`
  (read-only: quotes + price history for /ES, /ESZ26, /ESH27; hours
  covered; overnight high/low converted to SPX via the 4 PM basis, next to
  the SPY numbers).
- If ES works: switch the Context step to ES. If not: label it
  "pre-market" and accept the gap.
- **Result 2026-12-15 (Pi 1): ES WORKS.** `/ES` price history (5-min,
  extended) covers every hour 18:00 → 09:30 ET; SPY covers only 16-19 and
  07-09. `/ES`, `/ESZ26`, `/ESH27` return the same history (the continuous,
  already-rolled March contract: basis +70.92 over SPX at the 12/14 close);
  `/ESZ2026` is empty; quote works for `/ESZ26` and `/ESH27`, not `/ES`.
  12/15 overnight in SPX points: ES high 7,055.08 / low 6,987.83 vs SPY
  7,054.08 / 6,974.12 (high agrees; the SPY low likely came 16:00-18:00 on
  12/14, before the ES window). **Next:** Context step reads `/ES`
  18:00 → 09:30, minus the 4 PM basis; SPY stays as fallback. Open
  question: Saty's "overnight" may be SPY ETH on TradingView (4 AM-8 PM),
  not ES — ask or check his chart.
- **Saty answered (Discord, 2026-12-15):** "SPY 24H or ES is fine. I use
  SPY." → ES is OK for the bot. Pivot / how to use the levels: "First
  lesson in #lessons on VIX pivot. Also in the SPY plan video." He points
  to #orientation's study plan for most questions. User is now going
  through the videos and lessons (notes → Drive LESSONS / VIDEOS); the
  pivot and VIX-key-level definitions should come from there.
- **2026-12-23 (Pi 1, `probe_overnight.py /ES` at 02:17 ET):** `/ES` 30-min
  history is LIVE overnight: tonight's bars Tue 20:00 → Wed 02:00 already
  there (Sun and Mon nights complete). Stocks are not: SPY/GOOGL/NVDA price
  history (1- and 30-min) has no bars for the night in progress, only after
  it ends; their live "extended" quote is current. So since 2026-12-23
  `night_sampler.py` records SPY, QQQ and the SATY-Trades tickers every
  5 min overnight (1-hour high/low/close). For the 0DTE pre-market read:
  SPY 24H from the samples (Saty: "I use SPY") or `/ES` bars (live, real).

### 💡 PLAN — shadow context at every trigger (raised 2026-12-15) — AFTER the ES check
Turn the log-only context into rules that are **written, not enforced**:
at each trigger the bot says "context would PASS / BLOCK" and why. After
1-2 weeks, compare with results and switch on only what earned it.
Candidate rules (our reading of Saty's notes, not his exact words):

| Rule | CALL | PUT |
|---|---|---|
| Room | skip if supply (overnight high, prior-day high) is less than halfway to 61.8% | mirror, with demand below |
| VWAP side | only above VWAP | only below VWAP |
| VIX | skip if VIX rising vs open (or above the key level) | skip if VIX falling vs open |
| Scale | sell half at the first supply level | sell half at the first demand level |
| H21 | above the hourly 21 EMA | below it |
| Hourly ribbon | stacked up / compression flagged | stacked down / compression flagged |
| Entry quality | no 3-min evening star; PO extreme → wait for the 13-21 zone | mirror (morning star) |

12/15 check: all three PUTs would have passed (below VWAP, VIX rising,
demand already broken) — today's losses were the stop, not the context.
Supersedes the 12/13 "higher-timeframe filter" idea below.

### ❓ ASK SATY — two definitions the bot needs (raised 2026-12-15)
His 12/14 entry (~9:35 ET, before the drive) leaned on things we have data
for but no exact definition of:
1. **"Overnight pivot"** — how does he pick it? (a swing in the overnight
   session? the overnight midpoint? a volume level?)
2. **"VIX key level"** (24 on 12/14) — how is it chosen each day?
Also not copyable as a rule: entering inside the trigger box in
anticipation — that's his experience; the bot waits for the trigger.

### 💡 IDEA — shadow strike near the next level (raised 2026-12-15) — user undecided
Saty picks out-of-the-money strikes near a level before the open (12/14:
7140c just under 61.8% 7,145.86; 7040p near the put trigger). The bot buys
the nearest $5 (at the money; 12/14: 7120c). OTM = cheaper, bigger %, but
needs the move to reach the level and decays fast in a stall. Schwab has
no option price history, so this can't be replayed — only recorded: at
each entry also quote the level strike and track its P&L in parallel
(no trade). No "game plan" email line (user: not needed).

### 🔁 ROUTINE — compare with Saty's posts daily (raised 2026-12-15)
User pastes his notes / entries; we line up bot vs Saty vs the shadow
context for the same minutes. Notes stay in ~/SATY-NOTES + Drive; only
distilled lessons come to this repo.

### ✅ FIXED 2026-12-16 — email rule text on the new steps (seen 2026-12-15)
The "Context" row (step 3) shows the News rule text and "Context at entry"
(step 15) shows the Paper-buy rule text. Numbers are right; labels only.

### ✅ FIXED 2026-12-15 — SPX bot's DAY ATR was ~5% low vs TradingView (found 2026-12-14)

**Cause (saty_atr_check.py on Pi 1):** Schwab's $SPX daily history held a fake bar for **Sunday 2026-12-06** (high = low = close = Friday's close, true range 0). Inside the 14-bar ATR it pulled 128.95 down to 122.51 — reproduced exactly. Yahoo, TradingView and thinkorswim have no such bar; every real bar matched Yahoo to the cent. **Affected:** every session from 12/7 until the fix reached Pi 1 (12/16 open) — the bot's levels were too tight (12/15: bot 123.97 vs TradingView 129.95). Keep that in mind when reviewing those trades. **Fix:** `saty_levels.drop_phantom_bars` (weekend-dated or high == low bars) runs in `atr_levels` and on every daily fetch in `Market.candles`, so the prior-day high/low and VIX daily are clean too. Test: `test_schwab_fake_sunday_bar_is_dropped_from_the_atr`. Saty's Discord mentioned a "Sunday issue" around then — likely the same thing on the data side.

Original notes:
On 2026-12-14 the bot's levels used ATR **122.51** (trigger 7,095.08, 61.8%
7,141.88, +1 ATR 7,188.68). TradingView showed **128.95** (trigger 7,096.60,
61.8% 7,145.86, +1 ATR 7,195.12), and Yahoo daily bars give exactly 128.95 with
the bot's own formula. Prev close matches (7,066.17), so only the ATR differs.
- Ruled out on Pi 2: a missing day, short history, formula (H-L only = 111.95).
  Most likely one or more Schwab `$SPX` daily bars differ.
- **Next step (Pi 1):**
  `cd ~/github/myTrading && git pull && .venv/bin/python saty_atr_check.py 2026-12-14`
  and paste the output; it lines up Schwab vs Yahoo bar by bar.
- **Also check thinkorswim desktop:** Saty_ATR_Levels on SPX, Day mode —
  ~128.95 means Schwab's API bars differ from its own charts; ~122.5 means
  Schwab's data differs from TradingView's.
- Then decide which source the bot should match.

### 🐞 OPEN — POSITION-mode ATR is ~5% off (found 2026-12-13) — DON'T BUILD YET
The sheet loads 5 years of daily bars. The quarterly ATR (14 quarters, Wilder
average) needs decades of history to settle. SPX, Dec 11 2026, our own code:

| History loaded | Quarterly ATR | −1 ATR level |
|---|---|---|
| 5 years (what the sheet uses) | 624.30 | ~7,027 |
| 10 years | 597.23 | |
| 20+ years | **596.07** | **7,055.47** — exactly Saty's number |

SWING (monthly) and MULTI-DAY (weekly) are fine at 5 years; POSITION is
~5% off on every ticker. **Fix when he says go:** ~20 years for Position,
cheaply via monthly bars from Schwab.

### ❓ OPEN — can we reach Saty's SPX read ourselves? (raised 2026-12-13) — DON'T BUILD YET
Chakravarti: *"are you able to come to that conclusion yourself? Do we have
the logic to do that, or without him telling us?"* — answer: we can compute
his **map of levels**; we can't (and shouldn't automate) his **judgment** of
which levels matter and what happens there. His 12/13/26 SPX weekly note,
piece by piece (SATY-KNOWLEDGE.md §6):

| What he said | Where it comes from | Can our code get it? |
|---|---|---|
| 7055 = −1 quarterly ATR, key pivot | Position-mode ATR levels | ✅ Yes (exactly, once the bug above is fixed) |
| Below 6825 a "momentum GG" opens down | ATR **extensions** (−138.2% → −161.8%) | ✅ Easy math, **not built** (we stop at ±1 ATR) |
| Yearly pivot 6845.50 | Last year's close | ✅ Trivial, **not built** |
| Gap 6618–6740 | An unfilled gap in daily bars | ✅ Easy to detect, **not built** |
| Daily PO bearish, heading to bottom of range | Phase Oscillator | ✅ Ported 2026-12-13, not wired in |
| "Monitor for divergence" | Price lower low vs. PO higher low | ⚠️ Buildable as a simple detector |
| 6970 structural low / 7420-30 structural high | Swing highs/lows | ⚠️ Pivots are easy; **which ones matter** is judgment |
| 7200: lost it, must reclaim | A breakdown level (price structure) | ⚠️ Same — findable, ranking it "key" is judgment |
| Demand zone from the prior mean reversion | Where buyers stepped in before | ⚠️ Roughly definable, partly judgment |
| "Held, but not with much confidence" | How price behaves at the level | ❌ Experience |
| "Massive rally at the gap, everyone wants to buy there" | Crowd psychology / where shorts cover | ❌ Experience |

**Possible build, in order (only when he says):**
1. Fix the Position ATR (item above).
2. Add map lines to the levels: extensions ±123.6 / ±138.2 / ±161.8%, the
   yearly pivot, the nearest unfilled gaps above and below, the last swing
   high / swing low.
3. Phase Oscillator + a divergence flag on daily and 1-hour — once he knows
   how Saty uses it.
4. A weekly "SPX map" block in Saty's format, to compare with his weekly
   note: what the math caught vs. what only his experience added.

**Why parked:** he is going through all of Saty's videos oldest → newest
(Saty's advice) and can ask Saty directly; older videos may define these
pieces. Tackle one at a time.

### 💡 IDEA — MULTI-DAY read over the weekend uses last week's levels (raised 2026-12-13)
After Friday's close the 1-hour READYs on SATY-Trades are measured against
the week that just ended. On Monday the anchor becomes Friday's close, so
they start the week inside the trigger box (WAIT). Seen with CRWV / NBIS /
SNDK and TSLA. Option: roll MULTI-DAY to next week's levels once Friday's
close is in (same for SWING at month-end, POSITION at quarter-end).

### 💡 IDEA — confirm the pullback before entering (raised 2026-12-13)
Today the bot buys the moment SPX touches the 8 EMA (his 2026-12-10 rule:
*"pullback is just to 8 EMA & not close"*), so it can't know if the dip keeps
going — the stops handle that. Alternative: wait for the touch bar to CLOSE
still past the trigger and back on the right side of the 8 EMA. Better fills
vs. fewer bad entries. Test both on replays (Dec 10, Dec 11 …) before
changing anything.

### ❓ CHECK IN SATY'S LESSONS — 10-min / hourly confirmation for the 3-min bot (raised 2026-12-16)
User: *"maybe we should add 10 min higher timeframe filter too?"* — parked
("for now"): not seen in Saty's material yet (his 12/14 notes check the
HOURLY: H21, "hourly compression"). Look for: does he confirm a 3-min entry
with the 10-min or 1-hour ribbon? Meanwhile the 10-min bot is a free
comparison (3-min traded, 10-min didn't = the 10-min chart said no).
If wanted later: log-only line at each 3-min trigger ("10-min ribbon:
stacked up / down / chop", H21 above / below), judge after 1-2 weeks.
**Evidence 2026-12-16 (his #notes):** he used **10-min compression /
expansion** as the go / no-go ("choppy in 10m compression", "test overnight
lows if you get 10m expansion below [PDC]") and the 3-min for scalps. So
the 10-min check looks like his method — still confirm how exactly
(compression = PO "Compression"? ribbon fan?) in the lessons before building.

### 💡 IDEA — higher-timeframe filter for the SPX bots (raised 2026-12-13)
Saty: intraday charts go up to 1 hour. Some traders take a 3-min CALL only
if the 1-hour ribbon is also stacked up. Ask if Saty does this; test on
replays first. **2026-12-15:** he does (H21, "hourly compression" in his
12/14 notes) — folded into "shadow context at every trigger" above.

### 💡 IDEA — SPX / SPY as market context for every stock read (raised 2026-12-13)
Chakravarti: *"maybe we should use the SPX as a guidance too ... if SPX is
too extended ... these other AI ones might rally along with it."* Measured
2026-12-13 (6 months of daily returns vs SPY):

| Ticker | Beta | Correlation |
|---|---|---|
| LRCX | 3.29 | 0.69 |
| ONTO | 3.48 | 0.63 |
| ALAB | 4.66 | 0.71 |
| SIMO | 3.26 | 0.55 |
| MSTR | 2.75 | 0.52 |
| CRWV | 3.86 | 0.59 |
| NBIS | 4.48 | 0.58 |
| SNDK | 4.09 | 0.57 |

A 2% SPY bounce has meant ~6–9% moves in these, on average. That day SPY was
PUT EXTENDED on all three timeframes (ATR used 108% / 99% / 148%) and sitting
on Saty's key pivot — so every stock PUT READY was a put into a stretched
market at support.
**Idea:** a market line on SATY-Trades / the Dashboard (SPY's state in each
mode), and a flag on a stock READY when SPY is EXTENDED or LATE the same way
("market stretched the same direction — bounce risk; smaller size or wait").
Possibly the reverse too: a CALL READY while SPY is extended down = relative
strength. Not built — ask Saty how he weighs SPX against a single stock.

### ❓ ASK SATY — option expiry for Multi-day / Swing / Position (raised 2026-12-20)
His written rules cover only 0DTE. Our placeholder (rule of thumb, ~2–3× the
expected hold): Multi-day 1–2 weeks out, Swing 30–45 days, Position 60–120+
days; strike near the next level. **Ask:** which expiry and strike does he
use for each Trading Type, and does he stop on the stock's close or the
option's price? Working notes: SATY-OPTIONS-EXPIRY-AND-STOPS.md.

### ⏸ WAIT FOR SATY — Phase Oscillator divergence / exhaustion in the bots (raised 2026-12-20)
Our study notes are in SATY-KNOWLEDGE.md (Phase Oscillator video section):
divergence, exhaustion push by push, "don't chase" beyond ±61.8, and
tightening the stop from the 48 to the 21 EMA when divergence shows.
**User: "later we will codify based on Saty what verdict he gives".** Once
his video breakdown and lessons say how HE uses it, decide:
(a) no new entry when the PO is beyond ±61.8 (chasing),
(b) divergence → trim or raise the stop to the 21 EMA (ties to "short
leash"; the lower-high exit is OFF since 12/16),
(c) a divergence line in the emails / Dashboard as information first.
Nothing built until then.

### ⏸ WAIT FOR SATY — 0DTE options leaderboard in the bot (raised 2026-12-19)
His video "Build an Options Leaderboard in thinkorswim": Option Hacker scan
"SPX Leaderboard" (filters Days to exp + Volume) → today's SPXW contracts
ranked by volume, with open interest, mark, bid, ask. He hasn't yet said how
he USES it; the user expects: volume building at support / resistance, and
how sensitive the premium is.
**All available from Schwab's chain** (totalVolume, openInterest, bid/ask/mark,
delta, gamma — option_chain.parse_chain already reads them), so the bot
needs no thinkorswim tool. Catch: volume is a day running total, so "volume
rising at a level" needs our own per-bar snapshots. Open interest = last
night's. Build only after his lesson; first as a logged line, not a rule.
Overlaps the EOD logger below.

### 💡 IDEA — EOD paper logger (raised 2026-12-13)
Saty's EOD notes (SATY-KNOWLEDGE.md §9): during power hour, log the top 10
SPXW 0DTE contracts by volume each minute, an approximate contract VWAP, a
rough GEX by strike, and where SPX closed — to study against his videos.
Learning only; he says EOD comes after daytime trading is profitable.

**Sequencing:** keep the trading rules unchanged until 30 logged trades
(Playbook: review after 30), so there is a baseline to measure changes against.

### ⚠️ PUT BACK BEFORE LIVE — 2 trades / 2 losses daily stop (turned OFF 2026-12-14)
The Playbook rule (p. 42, p. 47) ends the day after 2 trades or 2 losses.
The user asked to remove it for paper trading so the bots log every setup
(2 losses always means 2 trades, so both caps are off).
- Where: `saty_engine.py` — `MAX_TRADES = None`, `MAX_LOSSES = None`.
- **Before any live trading:** set both back to `2`. The test
  `test_two_losses_end_the_day_when_the_live_limit_is_on` proves the rule
  still works when the values are set.
- Still in force: no entries before 9:45 or after 3:00 PM ET, flat at 3:55,
  70%-of-ATR skip, technical stop (48 EMA close; replaced −50% on 2026-12-15).
- Paper stats after 2026-12-14 include trades 3, 4, ... that the live rule
  would have skipped — keep that in mind when reviewing the first 30 trades
  (could split stats into "first 2 of the day" vs "later").

### ✔ FROM THE PLAYBOOK (for reference, no action)
- 2 trades or 2 losses ends the day (p. 42, p. 47) — OFF in the paper bots since 2026-12-14, see the ⚠️ item above
- −50% hard stop on the option; ½ size at VIX ≥ 28 (p. 42) — the −50% part replaced in the bots by a 48 EMA close stop on 2026-12-15 (user; Discord says Saty uses technical stops; confirm with him)
- Skip entries once 70%+ of the ATR is used (p. 16; Notes)
- No entries in the first 15 minutes or near news (p. 41)
- A manual paper trade (`saty_paper`) counts toward the 2-trade limit. That's
  the bot's choice; the Playbook has no manual-trade concept.
