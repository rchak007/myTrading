# myTrading — Project Plan & Open Items

**Living document.** Unlike the dated guides in this folder, this one is edited
in place. Ask Claude Code "what's still open?" and it works from this file.

Three kinds of entry, kept deliberately separate because they need different
responses:

| | |
|---|---|
| 💡 **IDEA / PLAN** | Something to build. Needs design before code. |
| 🐞 **DEFECT** | Something built that is wrong. Blocks trusting output. |
| ❓ **OPEN QUESTION** | A decision only Chakravarti can make. Blocks work downstream. |

Finished items move to [§8 Done](#8-done) rather than being deleted — the
history of what was fixed is worth as much as the list of what is left.

Last updated: 2026-09-24

---

## 1. Historical P&L per equity

**Goal:** Know the real profit and loss on every stock ever traded, across all
six Schwab accounts, with incremental updates so it stays current.

**Status:** Pipeline works end to end. First full pull completed 2026-09-08 —
**5,816 transactions, 2020-03 → 2026-09, six accounts.** Numbers are NOT yet
trustworthy; see the defects.

### 🟡 IN PROGRESS — 21 tickers where our share count exceeds Schwab's
**Root cause found 2026-09-24, and it is Schwab's, not ours.** The transactions
API returns NOTHING for account `...171` between 2023-10 and 2024-08 while the
web UI shows trades throughout. A full refetch from 2019 returned byte-identical
data.

Four causes were tested and excluded, in order:
1. **Journals dropped by the engine** — disproved. `JOURNAL_IN`/`JOURNAL_OUT`
   are 8 rows each and net to exactly zero (+4415/−4415). Discarding them is safe.
2. **Corporate actions mishandled** — real, and fixed (`feb58f8`), but only
   explained 2 of 23. See below.
3. **A failed chunk leaving a permanent hole** — a genuine latent bug, fixed
   (`6e9db19`), but not this cause: the refetch returned identical data.
4. **The `types` filter hiding `SECURITY_TRANSFER`** — disproved by
   `probe_types_param.py`. Fetching with and without `types` returns identical
   results, so the rows are not being filtered out; they are not there.

**Remedy: reconcile rather than recover** (`88e085a`).
`schwabAPI/manual_adjustments.csv` lists shares known to have left; they become
synthetic `MANUAL_EXIT` rows through the normal FIFO path. Without a proceeds
figure they exit **at cost**, so share counts and unrealized P&L become correct
while realized P&L gains nothing invented. Every applied row appears in
`anomalies.csv`. Seeded with all 21, proceeds blank.

*Still to do:* fill in `proceeds` from statements, ticker by ticker, biggest
first — SOFI 315, BITO 294, METV 175, AEHR 109. Each one filled makes that
ticker exact.

### ✅ RESOLVED 2026-09-24 — corporate actions booked as splits (`feb58f8`)
Schwab books a merger by REMOVING the position under its ticker and RE-ADDING
it under a CUSIP, with the later sale recorded against the CUSIP. Without a
mapping the old ticker kept a phantom position holding the real cost while the
CUSIP realized the whole proceeds against zero basis — wrong in both directions.
`862945102 -> ASST` added to `symbol_map`; ASST now books its real ≈$31 gain
instead of a fabricated $2,136. Confirmed against Chakravarti's account history.

Also: "Removed due to Assignment" matched no regex and fell through to
`SPLIT_ADD`, so `_rescale()` was asked to take a −1 short call to zero and
refused. Assignment and exercise now classify as `OPT_EXPIRE`.

### ✅ RESOLVED 2026-09-24 — a failed chunk could erase a year (`6e9db19`)
`_fetch_chunk` returned `[]` on any non-200, indistinguishable from "no
transactions in this window". `fetch_range` walked on, `_save_state` wrote a
watermark past data never fetched, and since the watermark only moves forward
the hole was permanent and invisible. There was also no retry on a non-200, so
one 429 during a cold start erased a year. Now 429/5xx retry with backoff and a
persistent failure raises. `--full-refetch` added to recover a gap — there had
been no mechanism at all.

<details><summary>Original report</summary>

### 🐞 DEFECT — 23 tickers where our share count exceeds Schwab's
The error is always in one direction: we hold *more* than reality, never less.
Thirteen tickers show Schwab at zero while the engine still has open lots
(SOFI 315, BITO 294, ASST 420, METV 175, TDOC 100, AI 100, SNOW 65, ROKU 50,
BYND 22, XYZ 14, `86800U104` 12, NFLX 8, `25058X105` 145). TSLA is off by
exactly 36.00, AMD by 90, NVDA by 33, AEHR by 109.

We are systematically missing **exits**. Prime suspect: the `SECURITY_TRANSFER`
type filter, dropped because the current API rejects the name — if ACATS
transfers-out are filed under it, every one was lost. Until this is closed the
cost basis of those positions is sitting in `open_cost_basis` instead of being
realized, so **realized P&L is understated**.

*Next step:* the action histogram from `ticker_txns.csv` — if `TRANSFER_OUT` is
absent while thirteen tickers went to zero, confirmed. Then find the new type
name.
</details>

### 🐞 DEFECT — 26 tickers with no cost basis (`UNKNOWN_BASIS`)
Transferred in from another broker, so Schwab reports cost 0 and their P&L is
overstated. Includes four raw CUSIPs: `512807108`, `862945102`, `25058X105`,
`86800U104`. Fix by filling `schwabAPI/manual_basis.csv` from old broker
statements. Affects TSLA, MRVL, MU, COIN, GOOGL, META, TTD, ASML and others.

### 🐞 DEFECT — 7 unconfirmed CUSIPs in `corporate_actions.json`
`unmapped_cusips_to_confirm`, one flagged as *likely* LRCX. A wrong mapping
silently merges two tickers' P&L, so confirm before adding.

### 💡 IDEA — Validate against statements
Pre-2022 was **TD Ameritrade**; those statements exist and a first check
"looked not bad." Needs far more testing before the numbers are believed.
Post-2022 Schwab history should be checked with `ticker_report.py <TICKER>`,
which lists every transaction with running position — the first date that
disagrees with Schwab's UI is the defect.

### 💡 IDEA — P&L dashboard
Views and analysis over the results: per-ticker, per-account, household.
**Time slices** are an explicit requirement — "what about the last 6 months?" —
so the engine needs to answer P&L over an arbitrary window, not just
all-time. Current output is all-time only; windowed realized P&L means
replaying FIFO between two dates.

### 💡 IDEA — schedule the incremental pull, and watch its health
Today `build_pl_report.py` is run by hand. It needs a cron on Pi 1 doing the
incremental fetch (`last_date − 10 days` → today per account), plus a health
check so a *silent* failure is noticed. Silence is the risk: a failed run
leaves the last good CSVs in place, so the report looks fine while going stale.
Health signals worth asserting: every account's `last_date` is recent, row
counts only grow, and `anomalies.csv` has not suddenly jumped.

Note the auth constraint — the Schwab **refresh token expires in ~7 days**, so
any schedule longer than that guarantees a dead run. Either the cron cadence
stays well inside the window, or re-auth is handled first (see §6).

### ❓ OPEN QUESTION — what cadence?
Daily after the close? Weekly? The trade-off is API load versus staleness.
Transactions settle and get back-dated by Schwab, which the 10-day overlap
already absorbs, so daily is not required for correctness — it is a question of
how fresh the dashboard should be.

### 💡 IDEA — publish P&L output so Pi 2 can analyse it
Pi 1 holds the credentials and does the fetching; Pi 2 has no Schwab access and
is the analysis box. The plumbing for this **already exists in the design**:
`schwab_client.REPORT_DIR` defaults to
`~/github/jobMyTrading/outputs/portfolio`, and `build_pl_report.py` deliberately
does not git push — `gitpush.py` remains the sole git writer. So dropping the
`--out` override makes the CSVs land where `gitpush.py` will carry them, and Pi
2 pulls read-only.

**Verified 2026-09-22:** `jobMyTrading` *is* cloned on Pi 1, and `gitpush.py`
runs `git add -A` at the repo root every 5 minutes (`*/5` in cron), so
`outputs/portfolio` is covered automatically. Dropping the `--out` override is
all that is needed — nothing else to wire.

Note the division of labour this confirms: the signal jobs all run `--no-push`
and only write files; `gitpush.py` is the sole git writer, on its own schedule.
So "did it reach GitHub?" is never a question about the job that produced the
file.

---

## 2. Seed money / capital reserves

**Goal:** Reserve a fixed dollar allocation per ticker. If MU is sold, the
remaining reserved dollars stay earmarked for buying MU back, rather than
being treated as free cash.

**Status:** Module added 2026-09-14 (`cash_reserve.py`, spec in
`Documentation/system/CASH_RESERVE_HANDOFF.md`). **First run 2026-09-19** — `171/MU`
seeded $7,606.68 under `TOTAL_CAPITAL`, target $7,968.10. Follows the house
injection contract: no paths, no logger, no HTML renderer, no Schwab client of
its own.

**Seedable from the ops sheet since 2026-09-19** — `seed` and `reserves` verbs,
so fencing cash needs no SSH. Usage in `remoteOpsGuide` §4. The ledger remains
authoritative; the sheet only ever carries intent.

**Wired into the orders sheet 2026-09-22** (`72b5623`). `orders_sheet.
load_reserves()` folds the ledger into the `{(acct, ticker): amount}` dict the
builders always expected, so `Seed_Reserved` is real on `Positions` and the
`Dashboard`, and `Free_To_Deploy = Cash_After_Open_Orders − Seed_Reserved`
finally subtracts something. Fail-soft: a missing ledger costs that one column,
never the sheet write. Zero-balance pairs are dropped so a closed reserve reads
blank rather than `$0.00`.

**Published to `jobMyTrading` since 2026-09-22** (`91b35c9`). Step 4d-2 writes
`reserves.csv` / `reserves.html` into `JOB_DIR`, picked up by the existing
`git add -A`, so the Streamlit app can show reserves alongside cash.

**Still outstanding:** nothing consumes fills, so `Deployed` stays 0 — a buy
that spends reserved money does not debit the reserve until `apply_fills()` is
run on a schedule. Until then the ledger records intent and the sheet reports
it, but the balance does not follow real trading. **This is the remaining
blocker on §4 phases 2 and 3.**

State lives outside the repo at `~/.local/state/myTrading/`
(`reserve_ledger.csv`, `reserves_config.csv`), override with
`MYTRADING_STATE_DIR`. The ledger is append-only money history and must never
be committed, sorted, or de-duplicated in place — corrections are new `ADJUST`
rows, and `fold_balances()` is the only authority on a balance.

### ✅ RESOLVED 2026-09-22 — `TOTAL_CAPITAL` now binds (`91b35c9`)
Two faults, not one. `position_value()` returned `0.0` because no caller ever
passed a positions frame — **and** it accepted only an `Account` column while
`orders_sheet.fetch_positions_detailed()` returns `Acct`, so even when a frame
was supplied the account filter was silently skipped and the value summed across
every account holding the ticker. A per-account reserve compared against a
whole-portfolio position.

`jobStocksSignals` step 4d-2 now fetches positions once, shares them with
`write_orders_sheet`, and passes them to `build_reserves_table`. Verified:
`target $7,968.10 - position $361.42 = $7,606.68, capped by reserve $7,606.68`.

The CLI (`--list`, `--check`) still injects nothing, so those two still report
`Position_Value 0.0`. Use the sheet or `reserves.csv` for the real number.

<details><summary>Original report</summary>

### 🐞 DEFECT — `TOTAL_CAPITAL` silently degrades to `CASH_ONLY` from the CLI
`position_value()` returns `0.0` when `positions_df is None` (line 529), and
neither the `--list` nor the `--check` CLI branch injects one. So headroom
computes as `Target_Capital - 0` and the reserve balance becomes the only real
cap — the target does no work at all.

Observed 2026-09-19: `171/MU` seeded $7,606.68 with `Target_Capital 7968.10`
reported `Position_Value 0.0` while the account actually held $361.42 of MU.
`Available_To_Buy` was right *by coincidence*, because the balance was the
tighter bound.

This over-permits precisely when the target should start binding — i.e. as a
position approaches its goal. **Must be fixed before the gate is wired to
anything that can submit an order.** Fix: have the CLI load positions (the same
frame `orders_sheet.fetch_positions_detailed()` builds, whose `Market_Value`
column `position_value()` already recognises) and pass it through.
</details>

### 🐞 DEFECT — a seed is never checked against the account's actual cash
`seed()` and `topup()` validate that the amount is positive and the policy is
known, but never compare it to what the account really holds. Fencing more than
exists is accepted silently; the only symptom is a negative `Free_To_Deploy`
noticed later, and only once §2 is wired into the sheet at all.

Concrete risk as of 2026-09-19: account `171` now carries **$15,106.52** of
reserves — `MU` $7,606.68 plus `MSTR` $7,499.84 — against a cash balance nobody
has checked. The ops-sheet `seed` verb makes this easier to hit, since it is
now a one-line entry from a phone.

*Fix:* have `seed`/`topup` read `cash.csv` (already written every cycle) and
**warn** when the account's total reserved would exceed its cash. A warning, not
a hard block — the cash figure can legitimately lag a same-day settlement, and
refusing a correct seed because of a stale CSV would be worse than flagging it.

**Partly addressed 2026-09-22** (`72b5623`) — over-fencing is now *visible* at
the point the sheet is written: `Free_To_Deploy` goes negative, the log warns
with the account and shortfall, and the header `ALERTS` row reads `OVER-FENCED:
171`. Still not caught at **seed time**, which is where it belongs — you learn
about it on the next cycle rather than when you type the row.

### ✅ RESOLVED 2026-09-22 — TOTAL row summed inactive reserves (`91b35c9`)
It added `Seed_Cash` and `Target_Capital` across **all** rows including
`Status = INACTIVE`, double-counting money that had been released — after
closing `885/MU` and re-seeding `171/MU` the total read `Seed_Cash $24,914.01`
against $17,307.33 of actual reserve. `Reserved_Cash` was always right because
it folds the ledger; the intent columns were not. Now sums live rows only.

### ❓ OPEN QUESTION — aggregate a ticker's target across accounts?
Reserves are keyed per `(Account, Ticker)`, but a capital goal is usually per
**ticker**. MU is held in both `885` ($2,031.90) and `171` ($361.42); a "$10k of
MU" goal has no single row to live on. Worked around 2026-09-19 by carving the
other account's value out of the target by hand (`10,000 - 2,031.90 = 7,968.10`),
which is a snapshot — it goes stale as the unfenced position moves. Real fix is
a ticker-level target with per-account reserves drawn against it.

### ❓ OPEN QUESTION — `CASH_ONLY` or `TOTAL_CAPITAL` as the default?
Both policies are implemented; the handoff deliberately declines to pick.
- **`CASH_ONLY`** (current default) — the reserve is dry powder. Buys debit,
  sells credit. `Available_To_Buy = balance`. Deterministic, needs no price data.
- **`TOTAL_CAPITAL`** — `Available_To_Buy = Target_Capital − Position_Value`,
  capped by the reserve. Self-limiting as a position runs up, **but a sharp
  drawdown automatically re-opens buying capacity.** That may be exactly what
  is wanted, or exactly what is not.

Must be confirmed before the gate is wired to anything that can submit an order.

### 🐞 DEFECT — `close()` raises on a breached reserve
`close()` appends a `CLOSE` event of `-cur`. When the balance is already
negative (a BREACH), `-cur` is **positive**, and `append_events()` enforces
`CLOSE` ∈ `DEBIT_EVENTS` must be `<= 0` — so it raises `ValueError` and the
reserve cannot be closed. A breached reserve is exactly the one you most want
to close.

### 🐞 DEFECT — the order-exec design calls an API that does not exist
`orderExecutionDesign-9-7-26.md` §7 uses
`cash_reserve.committed_for_other_tickers(account)`. The module has no such
function. Its gate is `available_to_buy(account, ticker) -> {"allowed",
"available", "policy", "reason"}` — per-pair and fail-closed, rather than a
per-account subtraction. The module's shape is the better one; the design doc's
§7 formula needs rewriting to match, not the reverse.

### 🐞 DEFECT — `fetch_fills()` still probes the pre-upgrade schwabdev
It tries `transactions` / `account_transactions` / `transactions_all` across
several kwarg shapes because the signature "varies by version". **We now know
the signature exactly** (measured 2026-09-08, see `probe_schwab_api.py`):
`transactions(accountHash, startDate, endDate, types: str, symbol=None)`, and
accounts come from `linked_accounts()`, not `account_linked()`. Replace the
probing with the confirmed call. Note `types` must be a comma-joined **string**;
`"TRADE"` alone is valid.

Handoff §8 step 4 also asks to confirm `activityId` not `transactionId`, and
`netAmount` not `amount` — both **already confirmed** on 2026-09-08 while
fixing `txn_cache.py`. The module already reads them correctly.

### 💡 IDEA — wire it in (handoff §8 build order)
Unrun and unwired. In order: smoke-test offline with
`MYTRADING_STATE_DIR=/tmp/rtest` (needs no Schwab), add `OUT_RESERVES_CSV` /
`OUT_RESERVES_HTML` to `jobStocksSignals.py`, add the reporting step in its own
`try/except` so a reserve failure stays non-fatal, then fix `fetch_fills()`.
**Do not** gate live orders on it until §4's security model exists.

### 💡 IDEA — decide where sell proceeds go
A SELL currently credits back to the ticker's fence, keeping the sleeve intact.
The alternative is releasing to free account cash. Affects `sell_guard.py`
integration.

### 🐞 DEFECT — the ledger has no backup
`reserve_ledger.csv` is money history, lives outside the repo, and is therefore
backed up by nothing. Needs a real backup path before it matters.

---

## 3. Order-coverage check ("is every position protected?")

**Goal:** For every ticker held, confirm the right resting orders exist:
- a **SELL** below, if it moves against you (downside protection)
- a **TRIM** above, to take profits
- a **BUY**, where seed money is allocated for that ticker

**Status:** 💡 Idea, partially prototyped. `sell_guard.py` already implements
the downside half — it flags 🔴 `NO_SELL` for any held position with no
protective SELL leg priced below the current price, and correctly refuses to
count a sell LIMIT *above* the price (that's a profit target, not protection).

### 💡 IDEA — extend to trims and seed-money buys
Needs design. The trim side is the mirror of `sell_guard`; the buy side depends
on §2 being settled first, since "where I want to buy" is a reserve question.

### 💡 IDEA — Claude reviews the Dashboard on request (asked 2026-09-19)
Chakravarti wants to be able to ask, on demand rather than on a schedule:
1. **Of what I hold, which is missing a TRIM level** (take profit above), and
   which is missing a SELL/stop (protection below)?
2. **Where I have seed money left, is a BUY actually resting** for that ticker,
   or is the reserve idle?

### ⏳ BLOCKED ON ONE CLICK — share both sheets with Pi 2's reader identity
**Everything on the Pi 2 side is ready and has been since 2026-09-19**;
the Drive share was never completed. Verified 2026-09-27: `PermissionError` on
both sheets, for read as well as write.

    Share myTrading-ORDERS-pi1 AND myTrading-ops-pi1 with
        mytrading-reader@mytrading-sheets.iam.gserviceaccount.com
    as VIEWER. Uncheck "Notify people" — a service account has no inbox.

Note the exact address: `mytrading-reader@`, **not** `reader@`. Google's share
dialog accepts a nonexistent principal without complaint, so a wrong address
fails later as an opaque `PermissionError` rather than at the point of the
mistake.

Already in place on Pi 2: the key at `~/.config/myTrading/gsheets-reader.json`
(mode 600), `gspread` + `google-auth` + `pandas` in `.venv`, and both sheet IDs
in the gitignored `.env`.

**Until this is done**, every question about live sheet state needs a
screenshot pasted into the conversation — which is how the whole of 2026-09-19
to 09-27 was worked. The identity is Viewer, so it can never write; the Drive
share is the real boundary, not the OAuth scope the code requests.

Question 1 is answerable **today** — `Has_Stop` / `Has_Trim` are already per
(ticker, account) on the Dashboard, and the per-account grain is what catches a
holding protected in one account and naked in another (AVGO on 2026-09-19: a
stop on all 10 shares in `431`, nothing on the 7.67 in `171`).

Question 2 is **blocked on §2** — `Seed_Reserved` is still blank in the sheet
because step 4d is not wired to `cash_reserve`, so there is no way to see idle
reserve money from the sheet alone. Fixing that wiring is the prerequisite.

This is a read-and-report job, not an automation — no orders are placed.

---

## 4. Sheet-driven trade execution

**Goal:** Specify an intent in a sheet — "buy MU if it closes above X" — and
have the program place the order when the condition is met. Conditions Schwab
itself cannot express as a resting order.

**Status: LIVE since 2026-09-28.** The engine has placed real orders. It runs
on cron at `5,30,45` past the hour, 06-14 weekdays, validating rows all day and
evaluating triggers after 13:15 PT.

    order_intent.py       validates and normalises one sheet row
    order_exec_config.py  every limit, in code the sheet cannot reach
    order_engine.py       evaluates, guards, and places
    smoke_test.py         asserts every cross-module function still exists

First live order: `BUY 1 TSLA GTC LIMIT $357.48`, 2026-09-28. Filled the next
morning at 357.48, and the fill correctly debited the TSLA reserve.

**Where the design docs stand:**
- `ordersSheetDesign-9-18-26.md` — **current and authoritative.** Sheet layout,
  coverage rules, and every engine decision made since.
- `orderExecutionDesign-9-7-26.md` — **partly superseded.** Its §6.2 HMAC
  scheme was dropped (see below); its ledger, state machine, kill switch and
  write-ahead reasoning were all built as written.

### What was built differently from orderExecutionDesign
Chakravarti's calls, each recorded in `ordersSheetDesign`:
- **No HMAC signing.** Requiring a laptop to sign each intent defeats a
  phone-edited sheet. Sheet access implies causing TRADES, not moving money
  out. Replaced by guards reading the real account — oversell, insufficient
  cash, unknown ticker — which catch the likelier failure anyway: a typo.
- **No dollar caps.** The account's own limits scale with the portfolio; a
  fixed ceiling blocks legitimate trades. Only a submissions-per-day cap
  remains, for runaway loops.
- **GTC LIMIT only**, never DAY or MARKET.
- **Limit prices are derived** from the live book at submit time, not typed.
- **Only close-triggered orders** belong in the sheet.

### 🐞 DEFECT — a placed order is never reconciled back
Once the engine submits, it stops looking. The row stays `SUBMITTED` for ever,
whatever the order actually does at Schwab:

| what happened | what the sheet says |
|---|---|
| filled | `SUBMITTED`, `Filled_Qty` and `Fill_Price` blank |
| cancelled by hand | `SUBMITTED`, pointing at an order that no longer exists |
| rejected later | `SUBMITTED` |
| still resting | `SUBMITTED` — the only case it is right |

Demonstrated 2026-09-29: three test TSLA orders were cancelled in Schwab and
the sheet went on reporting them as submitted.

Harmless today because `SUBMITTED` also blocks resubmission, so a stale row is
inert rather than dangerous. It makes the sheet dishonest though, and that is
the property everything else here depends on.

*Fix:* each cycle, look up every live `Schwab_Order_ID` via
`order_details(accountHash, orderId)` — measured present on the client — and
move the row to `FILLED`, `CANCELLED` or `REJECTED`, writing `Filled_Qty` and
`Fill_Price` back. `stocks_orders.build_orders_table(open_only=False,
days_back=N)` already fetches recent orders, so the data is to hand.

### ✅ SUPERSEDED — the phase 2/3 hold (was: decided 2026-09-22)
Phase 3 shipped 2026-09-28 without waiting on §2. The reserve gate is still not
wired into the order path, so a buy is bounded by the account's free cash
rather than by its ticker reserve — a real gap, recorded below, but not one
that justified holding the whole engine.

<details><summary>Original reasoning</summary>

Phases 2 and 3 are on hold until §2 (cash reserves) is resolved. Chakravarti's
call. The reserve gate decides how much may be spent on a ticker, so building
order placement on top of a reserve system whose `TOTAL_CAPITAL` policy does not
yet bind (see §2) would put money behind a number that is known to be wrong.

**Neither phase needs a 24/7 process** — confirmed 2026-09-22:
- **Phase 2** (`After_Close = N`): Pi 1 reads the row, places a resting order at
  Schwab, writes back `Schwab_Order_ID`, done. Schwab holds it from then on, so
  it survives Pi 1 dying. Code is required; *watching* is not.
- **Phase 3** (`After_Close = Y`): one evaluation per day shortly after the
  close. A daily close is a daily event.

A daemon that must stay alive to protect a position is a liability, which is
why §7 of the sheet design requires `SELL-STOPLOSS` to always rest at Schwab.

### ✅ RESOLVED 2026-10-09 — every order slept until the next morning
Chakravarti, from the Schwab order ticket: *"When you submit this order you
are doing GTC but i need you to do GTC + Extended hrs. this is why order stays
unexecuted till next day in that case."* Correct, and it had been wrong since
the engine went live.

`build_order_json` sent `session: "NORMAL"` — regular hours only. But the
engine triggers on a **completed daily close**, so submission always lands
after 16:00 ET. Every close-triggered order therefore sat inert until the next
open. The EOSE sell (`2026-10-09-EOSE-01`, 700 @ 2.65) submitted at 13:3x PDT
and did nothing overnight.

**The damage is the specific thing a close-triggered stop exists to prevent.**
Close-confirmation buys wick immunity by accepting gap risk; sleeping through
the extended session means you take the gap AND give up the hours in which you
could have got out ahead of it.

Now `cfg.ORDER_SESSION = "SEAMLESS"` (pre-market + regular + after-hours).

My original reasoning in the docstring — *"no reason to reach into pre-market
where spreads are worst"* — was wrong about the risk. A wide spread only costs
you if you cross it, and **every order this engine places is a LIMIT**. A limit
fills at the price asked or not at all, so the cost of a thin book is "no
fill" — exactly the state NORMAL guaranteed anyway. The LIMIT-only rule also
makes SEAMLESS legal: Schwab rejects market orders in extended hours.

Typical of what goes wrong here: nothing errored, and the row read SUBMITTED
because it *was* submitted. It just could not fill. `test_order_json.py` now
pins the session, the duration, and the LIMIT-only rule that permits it.

⚠️ **Orders already resting at Schwab are unaffected** — the session is fixed
at placement. Anything placed before this change is still NORMAL-only until
cancelled and re-placed.

### ✅ RESOLVED 2026-09-29 — conflict detection (`7940822`)
Built, though not as originally framed. Rather than warning about duplicates,
the engine now **cancels a resting sell that would starve a triggered exit**:
Schwab reserves shares against an open sell order, so a trim on the whole
position leaves a close-triggered sell with nothing to sell. It cancels only on
a genuine shortfall, and BLOCKS rather than stacking if the cancel fails.

### 🐞 DEFECT — the reserve gate is not wired into the order path
`available_to_buy()` exists and is correct, and nothing calls it before placing.
A BUY is bounded by the account's free cash, not by what is reserved for that
ticker — so a buy can spend money fenced for something else.

<details><summary>Original idea</summary>

### 💡 IDEA — conflict detection, buildable in phase 1
Chakravarti asked 2026-09-22 for a warning when a sheet intent duplicates
something already resting at Schwab — e.g. an `AFTER_CLOSE` sell typed while a
SELL already rests for the same (ticker, account).

**This needs no execution capability.** It only reads open Schwab orders, which
`stocks_orders.build_orders_table()` already does and the `Dashboard` already
renders per ticker. Column **O `Validation`** was reserved for exactly this.

Worth building *before* phases 2 and 3 rather than alongside: it is read-only,
it is the safety net that makes typing intents less dangerous, and it exercises
the sheet-intent-vs-Schwab-reality comparison that phase 2 depends on anyway.

**Sheet initialised 2026-09-18** (`orders_sheet_init.py --force`): four tabs
live — Orders with the status header, ownership banner and data from row 9, plus
Positions, Cash and History. `GSHEET_ORDERS_ID` is in Pi 1's `.env`.

**Build order: reporting first.** Phase 1 places no orders — Pi 1 writes
`Positions`, `Cash`, `Seed_Left`, the header, reconciles Schwab orders in, and
flags coverage gaps. Worst case it writes a wrong number in a cell. Phase 2
places resting orders; phase 3 evaluates watched triggers.

### ✅ RESOLVED 2026-09-18 — mixed order kinds
Answered by the `Venue` column: `SCHWAB_RESTING` (a native resting order —
survives Pi 1 dying), `PI_WATCHING` (a close condition Schwab cannot express),
`SCHWAB_DIRECT` (placed by hand, reconciled in from
`stocks_orders.build_orders_table()`). Both paths stay open deliberately —
requiring every order through the sheet would mean Pi 1 being down stops
trading. **SELL-STOPLOSS should always rest at Schwab.**

Also decided: account digits are the **last 3** (matching `acct_key()`),
`Row_ID` is **Pi-generated**, and completed rows are **copied** to a `History`
tab rather than moved down the sheet, since moving a row shifts every row
number below it.

### ✅ RESOLVED 2026-09-18 — the header's token line is unblocked
`schwab_auth.py` now reads and writes `~/.schwabdev/tokens.db` (see §7), so
`--status` is truthful and can back the header's token line.

### ❓ OPEN QUESTION — from the sheet design (§12)
1. **`PCT_POS` semantics** — is "trim 25%" a percentage of the *current*
   position or of the *original* entry? They diverge after the first trim.
2. **Expiry default** — blank `Expires_On`: live forever, or default to the
   90 days the execution design caps at?
3. **Partial fills** — does a partially filled row stay live for the
   remainder, or go terminal?
4. **Multiple accounts, same ticker** — one row per (account, ticker, action),
   or one row per ticker spanning accounts?
5. **Who cancels?** If a row already `SCHWAB_RESTING` is deleted, does Pi 1
   cancel the live order at Schwab or leave it and warn? Deleting a row is easy
   to do by accident, and silently cancelling a stop-loss is a bad outcome —
   warn-don't-cancel is the safer default, but it is a money decision.

### 🐞 DEFECT — §4.2 contradicts §6.3 on `Row_ID` collisions
§4.2 rejects collisions "in any state"; §6.3 skips terminal-state matches
silently and only voids live-state ones. §6.3 is correct — a filled row stays
in the sheet and is re-read every cycle, so §4.2's wording would flip every
historical row to `VOID`.

### 💡 OPEN — structure triggers (HH/HL/LL/LH) and ORDER CHAINING
Chakravarti, 2026-10-14. Two capabilities for the Orders tab, requested
together because the second is what makes the first useful.

#### 1. Trigger on a structure event, not a price

> *"just like how we wait for close and trigger buy/sell — i need to wait for
> the next HL or HH and then trigger buy, or wait for LL, LH and trigger
> sell"*

**Most of this already exists.** `hhll.py` computes exactly these labels every
cycle — `_label_pivots()` assigns HH/LH to pivot highs and HL/LL to pivot
lows, each **confirmed by a Break of Structure on a close**, not a wick. It
exports `Last_Label`, `Last_Label_Price`, `Structure`, `Regime` and
`Bars_Since_Flip` in `HHLL_MERGE_COLS`, and the only consumer today is
`core/recommend.py` using the support/resistance levels. See the separate open
item "nothing trades off HHLL yet" — this is its concrete use case.

So the work is a new `Close_Is` value, not new maths:

```
Ticker  Side  Close_Is   Trigger_Price   Qty   Acct
JOBY    BUY   HL         (blank)         50    171
```

Design points to settle:

- **Which event arms it.** "The next HL" means a NEW pivot low labelled HL
  appearing after the row was typed — not the fact that `Last_Label` is
  currently HL, which may be weeks old. The row needs the label's *pivot
  date* compared against its own `Date`, or it fires instantly on a stale
  structure. This is the same class of bug as the P_BREAKOUT stored boundary.
- **Confirmation lag is real.** A pivot is only confirmed once a later close
  breaks structure, so the HL is recognised some bars *after* the low itself.
  You are buying above the low, not at it. That is honest and worth stating on
  the row rather than discovering later.
- **An optional price bound.** `Trigger_Price` could stay blank, or act as a
  ceiling — "buy the next HL, but only if it is under 6.40".

#### 2. Chaining — fire row B only after row A fills

> *"i need another 2 columns — 'To trigger Row Id' and 'trigger row id' …
> this triggers only after earlier one was met and that order was placed and
> was successful in Schwab."*

The requirement is right. **I would suggest ONE column rather than two**, and
he explicitly invited a better mechanism.

| | |
|---|---|
| **His proposal** | `To_Trigger_Row_Id` on the parent, `Trigger_Row_Id` on the child |
| **Suggested** | `After_Row_ID` on the child only |

```
Row_ID                  Side  Close_Is  Trigger_Price  After_Row_ID
2026-10-14-JOBY-01      BUY   HL        (blank)        (blank)      ← arms now
2026-10-14-JOBY-02      SELL  ABOVE     7.20           2026-10-14-JOBY-01
```

**Why one column and not two.** Two columns encode the same link from both
ends, so they can disagree — if the parent says "I trigger row 5" and row 5
says "I wait for row 2", there is no right answer and the engine has to pick
one. One column cannot contradict itself. The chain is still fully
discoverable: to find what a row triggers, look for rows pointing at it.

**Use `Row_ID`, not a hand-numbered 1 / 2 / 3.** His sketch used `value 1`,
which creates a second namespace he has to keep unique by hand across a tab
that grows forever and gets rows deleted. `Row_ID` already exists, is stamped
by Pi 1, and is unique by construction.

**Both blank for ordinary rows**, exactly as he said — an unchained row arms
immediately, which is today's behaviour unchanged.

Rules this needs, none optional:

| rule | why |
|---|---|
| parent must be **FILLED**, not SUBMITTED | his words: *"was placed and was successful"*. A resting GTC limit may never fill; arming the child on submission would fire a sell for shares never bought. |
| parent VOID / EXPIRED / BLOCKED ⇒ child **VOIDs too** | otherwise the child waits forever on something that can no longer happen, which is a dead row that looks armed |
| parent partially filled ⇒ child arms for the **filled quantity** | or it sells more than was bought |
| **loop detection** at validation | A→B→A must be refused when typed, not discovered at 13:15 |
| chain depth cap (3?) | a long chain is far more likely a paste error than an intention |
| the child shows **WAITING ON `<row>`** in Status | an armed-looking row that cannot fire yet is the Dashboard's recurring failure in miniature |

**Natural fit with `P_BREAKOUT` and the structure triggers**: "buy the next
HL, then rest a trim 1 ATR above the fill" is two rows and one link, and the
trim's price can be derived from the parent's actual fill rather than typed
blind.

**Cost.** The column is cheap now that `orders_columns.py` resolves names from
the header. The engine work is a pre-pass marking chained rows as not-yet-
armed, plus reading the parent's fill from the ledger — which `trade_history`
and the order ledger already record.

### 🐞 DEFECT — the daily evaluation window can lose a bar
Timer runs 06:00–13:30 PT; trigger evaluation only fires after 13:15, roughly
four cycles. If the price fetch fails through 13:30 the rows correctly stay
`ARMED`, but next morning the "after 13:15" condition is false, so **that day's
close is never evaluated** and a trigger that genuinely fired is skipped
permanently. Fix: evaluate *the most recent unevaluated completed bar*, not
*today's if it is after 13:15*.

### 🐞 DEFECT — `enable_trading` reopens the hole §3.3 closes
§3.3 argues that putting order capability in the general ops channel makes a
`remote_ops` compromise an order-placement compromise. §6.7 then puts
`enable_trading` in exactly that channel, so sheet write access clears the kill
switch. The directions are not symmetric: disabling is fail-safe, enabling is
not. Suggest `disable_trading` + `trading_status` via the sheet, SSH/local
presence required to re-enable. Also mechanical: `remote_ops` runs as the user
and cannot create `/etc/myTrading/TRADING_DISABLED` without a sudoers rule.

### ❓ OPEN QUESTION — carried from the design doc
- **`Qty` vs `Notional`** — support both, or force `Qty` in v1? `Notional`
  needs a share-rounding rule, and a decision for rounding to zero.
- **Which accounts** — 401k/PCRA accounts are custodial and often not linked to
  the developer app. Confirm which account hashes actually accept orders.
- **Unfilled DAY limit orders** — auto-rearm next session, or terminal and
  require a new row? Doc assumes terminal.
- **Notification** — does a submission need to reach the phone? The sheet alone
  is not a notification channel.
- **GTC vs `Expires_On`** — §2 forbids order modification and the only
  `SUBMITTED → CANCELLED` path is a human cancelling at Schwab, so `Expires_On`
  has no effect once submitted. A GTC order can rest past its expiry date.
  Probably acceptable, but should be stated explicitly.

---

## 5. Evaluate bot / job runs

**Goal:** Every day, scan the logs from the trading jobs and bots, and report
anything that failed — without Chakravarti having to go and look.

**Status:** 💡 Idea. Nothing built.

**Shape:** Pi 1 runs the jobs and already pushes to two repos. Pi 2 has no
credentials and no execution role, which makes it the right place to analyse:
it pulls **read-only** and reports. Same split as §1's publishing idea — Pi 1
produces, Pi 2 reads.

```
   Pi 1 (executes, has creds)          Pi 2 (analyses, read-only)
        │ push                                  │ pull
        ▼                                       ▼
   github.com/rchak007/jobMyTrading   ──────────┤
   github.com/rchak007/botsMyTrading  ──────────┘
```

### ✅ RESOLVED — read-only access for Pi 2 to both repos (verified 2026-09-23)
`jobMyTrading` and `botsMyTrading` are both cloned on Pi 2 behind per-repo
read-only deploy keys, via SSH host aliases `github-jobmytrading-ro` and
`github-botsmytrading-ro`, and both pull cleanly. Separate from Pi 2's
`github-agents` identity, which has write on `myTrading` — read-only here was a
deliberate constraint, not a convenience.

### 🐞 DEFECT — the ONDO bot destroyed 96% of a position by churning it
Investigated on-chain 2026-10-14 after Chakravarti said *"This is friggin my
Ondo wallet — something crazy going on & I lost lot of money here."*

Wallet `0xD4847c8975C237a62EaCffE51574E0533b74F043`, Ethereum mainnet.

**Not a drain, and not fees.** Nonce 84 — eighty-four transactions in a year,
where a drainer shows thousands. Ordinary EOA, not a contract. Every
counterparty is legitimate: Uniswap SwapRouter02, UniversalRouter, 0x
AllowanceHolder. **Total gas for the year: 0.006670 ETH ≈ $16.78.**

The money went to CHURN:

| | |
|---|---|
| deposited Oct–Nov 2025 — 1,434.51 ONDO @ $0.82 / $0.69 + 186.51 USDC | **$1,318.94** |
| if simply held, at ONDO $0.4687 | **$858.90** |
| actually there on 2026-10-14 | **$34.48** |

```
lost to ONDO's price falling     $460.04     the market
lost to the BOT trading          $824.42     ← the defect
gas                               $16.78
```

5,494 ONDO bought and 5,437 sold across 38 transfers — the same position
round-tripped over and over, paying spread and slippage each time on a token
with thin liquidity. One swap in his screenshot netted **0.00037 USDC**: a
trade too small to cover its own slippage, which the bot placed anyway.

**Likely the same fault on every low-liquidity pair**, not ONDO specifically.
Worth checking the other bots' wallets the same way before concluding this is
one bad ticker. What a fix needs:

- a **minimum trade size** — below it, skip rather than churn
- a **slippage/round-trip cost model** in the rebalance decision, so a signal
  worth less than the cost of acting on it does not act
- 41 of the 84 transactions were `approve` on ONDO alone. Approving once
  (or via Permit2) rather than per-trade would cut transaction count by
  roughly half, even though the gas is small.

**Separately, a standing risk:** an **unlimited USDC approval to Permit2** and
a near-unlimited ONDO approval are open on that wallet. Permit2 is legitimate
Uniswap infrastructure, not an active threat — but an unlimited standing
approval is the mechanism by which a phished signature later empties a wallet.
Revoke at revoke.cash.

**Also present and harmless if untouched:** unsolicited scam airdrops — `EꓔH`
(Cherokee ꓔ impersonating ETH), `CAT`, `DOG`, `KING`, `NOODLE`, `ZIK`, and one
named *"Visit website ondoearn .org to claim rewards"*. Received only, never
interacted with. Selling or approving one is the trap; leave them.

### 💡 IDEA — daily log scan and failure report
Parse the logs, decide what "failing" means, report. First make it work by hand
on a real day's logs, *then* automate — the classifier is the hard part and is
best written against logs whose outcome is already known.

### 💡 IDEA — cron the pull-and-analyse loop
Only after the manual version works. Read-only `git pull` on Pi 2, then run the
analysis. Note Pi 2 pulls; it never pushes to these two.

### 💡 IDEA — quieten the idle audit lines (later, low priority)
`remote_ops.py` writes an `idle` event every cycle. At `*/10` that is 144 lines
a day, ~15KB, ~5MB a year, and nothing rotates it. Harmless, but it buries the
interesting events in noise.

Idea: when idle, only write the audit line a few times a day (say every 6 hours)
rather than every cycle — while still writing *every* non-idle event
immediately.

**Careful with this one.** The idle ticks are currently the heartbeat: seeing
them every 10 minutes is how you know the poller is alive, and their absence is
the alarm. Quietening them weakens that signal unless the replacement is
explicit — e.g. a `last_seen` timestamp written somewhere, or the orders-sheet
header's `LAST POLL` cell taking over the job. Do not just drop the lines.

A `logrotate` entry may be the simpler answer to the size concern, leaving the
heartbeat intact.

### ❓ OPEN QUESTION — what counts as "failing", and where does the report go?
A non-zero exit? A traceback in the log? A job that did not run at all —
which is the one that produces *no* log line and so is easiest to miss?
And delivery: terminal on demand, the ops sheet, a file in the repo, or a push
notification? "Nothing ran today" is the failure mode most worth catching and
the hardest to detect from logs alone.

---

## 6. Research review cadence

### ✅ STRUCK OUT 2026-10-02 — study: "Turn $8K Into $45K Without Killing Your Core Bag"
https://www.youtube.com/live/mZIwo0EBIkI

Asked 2026-09-30, struck out 2026-10-02 at Chakravarti's word. Reminded four
times over two days before that.

Kept rather than deleted, because the two options items below came out of this
video — the house-rules and process cards in `reminder_notes/` are its slides.
Deleting the source would leave those looking like they arrived from nowhere.

### ✅ STRUCK OUT 2026-10-02 — streamline Chitra's stocks
`CHITRA_TICKERS` in `app.py` — 12 symbols. Asked 2026-09-30, struck out
2026-10-02.

**What it turned up, which is why the entry stays.** CBRS and PBLS are recent
IPOs, and `fetch_stock_1d_df` required **120 daily bars** — so any stock
listed within the previous six months was dropped entirely, with no row and no
warning. Chakravarti's hypothesis ("maybe we go back quite a few days for some
indicators") was exactly right. Lowered to 60 via `MIN_DAILY_BARS`, and
skipped tickers now say why they were skipped (`fb2a909`).

**SATS was explained 2026-10-02, and it was never the bar count.** The job log
said so all along: `possibly delisted; no price data found (1d 1927-10-27 ->
2026-10-02)` — it asked for the symbol's entire history and got nothing, which
is the signature of a RENAME, not a thin listing. Chakravarti's hunch ("maybe
that company changed later") was right: **SATS is now ECHO**, renamed in
`app.py` across `STOCK_TICKERS`, `INVESTANSWERS`, `CHITRA_TICKERS` and the
space-sector label.

The dated `INVESTAnswers 4/17/26` allocation note keeps `SATS→ECHO` rather
than being rewritten — the ticker genuinely was SATS on that date, and
silently changing a dated record is how a note stops being evidence.

With that fixed, SATS was the **only** skipped ticker in the 2026-10-02 run;
CBRS and PBLS both produce signals since `MIN_DAILY_BARS` dropped to 60.

Superseded in part by the Chitra tab below, which renders her *actual*
holdings from a statement rather than a hand-kept ticker list.

### 🔁 OUTSTANDING — sell covered calls at the top
On assets actually worth holding. Premium when the asset is stretched; the risk
is the shares being called away, so strikes have to be placed to keep the core
position. Asked 2026-09-30, same 2-day reminder.

### 🔁 OUTSTANDING — sell cash-secured puts at the bottom
Only on assets genuinely wanted at that strike — assignment means buying them,
so the strike must be a price worth paying. Asked 2026-09-30, same reminder.

**Day one arrived 2026-10-05.** Chakravarti sold TSLA 10/30/26 445 C and MSTR
10/30/26 220 C in account 431, and asked why they were not on the Dashboard.
The note below had predicted exactly this, so it was built:

- `OPTION` positions are no longer filtered out. They render in the block's
  `ORDERS` list, tinted amber — an obligation, not an order you can cancel.
- A short call counts as **`Has_Trim = Y`**. It is a sell at the strike.
- `fetch_positions_detailed` now returns **`Collateral`** and **`Sellable`**.
  `Qty` is what is owned; `Sellable` is what can be sold. TSLA 431 reads
  100.0153 owned, 100 collateral, **0.0153 sellable**.
- The engine's guard reads `Sellable` and distinguishes the two mistakes:
  more than you own is `OVERSELL` (a typo), more than is free is `COLLATERAL`
  (a call you forgot about).
- A short **put** ties up cash, not shares, so it does not reduce `Sellable`
  and is not counted as a dip buy. Its cash obligation is recorded.
- A short call with no shares behind it logs `🔴 ... not fully covered`
  rather than letting `Sellable` clamp quietly to zero.

**Still equity-only where it matters:** the order engine cannot PLACE an
option order — `assetType: EQUITY` is still hardcoded in the payload. It can
now see them, account for them, and refuse to trade through them, which was
the dangerous half.

### 🔁 OPEN — buy and seed $1,000 each: STM · RDW · GEV · SMCI
Asked 2026-10-01. Two halves, and only the first is done.

**Done — tracking.** All four are now in `STOCK_TICKERS` (`app.py`), so they
get signals, scores, MRC bands and recommended levels from the next full
`jobStocksSignals` run. **GEV and SMCI were already there** — GEV is already
held, SMCI was tracked but not held. Only `STM` and `RDW` were new.

**Not done — the money.** Buying and seeding happen on PI 1 and are
Chakravarti's to run; nothing here places an order or moves cash.

Seed $1,000 per ticker, per account. Pick the account first — a reserve is per
*(account, ticker)*, so `171` and `431` are separate reserves and seeding
"STM" alone is not a thing.

From the **ops sheet** (no SSH — put the verb in column A):

```
seed  <ACCT> STM 1000
seed  <ACCT> RDW 1000
seed  <ACCT> GEV 1000
seed  <ACCT> SMCI 1000
```

Or **on Pi 1** directly:

```bash
.venv/bin/python cash_reserve.py --seed --account <ACCT> --ticker STM --amount 1000
```

**Seeding reserves cash, it does not buy.** The $1,000 is earmarked so it stops
showing as free-to-deploy; the purchase is still a separate act. And seeding
more than an account holds is possible — the Dashboard flags it as
`OVER-FENCED` rather than refusing, so check `Free_To_Deploy` on the Cash tab
first.

Strike this when all four are bought and seeded.

### 📒 LIVE — Chitra's account
Chakravarti manages his sister's **IRA-Edge 272-98230**. Added 2026-10-01 at
his request: *"once a while i will re-update what i hope for her here and you
can update the chitra tab."*

**That sentence set the design.** He sends a statement, Pi 2 edits
`chitra_holdings.csv` and pushes, Pi 1 renders it. The sheet is never the
source — anything typed into the Chitra tab is overwritten next cycle.

**Two outputs:** the `Chitra` tab (whole account, priced live), and a lavender
`CHITRA` row inside any Dashboard block whose ticker she shares. She currently
holds MU, MRVL, TSLA, MSFT, IBIT, GOOG and an IIAXX sweep — all six equities
are names he holds too, so all six blocks carry her line.

**Display-only, and that is load-bearing.** Her rows are injected at RENDER
time, after the per-ticker TOTAL is computed, so they cannot reach his totals,
the market-value sort, coverage flags, `sell_guard`, the reserve ledger or the
order engine. Coverage columns are blank rather than `N`: there is no Schwab
connection to her account, so "no stop" is not something this code can assert.

**To update:** send the statement. Replace the rows, bump `As_Of`, commit. The
header records what the statement totalled ($16,543.36, +14.82% on
2026-09-30) and the rows reproduce it to the cent — if TOTAL stops matching,
a row was mistyped.

**Not done:** no recommended levels on her rows (they are driven by his
position blocks), and no reconciliation against a real feed. If she ever needs
her own levels that is a larger change — her account is not in the Schwab
login, so there is no live quantity to check against.

#### ✅ BUILT 2026-10-02 — her tab is now the whole management surface
Chakravarti: *"i dont have ability to actually trade. So we can only manage
status of what to do. So lets manage everything for chitra on this very
sheet."*

Three sections on the `Chitra` tab:

| | source | who writes it |
|---|---|---|
| POSITIONS | `chitra_holdings.csv` | machine |
| BROKERAGE ORDERS | `chitra_orders.csv`, from his Merrill screenshots | machine |
| MY CONDITIONS | **the sheet itself, columns A–F** | **him** |

Her positions now carry the same `Has_Stop` / `Has_Trim` / `Has_Dip` /
`Has_Breakout` / `Fenced` flags his Dashboard does, computed by the SAME
`orders_sheet.coverage_for` — one definition of protection, so the two cannot
drift. `Seed_Reserved` is present but blank: there is no reserve ledger for
her account, and inventing one would be worse than an empty column.

A condition turns the whole row **bright green** when the close crosses it.
Judged on the CLOSE, never the live price — "closes below 500" is not
"touched 500". Nothing is ever placed; green means go do it by hand.

**The layout is fixed** so his typed rows cannot be shifted by a position
appearing, and each machine section clears only its own range. The first
version used `ws.clear()`, which would have erased every condition he had
typed.

**A row it cannot judge claims no protection.** Caught in testing: a
`SIDEWAYS` typo fell through to the price rule and showed `Has_Stop = P` on a
row that can never act — the Dashboard's recurring failure in miniature.

**Fencing and seeding, 2026-10-02.** `chitra_reserves.csv` carries both. All
six of her holdings — MU, MRVL, TSLA, MSFT, IBIT, GOOG — are fenced at his
request; nothing is seeded yet. Her cash is the **IIAXX sweep, $6,764.23**,
and the tab header shows `sweep · seeded · free`, flipping to **OVER-SEEDED**
when the earmarks exceed it.

**A note, not a ledger, and deliberately so.** `cash_reserve.py` on his own
accounts sees fills through the Schwab API and the order engine refuses an
over-spend. Neither exists for Merrill, so hers records intent and makes
over-commitment *visible*. It enforces nothing and is only as current as the
last screenshot. Pretending otherwise would be the worst option — a reserve
that looks enforced and is not.

*Still open:* `chitra_orders.csv` is empty, recorded as checked-and-none on
2026-10-02 (the Merrill page read "No orders found"). The reminder
`chitra-merrill-orders` stays on the 2-day email until there are orders to
transcribe. Send a screenshot whenever they change.

### ✅ BUILT 2026-10-06 — the History tab records what EXECUTED
Chakravarti: *"I need all pi places order but also all orders executed in
schwab manually. and it should populate newest at top and keep pushing older
lower."*

Built as a FILL log, not as the Orders archive the original design imagined.
Schwab makes no distinction between an engine-placed order and a hand-placed
one — a fill is a fill — so `trade_history.py` records everything from
`fetch_fills()` and attributes it afterwards by matching the fill's order id
against the engine's ledger: `PI` (with the Row_ID), `MANUAL`, or `?` when
Schwab returned no order id. An unattributable fill is NOT called manual;
that would be a claim rather than an observation.

`fetch_fills()` gained an `Order_ID` column to make the match possible. It is
the only link between the two worlds.

The file is append-only and deduped on Schwab's activity id — the fills window
is re-fetched every 35 minutes, so without that the same trade would be
recorded forever. The tab is rebuilt from the file each cycle, newest first,
showing the most recent 400.

<details><summary>The original design, which this replaced</summary>

### ✅ SUPERSEDED — the History tab is created and never written
`orders_sheet_init.py` builds it with `Orders` columns plus `Completed_At` and
`Outcome`. **Nothing writes to it** — zero code references outside the
creation call. The design intent was that a finished row (FILLED, CANCELLED,
EXPIRED, or a spent SUBMITTED) moves there so the Orders tab stays short.

Noticed 2026-10-06 when Chakravarti asked what it was for. The Orders tab is
now 11 rows, two of them spent, and the clutter is the thing History was meant
to prevent.

**Not done because the move is destructive** — it deletes from one tab and
appends to another, and a half-completed move loses the row.

Superseded: recording FILLS needs no destructive move at all, and answers the
question better. Archiving spent Orders rows is still worth doing one day,
purely to keep that tab short.
</details>

### 💡 OPEN — the retest step: `Close_Is` with a two-bar memory
Raised 2026-10-09 while comparing PbD against what the engine already does.

**The engine acts on the FIRST close through a level.** PbD asks for two
events: a close outside the range, *then* a retest where the boundary holds.
Chakravarti's own summary of where he stands: *"at least I added the trade
after close. So 1 step better."* Correct — a wick cannot fire a
close-triggered row, which is the part most people skip — but it is one step,
not the whole rule.

**Shape of the change:** a `Close_Is` variant — `BELOW_2` / `ABOVE_2`, or a
separate `Confirm_Bars` column — meaning *N consecutive closes past the
trigger*. The engine already reads the completed daily bar and already
refuses to act intrabar, so this is a one-bar memory on `triggered()`, not
new plumbing.

**The trade-off is real and should be stated on the row:** waiting a second
bar means a worse price when the break is genuine. It buys out of false
breakouts and pays for it in slippage on the true ones. Worth measuring
before defaulting anything to it.

**Note what is deliberately NOT changing:** `Rec_Stop_Hard` stays a TOUCH
stop. It is the disaster stop, where being out beats being right, and a
two-close confirmation on a crash is how you ride it down.

### ✅ RESOLVED 2026-10-09 — the Orders tab can take a new column safely
Prompted by wanting an `AMT` column for `P_BREAKOUT`: *"lets add a AMT column
man and not use Qty like that.. i am sure pi1 can add a column or should i?"*

Neither, yet — the answer was that **nothing could add a column safely**. Six
hardcoded letters in `order_engine.py`, integer indices in `orders_sheet.py`
and `token_watch.py`, and the column list written out in three files. Insert
one column and every one points at the wrong cell, silently, because a sheet
write does not fail for landing in the wrong place.

`orders_columns.py` now reads the header row and resolves names to letters.
Verified identical on today's layout (L/M/N/T/U, unchanged) and correct on a
simulated insert (M/N/O/U/V). Two smaller fixes fell out of it:

- **One cell per write, never a span.** `L{r}:M{r}` with two values assumes
  `Status` and `Status_Date` are adjacent — true today, false the moment
  something is inserted between them.
- **Fails closed.** A header missing a needed column raises rather than
  guessing an offset. Guessing is how a verdict ends up in somebody's Notes.

`AMT` itself still waits for the feature — an empty column nothing reads is
just something to wonder about later. Adding it is now: insert it in the
sheet, add one name to `orders_columns.HUMAN`.

### 💡 OPEN — `P_BREAKOUT`: buy the setup, not a price
Designed with Chakravarti 2026-10-09, against JOBY. His framing: *"all i want
to say is follow this stock and once it form PBD then buy."*

**Why this does not fit the current row shape.** Every Orders row today is
STATELESS — *is today's close below 282?* One number, one comparison, no
memory. This has memory: "form a P, then take off" is two events separated by
time, and the buy level is not known when the row is typed. It is whatever
the balance's upper edge turns out to be.

#### The row — the SEED is the budget

```
seed  171 JOBY 500          ← earmark the money

Ticker  Side  Close_Is      Trigger_Price  Qty     Acct
JOBY    BUY   P_BREAKOUT    (blank)        $500    171
```

`Trigger_Price` stays blank — that is the point. **`Qty` carries the dollar
budget and is REQUIRED**, not inferred from the reserve.

An earlier draft had blank meaning "spend the whole reserve". Chakravarti
corrected it, and he is right: one reserve may serve several rows, and a row
that does not say what it will spend forces a cross-reference to the Cash tab
to know. Explicit also gives the validation line something to check against.

**The budget may not exceed the reserve.** Checked twice, and the two checks
catch different mistakes:

| when | catches |
|---|---|
| every cycle, as the row sits | a budget typed larger than what was seeded — says so within minutes |
| at fire, weeks later | a reserve that has since been spent or withdrawn |

Failures are specific, never a bare refusal:

```
⛔ BUDGET_EXCEEDS_RESERVE: $500 but only $300 is reserved for JOBY in 171
⛔ NO_RESERVE: nothing is seeded for JOBY in 171 — seed it first
⛔ BUDGET_TOO_SMALL: $500 buys 0 whole shares at $612.40
```

**Chakravarti's idea, and better than the `$500`-in-a-cell version it
replaced.** The budget already has a home:

- the money shows as `Seed_Reserved` instead of looking spendable
- ONE source of truth — no dollar figure in a cell that can drift
- the fill debits it automatically; `apply_fills` already does that
- it wires in the reserve gate rather than adding a second budget mechanism
  beside it
- fenced as well, a later sale returns the proceeds to that ticker and the
  whole LILO loop closes on one row

`Qty` may still be given explicitly — shares (`100`) or a dollar budget
(`$300`) — to spend only part of a reserve. Dollars convert at fire time:
`floor(budget / limit_price)`, **whole shares only**. Too small for one share
BLOCKS rather than rounding to zero and looking like it worked.

**Dead reserves are accepted, not solved.** A setup that never forms ties up
cash indefinitely, and 171 was −$6,288 on 2026-10-07 largely from reserves
pointing at positions that did not exist. Chakravarti's call (2026-10-09):
*"dont worry about dead reserves.. i will monitor orders tab so its ok."*
So `Expires_On` voids the row and the seed is left for him to release. Worth
revisiting only if the Orders tab stops being read.

#### The state machine

```
WATCHING    no balance yet
   ↓        a strong leg, then N bars inside a tight range
P_FORMED    boundary known, written back into the sheet
   ↓        a CLOSE above the boundary
TRIGGERED   submit next session
   ↘        a close below the balance low → back to WATCHING
```

That last arrow is not optional. A P that fails has to expire, or a stale
boundary gets carried for weeks and fires on something unrelated.

#### Detection — all in ATR, so it works on JOBY at $5.75 and AVGO at $360

```
BALANCE_BARS  5     how long sideways counts as balance
BALANCE_MAX   1.5   range over those bars, in ATR
LEG_MIN       2.0   the move INTO the balance, in ATR

balance  = (high[-5:].max() - low[-5:].min()) <= 1.5 × ATR
leg      = close[-5] - close[-10]
P / b / D by the sign and size of `leg`
boundary = high[-5:].max()
fire     = close > boundary
```

**No new API call.** `daily_close()` already fetches a MONTH of daily bars
and discards all but the last one.

#### Cash is checked when it FIRES, not when it is typed

His requirement: *"you can only buy if that still exists in the account when
it happens."* Correct and important — a setup can take weeks, and the money
may be gone by then. Blocks rather than shrinking the order: he asked for the
budget or nothing.

**This is where the reserve gate finally gets wired in.** `available_to_buy`
appears ZERO times in `order_engine.py` today — the engine checks free cash
from `cash.csv` and has never consulted the per-ticker reserve. Seeding the
budget makes that gate the mechanism rather than an extra check: the question
becomes "is there cash earmarked for JOBY in 171", which is the honest one.

Worth wiring in for ordinary rows too, independent of this feature.

#### What the sheet shows while waiting

```
⏳ WATCHING — no balance yet (last 5 bars span 2.3 ATR)
⏳ P FORMED — balance 6.25–6.45 for 6 bars. Buys on a close above 6.45,
   ~86 sh for $500
🎯 TRIGGERED — closed 6.51 above 6.45
```

The setup becoming visible BEFORE it fires is most of the value — it lets him
disagree with what the machine is calling a P while there is still time to.

#### Open questions

- **A `Max_Price` cap.** Without one, a gap up means buying at any price.
- **The retest.** See the item above; this is where it would matter most.
- **Shrink or block on insufficient cash?** Blocking is specified; partial
  fill to the available budget is arguable for a dollar order.

#### Cost

Contained. `core/structure.py` with a pure `classify(bars, atr)` returning
shape, boundary and state — testable on Pi 2 with no Schwab, like
`core/recommend.py`. Then a `Close_Is` value the engine recognises and the
state written back each cycle. Bars and write-back both already exist.

#### ⛔ BACKTESTED 2026-10-09 — THE P RULE DOES NOT WORK. DO NOT BUILD IT.

Chakravarti's call before committing to it: *"ok that sounds like good idea to
first test and see which are marked at what stage?"* Right call. Built
`core/structure.py` (the detector) and `backtest_structure.py` (the harness),
pulled 2 years of daily bars for all 135 `STOCK_TICKERS`, and walked every
day using only bars available up to that day. Entry at the NEXT session's
open, because a close-triggered signal cannot be filled at that close.

**62,615 ticker-days, 2024-10-23 → 2026-10-08. 148 P breakouts.**

| what broke out | n | 5d | 10d | 20d | win 20d |
|---|---|---|---|---|---|
| **P — the proposed rule** | 148 | **−1.56%** | +0.74% | **+2.67%** | 53% |
| b — leg DOWN into balance | 122 | +0.59% | +3.48% | **+6.55%** | 57% |
| D — no leg into balance | 1,231 | +0.68% | +2.28% | +5.45% | 54% |
| buying on any random day | 62,480 | +1.22% | +2.73% | +5.63% | 55% |

**The P is the worst of the four, and it loses to doing nothing in
particular.** It is not an outlier artifact (medians agree: P 20d +1.51% vs
+1.74% baseline), not a single bad year (P is last in 2024, 2025 AND 2026),
and not a clustering artifact — collapsing each firing day to one trade
leaves P at **+0.12%** over 20 days against b at +8.03% and D at +6.65%.

The 5-day number being reliably NEGATIVE is the most robust part, and it makes
mechanical sense: buying a 5-day high after a 2 ATR rip into a tight range is
buying short-term exhaustion. The range breaks and the thing immediately mean-
reverts.

**The threshold sweep is the clincher — the parameter surface is noise:**

| balance bars | 20d | win |
|---|---|---|
| 4 | +8.70% | 65% |
| **5 (specified)** | **+2.67%** | **53%** |
| 7 | +8.91% | 68% |

±1 bar swings the result by 6 points, non-monotonically. A real edge does not
do that. Picking bars=4 or bars=7 because they look good here is curve-fitting
to 22–243 observations.

**And JOBY — the name this was designed for — never fired once in two years.**
Its 5-bar range is a median 2.23 ATR, so it clears the 1.5 ATR balance test on
only 50 of 491 days, and never with a +2 ATR leg into it. The feature would
have sat there doing nothing on the one ticker it was for, while $500 stayed
reserved.

**What survives, and is worth building anyway:**

- the `AMT` column and the dollar→whole-shares conversion — any conditional
  buy needs it, and `shares_for()` is written and tested
- the **`available_to_buy` reserve gate**, which still appears ZERO times in
  `order_engine.py`. That is a real hole independent of this feature.
- `core/structure.py` itself — kept, because it is the honest P/b/D detector
  and the thing that disproved the rule. Not wired to any order path.

**What to test if structure-based entry comes back.** The b shape — balance
after a leg DOWN — is the only one that beat the tape here, and it is exactly
Chakravarti's own "BUY CHEAP !" card. But n=122 over 81 independent days on
one extraordinary momentum tape is not enough to trade either, and it
contradicts the P premise rather than confirming it. Test it properly before
believing it; do not swap one untested rule for its mirror image.

Re-run any time: `.venv/bin/python backtest_structure.py --fetch` then
`--sweep`, or `--ticker JOBY` for one chart bar by bar.

### 💡 OPEN — nothing trades off HHLL yet
Raised 2026-10-09. `hhll.py` computes BOS-confirmed pivots, active
support/resistance, `Structure`, `Last_Label` and `Bars_Since_Flip` every
cycle, and **the only consumer is `core/recommend.py`**, which uses
`Nearest_Support` / `Nearest_Resistance` as price anchors. No order condition
references structure at all.

**What it already gives, for free:**

| | |
|---|---|
| BOS confirmation on a **close**, not a wick | the "and holds" discipline, already built |
| `broken_bar` | a level that has been closed through stops being a level |
| `Structure` | BULLISH / BEARISH / MIXED from the last two labels |
| `Bars_Since_Flip` | how long the current structure has held |

**Candidate conditions** worth considering, in rough order of how defensible
they are:

- **`BREAKS Nearest_Resistance`** — a close through an active level, which is
  what BOS already detects. Today he has to type the number by hand and it
  goes stale the moment the pivot moves.
- **`Structure flips to BEARISH`** — an exit on structure breaking rather
  than on a price he guessed.
- **A PbD-ish `Structure_Shape` column** — `P` / `b` / `D` derived from
  `Last_Label`, where price sits between support and resistance, and whether
  the range is tight relative to `ATR`. Then the sheet could say *"AVGO is a
  P, balancing 9 bars, upper boundary 312"* instead of him reading it off a
  chart. **No new data needed** — every input is already on the signals frame.

**Why this is worth more than it looks:** a level typed into the Orders tab is
a number frozen at the moment of typing. A structure-based condition tracks
the pivot as it moves, which is the difference between a rule and a snapshot
of one.

### 💡 OPEN — two refinements deferred from the 2026-10-01 build

**Size from the stop.** The biggest remaining gap. A stop level without a size
is half a risk decision. R-based sizing (risk 1% of the book, stop 8% away →
position is 12.5% of the book) would close it. AEHR carries an 8.3% ATR, where
a normal 1.5–4 ATR stop is a 12–33% stop — a sizing problem no level-tuning
fixes.

**Earnings should move the levels, not just warn.** The banner landed
2026-10-01; the levels did not change. Holding a close-confirmed `Rec_Stop`
through an earnings gap is exactly how the soft stop fails. Candidate rule:
inside the window, suppress the soft stop and show only `Rec_Stop_Hard`.

**Also deferred (ranked below these):** RSI → trim/dip timing, since `MRC_Zone`
uses a 200-bar mean and cannot see short-horizon stretch; ADXR → stop width, so
a strong trend gets the full 4 ATR and a chop does not; volume → a breakout
confirmation gate. `MOST` was skipped deliberately — it duplicates Supertrend.

### ❓ OPEN — is there a "keeper" list, and what defines one?
Raised 2026-10-01, after the Rec_* levels landed. Chakravarti:

> "I think i need to also identify some keepers. So then i dont sell those.
> but is there such a thing LOL?"

**Fencing is not it.** Asked directly, he was explicit: *"fenced still does not
mean i want to keep when its going down. It just means later i might pick it
up."* Fencing earmarks sale proceeds for a re-entry — it presumes a sale. A
keeper flag would be the opposite claim and needs its own storage;
`recommend.py` was corrected the same day to stop conflating the two.

**What exists today:** every held ticker gets a `Rec_Stop`, and the module
emits no size, so nothing in the system says "hold through this".

**Why the list is the hard part, not the flag.** The flag is a column. The
failure mode of keeper lists is that everything joins one. A mechanical test
worth considering, since the number is already on the Dashboard: *would you
buy more at this ticker's `Rec_Dip`?* If no, it is a position being tolerated,
not a keeper. Answerable while calm, which is the only time the answer is
worth anything.

**Observation that prompted it:** 🔒 fenced today is AMD, BE, GOOG, META,
MSTR, MU, TSLA — 40% of the book. ARKB ($107k, the single largest holding),
IBIT ($24k) and HODL ($10k) are **not** fenced, so 42% of the book sits in
bitcoin vehicles carrying no mark of any kind.

### 🎯 LIVE — the OPTIONS reminder channel
Added 2026-10-02. **09:30, 11:00 and 12:30 PT, weekdays, only while the market
is actually open.** Chakravarti's ask: a separate reminder from the open-items
list, for the things that need the market open to act on.

`options_reminders.csv`, sent by `reminders.py --channel options`. The two
options items moved here out of `reminders.csv` — they are exactly this kind
of thing, and leaving them on a daily cadence meant being reminded to sell
premium at 09:15 PT, fifteen minutes before the open.

**Cron fires; the program decides.** All three lines run every weekday, and
`market_calendar.py` says whether to send. Cron cannot know about Good Friday,
and it cannot know the day after Thanksgiving shuts at 10:00 PT — two of the
three would fire into a closed market three times a year and look exactly like
working ones. It fails **open**: a broken calendar costs an extra email, never
a missed one.

**`every_days` is 0 on this list**, meaning every send. Cron already decides
the cadence; a per-row day counter would only fight it.

**No images.** Three a day with a megabyte of cards attached is not a
reminder.

### ✅ RESOLVED 2026-10-05 — the auth code expired before the poller saw it
A code pasted into the ops sheet at 11:21 was rejected by the 11:30 exchange:
`invalid_grant — Authorization code is invalid, expired or revoked`. Schwab's
code TTL is shorter than nine minutes, so the ops-sheet re-auth had a race in
it the whole time and had only ever worked by luck of timing.

**Fixed by polling every minute** (`*/1`) instead of every ten. Worst case is
now 60 seconds. The alternative — telling Chakravarti to paste in the minute
before a tick — was rejected outright: *"bloody hell whole reason i created
this is i dont login to pi1."* Clock-watching is exactly what the ops channel
exists to remove.

Cheap: an idle poll is one sheet read, and `flock -n` means an overlapping run
skips rather than piling up.

### ✅ RESOLVED 2026-10-08 — the ops sheet could only add reserves, never release one
`withdraw` and `close` existed in `cash_reserve.py`'s CLI from the start and
were never added to `remote_ops`' allowlist. So an over-fenced account could
only be fixed by logging into Pi 1 — the one thing the ops channel exists to
avoid, and something Chakravarti has been explicit about ("bloody hell whole
reason i created this is i dont login to pi1").

Found when 171 went to **−$6,288 free to deploy**: $36,136 reserved against
$29,848 of cash. `withdraw 171 GOOG 5000` came back `'withdraw' is not in the
allowlist`.

Both verbs only REDUCE a reserve — neither moves money nor places an order —
so adding them does not widen what the sheet can do in any dangerous
direction.

### Escalating reminders
Added 2026-10-07 for `chitra-screenshots`, in his words: *"send this every
Sunday. and then till i confirm pasting here everyday. But once i send set
this to be sent on Sunday again."*

`escalate=Y` on a weekday row: it fires on the day, then **every day** until
the thing is actually delivered, then goes quiet until that weekday comes
round again.

**Cleared by `--delivered <id>`, never by being sent.** That distinction is
the whole mechanism — a reminder that silences itself by arriving is one that
never gets anything done. `last_done` is the state; `last_sent` only stops it
nagging twice in one day.

### Pinning a reminder to a weekday
Added 2026-10-02 for `chitra-screenshots` — "send this every Monday or so".

`every_days` **cannot** express that. `every_days=7` drifts the first time a
send is missed or runs late, and "every Monday" quietly becomes "every
Thursday". So rows gained an optional `weekday` column: `Mon`, `monday` or
`0`–`6`. Set it and the row is due on that day and only that day, once; leave
it blank and the day counter works as before.

### How the reminders work
`reminders.csv` lives in the REPO, not machine-local state: a reminder that
vanished with an SD card would be worse than none.

**One email, all outstanding items.** When anything is due, everything still
open goes in that single email and all of their clocks reset together.
Otherwise items added on different days drift onto separate schedules and
arrive as separate mails — which is how a reminder becomes noise you learn to
ignore.

### 📎 PRINCIPLES — `reminder_notes/`
Every image in `reminder_notes/` is shown **inline at the end of the first
OPTIONS email of each trading day** (moved there 2026-10-09 — the open-items
email goes quiet the moment everything is struck out, and principles you only
see while you happen to owe a task are principles you stop seeing). Added 2026-09-30 at Chakravarti's request: *"I'm going to
look at it once in a while just as a more like a info notes."*

These are **not to-dos** and are never struck out. They are the things worth
re-reading periodically rather than doing once:

| file | what |
|---|---|
| `01-ia-house-rules.png` | IA house rules — Always Rotate (trim into strength) · Always Hedge (defined-risk overlays) · Sell Premium (fund the next addition) · No Round-Trips (bank life-changing gains) |
| `02-ia-process.png` | The IA process — 1 Build Core (accumulate mattress assets) · 2 Apply LILO (enlarge bag via trims) · 3 Turbocharge (deploy options machine) · 4 Protect (risk hedge) |
| `03-pbd-structure.png` | P / b / D market structure (Tom Vorwald, via Patrick Nill) — strong move → balance → next opportunity — plus the breakout rule and the "and holds" caveat |
| `04-buy-cheap.png` | **BUY CHEAP !** — wait for `Rec_Dip`. Carries the MU 2026 numbers, because this is the one discipline his own record says he breaks |

**Cards 03 and 04 are OURS, so they are generated from code.** The first two
are screenshots of someone else's slides and can only be replaced. These come
from `reminder_notes/make_cards.py` — edit a line, re-run it, commit the new
PNG.

On `03`, the shapes are drawn rather than described, because the whole point
of the method is the shape. On `04`, the MU numbers are on the card
deliberately: a tile that only said "buy cheap" would be a slogan, and the
reason it is there is that trimming at $379 and buying back at $1,038 cost
$3,487 in a year the stock went 3.1x. The level was on the sheet the whole
time.

**The numeric prefix is the running order.** Filenames are sorted, so without
one the sequence is alphabetical accident — `ia-house-rules` happened to land
before `ia-process`, but the next note would go wherever its name fell. Number
them and the order is a decision.

**Inline, not attached.** A note you have to tap twice to open is one you stop
opening. The message is `multipart/alternative[ text/plain,
multipart/related[ text/html, image… ] ]` — the pictures hang off the HTML
part, so a client showing plain text does not advertise attachments it cannot
place, and the text part stays the authoritative copy of the words.

**To add one:** drop the image in the folder with the next number and commit.
No code change — the folder is read at send time. `--dry-run` lists what would
ride along and how big each one is. Anything over 8 MB or not an image is
skipped with a log line rather than costing the email.


**Goal:** Keep the coverage log and watchlist current, so bucket assignments
(accumulate / trade / avoid) reflect what the businesses are actually doing
rather than what they were doing months ago.

**Source:** `Documentation/research/WALL-STREET-LEVEL-STOCK-ANALYSIS.md` — prompt library
(Part A), portfolio framework and tier rules (Part C), analytical principles
(Part D), coverage log (Part E), review protocol (Part F), 29-name watchlist
(Part G).

### 🔁 RECURRING — run the full review MONTHLY

**Cadence override:** Part F of that document says *quarterly*. Chakravarti
changed this to **monthly** on 2026-09-14. This section is authoritative.

- **Scope:** the 29-name watchlist (Part G) plus the coverage log (Part E)
- **Per name:** the 8-point checklist in Part F — price/ATH with as-of date,
  latest quarter, guidance shape, **estimate revision direction**, share-count
  change, forward P/E and PEG, any Tier 1 invalidation event, bucket confirmation
- **Portfolio level:** hyperscaler capex guidance (the stated leading indicator),
  DRAM contract pricing for the memory bucket, Fed path, theme exposure vs dry
  powder, any position past its dollar cap
- **Prompts:** #1 + #6 + #10 per name; #4 ahead of any earnings inside the window
- **Priority backlog:** 15 names have never been verified against current
  fundamentals — ALAB, SIMO, SITM, COHR, LITE, GLW, NET, CEG, VST, NEE, GEV,
  VRT, BE, AMD, MRVL. Work these first.

**Next due: October 2026.**

| Run | Date completed | Notes |
|---|---|---|
| Sep 2026 | 2026-09-14 | Baseline — Part E coverage log as written |
| Oct 2026 | — | |

### 💡 IDEA — automate the reminder, and make it persist until acknowledged
Chakravarti's requirement: the reminder should keep nagging **until he confirms
it is done**, not fire once and vanish. A plain cron that prints into a log is
exactly the silent-failure shape already flagged in §1 and §5 — a reminder
nobody sees is not a reminder.

So it needs somewhere to record acknowledgement and something that re-raises
while that is unset. Options not yet chosen: a row in the ops sheet, a state
file on Pi 2 plus a re-raise on each session, or a scheduled agent. Decide when
the ops-sheet work settles.

Until then this is manual: ask "what's open?" and this section reports it.

---

## 7. Infrastructure defects (cross-cutting)

### 🟡 IN PROGRESS — email warning before the Schwab token dies
`token_watch.py`, added 2026-09-24. Reads `schwab_auth.status()` and emails
when fewer than `TOKEN_WARN_DAYS` (default 2) remain, or on
`EXPIRED`/`MISSING`/`UNKNOWN`/`RENEW_NOW`. The message carries the expiry, the
safe re-auth windows, and **the authorize link itself**, so the phone flow
starts from the email rather than an ops-sheet round trip. A marker file
suppresses re-sends inside 20 hours, so it stays a reminder and not noise.

**The key fact it exists to exploit:** re-authorizing early gives a full fresh
7 days. `expires = refresh_issued + REFRESH_TTL` and `install()` stamps
`refresh_token_issued` to *now*, so day 6 buys 7 more days, not 1. This is
unlike *refreshing*, which extends nothing — the 7-day cap is from issue and
was measured 2026-09-08.

**Remaining:** SMTP credentials and the cron entry on Pi 1. Needs a Google
**App Password** (plain account passwords are refused by Gmail SMTP) for
`geniusact@keep-empowering.com`, plus `ALERT_TO`. `--dry-run` prints the email
and needs no credentials at all.

Suggested cron — twice daily, well clear of the stocks job:

```cron
30 8,18 * * * cd /home/rchak007/github/myTrading && set -a && . ./.env && set +a && timeout 120 .venv/bin/python token_watch.py >> /home/rchak007/.local/state/myTrading/token_watch.log 2>&1
```

### ❓ OPEN QUESTION — should re-auth be a calendar habit instead?
Given an early re-auth resets the full window, a standing Sunday-evening
two-minute job would mean the token never gets near expiry and the email never
fires. The watcher then becomes a backstop rather than the mechanism. Worth
deciding once the email is proven.

### 🐞 DEFECT (latent) — the job's `timeout` outlives its own cron gap
Measured 2026-09-19: a full `jobStocksSignals.py` cycle takes **~9-10 minutes**.
The active crontab line is

```
15,50 1-16 * * 1-5  flock -w 600 … timeout -k 30 2400 … jobStocksSignals.py --no-push
```

Runs fire at `:15` and `:50`, so the **narrow gap is 25 minutes** while
`timeout` allows **40**. Today's 10 minutes leaves plenty of room, but the two
new Schwab round-trips per cycle (cash, positions) already grew it, and the
crontab's own history shows the cap being raised 900 → 2400 because 15 minutes
was once hit.

If a run ever exceeds 25 minutes: the next fires while it is still going, waits
on `flock -w 600`, and dies silently after ten minutes without running. No
error — just a skipped cycle, and `job_stocks.log` overwritten by whichever run
finishes last. *Fix when it gets close:* either widen the schedule to hourly at
`:15`, or drop `timeout` to ~1200 so a hung run dies before it can eat the next
slot. Not urgent; worth a look if the runtime passes ~20 minutes.

### ✅ RESOLVED — the ops channel is live on cron (verified 2026-09-22)
**First successful end-to-end run 2026-09-18.** `git_pull` typed into A3
executed on Pi 1 and wrote its result back: `OK`, exit 0, 14.8s, the real
`6ca06c6..5ebdd3e` pull output in column I. The audit log reads
`cold_start_adopt → cursor_reset → start → done`.

That run also settles the **Editor-vs-Viewer** question empirically — the
write-back landed, so the share is Editor.

Two things learned bringing it up:

- **`gspread` and `google-auth` were never in `requirements.txt`**, although
  `remote_ops.py` and `gsheet_notes.py` both import them. The gap stayed hidden
  because `gsheet_notes` wraps its imports in a try/except and degrades
  silently. Fixed in `5ebdd3e`.
- **Cold start adopted the bottom row**, so a verb typed in *before* the first
  run got swallowed. That whole mechanism is gone as of `932f247` — there is no
  cursor and no cold start; see the top-scan section of `remoteOpsGuide`.

**The schedule is in place.** Confirmed in Pi 1's crontab 2026-09-22, polling
every 10 minutes. The plan had said otherwise for days and that was simply
stale — the `seed` rows on 2026-09-21 were executed by this cron, not by hand.
The entry **must source `.env`** — `remote_ops.py` has no `dotenv` import, so a
naive line gets "GSHEET_OPS_ID is not set" and never runs:

```cron
*/10 * * * * cd /home/rchak007/github/myTrading && set -a && . ./.env && set +a && flock -n /tmp/remote_ops.lock timeout 300 .venv/bin/python remote_ops.py >> /home/rchak007/.local/state/myTrading/remote_ops_cron.log 2>&1
```

`flock -n` skips if a previous run is still going; `timeout 300` stops a wedged
verb; `MAX_ROWS_PER_RUN = 5` already caps one cycle.

**Do not use `auth_url` / `auth_code` from the sheet until the `.env` defect
below is fixed.** They work in a shell where `.env` has been sourced, but under
cron `creds()` raises and `auth_url` — not wrapped in a try/except — crashes the
poll cycle *after* the row is marked `RUNNING`, stranding it. `token_status` is
unaffected.



### ✅ RESOLVED 2026-09-23 — in-process verbs can no longer kill the poller
`run_pyverb` now wraps its whole body: every exception becomes exit 1 plus the
message in column I, and the row reads `FAIL` instead of being stranded on
`RUNNING`. It also loads `.env` itself, so running `remote_ops.py` by hand
without sourcing it first no longer fails.

Reproduced before fixing — on a box without credentials, `auth_url` raised
`RuntimeError: missing in .env: app_key, app_secret, callback_url`, which under
the old code escaped `run_verb`, escaped `main()`, and killed the cycle after
the row was claimed. Verified after: exit 1, message returned, poller intact.

<details><summary>Original report</summary>

### 🐞 DEFECT — `auth_url` / `auth_code` verbs fail from the sheet
`remote_ops.py` has no `dotenv` import, and `schwab_auth.py` reads credentials
only from the environment. So `authorize_url()` and `install()` raise
`missing in .env` unless the service environment supplies them. Worse,
`auth_url` is **not** wrapped in `try/except` in `run_pyverb`, so the exception
escapes `run_verb` into `main()`, crashes the poll cycle *after* the row was
marked `RUNNING`, and strands that row forever (non-empty Status = "already
handled"). `token_status` is unaffected — `status()` reads only the token file.
**Half mitigated.** The cron entry does `set -a && . ./.env && set +a`, so the
credentials *are* in the environment when the poller runs — the "missing in
.env" half does not fire in practice. Running `remote_ops.py` by hand without
sourcing `.env` first still hits it.

**Still live:** `run_pyverb` has no `try/except`, so any exception escapes into
`main()`, kills the poll cycle *after* the row was marked `RUNNING`, and strands
that row forever. Small fix, and it protects the flow that matters most — the
refresh token expires every 7 days, and phone re-auth is the whole point of
these verbs. Confirmed relevant 2026-09-23, when the token expired and re-auth
had to be done over SSH instead.

*Fix:* wrap the body of `run_pyverb`, and load `.env` inside it as a belt.
</details>

### ✅ RESOLVED 2026-09-18 — `schwab_auth.py` now uses `tokens.db`
Both directions were wrong, not just `--status`. It read *and wrote*
`tokens.json`, which current schwabdev ignores entirely — so `--status`
reported on a dead file (causing a wrong "your token expired" call on
2026-09-14 while Schwab calls were succeeding), and `install()` would have
written a fresh re-auth into that same ignored file and reported success while
changing nothing. Fixed in `e9a866a`. Unblocks the sheet header in §4.

### 🐞 DEFECT (minor) — auth code leaks into the audit log on a typo
A mistyped verb (`auth_cod`) with a real redirect URL in column B is rejected,
and `audit(event="rejected", args=arg)` logs the URL in plaintext, because the
typo is not in `PY_VERBS` and so escapes `safe_arg()`. Codes are single-use and
short-lived, so this is minor.

### ✅ RESOLVED 2026-09-18 — both sheets are Editor, one service account
`mytrading-ops@mytrading-sheets.iam.gserviceaccount.com` has **Editor** on both
`myTrading-ops-pi1` and `myTrading-ORDERS-pi1`. Editor is required, not
convenient: with Viewer, `remote_ops` runs the verb and then fails every
write-back silently — three retries, an audited `writeback_failed`, and a row
that stays blank.

Chakravarti decided **not** to split into a second service account for the
orders sheet, contrary to `orderExecutionDesign` §6.8, now or later. Rationale
and the residual risk are recorded in `ordersSheetDesign-9-18-26.md` §12. Do not
re-raise it as a defect.

### ✅ ACCEPTED RISK — the repo is public, history is not being scrubbed
Confirmed public 2026-09-15. Before that date, history contains full account
numbers (`ReadMePi.md` since 2026-07-13) and a position dump with quantities and
cost basis (`scratch/`). Both are masked or untracked going forward as of
`831c899`, but the old blobs remain reachable.

Chakravarti's decision, 2026-09-15: **leave history as-is.** Scrubbing would
mean a force-push across Pi 1, Pi 2 and the Dell to remove data that is already
public. No live credential is exposed — `.env` was never committed, and the
`tokens.json.bak` blob holds January tokens against a 7-day TTL, dead and
useless without the app secret.

Also in history: a crypto position size, present only in `d7ff163`
(2026-09-15) and removed from the working tree in `5c90618`. Same
decision, same day — leave it.

Do not re-raise any of this at future audits. The residual risk is
Schwab-impersonation phishing, not account access.

### 💡 IDEA — `ls jobs` / `ls bots` verbs probably fail on Pi 1
`JOBS_REPO` and `BOTS_REPO` default to `~/github/jobMyTrading` and
`~/github/botsMyTrading`. Confirm Pi 1's layout or repoint the `DIRS` dict.

---

## 8. Done

Kept for history — what was fixed, and when.

**2026-09-28 — FIRST LIVE ORDER PLACED BY THE ENGINE**
`BUY 1 TSLA, GTC LIMIT $357.48` at Schwab, from a row typed into the Orders
tab. The full chain ran: read the tab → stamp a Row_ID → load 61 positions and
cash across 6 accounts → fetch the real daily close (357.45) → evaluate
`BELOW 400` → guards → derive a marketable limit from the live ask → Schwab
preview → `place_order`.

Decisions Chakravarti made that changed the design, all for the better:
- **No HMAC signing.** Requiring a laptop to sign each intent defeated the
  point of a phone-editable sheet. Sheet access implies the ability to cause
  TRADES, not to move money out — bounded, and accepted deliberately. Replaced
  with guards that read the real account (oversell, insufficient cash, unknown
  ticker), which catch the likelier failure anyway: a mis-typed cell.
- **No dollar caps.** A fixed ceiling blocks legitimate trades and was never
  what caught a typo. The account's own limits — shares held, free cash — scale
  with the portfolio. Only a submissions-per-day cap remains, because a runaway
  loop is the one failure no other guard can see.
- **GTC LIMIT, never DAY or MARKET.** A GTC market order is a contradiction.
- **The limit is derived, not typed.** "Buy when it closes below 400" says
  nothing about what to pay; the answer is whatever the market is asking when
  the order goes in. Blank `Limit_Price` is now normal.
- **Only close-triggered orders belong in the sheet.** Anything Schwab can
  express as a resting order goes straight to Schwab.

Bugs found and fixed along the way, several only visible because the engine was
run end to end:
- `price_history` silently returned FRIDAY's bar without an explicit `endDate`
  — the engine would have traded on a close that was a day and $15 stale.
- Daily bars are stamped midnight ET, so local-time conversion read every bar
  as the previous day.
- Staleness was measured in calendar days, so any long weekend looked like a
  dead feed.
- `stamp_row_ids` recycled a Row_ID the ledger had already marked terminal, so
  a "new" row was skipped as history — silently, which read as the engine
  ignoring a live order.
- `SchwabClient.get_client()` assigned `self._client` but never read it, so
  every caller built a fresh client with its own auth round trip. One cycle
  created five. Fixed in the shared helper, so every job benefits.
- The method is `place_order`, not `order_place`. `preview_order` also exists
  and now backs the dry run with real server-side validation.

**Still open before trusting it unattended:** the cron is not added, no
`Expires_On` handling has been exercised, and a filled order does not yet
reconcile back into the sheet.

**2026-09-24 — live prices everywhere, and the ticker list caught up**
- **`Current Price` was never current.** `data/stocks.fetch_current_price()`
  read Yahoo's `regularMarketPrice`, the *regular session* price, so after the
  close it simply repeated `Last Close` — AAPL 337.02/337.02. Now one Schwab
  `quotes` call for all 133 tickers, real-time and extended-hours aware, which
  also replaces 133 sequential HTTP requests with one (`4693360`). Asked for
  long ago and never fixed until the cause was found.
- Price logic centralised in `schwab_quotes.py` so the Dashboard and
  `stocks_signals.csv` cannot disagree about what "current price" means.
- **Newest block wins.** Preferring `quote` gave the stale close after hours
  (AMD 614.61 vs the 608.00 overnight print); preferring `extended` would be
  wrong mid-session. It compares `tradeTime`/`quoteTime` (`8a5605e`).
- `orders_sheet_prices.py` added — one quotes call, two columns, seconds not
  minutes, so prices refresh every 5 min instead of every 35 (`0d644d6`). Cron
  added 2026-09-24. Sheet-only: no files, no git.
- The full job now fills `Live_Price` itself, rather than blanking it and
  waiting for the updater (`9b6955c`).
- Dashboard tickers link to the saved TradingView layout (`7a74a4e`), styled
  blue so they read as links (`8a5605e`).
- **`ticker_audit.py`** found 9 holdings absent from `STOCK_TICKERS` — they had
  no RSI, no Supertrend and no exit signal, while the Dashboard showed them
  because it reads Schwab directly. Seven added; CALA and VYGVQ left out as
  bankrupt (`edea77a`, `da254df`).
- **`run_pyverb` can no longer kill the poller** (`9dc0586`). Only `auth_code`
  had a try/except; any other verb's exception escaped into `main()`, killed
  the cycle *after* the row was stamped `RUNNING`, and stranded it forever.
- `token_watch.py` added (`b1e114b`) — emails before the token dies, with the
  authorize link in the message. Awaiting SMTP credentials.
- **Measured:** an early re-auth grants a *full fresh 7 days*, not one extra
  day — `expires = refresh_issued + TTL` and `install()` restamps the issue
  time. So re-authing on day 5 or 6 removes the expiry problem entirely.

**2026-09-19 — Orders sheet phase 1 live, and Pi 2 can read it**
- `Dashboard` tab built: one block per ticker, positions and live Schwab orders
  together, read-only by construction (`3fab4f2`). Documented in
  `ordersSheetDesign` §11c.
- **Defect fixed** — a single `NaN` blanked the entire tab. Google rejects the
  whole batch on one non-compliant float, and order legs are full of them (a
  stop has no `Limit_Price`, a limit has no `Stop_Price`). `_put()` had always
  scrubbed; the dashboard path was the one place it was missed. Both now share
  `_scrub()` (`d1c253b`).
- **Defect fixed** — `Free_To_Deploy` was exactly doubled ($77,168 vs $38,584):
  `acct_key("TOTAL")` returns `"TAL"`, matching nothing, so the TOTAL row was
  counted as a seventh account. Now the raw value is tested before masking
  (`c109e8d`). Verified on Pi 1: `available $38,584.19`.
- **Defect fixed** — the unprotected-holdings warning listed rows while the
  header counted uniques. Both count uniques now (`c109e8d`).
- Timestamps moved to **Pacific** with `%Z` in both the job log and the sheet.
  The job had printed UTC while the sheet used the Pi's own timezone — two
  clocks, neither matching the market hours or cron schedule they are read
  against (`d1c253b`).
- **Pi 2 got read-only Sheets access** — `mytrading-reader@…`, Viewer on both
  sheets, key at `~/.config/myTrading/gsheets-reader.json`. Documented in
  `googleDriveSheetsAccess` §3.5 and `ordersSheetDesign` §12.
- **Measured:** a full `jobStocksSignals.py` cycle takes **~9-10 minutes**
  (Friday's 16:50 cron run finished 16:59). Cron fires `:15` and `:50`, so the
  narrow gap is 25 minutes — comfortable, but the `timeout` is set to 40, which
  is longer than that gap. See §7.

**2026-09-19 — seeding without SSH**
- `seed` and `reserves` verbs added to the ops sheet (`4362bcd`). The ledger
  stays authoritative; the sheet carries intent only.
- `PY_VERBS` became `(needs_arg, sensitive)`. One boolean had been doing both
  jobs — fine while they coincided, but it would have **redacted every seed
  amount from the audit log**, the opposite of what a money verb needs.
  Redaction now defaults to on and must be opted out of; a malformed entry is
  treated as sensitive.
- First real reserve seeded: `171/MU` $7,606.68, `TOTAL_CAPITAL`, target
  $7,968.10 (= $10,000 goal less the $2,031.90 held unfenced in `885`).

**2026-09-14 — RSI was not RSI**
- `core/indicators.compute_rsi` averaged gains/losses with a SIMPLE moving
  average rather than Wilder's RMA. That is a different indicator (Cutler's
  RSI) and reads far too low after a decline. CRDO showed **20.9** in
  `beth_funds.csv` against **~30.8 on both TradingView and Yahoo daily** —
  measured 11–17 points of divergence on a comparable series.
- The same file's `compute_most_rsi()` had always used the correct RMA, so
  `RSI` and `MOST_RSI` in one CSV were computed by two different definitions.
- Affects `signal_combined` (BUY requires RSI > 50) and therefore the
  `Combined Signal` / `Full Combined` columns. Does **not** affect
  `SIGNAL-Super-MOST-ADXR`, which uses only Supertrend/MOST/ADXR.
- **Deliberately NOT changed:** `backtest_strategies.py:454-455` keeps the old
  simple-mean formula in `run_backtest_mean_reversion_rsi`. Chakravarti's call,
  2026-09-14 — that strategy has been tuned against it and changing the formula
  would move every historical result. So backtest and live RSI now use
  different definitions **on purpose**; do not "fix" it without asking.

**2026-09-08 — Schwab P&L pipeline made to run**
- Fixed `schwab_client.py` for current schwabdev: tokens live in
  `~/.schwabdev/tokens.db`, not `tokens.json`; the `tokens_file` kwarg no
  longer exists (`9a959c8`)
- Fixed `txn_cache.py` for the current API: `account_linked()` →
  `linked_accounts()`; `types` is a comma-joined **string**, not a list; five
  type names now rejected as invalid enums (`4431c0b`)
- Added `probe_schwab_api.py` — measures the max date window (364 days) and
  which `types` values are valid, instead of guessing (`5c371b8`)
- Added `ticker_report.py` — per-ticker transaction listing with running
  position, for validating against Schwab (`49c35f1`)
- Rewrote `schwabAPI/README.MD`, which was two generations stale and pointed at
  a file that does not exist (`2b4222b`)
- **First successful full history pull: 5,816 transactions, six accounts**

**2026-09-07 — Schwab re-auth from the phone**
- Added `token_status` / `auth_url` / `auth_code` in-process verbs to
  `remote_ops.py`, with the pasted code burned from the sheet cell after use
  (`c5e714c`)
- Redacted free-form arguments from the audit log by rule rather than by verb
  name, so future `PY_VERBS` entries are covered automatically — the code was
  previously written to the audit log in plaintext, twice, despite being
  scrubbed from the sheet (`c5e714c`)
- Fixed `--dry-run`, which reported the new verbs as `WOULD REJECT` (`c5e714c`)
- Wrote `Documentation/remoteOpsGuide-9-7-26.md` (`e7b5114`)
- Recorded `Documentation/orderExecutionDesign-9-7-26.md` (`ad8f5f6`)
- Untracked `tokens.json.bak`: `.gitignore` had covered it since line 66, but
  gitignore has no effect on an already-tracked file, and `schwab_auth.py`
  rotates a live token into that exact path on every re-auth (`b7febe8`)

---

## 9. Supply-chain defence for Pi 1

### 💡 OPEN — a guard that inspects code BEFORE Pi 1 runs it

Chakravarti, 2026-11-08: *"What if malicious code comes in? ... i need you to
develop a program that guards against any program that could take my .env
keys etc, or code any schwab to transfer money out. or my Crypto ... So it
will run standalone in pi1 only and cant be re-written."*

**The trust boundary is real and I am inside it.** Pi 2 writes code, he runs
`git_pull`, Pi 1 executes it with the brokerage credentials. There is no
review step. The honest list of what could put bad code on that path:

- **My mistakes.** Not hypothetical: on 2026-11-03 a guard I wrote refused to
  value a ticker and the retry path then restored the rejected number anyway.
  Same week, `tail_log stocks` pointed at a file nothing writes.
- **Prompt injection.** I read the ops sheet, EDGAR, web pages and Schwab
  responses. Text from any of those can try to steer what I write next.
- **A compromised GitHub account or Pi 2.**

**A SCANNER ALONE CANNOT DO THIS.** Deciding what arbitrary Python will do is
undecidable, and `getattr(__import__('o'+'s'), 'system')` defeats pattern
matching. Anything sold as "scans for malicious code" is a speed bump. The
controls that actually hold are the ones that do not depend on understanding
the code:

**Layer 1 — egress allowlist (strongest single control, simplest to build).**
nftables on Pi 1 permitting outbound only to `api.schwabapi.com`,
`sheets.googleapis.com`, `data.sec.gov`, `query*.finance.yahoo.com` and the
package mirror. Exfiltrating `.env` requires reaching an attacker's host; if
that packet cannot leave, the secret cannot either — whatever the code says.

**Layer 2 — least privilege.** `.env` and `tokens.json` readable only by the
user that trades. The guard runs as a DIFFERENT user that can read the repo
and cannot read the secrets, so a compromised guard leaks nothing and
compromised trading code cannot rewrite the guard.
*Check and record: the Schwab Trader API appears to have no money-movement
endpoint at all — trading only. If true, "transfer money out" is not
reachable through that token and the crypto wallets are the real exposure.*

**Layer 3 — verified provenance.** Pi 1 verifies a GPG signature on HEAD
before fast-forwarding. Stops a GitHub-account compromise; does not stop a
compromised Pi 2.

**Layer 4 — diff review, not repo scan.** `git fetch` into a temp clone,
diff `old..new`, and inspect ONLY what changed. High-signal patterns:
`eval`/`exec`/`compile`, dynamic `__import__`, base64/hex decode feeding
`exec`, `subprocess`/`os.system`, new network destinations, reads of `.env`
or `tokens.json`, writes outside the repo, and any change to crontab,
systemd units, ssh keys or the guard itself. Shell scripts get their own
rules: `curl … | bash`, `/dev/tcp`, `nc`, `chmod +x` on a download.
Not clean → quarantine, email the diff, wait for an explicit approval verb.

**Layer 5 — the guard lives outside this repo.** His instinct is right. But
kept nowhere it can never be fixed either: a SEPARATE private repo Pi 1 does
not auto-pull, updated by hand.

**The part I cannot be the only check on:** a guard I wrote is one I could in
principle subvert. Layers 1 and 2 must be built and verified by him (or
reviewed by something that is not me), because they are the ones that hold
even if the guard is wrong.

**Also to inventory:** every `.sh` in the repo, every crontab line on Pi 1,
and `benter_refresh.sh` — currently the only shell script the scheduler runs.

Open until all five layers exist and a deliberately bad commit has been
caught by a drill.

### 💡 OPEN — EDGAR cannot read foreign filers (20-F)

`core/edgar.py` filters to `form == "10-K"`. Foreign private issuers file a
**20-F** instead, so the reader returns ZERO years for them and the model
silently falls back to yfinance's four — which is the sample size that
produced every calibration error we have had.

TSM is the case in the book: four years of history gave an OracleValue of
**26x the share price**, so the sanity guard refused it and TSM carries no
fair value at all. Its FINANCIALS are fine (PE 25.7, PEG 0.71, five-year
margin 42.0%) now that a refusal keeps the row; it is only the valuation
that is missing, and it is missing for a reason we can fix rather than a
limit of the data.

Fix: accept `20-F` alongside `10-K` in `_concept()`, and check the fiscal
period filter still holds — a 20-F uses the same XBRL tags but the
submission shape differs. Worth auditing which other holdings are foreign
filers at the same time.


---

## 10. Options — covered calls and cash-secured puts

Built 2026-11-17 (`6460283`): `option_chain.py`, `options_sheet.py`, the
OPTIONS tab, and the `options` / `cc` / `csp` verbs. 44 tests.

### ❓ UNVERIFIED — Schwab option chains have never been called from here

Nothing in this repo has ever hit a Schwab **market-data** endpoint. Every
existing call is accounts, positions, orders or transactions. So
`option_chain.fetch_chain()` is written against the documented shape of
`/marketdata/v1/chains` and has run only against fixtures.

Three things could be wrong, in rising order of annoyance:

1. **Method name.** `_call_chain()` already probes `option_chains`,
   `option_chain`, `optionChains` and `chains` with two kwarg shapes, and
   raises a named error rather than failing quietly. Cheap to fix.
2. **Entitlement.** Option chains may need a market-data agreement accepted
   on the developer app, separate from trading. That is a checkbox on
   developer.schwab.com, not a code change — but it is not something Pi 2
   can test or Pi 1 can fix unattended.
3. **Units.** The code expects `volatility` as a percent (48.3, not 0.483)
   and `-999.0` for a missing greek. If IV comes back as a decimal the
   column reads wrong by 100x — and wrong by exactly 100x is the kind of
   error that looks like a different ticker rather than a bug.

Verify by running the `options` verb on Pi 1 once and reading the log. It
names which of the three failed.

### 💡 IDEA — yfinance as the fallback source

`yfinance==1.7.0` returns full chains (every expiry, every strike, bid/ask,
open interest, volume, IV, inTheMoney) for free with no token — but **no
greeks**. Delta is computable from its IV with Black-Scholes and looks sound
near the money; checked 2026-11-17 on MSTR 12/18, the ladder was monotone
and sensible from Δ0.58 down to Δ0.13.

It falls apart in the tail. A strike whose last trade is four days old
produces a nonsense IV (MSTR 11/27 $30C showed 283%) and therefore a nonsense
delta. The existing liquidity filter (OI ≥ 10, spread ≤ ⅓ of mid) discards
most of those already.

Worth building because the OPTIONS tab inherits the dependency that killed
three tabs this week: an expired Schwab token. If it is built, yfinance rows
must be labelled in `Src` and their greeks marked as computed — never
silently mixed with Schwab's, because a second source that disagrees by a few
cents on every row is a reconciliation job every time you look at the tab.

Becomes the primary plan, not the fallback, if §10's entitlement question
turns out badly.

### 🐞 GAP — SoFi positions are typed, and nothing verifies them

The OPTIONS tab's manual rows are the only numbers in this system with no
second source. `covered_text()` deliberately refuses to call a hand-typed
short call NAKED, because Schwab cannot see SoFi shares and crying wolf there
would train the flag to be ignored on the Schwab rows where it is real. That
is the right call, but it leaves a genuinely naked SoFi call invisible.

No fix proposed. SoFi has no API worth the name. Noted so it is a known
limit rather than a surprise.

---

## 11. SATY — moved to its own file

All Saty open items (SPX 0DTE bots, swing read, market internals, questions
for the mentor) now live in **`Documentation/SATY/SATY-OPEN-ITEMS.md`** (moved
2026-12-11). Knowledge and glossary: `Documentation/SATY/SATY-KNOWLEDGE.md`.
