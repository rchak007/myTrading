# SATY Multiday on Hyperliquid — VIRTUAL, BTC, ETH, ZEC (running notes)

**Setting up a coin, step by step:** [SATY-CRYPTO-SETUP.md](SATY-CRYPTO-SETUP.md). **How we use Hyperliquid** (accounts, keys, API, risks): [HYPERLIQUID.md](HYPERLIQUID.md).
The newest entries go at the top of the log. Code: `saty_crypto.py` (rules and paper),
`saty_crypto_live.py` (real orders, OFF unless armed), `remote_ops.py` (the
`crypto_saty` verb and the hourly start). Tests: `test_saty_crypto.py`.

## What it is
- **Mode:** Saty Multiday. Weekly ATR(14) levels on last week's close, read on a
  **1-hour chart** (Videos 16 and 24). The crypto week runs from Monday 00:00 UTC, which is 4 PM PT Sunday
  (our framing; Hyperliquid's daily bars start at 00:00 UTC). It uses all of the daily
  history, because Wilder's ATR changes with a short history.
- **Market:** the Hyperliquid **VIRTUAL perp** at 1x isolated (the market allows up to 5x).
- **Entry:** a 1-hour close past the trigger (23.6%), with the Pivot Ribbon
  stacked that way for 3 bars and price not already at 61.8%. The CALL side
  opens a **long**; the PUT side opens a **short**. After an exit, it re-arms only once price closes back inside the box.
- **Exits (QUARTERS since 2027-01-01):** ¼ at 50%, ¼ at 61.8%, ¼ at ±1 ATR, and the last ¼ is a
  **runner** with no target. The only stop is a 1-hour close through the 48 EMA, which moves with the EMA
  every hour and sells everything still open. A trade opened before the change keeps its thirds. **A new week does not close a trade**
  (since 2027-01-01): the trade keeps the levels of the week it started in and runs until the 48 EMA stop.
- **Runs:** every hour, 24/7, at :03 past the hour, from the ops poller on Pi 1. A missed hour is
  caught up the next hour.
- **The bot's signal** (what `saty_crypto.py` computes each hour) decides the trades. For a coin that
  isn't armed, it is only tracked, on $1,000 a trade. Fees are counted (0.045% per side); **funding is not**.
- **Live:** after each run, the Hyperliquid account is made to match the paper position.
  - A NEW entry on the newest bar opens a position. An older entry is never chased, but live JOINS a held signal
    when the newest bar closes past its trigger again after a close back inside the box (`recross`).
  - Each part (¼) is a reduce-only sale; the exit is a reduce-only close.
  - Size: 95% of the **Perps** account value (on a unified account, the free USDC), capped at `max_usd` (default $600).
  - A position the bot didn't open is left alone.

## Where to look
- **Email:** ONE for all coins, `[from SATY TRADING - CRYPTO LIVE] week YYYY-Www`, one thread per week.
  It is sent when a live coin has news, and as a 6 AM PT daily summary (the log is `tail_log satymail`).
- **Trades and P&L:** the Google Sheet SATY-CRYPTO-TRADES. The LIVE tab holds the real trades; the PAPER tab
  holds the coins that aren't live. It is rewritten every hour at :10 (`saty_trades`).
- Journal: SATY-BOT-JOURNAL, tab **CRYPTO VIRTUAL YYYY-MM**, with one row every hour, plus events and LIVE lines.
- Verbs: `crypto_saty` (status), `crypto_saty check`, `tail_log satycrypto`.

## Verbs (`crypto_saty <argument>`)
| Argument | What it does |
|---|---|
| blank | status: paper position, closed P&L, live position, last log lines |
| `check` | SDK, key, approval, Perps and Spot balance. **No order.** |
| `live_on` / `live_off` | arm / disarm. `live_off` does not close a position. |
| `flat` | close the live position now |
| `adopt` | hand a position you opened by hand to the bot (no order; only if paper holds the same side) |
| `max 600` | cap per trade in dollars |
| `account 0x…` (or a bare address) | the Hyperliquid account; stored on Pi 1 only |
| `keyenv bot` | sign with the Base VIRTUAL bot's own wallet key (from `.env`, as `bots/bot.py` does) |
| `newkey` | instead: make a trade-only API wallet key ON Pi 1 and print only its address |
| `run`, `off`, `on` | one run now, or stop / resume the hourly runs |

## Log
- **2027-01-01 PT**: **No more new-week close** (the user: "let it close only when it breaks the 48 EMA"). An open
  trade carries into the next week, keeps its own week's 50% / 61.8% / ±1 ATR levels for the sells left, and only
  the 48 EMA close ends it. Trades saved before this pick up their levels on the next run of their own week.
- **2027-01-01 PT**: **Quarters and a runner** (the user's rule): sell ¼ at 50%, ¼ at 61.8%, ¼ at ±1 ATR, and let
  the last ¼ run with the 48 EMA close as its only stop (and the new-week close). Before this, the last third was
  sold at ±1 ATR. A position already open keeps its 3 parts (`units` missing = 3); new ones have `units: 4`.
  The CALL/PUT trigger entry is unchanged.
- **2027-01-01 PT**: **Live now joins a signal it missed.** VIRTUAL's signal went SHORT on 12-31 at 8 AM PT, before
  live was armed (2 PM), so live stayed flat. Price then closed back above the PUT trigger (0.2864) and crossed below
  again at 10 AM PT today. The user: it should have taken this. New rule: when the signal already holds a side and the
  newest hour closes past that side's trigger again (after a close back inside the box), live opens that side,
  split into the parts still left, and follows the signal from there. On these prices it would have joined on
  12-31 at 3 PM PT. The 48 EMA stop still applies.
- **2026-12-31 PT**: Both trade sheets are set up and syncing. **The SATY-0DTE-TRADES LIVE tab now comes from Schwab's own
  fills** (`trade_history.csv` on Pi 1), so manual trades count too. Who = bot, MANUAL or "bot + by hand". There is
  one row per round trip, and an exercised option includes its stock result (the shares at the strike, then the later sale).
- **2026-12-31 ~17:30 PT**: The user closed the hand-opened ZEC long with `crypto_saty ZEC flat`. `adopt` wasn't possible,
  because the bot's ZEC signal had already exited at +1 ATR, and price was at the 48 EMA. ZEC is armed and flat, and
  the bot takes the next new setup itself.
- **2026-12-31 PT**: **One email, live P&L and a trades sheet.**
  - **ONE combined HTML email** for all the live coins replaces the per-coin emails. Its subject is
    `[from SATY TRADING - CRYPTO LIVE] week YYYY-Www`, in one thread per week. It has a table per coin
    (price, live position, the bot's signal, this week's levels, week P&L and all live P&L), plus a total
    and "What happened". It is sent at :08 past the hour when a live coin had news, and every morning at 6 AM PT
    as a summary. Coins that aren't live get one grey line.
  - **Live P&L comes from the real fills:** the entry and each exit's average price from Hyperliquid, fees in,
    funding not counted. `crypto_saty ZEC` shows the LIVE P&L.
  - **No "paper" wording for armed coins:** the email, status, live lines and `adopt` all say "bot signal".
  - **SATY-CRYPTO-TRADES** (Google Sheet): see `saty_trades` in [SATY-CRYPTO-SETUP.md](SATY-CRYPTO-SETUP.md).
- **2026-12-31 PT**: **`adopt` added** (`crypto_saty ZEC adopt`). It hands a position opened by hand to the bot
  without placing an order, and only if the paper bot holds the same side. From then on the bot sells the thirds
  paper still has left and closes the rest on the paper exit. It refuses if paper is flat or on the other side.
  ZEC is armed and holds a hand-opened long, which stays left alone until it is adopted.
- **2026-12-31 18:10 PT**: **ZEC set up**: account, key, and `check` all OK (own wallet key, SDK, balance). **Not armed yet.**
  A ZEC long was opened BY HAND before the bot was armed. The bot treats it as not its own, so it is left
  alone and no new ZEC entries happen until it is closed. An `adopt` argument was offered so the bot could
  manage it; that needs the user's yes. The crypto docs now have their own folder, `Documentation/crypto/`: a setup guide, `HYPERLIQUID.md` and a README.
- **2026-12-31 PT**: **ZEC added** (the Hyperliquid ZEC perp allows up to 10x; the bot uses 1x). It uses its own account, and the key
  is the ZEC bot's `.env` wallet key, found by `crypto_saty find`. Setup: `ZEC <address>`, `ZEC keyenv bot`, `ZEC check`,
  `ZEC live_on`. Log: `satyzec`. Journal tab: `CRYPTO ZEC …`. The weekly levels compute (prev close 795.15, ATR 232.7).
- **2026-12-31 16:45 PT**: **BTC and ETH added**, each with its OWN Hyperliquid account and key.
  Put the coin first in the verb: `crypto_saty BTC check`. No coin means VIRTUAL; a fully blank
  argument shows the status of all three. The paper bots run hourly for all three at once; live is
  armed per coin. Logs: `satybtc`, `satyeth`. Journal tabs: `CRYPTO BTC …`, `CRYPTO ETH …`.
  New: `crypto_saty find 0x…` reports which `.env` wallet key on Pi 1 belongs to an address
  (names only). Setting up a coin: `BTC <address>`, then `find <address>` or `BTC keyenv bot <ASSET>`,
  then `BTC check`, then `BTC live_on`.
- **2026-12-31 14:15 PT**: the account is **unified**, with one USDC balance (the app shows it as "Avail. to Trade")
  and no Spot/Perps split, so the perps value read $0. Fix: when the perps value is under $1,
  the bot sizes from the free USDC. Next trade is about 95% of that, under the $600 cap.
- **2026-12-31 14:00 PT**: **LIVE ARMED.** `check`: the SDK (0.24.1) is installed, the key is the wallet's own
  key (the Base bot's), and it decrypts OK. **The Perps account value was $0.00**, because the deposit
  wasn't in Perps yet. Until it is, an entry stops with "too small" and sends no order.
  Added the Spot USDC balance to `check`.
- **2026-12-31**: the paper bot opened a SHORT at 0.28237 (16:00 UTC) before live was armed. Live
  won't chase it, so the first live trade is the next NEW entry.
- **2026-12-31**: built it. A replay of 2026-11-03 to 12-31 gave 10 closed paper trades and **+$246 on $1,000**.
  Mostly shorts, while VIRTUAL fell from 0.60 to 0.28. Fills were idealized, with no funding.
- **2026-12-31**: the user chose Multiday on the 1-hour chart, 1x long and short, and moved USDC from Base to
  Hyperliquid through Arbitrum.

## Open items
- **The Base VIRTUAL bot (`bots/bot.py`) is still running** on the same wallet. A verb to switch it
  off and sell its VIRTUAL to USDC is not built yet.
- **The HYPE spot bot may be broken since 2026-11-08.** The repo's `hyperliquid.py` (the dashboard) has the
  SDK's name, so `bots/bot.py` probably can't import the SDK. Not fixed; waiting on the user's OK.
- Funding isn't in the P&L yet.
- Hyperliquid's terms restrict US persons (raised 2026-12-30; the user's decision).
