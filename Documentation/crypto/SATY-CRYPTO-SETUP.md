# Setting up a Saty Multiday crypto bot on Hyperliquid (step by step)

How the bots trade, plus the dated log of changes: [SATY-CRYPTO-HYPERLIQUID.md](SATY-CRYPTO-HYPERLIQUID.md). Hyperliquid details: [HYPERLIQUID.md](HYPERLIQUID.md).
Code: `saty_crypto.py` (rules and paper), `saty_crypto_live.py` (real orders), `remote_ops.py`
(the `crypto_saty` verb). Coins supported now: **VIRTUAL, BTC, ETH, ZEC**.

Every step is an **ops verb** typed in the ops sheet. You never log in to Pi 1.
The **verb** is `crypto_saty`; the **argument** is everything after it, in one cell, with the
coin first. For example, the argument `ZEC keyenv bot` is a single cell. Leaving out the coin means VIRTUAL.

Rules that always apply:
- Wallet addresses and keys never go in the repo, the notes or an email. An address lives only in the Pi 1 config.
- Never paste a private key anywhere. The bot uses keys that are already encrypted in Pi 1's `.env`.
- Each coin has its **own** Hyperliquid account. You control the risk by how much USDC you put in it.

## 0. Before you start: fund the account
1. Move USDC from Base to Arbitrum (for example, with deBridge).
2. On app.hyperliquid.xyz, connect that wallet and deposit the USDC from Arbitrum.
3. A **unified** account shows a single USDC balance ("Avail. to Trade"). That's fine; the bot sizes from it.

## 1. Pull the code
| Verb | Argument | Why |
|---|---|---|
| `git_pull` | | get the latest code on Pi 1 |
| `verbs_doc` | | refresh the verbs tab |
| `pip_upgrade` | `hyperliquid-python-sdk` | only the first time (needs SDK 0.24.1 or later) |

The paper bot starts running every hour for every coin straight after the pull. It places no orders.

## 2. Point the coin at its account
| Argument | Notes |
|---|---|
| `ZEC 0x…` (or `ZEC account 0x…`) | the Hyperliquid account for that coin; stored on Pi 1 only |

## 3. Pick the signing key
First, find out whether Pi 1 already has the key for that address:

| Argument | Result |
|---|---|
| `find 0x…` | `MATCH: .env NAME (bot_registry assets: …)`, or `no key on Pi 1` |

Then use one of these:

| Case | Argument |
|---|---|
| The address belongs to a `bots/bot.py` wallet (the usual case) | `ZEC keyenv bot` (or `ZEC keyenv bot ASSET` if the registry asset has a different name) |
| A `.env` variable whose name you know | `ZEC keyenv NAME` |
| No key on Pi 1 | `ZEC newkey`. It makes a trade-only API wallet on Pi 1 and prints only its address; approve that address at app.hyperliquid.xyz/API |

**Skipping this step leaves the coin with no key**, so `check` says NOT READY.

## 4. Check (places no order)
Argument: `ZEC check`. What a good result looks like:

| Line | Good |
|---|---|
| `armed:` | `no` (you arm it in step 6) |
| `account: …XXXX  key: .env NAME  max per trade: $600` | the last 4 characters of the account, and the key name |
| `SDK:` | `installed` |
| `API wallet key:` | `decrypts OK` |
| `key:` | `the account's OWN wallet key … OK`, or `agent approved` |
| `Trading balance … -> next trade ~$…` | about 95% of the balance, capped at `max` |
| `<COIN> position now:` | **`0.0`**. Anything else, see step 5 |

## 5. A position you opened by hand: close it, or adopt it
The bot manages **only positions it opened itself**. If it finds another position on that coin,
it leaves that position alone: it sells no parts, places no 48 EMA (Exponential Moving Average) stop,
and opens no new entries until the position is gone. It never fights a manual trade.
- Close it yourself in the app, **or**
- Argument `ZEC flat`, which closes it with a reduce-only order.
- **Or hand it to the bot:** the argument `ZEC adopt`. This places no order. It works only if the paper bot
  holds the SAME side this week (`crypto_saty ZEC` shows the paper position); otherwise it refuses and explains why.
  After that, the bot sells the parts the signal still has left and closes the rest on the paper exit, but only while armed.

## 6. Arm the bot
| Argument | What it does |
|---|---|
| `ZEC live_on` | arm it. This is refused unless `check` shows no NOT or MISSING line |
| `ZEC max 300` | optional: cap each trade in dollars (the default is 600) |

Once armed, a **new** signal entry opens a real trade. If the signal already holds a side (it started before
you armed), live joins it the next time price crosses that side's trigger again, with the parts still left.
The first live trade can be hours or days away.

## 7. Watch it
- **Email:** ONE for all the live coins, `[from SATY TRADING - CRYPTO LIVE] week YYYY-Www`. It shows a table
  per coin, with the total, and "What happened". It comes when there's news, and at 6 AM PT every day.
- **P&L sheet SATY-CRYPTO-TRADES** (one-time setup):
  1. In Drive, in your SATY folder, make a folder **SATY-CRYPTO-TRADES** and a new Google Sheet in it, with the same name.
  2. Share the sheet (**Editor**) with the same service account as SATY-BOT-JOURNAL.
  3. Verb `saty_trades`, argument `crypto <the sheet's link>`. This saves the ID on Pi 1 and fills it at once.
  It gets a LIVE tab and a PAPER tab, each with totals, win %, this and last month, a table by coin, and monthly totals.
  It is rewritten every hour at :10 from Pi 1's files, so don't type in rows 7+.
- **Journal:** SATY-BOT-JOURNAL, tab `CRYPTO ZEC YYYY-MM` (one row an hour, plus events and LIVE lines).
- **Verbs:** the argument `ZEC` gives the status. A fully blank argument gives the status of every coin.
  Logs: `tail_log satyzec` (also `satycrypto` for VIRTUAL, `satybtc` and `satyeth`); the email: `satymail`; the sheet: `satytrades`.

## 8. Stop
| Argument | What it does |
|---|---|
| `ZEC live_off` | no new orders. **An open position stays open** |
| `ZEC flat` | close the live position now |
| `ZEC off` / `ZEC on` | stop or resume the hourly paper runs |

## Adding a new coin (a code change on Pi 2)
1. Check that Hyperliquid has the perp: `POST https://api.hyperliquid.xyz/info {"type":"meta"}`.
2. Add the coin to `COINS` in `saty_crypto.py`, and to `CRYPTO_COINS`, `CRYPTO_LOG_KEY` and `LOGS` in `remote_ops.py`.
3. Add it to the `crypto_saty` and `tail_log` VERB_DOCS rows, and to the autostart test in `test_saty_crypto.py`.
4. Run the tests, scan for emails and addresses, then push. On Pi 1 run `git_pull`, then `verbs_doc`, then steps 2 to 6 above.

## Problems seen so far
| Symptom | Cause and fix |
|---|---|
| `crypto_saty 0x…` FAIL | this was fixed: a bare address is accepted now |
| `.env var HL_API_KEY_ENCRYPTED is empty or missing` | step 3 was skipped. Run `keyenv bot` or `newkey` |
| Perps value $0.00 with USDC in the app | a unified account. The bot sizes from the free USDC (fixed) |
| `too small` in the log | the balance is under $30, or `max` is too low |
| Position not managed | it was opened by hand. Run `adopt` or `flat` (see step 5) |
