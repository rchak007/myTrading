# Hyperliquid: how we use it

Hyperliquid is a crypto exchange that runs on its own chain. It has spot markets and perpetual futures
("perps"). We use it in two places:

| What | Code | Market | Status |
|---|---|---|---|
| **Saty Multiday bots** (VIRTUAL, BTC, ETH, ZEC) | `saty_crypto.py`, `saty_crypto_live.py` | **perps**, 1x isolated, long and short | live per coin once armed (started 2026-12-31) |
| **HYPE spot bot** (Supertrend trend bot) | `bots/bot.py` → `core/execution/hyperliquid_hl.py` | spot HYPE/USDC, long only | may be broken since 2026-11-08 (see below) |

Setup steps: [SATY-CRYPTO-SETUP.md](SATY-CRYPTO-SETUP.md). How the Saty bots trade, plus the change log:
[SATY-CRYPTO-HYPERLIQUID.md](SATY-CRYPTO-HYPERLIQUID.md).

## Accounts and money
- **One Hyperliquid account per coin.** The account is an ordinary EVM (Ethereum-style) wallet address.
  Each Saty coin uses the same wallet as that coin's `bots/bot.py` bot.
- **Funding path:** USDC on Base → bridge to USDC on Arbitrum (for example, deBridge) → deposit on app.hyperliquid.xyz.
- **Unified account:** our accounts show a single USDC balance ("Avail. to Trade") with no Spot/Perps split.
  There, the perps `accountValue` reads **0**, so the bot sizes from the **free spot USDC** (total − hold).
- **Sizing:** 95% of the trading balance, capped at `max_usd` (default $600). Below $30 the bot refuses ("too small").
  You control the risk by how much USDC you deposit.

## Keys
- **Own wallet key (what we use):** the key already in Pi 1's `.env`, encrypted with Fernet
  (`/etc/myTrading/bot.key`), named by `wallet_env` in `bot_registry.json`. `crypto_saty <COIN> keyenv bot` picks it up.
  If the signing wallet is the account itself, Hyperliquid needs no approval.
- **API (agent) wallet (the alternative):** `crypto_saty <COIN> newkey` makes a key on Pi 1 (encrypted, file mode 0600,
  never shown) and prints only its address. You approve it at app.hyperliquid.xyz/API. It can trade but can't withdraw.
  `check` confirms the approval through the info API's `userRole`.
- `crypto_saty find <address>` tells you which `.env` key on Pi 1 belongs to an address (names only).
- Config per coin lives on Pi 1: `~/.config/myTrading/saty_crypto.json` (VIRTUAL) and `saty_crypto_<COIN>.json`
  (account, key_env, max_usd). It is never in the repo.

## API and SDK
- **Prices and levels (public, no key):** `POST https://api.hyperliquid.xyz/info`
  - `candleSnapshot`: 1-hour and daily bars. Daily bars start at **00:00 UTC**. Only closed bars are used.
  - `meta`: the perp list. Size decimals and max leverage per coin (VIRTUAL 1 / 5x, ZEC 2 / 10x).
  - `clearinghouseState` (perps value and positions), `spotClearinghouseState` (USDC), `userRole` (agent approval).
- **Orders:** `hyperliquid-python-sdk` **0.24.1 or later** (install on Pi 1 with `pip_upgrade hyperliquid-python-sdk`).
  - `update_leverage(1, coin, is_cross=False)`: 1x isolated, set before each entry.
  - `market_open(coin, is_buy, size, slippage=0.05)`: an IOC (immediate-or-cancel) order priced 5% through the mid.
  - `market_close(coin, size)`: reduce-only IOC, used for each part (¼) and for the exit.
- **Name clash:** the repo has its own `hyperliquid.py` (the dashboard), which hides the SDK package.
  `saty_crypto_live._sdk()` works around it by taking the repo folder off `sys.path` while importing.
  `bots/bot.py` has no such workaround, which is why the HYPE spot bot may be broken. It's not fixed yet, pending the user's OK.

## How live trading follows the bot's signal
Each hour, after the paper bot processes the new bar, `reconcile()` makes the account match paper:
1. If paper has a **new entry on the newest bar** and the account is flat, it opens the same side.
   The size is split into 3 units. An older entry is never chased, but if the signal already holds a side and the
   newest hour closes past that side's trigger again (after closing back inside the box), live joins it then,
   split into the parts still left.
2. When the signal sells a part (¼ at 50%, ¼ at 61.8%, ¼ at ±1 ATR), it sells one part reduce-only.
3. The last ¼ is the runner. When the signal exits (a 1-hour close through the 48 EMA; a new week doesn't close it),
   it closes the rest.
4. If the position disappears (you closed it in the app), the bot forgets it.
5. **A position the bot didn't open** (a manual one): the bot leaves it alone and opens no new entries while it's there, unless you run
   `crypto_saty <COIN> adopt`, which records it as the bot's position (no order) when paper holds the same side.
6. It never raises an error that could stop the paper bot. Problems go to the log, email and journal as LIVE lines.

State per coin on Pi 1: `saty-crypto-<coin>/` (paper `state.json`, `live.json`, `live-armed`, `disabled`, `run.log`).

## Live P&L
Each order's fill (size and average price) is kept in `live.json`. When a trade closes,
P&L = Σ (exit − entry) × size (the sign flips for a short) − 0.045% of every fill's value. Funding is not included.
It shows in `crypto_saty <COIN>`, in the combined email, and in SATY-CRYPTO-TRADES (LIVE tab).
A position closed by hand in the app is recorded with no P&L, because its price isn't known to the bot.

## Costs and risks
- **Fees:** 0.045% per side (taker), counted in paper P&L.
- **Funding:** perps pay or receive funding every hour. **It isn't counted in P&L yet.**
- **Slippage:** an IOC order at up to 5% from the mid can fill worse than paper. Paper uses the bar close.
- **Terms:** Hyperliquid's terms restrict US persons. That's the user's decision (raised 2026-12-30).
