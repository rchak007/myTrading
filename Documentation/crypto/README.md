# Crypto documentation

| Doc | Covers |
|---|---|
| [HYPERLIQUID.md](HYPERLIQUID.md) | How we use Hyperliquid: accounts, keys, API and SDK, how live follows the bot's signal, live P&L, costs and risks |
| [SATY-CRYPTO-SETUP.md](SATY-CRYPTO-SETUP.md) | Step by step: set up, arm, watch and stop a Saty Multiday perps bot (VIRTUAL, BTC, ETH, ZEC) |
| [SATY-CRYPTO-HYPERLIQUID.md](SATY-CRYPTO-HYPERLIQUID.md) | **Living document.** The Saty crypto rules, a dated log of every change, and the open items |

**Trades and P&L:** Google Sheets SATY-CRYPTO-TRADES (and SATY-0DTE-TRADES for the SPX bots), which are kept by
`saty_trades.py` (verb `saty_trades`). **Email:** one combined crypto email (`saty_crypto.py --digest`).

The other crypto bots (the Supertrend, MOST and ADXR trend bots on Solana/Jupiter, Base/Uniswap, BNB, Sui and
Hyperliquid spot) run as `bots/bot.py` (systemd `mytrading-bot.service` on Pi 1). Their notes are in `bots/readme.md`.
