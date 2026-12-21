#!/usr/bin/env python3
"""
crypto_sheets.py — the CRYPTO and SATY-Crypto tabs, every hour, 24/7
=====================================================================

Chakravarti, 2026-12-21: *"i need the crypto tab "CRYPTO" and SATY-Crypto
also to update every hour 24/7"*.

Until now both tabs were written only at the end of jobStocksSignals.py,
which runs on weekdays in market hours and needs Schwab. Crypto trades all
weekend, so the tabs went stale every Friday afternoon.

This is the crypto-only half of that write:

  CRYPTO       the same indicator table the stocks job builds (Yahoo prices,
               macro regime, HHLL, ATH, FIB), for CRYPTO_DASHBOARD only, then
               orders_sheet.write_crypto_dashboard.
  SATY-Crypto  orders_sheet.write_saty_crypto, the same call the stocks job
               makes.

No Schwab call anywhere: these are not brokerage instruments, and a Schwab
token problem must never stop a crypto refresh.

WHO RUNS IT
  jobCryptoSignals.py calls run() after every hourly run (cron `0 * * * *`,
  24/7, under /tmp/jobmytrading.lock). No crontab change. On weekdays the
  stocks job still writes both tabs too; the later write simply wins.
  By hand: `python crypto_sheets.py`.

ENV
  The crypto cron line does not source .env, so this loads it itself
  (GSHEET_ORDERS_ID and the sheet credentials live there). Values already
  in the environment win, as with `set -a; . ./.env`.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load_env(path: Path = HERE / ".env") -> None:
    """KEY=VALUE lines into os.environ, without overriding what is set."""
    try:
        from dotenv import load_dotenv
        load_dotenv(path, override=False)
        return
    except ImportError:
        pass
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    except OSError:
        pass


def build_crypto_signals(tickers: list, log=print):
    """The stocks job's indicator table, for crypto names only, no Schwab."""
    import pandas as pd
    from core.config import INDICATOR_PARAMS, MACRO_REGIME_OVERRIDE
    from core.macro import compute_macro_regime
    from data.stocks import build_stocks_signals_table, add_macro_regime_columns
    from data.breadth import (fetch_vix_value, fetch_spy_vs_200ma,
                              breadth_proxy_from_spy)
    import jobStocksSignals as jss

    df = build_stocks_signals_table(list(tickers), price_map={},
                                    **INDICATOR_PARAMS)
    log(f"crypto signals: {len(df)} row(s)")

    try:
        vix = fetch_vix_value()
        spy_close, spy_ma200, spy_status = fetch_spy_vs_200ma()
        breadth = breadth_proxy_from_spy(spy_close, spy_ma200)
        regime = compute_macro_regime(
            vix=vix, spy_above_200ma=(spy_status == "ABOVE"),
            breadth_pct=breadth["pct"], override=MACRO_REGIME_OVERRIDE,
        )["regime"]
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  macro regime failed ({e}) — NEUTRAL")
        regime = "NEUTRAL"
    df = add_macro_regime_columns(df, regime)

    # Not brokerage holdings: QTY / VALUE are 0, as in the stocks job's merge.
    df["QTY"] = 0
    df["VALUE"] = 0.0
    df = jss.reorder_columns(df)

    for name, step in (
        ("HHLL", lambda d: __import__("hhll").attach_hhll_columns(
            d, tickers, after="VALUE", log_fn=log)[0]),
        ("ATH", lambda d: __import__("ath").attach_ath_columns(
            d, tickers, after=["Current Price", "Last Close"], log_fn=log)[0]),
        ("FIB", lambda d: __import__("fib").attach_fib_columns(
            d, tickers, log_fn=log)[0]),
    ):
        try:
            df = step(df)
        except Exception as e:                           # noqa: BLE001
            log(f"⚠️  {name} failed (continuing without it): {e}")

    if "MRC_Zone" in df.columns:
        df["MRC_Zone"] = df["MRC_Zone"].map(jss._decorate_mrc_zone)
    return df


def run(log=print) -> int:
    """Write CRYPTO, then SATY-Crypto. Never raises; returns tabs written."""
    _load_env()
    t0 = time.time()
    try:
        import pandas as pd
        import orders_sheet as osh
        book = osh._open_book()
    except Exception as e:                               # noqa: BLE001
        log(f"⚠️  crypto sheets: cannot open the sheet ({type(e).__name__}: {e})")
        return 0

    done = 0
    tickers = osh.crypto_tickers()
    if tickers:
        try:
            sig = build_crypto_signals(tickers, log=log)
            empty = pd.DataFrame(columns=osh.POSITIONS_COLS)
            osh.write_crypto_dashboard(book, empty, log=log, quotes={},
                                       signals_df=sig)
            done += 1
        except Exception as e:                           # noqa: BLE001
            log(f"⚠️  CRYPTO skipped ({type(e).__name__}: {e})")
    else:
        log("CRYPTO: no CRYPTO_DASHBOARD list in app.py — skipping")

    if osh.write_saty_crypto(book, log=log):
        done += 1
    log(f"crypto sheets: {done}/2 tab(s) in {time.time() - t0:.0f}s")
    return done


if __name__ == "__main__":
    sys.exit(0 if run() == 2 else 1)
