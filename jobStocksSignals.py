#!/usr/bin/env python3
"""
jobStocksSignals.py
===================
Standalone cron job (no Streamlit) that:
  1. Loads STOCK_TICKERS from app.py, params from core.config (single source of truth)
  2. Builds stock signals table
  3. Computes macro regime (VIX + SPY vs 200MA + breadth) and adds Macro_Regime / Regime_Action columns
  4. Fetches Schwab holdings (QTY / VALUE) via saved tokens.json
  5. Merges them → outputs/merged_holdings_signals.csv + HTML + README
  6. Git commits & pushes to jobMyTrading repo

Cron on Pi (weekdays 6 AM PST = 14:00 UTC):
    0 14 * * 1-5 cd /home/rchak007/github/myTrading && .venv/bin/python jobStocksSignals.py >> /home/rchak007/github/jobMyTrading/job_stocks.log 2>&1
"""
from __future__ import annotations

import os
import sys
import json
import subprocess
import time
import importlib.util
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import pytz

# -----------------------------
# Paths
# -----------------------------
MYTRADING_DIR = Path.home() / "github" / "myTrading"
JOB_DIR       = Path.home() / "github" / "jobMyTrading"

OUT_CSV     = JOB_DIR / "stocks_signals.csv"
OUT_HTML    = JOB_DIR / "stocks_signals.html"
OUT_README  = JOB_DIR / "README_stocks.md"
OUT_META    = JOB_DIR / "meta_stocks.json"
LOG_FILE    = JOB_DIR / "job_stocks.log"
OUT_CASH_CSV  = JOB_DIR / "cash.csv"
OUT_CASH_HTML = JOB_DIR / "cash.html"
OUT_RESERVES_CSV  = JOB_DIR / "reserves.csv"
OUT_RESERVES_HTML = JOB_DIR / "reserves.html"


TOKEN_PATHS = [
    MYTRADING_DIR / "tokens.json",
    MYTRADING_DIR / "data" / "schwab" / "tokens.json",
]
SCHWAB_USER_ID = "main"

OUT_ORDERS_CSV  = JOB_DIR / "stocks_orders.csv"
OUT_ORDERS_HTML = JOB_DIR / "stocks_orders.html"

# Curated fund sub-table CSVs + macro snapshot + notes
OUT_IO_FUND_CSV       = JOB_DIR / "io_fund.csv"
OUT_BETH_FUNDS_CSV    = JOB_DIR / "beth_funds.csv"
OUT_INVESTANSWERS_CSV = JOB_DIR / "investanswers.csv"
OUT_CHITRA_CSV        = JOB_DIR / "chitra_tickers.csv"
OUT_MACRO_CSV         = JOB_DIR / "macro.csv"
OUT_STOCKS_NOTES_CSV  = JOB_DIR / "stocks_notes.csv"

# Mirrors app.py: GOOGL listed in a fund maps to the GOOG ticker, and the
# *USD entries are crypto-only — skipped when filtering against the stocks df.
_TICKER_ALIAS = {"GOOGL": "GOOG"}
_CRYPTO_ONLY  = {"BTCUSD", "LINKUSD"}


def _filter_fund_df(df: pd.DataFrame, fund_list: list[str]) -> pd.DataFrame:
    """Filter the merged stocks df down to just the tickers in a curated fund list."""
    mapped = [_TICKER_ALIAS.get(t, t) for t in fund_list if t not in _CRYPTO_ONLY]
    return df[df["Ticker"].isin(mapped)].copy()


# -----------------------------
# MRC_Zone decoration + coloring  (mirrors app.py exactly)
# -----------------------------
# Emoji is prepended into the CSV value so the zone survives GitHub/CSV previews
# where the HTML background color is stripped. Only the actionable extremes get
# styled; Above_Mean / Below_Mean / N/A are left plain.
_MRC_ZONE_EMOJI = {
    "Strong_OB": "🔴",
    "OB":        "🟠",
    "Near_Mean": "🔵",
    "OS":        "🟢",
    "Strong_OS": "🟩",
}
_MRC_ZONE_BG = {
    "Strong_OB": ("#ff6b6b", "#1a1a1a"),   # red — at/above R2
    "OB":        ("#ffd699", "#1a1a1a"),   # light orange — R1→R2
    "Near_Mean": ("#a8c8e8", "#1a1a1a"),   # blue — fair value
    "OS":        ("#b8e0b8", "#1a1a1a"),   # light green — S1→S2
    "Strong_OS": ("#5fa86f", "#ffffff"),   # dark green — at/below S2
}


def _decorate_mrc_zone(val: object) -> str:
    """Prepend the legend emoji to a raw zone label (e.g. 'Strong_OB' → '🔴 Strong_OB')."""
    s = "" if val is None else str(val)
    emoji = _MRC_ZONE_EMOJI.get(s, "")
    return f"{emoji} {s}".strip() if emoji else s


def _zone_key_from_decorated(val: object) -> str:
    """Recover the raw zone key from a possibly-decorated value (for color lookup)."""
    s = "" if val is None else str(val)
    for emoji in _MRC_ZONE_EMOJI.values():
        if s.startswith(emoji + " "):
            return s[len(emoji) + 1:]
    return s


def get_schwab_client():
    """Single source of truth for Schwab client creation. Used by holdings + orders."""
    from data.schwab.schwab_helper import create_schwab_client
    return create_schwab_client(SCHWAB_USER_ID, TOKEN_PATHS, local_only=True)
# -----------------------------
# Logging
# -----------------------------
def log(msg: str):
    # Pacific, not UTC. These lines get read against market hours and against
    # the cron schedule, both of which are local — a UTC stamp meant doing the
    # arithmetic in your head every time. %Z prints PDT or PST as appropriate.
    ts   = datetime.now(pytz.timezone("America/Los_Angeles")).strftime(
        "%Y-%m-%d %H:%M:%S %Z")
    line = f"[{ts}] {msg}\n"
    print(line, end="")
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


# -----------------------------
# Git helpers  (same as jobCryptoSignals.py)
# -----------------------------
def run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    p = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return p.returncode, p.stdout


def git_has_changes(repo_dir: Path) -> bool:
    code, out = run_cmd(["git", "status", "--porcelain"], cwd=repo_dir)
    if code != 0:
        raise RuntimeError(f"git status failed:\n{out}")
    return out.strip() != ""


# -----------------------------
# HTML builder  (mirrors jobCryptoSignals.py style)
# -----------------------------
def build_html_table(df: pd.DataFrame, title: str, updated_pst: str) -> str:
    df2 = df.copy()

    # Format numeric columns
    for c in df2.columns:
        if c == "VALUE":
            df2[c] = pd.to_numeric(df2[c], errors="coerce").fillna(0.0).map(lambda v: f"${v:,.2f}")
        elif c == "QTY":
            df2[c] = pd.to_numeric(df2[c], errors="coerce").fillna(0.0).map(lambda v: f"{v:,.2f}")
        elif c in ("%RET30", "%RET60", "%RET90", "%RET120", "ATH_Dist_Pct"):
            df2[c] = pd.to_numeric(df2[c], errors="coerce").map(
                lambda v: f"{v:+.2f}%" if pd.notna(v) else ""
            )

    cols = list(df2.columns)

    html = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>{title}</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 16px; }",
        "h2 { margin-bottom: 6px; }",
        ".meta { color: #666; margin-bottom: 12px; }",
        "table { border-collapse: collapse; width: 100%; font-size: 13px; }",
        "th, td { border: 1px solid #ddd; padding: 5px 7px; }",
        "th { background: #f5f5f5; text-align: left; position: sticky; top: 0; }",
        "tr:nth-child(even) { background: #fafafa; }",
        ".num { text-align: right; font-variant-numeric: tabular-nums; }",
        ".exit { color: #c00; font-weight: 700; }",
        ".buy  { color: #080; font-weight: 700; }",
        ".small { font-size: 12px; color: #666; margin-top: 10px; }",
        "</style></head><body>",
        f"<h2>{title}</h2>",
        f"<div class='meta'>Last updated: <b>{updated_pst}</b></div>",
        "<table><thead><tr>",
    ]
    for c in cols:
        html.append(f"<th>{c}</th>")
    html.append("</tr></thead><tbody>")

    num_cols = {"VALUE", "QTY", "%RET30", "%RET60", "%RET90", "%RET120",
                "Score_30", "Score_60", "Score_90", "Score_120", "Score_Weighted",
                "Supertrend", "Last Close", "Current Price",
                "ATH", "ATH_Dist_Pct",
                "MRC_Dist_Pct", "MRC_R2", "MRC_R1", "MRC_Mean", "MRC_S1", "MRC_S2"}

    for _, row in df2.iterrows():
        sig = str(row.get("SIGNAL-Super-MOST-ADXR", ""))
        row_cls = " class='exit'" if "EXIT" in sig else (" class='buy'" if "BUY" in sig else "")
        html.append(f"<tr{row_cls}>")
        for c in cols:
            v = row.get(c, "")
            if c == "MRC_Zone":
                key = _zone_key_from_decorated(v)
                colors = _MRC_ZONE_BG.get(key)
                if colors:
                    bg, fg = colors
                    style = f"background-color:{bg};color:{fg};font-weight:600;text-align:center;"
                    html.append(f"<td style=\"{style}\">{v}</td>")
                else:
                    html.append(f"<td>{v}</td>")
            elif c == "SELL_ORDER" and str(v).strip():
                bg = "#ffe0e0" if "NO_SELL" in str(v) else "#e0f5e0"
                html.append(
                    f"<td style=\"background-color:{bg};text-align:center;"
                    f"font-weight:600;\">{v}</td>"
                )
            else:
                td_cls = " class='num'" if c in num_cols else ""
                html.append(f"<td{td_cls}>{v}</td>")
        html.append("</tr>")

    html.append("</tbody></table>")
    html.append("<div class='small'>Generated by Raspberry Pi daily job.</div>")
    html.append("</body></html>")
    return "\n".join(html)


# -----------------------------
# Schwab holdings  (clean, no st.* calls)
# -----------------------------
def fetch_schwab_holdings(app_mod) -> pd.DataFrame:
    """
    Pure-Python equivalent of app.py's fetch_schwab_stock_holdings().
    Client creation is centralized in get_schwab_client().
    """
    from data.schwab.schwab_helper import SchwabAuthError

    try:
        client_wrapper = get_schwab_client()
        data = client_wrapper.fetch_positions()

        rows = []
        for acct in data:
            sa = acct.get("securitiesAccount", {})
            for pos in sa.get("positions", []) or []:
                inst       = pos.get("instrument", {}) or {}
                symbol     = inst.get("symbol")
                asset_type = inst.get("assetType")
                if asset_type not in ("EQUITY", "COLLECTIVE_INVESTMENT", "ETF"):
                    continue
                long_qty  = float(pos.get("longQuantity")  or 0.0)
                short_qty = float(pos.get("shortQuantity") or 0.0)
                mkt_value = float(pos.get("marketValue")   or 0.0)
                if symbol:
                    rows.append({"Ticker": symbol, "QTY": long_qty - short_qty, "VALUE": mkt_value})

        if not rows:
            log("⚠️  No equity positions found — holdings will be 0")
            return pd.DataFrame(columns=["Ticker", "QTY", "VALUE"])

        df = (
            pd.DataFrame(rows)
            .groupby("Ticker", as_index=False)
            .agg({"QTY": "sum", "VALUE": "sum"})
        )
        log(f"Schwab holdings: {len(df)} unique tickers")
        return df

    except SchwabAuthError as e:
        log(f"⚠️  Schwab auth error (token expired?): {e}")
        log("    Holdings will be empty. Copy fresh tokens.json from WSL after re-auth.")
        return pd.DataFrame(columns=["Ticker", "QTY", "VALUE"])

    except Exception as e:
        log(f"⚠️  Unexpected error fetching Schwab holdings: {e}")
        return pd.DataFrame(columns=["Ticker", "QTY", "VALUE"])


# -----------------------------
# Column reorder  (mirrors app.py logic exactly)
# -----------------------------
def reorder_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Layout (mirrors app.py):
      ... SIGNAL-Super-MOST-ADXR | MRC_Zone | QTY | VALUE | Score_30...Score_Weighted
          | %RET30...%RET120 | Earnings_Alert | Market_Cap_M
          | MRC_Dist_Pct | MRC_R2 | MRC_R1 | MRC_Mean | MRC_S1 | MRC_S2 | ...
    MRC_Zone is pulled forward (right after the signal) for at-a-glance scanning;
    the numeric MRC band block stays grouped after Market_Cap_M.
    """
    cols = list(df.columns)

    priority_cols = [
        "QTY", "VALUE",
        "Score_30", "Score_60", "Score_90", "Score_120", "Score_Weighted",
        "%RET30", "%RET60", "%RET90", "%RET120",
        "Earnings_Alert", "Market_Cap_M",
        # ── Mean Reversion Channel numeric block (MRC_Zone placed separately) ──
        "MRC_Dist_Pct",
        "MRC_R2", "MRC_R1", "MRC_Mean", "MRC_S1", "MRC_S2",
    ]
    for c in priority_cols:
        if c in cols:
            cols.remove(c)
    # Pull MRC_Zone out — placed separately, right after the signal column.
    if "MRC_Zone" in cols:
        cols.remove("MRC_Zone")

    insert_after = "SIGNAL-Super-MOST-ADXR"
    if insert_after in cols:
        idx = cols.index(insert_after) + 1
        # MRC_Zone lands immediately after the signal
        if "MRC_Zone" in df.columns:
            cols.insert(idx, "MRC_Zone")
            idx += 1
        for extra_col in reversed(priority_cols):
            if extra_col in df.columns:
                cols.insert(idx, extra_col)
    else:
        head = ["Ticker", "QTY", "VALUE"]
        mrc_zone_block = ["MRC_Zone"] if "MRC_Zone" in df.columns else []
        cols = head + mrc_zone_block + priority_cols + [
            c for c in cols if c not in tuple(head) + tuple(mrc_zone_block) + tuple(priority_cols)
        ]

    for move_col in ["Timeframe", "Bar Time"]:
        if move_col in cols:
            cols.remove(move_col)
            cols.append(move_col)

    return df[[c for c in cols if c in df.columns]]


# -----------------------------
# Main
# -----------------------------
def main(no_push: bool = False):
    # Make sure myTrading modules are importable
    if str(MYTRADING_DIR) not in sys.path:
        sys.path.insert(0, str(MYTRADING_DIR))

    # ── Load config: params from core.config, tickers from app.py ──────────────
    from core.config import INDICATOR_PARAMS, MACRO_REGIME_OVERRIDE
    from core.macro import compute_macro_regime
    from data.stocks import build_stocks_signals_table, add_macro_regime_columns
    from data.breadth import fetch_vix_value, fetch_spy_vs_200ma, breadth_proxy_from_spy

    # Still need app.py for STOCK_TICKERS list and Schwab module ref
    try:
        spec = importlib.util.spec_from_file_location("myTrading_app", str(MYTRADING_DIR / "app.py"))
        mod  = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        STOCK_TICKERS = getattr(mod, "STOCK_TICKERS")
    except Exception as e:
        raise RuntimeError(f"Could not load STOCK_TICKERS from myTrading/app.py: {e}")

    # Curated fund lists (display filters over STOCK_TICKERS) + notes, from app.py.
    # getattr defaults keep the job alive if a list is renamed/removed upstream.
    IO_FUND        = getattr(mod, "IO_FUND", [])
    BETH_FUNDS     = getattr(mod, "BETH_FUNDS", [])
    INVESTANSWERS  = getattr(mod, "INVESTANSWERS", [])
    CHITRA_TICKERS = getattr(mod, "CHITRA_TICKERS", [])
    STOCKS_NOTES   = getattr(mod, "STOCKS_NOTES", [])

    # CRYPTO tab universe. Folded into the SIGNALS pass only — these are
    # priced by Yahoo like any other symbol, so every indicator the stocks
    # get, they get, with no second pipeline to keep in step.
    #
    # Deliberately kept OUT of:
    #   - the Schwab quote fetch   (not Schwab instruments; the call 404s)
    #   - the Schwab holdings merge (QTY/VALUE fall to 0, which is correct —
    #     Chakravarti's subnet alpha sits in a Bittensor wallet, not a
    #     brokerage account)
    #   - REST-DASHBOARD           (it renders "every app.py ticker not on
    #     the Dashboard", which without an exclusion would pull all twelve
    #     of these onto the wrong tab)
    #
    # SIGNALS_TICKERS is what gets indicators; STOCK_TICKERS stays exactly
    # what it was, so every Schwab-facing path below is untouched.
    CRYPTO_DASHBOARD = getattr(mod, "CRYPTO_DASHBOARD", [])
    SIGNALS_TICKERS  = list(STOCK_TICKERS) + [
        t for t in CRYPTO_DASHBOARD if t not in set(STOCK_TICKERS)
    ]

    pacific     = pytz.timezone("America/Los_Angeles")
    updated_pst = datetime.now(pacific).strftime("%Y-%m-%d %H:%M:%S %Z")

    log("=== jobStocksSignals.py start ===")
    log(f"Loaded {len(STOCK_TICKERS)} tickers from app.py"
        + (f" + {len(SIGNALS_TICKERS) - len(STOCK_TICKERS)} crypto"
           if len(SIGNALS_TICKERS) > len(STOCK_TICKERS) else ""))
    log(f"Params from core.config: ATR={INDICATOR_PARAMS['atr_period']}/{INDICATOR_PARAMS['atr_multiplier']}, "
        f"ADXR_LOW={INDICATOR_PARAMS['adxr_low_threshold']}")

    # ── 1. Build signals (using centralized params) ─────────────────────────────
    log("Computing stock signals...")
    # Live prices first, so "Current Price" is genuinely current. Yahoo's
    # regularMarketPrice repeats the close after hours, and costs one HTTP
    # request per ticker; Schwab answers all of them in one call and includes
    # the extended session. Non-fatal: an empty map falls back per ticker.
    # Raw quotes are kept, not just the prices: the orders sheet wants Day_%
    # as well, and one fetch should serve both rather than two calls that can
    # disagree with each other.
    quotes, price_map = {}, {}
    try:
        from schwab_quotes import fetch_quotes, extract_price
        quotes = fetch_quotes(get_schwab_client(), STOCK_TICKERS, log=log)
        for _sym, _entry in quotes.items():
            _p, _ = extract_price(_entry)
            if _p is not None:
                price_map[_sym.upper()] = _p
        log(f"Quotes: {len(price_map)}/{len(STOCK_TICKERS)} symbol(s) priced live")
    except Exception as e:
        log(f"⚠️  live quotes unavailable, falling back to Yahoo per ticker: {e}")

    df_signals = build_stocks_signals_table(
        SIGNALS_TICKERS,
        price_map=price_map,
        **INDICATOR_PARAMS,
    )
    log(f"Signals built: {len(df_signals)} rows")

    # ── 1b. Compute macro regime & add columns ─────────────────────────────────
    log("Computing macro regime...")
    # Defaults so macro.csv can always be written even if the fetch below fails.
    vix        = float("nan")
    spy_close  = float("nan")
    spy_ma200  = float("nan")
    spy_status = "UNKNOWN"
    breadth    = {"pct": float("nan"), "status": "", "action": ""}
    try:
        vix = fetch_vix_value()
        spy_close, spy_ma200, spy_status = fetch_spy_vs_200ma()
        breadth = breadth_proxy_from_spy(spy_close, spy_ma200)

        macro_info = compute_macro_regime(
            vix=vix,
            spy_above_200ma=(spy_status == "ABOVE"),
            breadth_pct=breadth["pct"],
            override=MACRO_REGIME_OVERRIDE,
        )
        macro_regime = macro_info["regime"]
        log(f"Macro regime: {macro_regime} — {macro_info['reason']}")
    except Exception as e:
        log(f"⚠️  Macro regime computation failed: {e} — defaulting to NEUTRAL")
        macro_regime = "NEUTRAL"
        macro_info = {"regime": "NEUTRAL", "reason": f"Fallback (error: {e})", "risk_pct": 1.0}

    df_signals = add_macro_regime_columns(df_signals, macro_regime)
    log(f"Macro columns added: Macro_Regime={macro_regime}")

    # ── 2. Fetch Schwab holdings ────────────────────────────────────────────────
    df_holdings = fetch_schwab_holdings(mod)
    if df_holdings.empty:
        log("⛔ Holdings fetch returned nothing — aborting before write so the "
            "last good stocks_signals.csv is preserved.")
        return

    # ── 3. Merge ────────────────────────────────────────────────────────────────
    df = df_signals.merge(df_holdings, on="Ticker", how="left")
    df["QTY"]   = df["QTY"].fillna(0)
    df["VALUE"] = df["VALUE"].fillna(0.0)
    df = reorder_columns(df)
    log(f"Merged: {len(df)} rows, {len(df.columns)} columns")

    # ── 3b. Compute HHLL structure in-process & fold in (right after VALUE) ─────
    try:
        from hhll import attach_hhll_columns
        log("Computing HHLL structure...")
        df, hhll_msg = attach_hhll_columns(df, SIGNALS_TICKERS, after="VALUE", log_fn=log)
        log(hhll_msg)
    except Exception as e:
        log(f"⚠️  HHLL merge failed (continuing without it): {e}")

    # ── 3b2. SATY swing read (Swing mode levels on the 1-hour chart) ─────────
    # Wrapped like HHLL: an addition to the picture must never cost the job.
    try:
        from saty_swing import attach_saty_columns
        log("Computing SATY swing...")
        df, saty_msg = attach_saty_columns(df, SIGNALS_TICKERS, log_fn=log,
                                           client=get_schwab_client())
        log(saty_msg)
    except Exception as e:
        log(f"⚠️  SATY swing failed (continuing without it): {e}")

    # ── 3c. Compute ATH distance (% below all-time high) & fold in after price ──
    try:
        from ath import attach_ath_columns
        log("Computing ATH distance...")
        df, ath_msg = attach_ath_columns(
            df, SIGNALS_TICKERS, after=["Current Price", "Last Close"], log_fn=log
        )
        log(ath_msg)
    except Exception as e:
        log(f"⚠️  ATH merge failed (continuing without it): {e}")

    # ── 3c2. Benter expected-value rating (0-10) from cached analyst targets ──
    # The targets are refreshed WEEKLY by benter_targets.py --refresh; this
    # only re-scores them against today's price and ATR, which is the half
    # that actually moves. Blank rather than wrong when a ticker has no
    # coverage (ETFs) or the cache has gone stale.
    try:
        from benter_targets import attach as attach_benter
        log("Scoring Benter expected value...")
        df = attach_benter(df, log=log)
    except Exception as e:
        log(f"⚠️  Benter rating failed (continuing without it): {e}")

    # ── 3c3. Fibonacci buy / trim ladders, anchored automatically ──────────
    # Appended at the end: the Dashboard's FIB section reads them by name.
    # Fail-soft like the rest — a missing ladder costs a section, not the job.
    try:
        from fib import attach_fib_columns
        log("Anchoring Fibonacci ladders...")
        df, fib_msg = attach_fib_columns(df, SIGNALS_TICKERS, log_fn=log)
        log(fib_msg)
    except Exception as e:
        log(f"⚠️  FIB failed (continuing without it): {e}")

    # ── 3d. Decorate MRC_Zone with legend emoji (survives CSV / GitHub previews) ─
    # Done on the real df so the fund sub-tables (filtered below) inherit it.
    if "MRC_Zone" in df.columns:
        df["MRC_Zone"] = df["MRC_Zone"].map(_decorate_mrc_zone)

    # ── 3e. Open Schwab orders — must precede the signals write (SELL_ORDER) ───
    #   ALL open orders across accounts, not just STOCK_TICKERS.
    df_orders = pd.DataFrame()
    try:
        from stocks_orders import build_orders_table, write_orders_outputs
        schwab = get_schwab_client()
        df_orders = build_orders_table(
            schwab, STOCK_TICKERS,
            days_back=90, open_only=True, restrict_to_tickers=False, log=log,
        )
        write_orders_outputs(
            df_orders, updated_pst,
            out_csv=OUT_ORDERS_CSV, out_html=OUT_ORDERS_HTML,
            html_builder=build_html_table, log=log,
        )
    except Exception as e:
        log(f"⚠️  Orders step failed (non-fatal): {e}")

    # ── 3f. SELL_ORDER protection flag (inserted right after Current Price) ────
    try:
        from sell_guard import attach_sell_order_column
        df, sell_msg = attach_sell_order_column(
            df, df_orders, after="Current Price", log_fn=log
        )
        log(sell_msg)
    except Exception as e:
        log(f"⚠️  SELL_ORDER merge failed (continuing without it): {e}")


    # ── 4. Write outputs ────────────────────────────────────────────────────────
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    html = build_html_table(df, title="Stock Signals + Schwab Holdings", updated_pst=updated_pst)
    OUT_HTML.write_text(html, encoding="utf-8")

    # ── 4c. Cash & cash investments per account → cash.csv/html (non-fatal) ─────
    # Hoisted so the orders-sheet step below still has it if the cash step fails.
    df_cash = None
    try:
        from stocks_cash import build_cash_table, write_cash_outputs
        df_cash = build_cash_table(get_schwab_client(), df_orders, mask=True, log=log)
        write_cash_outputs(
            df_cash, updated_pst,
            out_csv=OUT_CASH_CSV, out_html=OUT_CASH_HTML,
            html_builder=build_html_table, log=log,
        )
    except Exception as e:
        log(f"⚠️  Cash step failed (non-fatal): {e}")

    # ── 4d. Orders sheet: Positions, Cash and the header block (non-fatal) ─────
    # Phase 1 of ordersSheetDesign-9-18-26.md — writes only Pi-1-owned tabs and
    # columns, places nothing. A Sheets hiccup must never take down signals.
    # Hoisted: the reserves step below needs the same per-account frame, and
    # TOTAL_CAPITAL is wrong without it (it would see a position value of 0).
    df_positions = None
    try:
        from orders_sheet import write_orders_sheet, fetch_positions_detailed
        try:
            import schwab_auth
            tok = schwab_auth.status()
        except Exception:
            tok = None                      # header will show UNKNOWN
        df_positions = fetch_positions_detailed(get_schwab_client(), log=log)
        write_orders_sheet(
            client_wrapper=get_schwab_client(),
            signals_df=df, orders_df=df_orders, cash_df=df_cash,
            positions_raw=df_positions, quotes=quotes, token_status=tok, log=log,
        )
    except Exception as e:
        log(f"⚠️  Orders sheet step failed (non-fatal): {e}")

    # ── 4d-2. Cash reserves → reserves.csv/html (non-fatal) ───────────────────
    # Publishes to jobMyTrading so the Streamlit app can show it. Passing
    # positions is what makes TOTAL_CAPITAL's headroom real rather than
    # "target - 0"; passing cash gives the coverage columns something to
    # compare against.
    try:
        from cash_reserve import (build_reserves_table, write_reserve_outputs,
                                  fetch_fills, apply_fills)

        # Consume executed trades FIRST, so the table below reflects them.
        # A sale of a fenced ticker credits its reserve (the money stays
        # earmarked for that ticker); a purchase debits it. Every event
        # carries the Schwab activityId as its idempotency key, so running
        # this every cycle cannot double-count — 7 days of overlap simply
        # re-reads fills already in the ledger and drops them.
        try:
            fills = fetch_fills(get_schwab_client(), days_back=7, log=log)
            apply_fills(fills, log=log)
        except Exception as e:
            log(f"⚠️  Fill application failed (reserves may lag): {e}")

        df_reserves = build_reserves_table(positions_df=df_positions,
                                           cash_df=df_cash, log=log)
        write_reserve_outputs(
            df_reserves, updated_pst,
            out_csv=OUT_RESERVES_CSV, out_html=OUT_RESERVES_HTML,
            html_builder=build_html_table, log=log,
        )
    except Exception as e:
        log(f"⚠️  Reserves step failed (non-fatal): {e}")

    # Summary stats
    held      = df[df["VALUE"] > 0]
    exits     = df[df.get("SIGNAL-Super-MOST-ADXR", pd.Series(dtype=str)).str.contains("EXIT", na=False)]
    total_val = float(df["VALUE"].fillna(0).sum())

    meta = {
        "updated_at_pst": updated_pst,
        "macro_regime": macro_regime,
        "macro_reason": macro_info["reason"],
        "macro_risk_pct": macro_info.get("risk_pct", 0),
        "tickers_scanned": len(df_signals),
        "tickers_held": len(held),
        "total_portfolio_value": total_val,
        "exit_signals": list(exits["Ticker"]) if not exits.empty else [],
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    readme = f"""# Stock Signals Snapshot

Last updated: **{updated_pst}**

## Market Regime
- **Macro Regime:** {macro_regime}
- **Risk per trade:** {macro_info.get('risk_pct', 0)}%
- **Reason:** {macro_info['reason']}

## Portfolio Summary
- **Tickers scanned:** {len(df_signals)}
- **Tickers held:** {len(held)}
- **Total portfolio value:** ${total_val:,.2f}
- **EXIT signals:** {", ".join(meta["exit_signals"]) or "none"}

## Table
Open **stocks_signals.html** in the repo for the formatted table.

(Generated daily from Raspberry Pi — weekdays ~6 AM PST.)
"""
    OUT_README.write_text(readme, encoding="utf-8")

    # ── 4b. Curated fund sub-table CSVs (filtered views of the merged df) ──────
    # Operates on `df`, which already carries HHLL columns from step 3b, so the
    # fund views inherit HHLL automatically.
    for label, csv_path, fund_list in [
        ("io_fund",        OUT_IO_FUND_CSV,       IO_FUND),
        ("beth_funds",     OUT_BETH_FUNDS_CSV,    BETH_FUNDS),
        ("investanswers",  OUT_INVESTANSWERS_CSV, INVESTANSWERS),
        ("chitra_tickers", OUT_CHITRA_CSV,        CHITRA_TICKERS),
    ]:
        if not fund_list:
            log(f"⚠️  {label}: fund list empty in app.py — skipping")
            continue
        df_fund = _filter_fund_df(df, fund_list)
        df_fund.to_csv(csv_path, index=False)
        log(f"Wrote {label}.csv ({len(df_fund)} rows)")

    # ── 4c. Macro snapshot CSV (single row) ───────────────────────────────────
    try:
        macro_row = {
            "Updated_PST":     updated_pst,
            "Macro_Regime":    macro_regime,
            "Risk_Pct":        macro_info.get("risk_pct", 0),
            "Reason":          macro_info.get("reason", ""),
            "Overridden":      macro_info.get("overridden", False),
            "VIX":             round(float(vix), 2) if pd.notna(vix) else None,
            "SPY_Close":       round(float(spy_close), 2) if pd.notna(spy_close) else None,
            "SPY_200MA":       round(float(spy_ma200), 2) if pd.notna(spy_ma200) else None,
            "SPY_vs_200MA":    spy_status,
            "Breadth_Pct":     round(float(breadth["pct"]), 1) if pd.notna(breadth["pct"]) else None,
            "Breadth_Status":  breadth.get("status", ""),
            "Breadth_Action":  breadth.get("action", ""),
            "Tickers_Scanned": len(df_signals),
            "Tickers_Held":    len(held),
            "Total_Value":     round(total_val, 2),
            "Exit_Signals":    ", ".join(meta["exit_signals"]) or "",
        }
        pd.DataFrame([macro_row]).to_csv(OUT_MACRO_CSV, index=False)
        log(f"Wrote macro.csv ({len(macro_row)} fields)")
    except Exception as e:
        log(f"⚠️  Failed to write macro.csv: {e}")

    # ── 4d. Stocks notes CSV (one note per line) ──────────────────────────────
    try:
        notes = [str(n).strip() for n in STOCKS_NOTES if str(n).strip()]
        pd.DataFrame({"Note": notes}).to_csv(OUT_STOCKS_NOTES_CSV, index=False)
        log(f"Wrote stocks_notes.csv ({len(notes)} notes)")
    except Exception as e:
        log(f"⚠️  Failed to write stocks_notes.csv: {e}")

    log("Outputs written: csv / html / readme / meta / funds / macro / notes")

    # ── 5. Git commit & push ────────────────────────────────────────────────────
    if no_push:
        log("--no-push flag set — skipping git commit/push.")
        log("=== jobStocksSignals.py done ===")
        return

    code, _ = run_cmd(["git", "rev-parse", "--is-inside-work-tree"], cwd=JOB_DIR)
    if code != 0:
        log("jobMyTrading is not a git repo — skipping push.")
        return

    if not git_has_changes(JOB_DIR):
        log("No changes detected — skipping commit/push.")
        return

    run_cmd(["git", "add", "-A"], cwd=JOB_DIR)
    msg = f"Daily stocks snapshot: {updated_pst}"
    code, out = run_cmd(["git", "commit", "-m", msg], cwd=JOB_DIR)
    if code != 0:
        log(f"git commit failed:\n{out}")
        return

    code, out = run_cmd(["git", "push", "origin", "main"], cwd=JOB_DIR)
    if code != 0:
        log(f"git push failed:\n{out}")
        return

    log("Pushed to GitHub ✅")
    log("=== jobStocksSignals.py done ===")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-push", action="store_true",
                        help="Skip git commit/push (useful for local testing)")
    args = parser.parse_args()

    # Timed out here rather than inside main(): main() returns from several
    # places (--no-push, "no changes", a failed push), and a finally block
    # catches every one of them plus the fatal path.
    #
    # Why this matters: cron fires at :15 and :50, a 25-minute gap, while the
    # crontab's `timeout` allows 40. A run that ever exceeds the gap collides
    # with the next one, which then waits on flock and dies without running —
    # silently. See PROJECT_PLAN §7. Per-step timings are already derivable
    # from the timestamps on every log line; this is the total.
    _t0 = time.monotonic()
    try:
        main(no_push=args.no_push)
    except Exception as e:
        log(f"FATAL: {repr(e)}")
        raise
    finally:
        _secs = time.monotonic() - _t0
        _m, _s = divmod(int(_secs), 60)
        log(f"⏱  Total runtime: {_m}m {_s:02d}s  ({_secs:.1f}s)"
            + ("   ⚠️  longer than the 25-minute gap between cron runs"
               if _secs > 1500 else ""))