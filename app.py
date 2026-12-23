# app.py
from __future__ import annotations

from data.schwab.schwab_helper import create_schwab_client, SchwabAuthError


import schwabdev

import os
import numpy as np
import pandas as pd
import streamlit as st


from datetime import datetime, timezone

from data.schwab.token_store import load_tokens_db, delete_tokens_db
from data.schwab.token_sync import sync_db_to_local_multi, sync_local_to_db_multi



import schwabdev


from dotenv import load_dotenv
load_dotenv()


from data.stocks import build_stocks_signals_table
from data.crypto import (
    build_complete_crypto_table,  # <-- NEW: Use consolidated function
    fetch_coingecko_global,
    fetch_total_mcap_history_coingecko,
    fetch_total_mcap_history_coinmarketcap,
    compute_total_vs_200ma,
    fetch_altcoin_season_index,
)
from data.breadth import fetch_vix_value, fetch_spy_vs_200ma, breadth_proxy_from_spy
from core.utils import fmt_usd_compact

# First: prove where Streamlit is running + where it thinks outputs is
import os
from pathlib import Path
import streamlit as st

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# APP_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = APP_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# TOKEN_PATH = OUTPUTS_DIR / "schwab_tokens.json"
# TOKEN_PATH = APP_DIR / "tokens.json"
TOKEN_PATHS = [
    APP_DIR / "tokens.json",
    APP_DIR / "data" / "schwab" / "tokens.json",
]
USER_ID = "main"

# When True, the app never touches the Supabase token DB.
# Use the local tokens.json files only. Flip to False (or set env var
# LOCAL_ONLY=0) only when deploying to a hosted environment where
# the local filesystem is ephemeral (e.g. Streamlit Cloud).
LOCAL_ONLY = os.getenv("LOCAL_ONLY", "1") not in ("0", "false", "False", "")

STOCKS_CSV = OUTPUTS_DIR / "supertrend_stocks_1d.csv"
CRYPTO_CSV = OUTPUTS_DIR / "supertrend_crypto_4h.csv"





# -----------------------
# SETTINGS / PARAMETERS  (from core.config — single source of truth)
# -----------------------
from core.config import INDICATOR_PARAMS, MACRO_REGIME_OVERRIDE
from core.macro import compute_macro_regime
from data.stocks import add_macro_regime_columns

# Unpack for backward-compatibility with existing code in this file
ATR_PERIOD         = INDICATOR_PARAMS["atr_period"]
ATR_MULTIPLIER     = INDICATOR_PARAMS["atr_multiplier"]
RSI_PERIOD         = INDICATOR_PARAMS["rsi_period"]
VOL_LOOKBACK       = INDICATOR_PARAMS["vol_lookback"]
VOL_MULTIPLIER     = INDICATOR_PARAMS["vol_multiplier"]
RSI_BUY_THRESHOLD  = INDICATOR_PARAMS["rsi_buy_threshold"]
ADXR_LEN           = INDICATOR_PARAMS["adxr_len"]
ADXR_LENX          = INDICATOR_PARAMS["adxr_lenx"]
ADXR_LOW_THRESHOLD = INDICATOR_PARAMS["adxr_low_threshold"]
ADXR_FLAT_EPS      = INDICATOR_PARAMS["adxr_flat_eps"]

# NOT USED YET (kept for future expansion)
# - Schwab integration
# - wallet balances
# - geo / time session filters
PLACEHOLDER_FUTURE = True

# OUTPUTS_DIR = "outputs"
# os.makedirs(OUTPUTS_DIR, exist_ok=True)



STOCK_TICKERS = [
    "AAPL","AAOI","ABTC", "AEHR",  "ALAB", "AMAT", "AMD", "AMZN", "ANT", "APH","APLD","APP","ARKB", "ARM" , "ASML", "ASTS", "AVAV", "AVGO",
    "BABA", "BE", "BKR", "BMNR", "BOTZ", "BWXT", "CBRS",
    "CEG",  "CFG", "CIEN", "CLSK", "COIN","COHR","COPX", "CORZ", "CRCL", "CRDO","CRWV", "CRWD", "CTVA",
    "DELL", "DPRO", "DRAM",
    "ETHA", "FCEL", "FIG", "GEV", "GLD", "GLXY", "GLW",  "GOOG",
    "HHH", "HIMS", "HODL","HOOD","IBIT", "IBM", "IDR","INOD","INVA", "IONQ", "IRDM",  "IREN", "JOBY", "KTOS",
    "LEU","LITE", "LMT", "LRCX","LTBR" , "LUNR",
    "META","MNST", "MP", "MPWR", "MRVL", "MSFT","MSTR","MSTX", "MTSI",  "MU", "MXL",
    "NBIS", "NBR", "NEE", "NET", "NOC", "NPK", "NPPTF","NVDA", "OKLO", "ONDS", "ONTO", "ORCL", "OUST",
    "PANW", "PBLS", "PL", "PLTR",
    "QBTS","QQQ","QUBT","RCAT", "RDDT", "RDW", "RGTI", "RIOT", "RKLB", "RTX",
    "ECHO", "SE", "SIMO", "SITM", "SKHY", "SLV", "SOFI", "SPCX", "SPY", "SMCI", "SMR", "SNA", "SNDK", "SSK","STKE", "STM", "STRC", "STX",
    "TEM",  "TER", "TLN",  "TSLA","TSM","UMAC", "UPXI","VCX", "VRT", "VST", "VUG", "WDC", "WTI", "XLE",
    # robotics / photonics — see ROBOTICS below
    "ARBE", "SERV", "LWLG", "POET",
]


# I/O Fund list, back in use. Replaced 2026-12-05 from Chakravarti's sheet
# (it was retired 2026-10-19). Was: ALAB AAOI AMD BE COHR GEV GLW LITE LINKUSD
# META MTSI MU MXL NEE NVDA PLTR RDDT SIMO SITM SNDK. Names here but NOT in
# BETH_FUNDS get an "IO-FUND" tag on the Dashboard instead of "BETH".
IO_FUND = [
    "AAOI", "ALAB", "AMD", "BE", "COHR", "GEV", "LRCX", "MU", "MXL", "MPWR",
    "NET", "NVDA", "ONTO", "SKHY", "SIMO", "SITM", "SNDK", "STX", "WDC",
]

# Beth Kindig / I/O Fund — the CURRENT quarterly list.
#
# Synced 2026-10-19 to "Top 20 AI Stocks for Q4 2026" (published 2026-10-20).
# The full report is kept at Documentation/research/BethQtr4-2026.md, which is where the
# per-name numbers and her stated risks live.
#
# WHAT COUNTS AS "ON THE LIST". Only names she actually picks: the 18 with full
# write-ups, plus the 3 she labels honorable mentions (TSM, AVGO, PLTR), which
# get the same tables and so are picks in everything but name. NOT included:
# companies discussed at length as competitors, customers or valuation
# comparables. GOOG, META, ARM, MRVL, CEG, VST and NEE are all over that
# report and none of them is a pick — reading mentions as endorsements is how
# this list grew to 29 names in the first place. NVDA is the ONE deliberate
# exception, added by hand; the note beside it says why.
BETH_FUNDS = [
    # Networking (7)
    "LITE", "AAOI", "SITM", "MXL", "MTSI", "COHR", "ALAB",
    # Memory and storage (5)  — SKHY is the SK Hynix ADR
    "MU", "SKHY", "SNDK", "SIMO", "STX",
    # Semis and equipment (3)
    #
    # NVDA is here by Chakravarti's call, 2026-10-24, NOT because Beth picks
    # it — she does not. Her Q4 report discusses Nvidia on nearly every page
    # as the thing everyone else is measured against, and never puts it on
    # the list. It sat in BETH_REMOVED for exactly that reason.
    #
    # The independent reason it belongs anyway: NVDA is TIER 1 in
    # WALL-STREET-LEVEL-STOCK-ANALYSIS.md — 18.1x forward, PEG 0.35, ROIC
    # 92%, share count DOWN 1.04%. A watchlist that tracks her picks but
    # omits the name his own framework rates highest would be a strange
    # thing to read every morning.
    "AMD", "LRCX", "NVDA",
    # Energy and power (2)
    "BE", "GEV",
    # Software (2)
    "NET", "CRWD",
    # Honorable mentions (3)
    "TSM", "AVGO", "PLTR",
]

# Dropped from the Q4 2026 list. PARKED, NOT DELETED.
#
# Every one of these was on the list as of Q3 2026 and is absent from Q4. That
# is information worth keeping: a name leaving tells you something, and if it
# returns next quarter we want to know it is a re-add rather than a discovery.
#
# Three distinct reasons are mixed in here, and the list does not distinguish
# them because the report does not either:
#   - closed for a realized gain (GOOG — she exited GOOGL earlier in 2026)
#   - still discussed heavily but never a pick (ARM, MRVL, META)
#   - simply absent from the Q4 report (CRDO, VRT, RDDT, WDC)
#   - named only as a valuation comparable or in passing (CEG, VST, NEE, GLW)
#
# Not wired into the dashboard. These are here so the drop is recorded, not so
# it gets its own block of cards.
BETH_REMOVED = [
    # NVDA left this list on 2026-10-24 — added back to BETH_FUNDS by
    # request. Still not one of her picks; see the note above.
    "ARM", "CEG", "CRDO", "GLW", "GOOG", "META", "MRVL", "NEE",
    "RDDT", "VRT", "VST", "WDC",
]

# Early-stage robotics, photonics and sensing. Chakravarti, 2026-11-10.
#
# READ THE REPORTS BEFORE SIZING ANY OF THESE. All four are pre-revenue or
# near it and every one of them burns cash: ARBE sells at a NEGATIVE gross
# margin, SERV at zero, and Lightwave Logic carries a $677M market value on
# $0.3M of revenue. They are option-like positions, not holdings, and the
# valuation model will decline to price most of them for exactly that
# reason — which is the model working, not failing.
ROBOTICS = [
    "ARBE",      # Arbe Robotics — 4D imaging radar chipsets
    "SERV",      # Serve Robotics — sidewalk delivery robots
    "LWLG",      # Lightwave Logic — electro-optic polymer modulators
    "POET",      # POET Technologies — photonic integration (Optical Interposer)
]

INVESTANSWERS = [
    "TSLA","NVDA","STRC","MSTR", "ECHO", "MU", "AMD",   "AVGO", "BABA","ALAB", "MRVL"
]

# Chitra's account — DERIVED from chitra_holdings.csv, which is what the
# Chitra tab renders and what Chakravarti refreshes from her statement.
#
# Hand-kept, this list drifted to a 4-of-12 overlap with what she actually
# owned: eight names she did not hold, and missing MRVL and MU, which she did.
# Deriving it means the next statement fixes it for free instead of needing
# someone to notice.
#
# Falls back to a static list if the file is unreadable — losing her signals
# entirely would be a worse failure than tracking a slightly stale set.
def _chitra_tickers() -> list:
    fallback = ["TSLA", "GOOG", "MSFT", "IBIT", "MU", "MRVL"]
    try:
        import chitra
        held = sorted({r["Ticker"] for r in chitra.load(log=lambda *_: None)
                       if r.get("Asset") != "CASH"})
        return held or fallback
    except Exception:
        return fallback


CHITRA_TICKERS = _chitra_tickers()
# Invest answers old - "NPPTF","PLTR","SE", ,"RIOT","CLSK

# DESCRIPTION_STOCKS = ["
# # SNA, O and CTVA - just momemntum 45 degree trades in scharls scwab 885 "MNST",
# # 10 WAYS TO CAPTURE A $1.5T U.S. DEFENSE BUDGET IN 2027
# # PLTR ONDS AVAV KTOS DPRO UMAC RCAT NOC RTX LMT
#  "
# ]

STOCKS_NOTES = [
    "SNA, O and CTVA - just momentum 45 degree trades in Charles Schwab 885",
    "10 WAYS TO CAPTURE A $1.5T U.S. DEFENSE BUDGET IN 2027 = ONDS AVAV KTOS DPRO UMAC RCAT NOC RTX LMT",
    "🤖 AI / Data Center / Infrastructure AMD, MSFT, , ORCL, APP, APLD, CIEN CORZ, ",
    "🤖 AI / Data Center / Infrastructure   CRWV, NBIS,  VRT  ",
    "AI Energy - BE GEV",
    "SEMIS NVDA (& AI Accelerator,EV,Data Cenetrs/Gaming/Crypto)",
    "🚗 AI Applications / Consumer Tech TSLA, AAPL, ARM, ASML, LRCX, TSM, MRVL, AVGO, TER, , WDC, CRDO",
    "AI Networking - AAOI ALAB CLS COHR LITE",
    "AI Software GOOG META (& ADs) NET (& inference) PLTR RDDT",
    " AI Hardware AEHR",
    "AI Memory MU SNDK",
    "⚛️ Quantum Computing QBTS, QUBT, RGTI, IONQ (preferred among the 4)",
    "☢️ Nuclear / Energy CEG, OKLO, SMR, LTBR, LEU, BWXT, ",
    "🌐 Crypto / Bitcoin Proxy IBIT, ETHA, HODL, ARKB, COIN, HOOD, MSTR, MSTX, ABTC GLXY STRC BMNR IREN, CLSK",
    "🔒 Cybersecurity CRWD, PANW",
    "🛸 Defense  Rare earth MP , NPPTF ,  ONDS, UMAC, RKLB ASTS IRDM LUNR (space) PL",
    "🛸 Space  ECHO RKLB ASTS IRDM LUNR (space) PL",
    "💊 Healthcare / Biotech HIMS",
    "🏦 Fintech / Banking SOFI, CFG, SE",
    "🪙 Commodities / Macro Hedges GLD, SLV, COPX    ",
    "Defense construction NPK - ",
    "Oil and gas - BKR,"
    "IO-FUND 4/24/26 - ALAB 7%, AAOI 8%,  AEHR 6%, BE 11%, BTCUSD 2%, COHR 7%, GEV 8%, GOOGL 4%, LITE 7%, LINKUSD 1%  ",
           "META 5%, MU 9%, NEE 5%, NVDA 5%, PLTR 2%, RDDT 4%, SNDK 8%",
           "Knox momentum - SIMO SITM MXL ",
    "INVESTAnswers 4/17/26 - BTC 6.7%, SOL 4.5%, AVGO 1.0%, IBIT 3.6%, SATS→ECHO 1.5%, BABA 0.4%, ALAB 0.6%", 
    "    InvestAnswers NPPTF 0.4%, STRC 11.1%, PLTR 1.2%, SE 0.7%, MRVL 0.4%, AMD 0.4%, RIOT 0.1%, CLSK 0.7%, NVDA 5.5%, MSTR 10.8%",


    "********  4/23/26 Sold 23 MSTX shares $827.75 @35.99, bought STRC $796.95, remaining - 5/4/26 wait till mean revert more happens curent price 40.16",
    
    " *****  Bought 50 shares STRC @$99.4099 total amount $4,970.50 - Reserved for Quantum stocks - RGTI, IONQ QBTS",
    " *****                         5/4/26 - sold STRC 21	$99.9219 = $2,098.32, Bought IONQ 45	$46.4174	for $2,088.78	 ",
    " *****                                   remaining STRC = $2,088.78 ",

 
  
 
]

history = [

"*******  SOLD META -2 shares @669.04 - total 1,338.05, bought back 2 Meta @624.6594 in acct 885 for -$1,249.32 - Bought STRC qty 13 @99.515 total 1,293.70 Acct 922",
"*********************  SOLD MSFT -2 shares @422.78 total 845.54, Bought 8 STRC @99.505 for $796.04  Account 171, again bought back 2 @421.43 total $842.86 ",
" 5/4/26 ***********   IRDM sold 10 @$39.7307 acct 431 total $397.30; did not do STRC buyt and allocation yet - 5/4/26 - now sold all as its EXIT",
    

]


CRYPTO_TICKERS = [
    "BTC-USD","ETH-USD", "WETH-USD","SOL-USD","HYPE32196-USD", "SUI20947-USD", "LINK-USD","DOGE-USD", "ONDO-USD","BNB-USD",
    "AAVE-USD" , "ADA-USD" , "AIXBT-USD", "AKT-USD", "ANON35092-USD", "ASTER36341-USD", "AUKI-USD", "AURORA14803-USD", "blue-usd" , 
    "cetus-usd" ,"cookie31838-usd" ,"CRV-USD",
     "DBR31528-USD","DEEP33391-USD",  "DOGE-USD", "DRIFT31278-USD", "ELIZAOS-USD",  "elon-usd" ,"ENA-USD","ENS-USD",
    "fluid-usd", "fluxb-usd","FAI34330-USD","GIZA36216-USD",  "griffain-USD",
    "HNT-USD", "IKA37454-USD", "JTO-USD", "JUP29210-USD", "KMNO-USD", "LFNTY-USD", 
    "MOBILE-USD",  "MON30495-USD", "navx-USD" , "NEAR-USD", "NOS-USD",  "ORCA-USD" , "ore32782-USD",
    "pippin-usd" , "PNK-USD", "PROVE-USD", "PYTH-USD","RAY-USD","RENDER-USD",
     "SUAI-USD", "suins-usd",  "TAI20605-USD",
    "VIRTUAL-USD", "W-USD" , "WAL36119-USD", "WLD-USD", "wlfi33251-usd", "WTAO-USD", "XBG-USD" , "XRP-USD", "ZEREBRO-USD" , "ZEUS30391-USD", "zk24091-USD"
]



# The CRYPTO tab's universe — NOT the big CRYPTO_TICKERS list above.
#
# Chakravarti, 2026-11-15: *"Keep new tickers list in App.py maybe -
# CryptoDashboard list. And only keep these - i might add a few more later."*
# CRYPTO_TICKERS is the wallet-scanning list (70+ names, many dust); this is
# a short watchlist that gets the full indicator treatment on its own tab.
#
# SYMBOLS ARE YAHOO'S, AND THEY ARE NOT GUESSABLE. Verified live 2026-11-15,
# every one returning 366 daily bars with real High/Low/Volume except where
# noted — which is the only reason this needs no new price plumbing at all:
#
#   SN51-USD      Lium            Yahoo carries Bittensor subnet alphas under
#   SN4-USD       Targon          their SN<netuid>-USD ticker, sourced from
#   SN64-USD      Chutes          CoinMarketCap. Chakravarti found this; the
#   SN62-USD      Ridges AI       fallback being built before he did was a
#                                 CoinGecko hourly-resample layer, now unneeded.
#   VANTA-USD     Vanta Network   SN8 does NOT resolve. Taoshi's Proprietary
#                                 Trading Network rebranded, and Yahoo tracks
#                                 the new name — its own description says
#                                 "operates on the Bittensor platform", and
#                                 the supply (4.29M) and cap ($29M) match the
#                                 subnet. 207 bars from 2026-04-23, so the
#                                 120-day momentum scores are thin but real.
#   TAO22974-USD  Bittensor       Plain TAO-USD is EMPTY. Yahoo disambiguates
#                                 colliding symbols with a numeric suffix.
#
# Add to this list freely; anything Yahoo prices daily will work. Check a new
# symbol with yfinance BEFORE adding it — a bad one is silently skipped by
# fetch_stock_1d_df and the ticker just never appears on the tab.
CRYPTO_DASHBOARD = [
    # Bittensor subnet alphas
    "SN51-USD",      # Lium        — GPU rental
    "SN4-USD",       # Targon      — confidential compute (TEE)
    "SN64-USD",      # Chutes      — serverless inference      [held]
    "SN62-USD",      # Ridges AI                               [held]
    "VANTA-USD",     # SN8 Vanta Network (ex-Prop Trading)     [held]
    # Majors
    "BTC-USD",
    "ETH-USD",
    "SOL-USD",
    "LINK-USD",
    "TAO22974-USD",  # Bittensor
    "ONDO-USD",
    "NEAR-USD",
]


CRYPTO_NOT_FOUND_YAHOO = {
    "LQL": "https://www.geckoterminal.com/solana/pools/GiRyo4r3kREH8oRCe9GoJJARZuGo4ksto6xXvUok4wdd",
    "A0X": "https://www.geckoterminal.com/base/pools/0xfd100e192d0ff7a284f31a93b367d582666e406b",
    "GAME": "https://www.geckoterminal.com/base/pools/0xd418dfe7670c21f682e041f34250c114db5d7789",
    "AoT": "https://www.geckoterminal.com/base/pools/0x6e7a1875810afb6074953094c35a101e1cc7aee010fb1372d8f41b0fbe92d83c",   
}

# AoT 0xcc4adb618253ed0d4d8a188fb901d70c54735e03



def _parse_iso_dt(s: str) -> datetime | None:
    if not s:
        return None
    try:
        # supabase stores ISO; ensure tz-aware
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def schwab_token_status(user_id: str, token_paths: list[Path]) -> dict:
    now = datetime.now(timezone.utc)

    status = {
        "profile_user_id": user_id,
        "callback_url": st.secrets.get("callback_url", None) if hasattr(st, "secrets") else None,
        "db": None,
        "local_files": [],
        "local_only": LOCAL_ONLY,
    }

    # DB info -- skip in LOCAL_ONLY mode, and never let DB errors crash the page
    if LOCAL_ONLY:
        status["db"] = {"skipped": "LOCAL_ONLY mode"}
    else:
        try:
            db = load_tokens_db(user_id=user_id)
            if db:
                exp = _parse_iso_dt(db.get("expires_at"))
                seconds_left = int((exp - now).total_seconds()) if exp else None
                status["db"] = {
                    "has_access_token": bool(db.get("access_token")),
                    "has_refresh_token": bool(db.get("refresh_token")),
                    "expires_at": db.get("expires_at"),
                    "seconds_left": seconds_left,
                    "expired": (seconds_left is not None and seconds_left <= 0),
                    "updated_at": db.get("updated_at"),
                }
            else:
                status["db"] = {"present": False}
        except Exception as e:
            status["db"] = {"error": f"{type(e).__name__}: {e}"}

    # Local files info
    for p in token_paths:
        exists = p.exists()
        status["local_files"].append({
            "path": str(p),
            "exists": exists,
            "size": p.stat().st_size if exists else 0,
            "mtime": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat() if exists else None
        })

    return status


# Replace your fetch_schwab_stock_holdings() function in app.py with this:

from data.schwab.schwab_helper import create_schwab_client, SchwabAuthError

def fetch_schwab_stock_holdings() -> pd.DataFrame:
    """
    Returns a DataFrame: Ticker, QTY, VALUE
    Aggregated across all accounts, equities only.
    """
    try:
        # Uses module-level LOCAL_ONLY flag (set near top of file).
        client_wrapper = create_schwab_client(USER_ID, TOKEN_PATHS, local_only=LOCAL_ONLY)
        
        # Fetch positions (handles token refresh automatically)
        data = client_wrapper.fetch_positions()
        
        # DEBUG: Show raw response structure
        st.write("🔍 DEBUG: Number of accounts:", len(data))
        
        # Parse positions
        rows = []
        for i, acct in enumerate(data):
            st.write(f"📊 Account {i+1}:")
            
            sa = acct.get("securitiesAccount", {})
            acct_type = sa.get("type", "UNKNOWN")
            st.write(f"  - Type: {acct_type}")
            
            positions = sa.get("positions", []) or []
            st.write(f"  - Total positions: {len(positions)}")
            
            equity_count = 0
            for pos in positions:
                inst = pos.get("instrument", {}) or {}
                symbol = inst.get("symbol")
                asset_type = inst.get("assetType")
                
                st.write(f"    - {symbol}: {asset_type}")
                
                if asset_type not in ("EQUITY", "COLLECTIVE_INVESTMENT", "ETF"):
                    continue
                
                equity_count += 1
                long_qty = float(pos.get("longQuantity") or 0.0)
                short_qty = float(pos.get("shortQuantity") or 0.0)
                qty = long_qty - short_qty
                mkt_value = float(pos.get("marketValue") or 0.0)
                
                if symbol:
                    rows.append({"Ticker": symbol, "QTY": qty, "VALUE": mkt_value})
                    st.write(f"      ✅ Added: {symbol} | Qty: {qty} | Value: ${mkt_value:,.2f}")
            
            st.write(f"  - EQUITY positions: {equity_count}")
        
        st.write(f"🎯 Total equity rows collected: {len(rows)}")
        
        if not rows:
            st.warning("⚠️ No EQUITY positions found in any Schwab accounts.")
            st.info("This could mean: 1) All positions are cash/options/futures, or 2) Account structure is different than expected")
            return pd.DataFrame(columns=["Ticker", "QTY", "VALUE"])
        
        out = (
            pd.DataFrame(rows)
            .groupby("Ticker", as_index=False)
            .agg({"QTY": "sum", "VALUE": "sum"})
        )
        
        st.write(f"📈 Final holdings DataFrame ({len(out)} unique tickers):")
        st.dataframe(out)
        
        return out
        
    except SchwabAuthError as e:
        # User-friendly error message
        st.error(f"🔐 Schwab Authentication Error:\n\n{str(e)}")
        return pd.DataFrame(columns=["Ticker", "QTY", "VALUE"])
    
    except Exception as e:
        st.error(f"Unexpected error fetching Schwab holdings:\n{str(e)}")
        st.exception(e)
        return pd.DataFrame(columns=["Ticker", "QTY", "VALUE"])


# Also update your schwab_auth_panel() test button:

def schwab_auth_panel():
    st.sidebar.header("🔐 Schwab Auth")

    # Profiles so LOCAL + HOSTED tokens are separate
    profile = st.sidebar.radio("Token profile", ["LOCAL", "HOSTED"], horizontal=True)
    user_id = "main_local" if profile == "LOCAL" else "main_hosted"

    token_paths = [Path(p) for p in TOKEN_PATHS]
    st.sidebar.caption(f"DB user_id: `{user_id}`")

    with st.sidebar.expander("Status", expanded=True):
        st.json(schwab_token_status(user_id, token_paths))

    col1, col2 = st.sidebar.columns(2)

    if col1.button("📥 DB → Local"):
        if LOCAL_ONLY:
            st.sidebar.info("LOCAL_ONLY mode -- DB sync skipped.")
        else:
            try:
                ok = sync_db_to_local_multi(user_id, token_paths)
                st.sidebar.success(f"DB → Local sync: {ok}")
            except Exception as e:
                st.sidebar.error(f"DB sync failed: {e}")

    if col2.button("📤 Local → DB"):
        if LOCAL_ONLY:
            st.sidebar.info("LOCAL_ONLY mode -- DB sync skipped.")
        else:
            try:
                sync_local_to_db_multi(user_id, token_paths)
                st.sidebar.success("Local → DB sync done")
            except Exception as e:
                st.sidebar.error(f"DB sync failed: {e}")

    st.sidebar.divider()

    # Clear buttons
    st.sidebar.subheader("Reset / Re-auth")
    st.sidebar.caption("Clears tokens so next Schwab call forces a fresh login.")

    c1, c2 = st.sidebar.columns(2)

    if c1.button("🗑️ Clear LOCAL files"):
        for p in token_paths:
            try:
                p.unlink(missing_ok=True)
            except Exception as e:
                st.sidebar.warning(f"Could not delete {p}: {e}")
        st.sidebar.success("Local token files cleared.")

    if c2.button("🗑️ Clear DB tokens"):
        if LOCAL_ONLY:
            st.sidebar.info("LOCAL_ONLY mode -- skipped.")
        else:
            try:
                delete_tokens_db(user_id=user_id)
                st.sidebar.success("DB tokens cleared.")
            except Exception as e:
                st.sidebar.error(f"DB delete failed: {e}")

    if st.sidebar.button("🔥 Clear BOTH (DB + Local)", type="primary"):
        for p in token_paths:
            try:
                p.unlink(missing_ok=True)
            except Exception as e:
                st.sidebar.warning(f"Could not delete {p}: {e}")
        if not LOCAL_ONLY:
            try:
                delete_tokens_db(user_id=user_id)
            except Exception as e:
                st.sidebar.error(f"DB delete failed: {e}")
        st.sidebar.success("✅ Cleared local tokens. Next Schwab call will require login.")

    st.sidebar.divider()

    # Test connection with better error handling
    st.sidebar.subheader("Test")
    
    col_a, col_b = st.sidebar.columns(2)
    
    # Normal test (uses existing tokens)
    if col_a.button("✅ Test", help="Test with existing tokens"):
        try:
            client_wrapper = create_schwab_client(user_id, token_paths)
            data = client_wrapper.fetch_positions()
            st.sidebar.success(f"✅ Schwab OK! Found {len(data)} accounts.")
            
        except SchwabAuthError as e:
            st.sidebar.error(str(e))
            
        except Exception as e:
            st.sidebar.error(f"Unexpected error: {str(e)}")
            st.sidebar.exception(e)
    
    # Force new login (clears tokens and triggers OAuth)
    if col_b.button("🔐 Login", help="Force new OAuth login", type="primary"):
        st.sidebar.info("🌐 Starting OAuth flow...")
        st.sidebar.warning(
            "⚠️ IMPORTANT:\n"
            "1. A browser window will open\n"
            "2. Login to Schwab\n"
            "3. After login, you'll see 'Site can't be reached'\n"
            "4. COPY the full URL from browser\n"
            "5. Check your VSCode TERMINAL below\n"
            "6. Look for: 'Paste the callback URL here:'\n"
            "7. PASTE the URL and hit Enter"
        )
        
        try:
            # Clear tokens first
            for p in token_paths:
                p.unlink(missing_ok=True)
            if not LOCAL_ONLY:
                try:
                    delete_tokens_db(user_id=user_id)
                except Exception as e:
                    st.sidebar.warning(f"DB clear skipped: {e}")
            
            # Force OAuth flow
            client_wrapper = create_schwab_client(user_id, token_paths)
            client = client_wrapper.get_client(force_new_auth=True)
            
            # If we get here, auth succeeded
            st.sidebar.success("✅ Login successful!")
            st.sidebar.info("Now click 'Local → DB' to save tokens to database.")
            
        except Exception as e:
            st.sidebar.error(f"Login failed: {str(e)}")
            st.sidebar.exception(e)





def main():

    st.set_page_config(page_title="Supertrend + MOST RSI + ADXR", layout="wide")
    st.title("🟢 Exact KivancOzbilgic Supertrend + MOST RSI + ADXR — Stocks 1D + Crypto 4H")

    try:
        test_path = OUTPUTS_DIR / "_write_test.txt"
        test_path.write_text("ok\n", encoding="utf-8")
        # st.success(f"Write test OK: {test_path}")
    except Exception as e:
        print("Write test FAILED:", e)
        st.error("Write test FAILED — outputs folder is not writable:")
        st.exception(e)


    schwab_auth_panel()

    with st.sidebar:
        st.subheader("🔐 Schwab Token (DB)")

        if LOCAL_ONLY:
            st.caption("LOCAL_ONLY mode -- DB token panel disabled.")
        else:
            try:
                t = load_tokens_db(USER_ID)
            except Exception as e:
                t = None
                st.error(f"DB unreachable: {e}")

            if t:
                st.write("DB token expires:",
                        datetime.fromtimestamp(t["expires_at"]).strftime("%Y-%m-%d %H:%M:%S"))
                if st.button("⬇️ Sync DB → local (for schwabdev)"):
                    ok = sync_db_to_local_multi(USER_ID, TOKEN_PATHS)
                    st.success("Synced DB → local ✅" if ok else "No DB token found ❌")
                if st.button("⬆️ Sync local → DB (after login/refresh)"):
                    ok = sync_local_to_db_multi(USER_ID, TOKEN_PATHS)
                    st.success("Synced local → DB ✅" if ok else "No valid local token ❌")
            else:
                st.warning("No token in DB yet.")
                st.caption("After you login once, click 'Sync local → DB'.")

    with st.sidebar:
        st.subheader("🎛️ Macro Regime Override")
        regime_options = ["AUTO", "BULL", "NEUTRAL", "BEAR"]
        default_idx = regime_options.index(MACRO_REGIME_OVERRIDE) \
            if MACRO_REGIME_OVERRIDE in regime_options else 0
        macro_override = st.selectbox(
            "Override macro regime:",
            regime_options,
            index=default_idx,
            help="AUTO = computed from VIX+SPY+breadth. "
                 "Set BULL/NEUTRAL/BEAR to force a regime for testing. "
                 "Can also be set via .env: MACRO_REGIME_OVERRIDE=BULL"
        )
        if macro_override != "AUTO":
            st.warning(f"⚠️ Macro regime OVERRIDDEN → {macro_override}")

    # @st.cache_data(ttl=120)






    # -----------------------
    # TOP: Left/Right blocks
    # -----------------------
    left, right = st.columns([1, 1])

    with left:
        st.markdown("### Signals Explained (compact)")

        st.markdown("- **Supertrend**: BUY if price > line (uptrend), SELL if price < line (downtrend)")
        st.markdown("- **MOST RSI**: BUY if yellow MA > brown MOST line; SELL otherwise")
        st.markdown("- **ADXR State**: RISING / FALLING / FLAT / LOW_FLAT *(LOW_FLAT = stand down / chop)*")

        st.markdown("**SIGNAL-Super-MOST-ADXR** logic:")
        st.markdown("• **EXIT** → Supertrend=SELL")
        st.markdown("• **BUY** → Supertrend=BUY AND MOST=BUY AND ADXR=RISING")
        st.markdown("• **HOLD** → Supertrend=BUY but **not aligned**:")
        st.markdown("   - MOST=SELL  **OR**  ADXR=FLAT/FALLING")
        st.markdown("• **STANDDOWN** → ADXR=LOW_FLAT (avoid new trades)")
        st.markdown("---")
        st.markdown("**📝 Stocks Notes**")
        for note in STOCKS_NOTES:
            st.markdown(f"- {note}")
    with right:
        st.markdown("### 📊 Stock Market Context")

        vix = fetch_vix_value()
        spy_close, spy_ma200, spy_status = fetch_spy_vs_200ma()

        c1, c2 = st.columns(2)
        with c1:
            st.metric("VIX level", "N/A" if np.isnan(vix) else f"{vix:.2f}")
        with c2:
            st.metric("SPY vs 200MA", spy_status)

        if not np.isnan(spy_close) and not np.isnan(spy_ma200):
            st.caption(f"SPY Close: {spy_close:.2f}  |  200MA: {spy_ma200:.2f}")

        breadth = breadth_proxy_from_spy(spy_close, spy_ma200)
        st.markdown("**Breadth (proxy): % of S&P 500 stocks above 200MA**")
        if np.isnan(breadth["pct"]):
            st.write("Current: N/A")
        else:
            st.write(f"Current: **{breadth['pct']:.0f}%** → {breadth['action']}")

        st.code(
            "% of S&P stocks > 200-MA    Your Action\n"
            ">60%   ✅ Breadth is healthy → Trade full size\n"
            "50–60% 🟡 Breadth weakening → Trade half size\n"
            "<50%   🔴 Breadth poor → Sit out",
            language="text",
        )

        st.markdown("**Position Sizing Framework (3 filters):**")
        st.markdown("- VIX < 20 ✅  + Breadth healthy ✅  + SPY > 200MA ✅  → **Risk 2% per trade**")
        st.markdown("- VIX < 20 ✅  + Breadth diverging ⚠️  + SPY > 200MA ✅  → **Risk 1% per trade**")
        st.markdown("- VIX 20–30 ⚠️ + Either breadth OR 200MA warning → **Risk 0.5% per trade**")
        st.markdown("- VIX > 30 ❌ OR SPY < 200MA ❌ → **Sit out**")

        # ── Compute macro regime ──
        macro_info = compute_macro_regime(
            vix=vix,
            spy_above_200ma=(spy_status == "ABOVE"),
            breadth_pct=breadth["pct"],
            override=macro_override,
        )
        macro_regime = macro_info["regime"]

        st.markdown("---")
        regime_icons = {"BULL": "🟢", "NEUTRAL": "🟡", "BEAR": "🔴"}
        st.markdown(
            f"### Macro Regime: {regime_icons.get(macro_regime, '')} **{macro_regime}** "
            f"(Risk {macro_info['risk_pct']}%/trade)"
        )
        st.caption(macro_info["reason"])
        if macro_info["overridden"]:
            st.warning("⚠️ Regime is manually overridden — not computed from market data")


    st.divider()




    st.subheader("📈 Stocks 1D Signals")
    try:
        # Check CSV age and auto-refresh if older than 1 hour
        csv_exists = STOCKS_CSV.exists()
        csv_age_minutes = None
        needs_refresh = False
        
        if csv_exists:
            csv_mtime = STOCKS_CSV.stat().st_mtime
            csv_age_seconds = datetime.now(timezone.utc).timestamp() - csv_mtime
            csv_age_minutes = int(csv_age_seconds / 60)
            
            if csv_age_minutes > 60:  # Older than 1 hour
                needs_refresh = True
                st.warning(f"⚠️ Stock data is {csv_age_minutes} minutes old (>{csv_age_minutes//60}h). Auto-refreshing...")
        else:
            needs_refresh = True
            st.info("No stock data found. Computing for the first time...")
        
        # Auto-refresh if needed
        if needs_refresh:
            with st.spinner("Computing stock signals..."):
                df_stocks = build_stocks_signals_table(
                    STOCK_TICKERS,
                    atr_period=ATR_PERIOD,
                    atr_multiplier=ATR_MULTIPLIER,
                    rsi_period=RSI_PERIOD,
                    vol_lookback=VOL_LOOKBACK,
                    vol_multiplier=VOL_MULTIPLIER,
                    rsi_buy_threshold=RSI_BUY_THRESHOLD,
                    adxr_len=ADXR_LEN,
                    adxr_lenx=ADXR_LENX,
                    adxr_low_threshold=ADXR_LOW_THRESHOLD,
                    adxr_flat_eps=ADXR_FLAT_EPS,
                )
                df_stocks.to_csv(STOCKS_CSV, index=False)
                st.success("✅ Stock data refreshed!")
        else:
            # Read existing CSV
            df_stocks = pd.read_csv(STOCKS_CSV)
            if csv_age_minutes is not None:
                st.caption(f"📅 Stock data age: {csv_age_minutes} minutes old")

        # --- Add Schwab portfolio columns (QTY, VALUE) ---
        st.write("🔄 Fetching Schwab holdings...")
        try:
            holdings = fetch_schwab_stock_holdings()
            st.write(f"✅ Got {len(holdings)} holdings from Schwab")
            
            # Show what we got
            if not holdings.empty:
                st.write("Holdings preview:")
                st.dataframe(holdings)
            
            df_stocks = df_stocks.merge(holdings, on="Ticker", how="left")
            st.write("✅ Merged holdings with signals")
            st.caption(
                "Legend — **MRC_Zone** (Mean Reversion Channel): "
                "🔴 **Strong_OB** = at/above R2 (very stretched up) · "
                "🟠 **OB** = Overbought (R1→R2) · "
                "Above_Mean / Below_Mean = mild · "
                "🔵 **Near_Mean** = fair value · "
                "🟢 **OS** = Oversold (S1→S2) · "
                "🟩 **Strong_OS** = at/below S2 (very stretched down). "
                "OB = Overbought, OS = Oversold."
            )
            
        except SchwabAuthError as e:
            st.error(f"Schwab auth failed: {e}")
            df_stocks["QTY"] = np.nan
            df_stocks["VALUE"] = np.nan
            
        except Exception as e:
            # Don't silence errors - show them!
            st.error(f"Error fetching Schwab holdings: {str(e)}")
            st.exception(e)
            df_stocks["QTY"] = np.nan
            df_stocks["VALUE"] = np.nan

        # Fill blanks for non-held tickers
        if "QTY" in df_stocks.columns:
            df_stocks["QTY"] = df_stocks["QTY"].fillna(0)
        if "VALUE" in df_stocks.columns:
            df_stocks["VALUE"] = df_stocks["VALUE"].fillna(0.0)

        # --- Add macro regime + action columns ---
        df_stocks = add_macro_regime_columns(df_stocks, macro_regime)

        # --- Ensure Market_Cap_M is numeric for proper sorting ---
        if "Market_Cap_M" in df_stocks.columns:
            df_stocks["Market_Cap_M"] = pd.to_numeric(df_stocks["Market_Cap_M"], errors="coerce")

        # --- Reorder columns ---
        # Layout:
        #   ... SIGNAL-Super-MOST-ADXR | MRC_Zone | QTY | VALUE | Score_30...Score_Weighted
        #       | %RET30...%RET120 | Earnings_Alert | Market_Cap_M
        #       | MRC_Dist_Pct | MRC_R2 | MRC_R1 | MRC_Mean | MRC_S1 | MRC_S2 | ...
        # MRC_Zone is pulled forward (right after the main signal) for at-a-glance scanning.
        # The numeric MRC band block stays grouped together after Market_Cap_M.
        cols = list(df_stocks.columns)

        # Pull out columns we want to place explicitly
        priority_cols = [
            "QTY", "VALUE",
            "Score_30", "Score_60", "Score_90", "Score_120", "Score_Weighted",
            "%RET30", "%RET60", "%RET90", "%RET120",
            "Earnings_Alert", "Market_Cap_M",
            # ── Mean Reversion Channel numeric block ──
            # (MRC_Zone is pulled forward to sit next to SIGNAL-Super-MOST-ADXR; see below)
            "MRC_Dist_Pct",
            "MRC_R2", "MRC_R1", "MRC_Mean", "MRC_S1", "MRC_S2",
        ]
        for c in priority_cols:
            if c in cols:
                cols.remove(c)
        # Also pull MRC_Zone out — we'll place it separately, right after the signal column
        if "MRC_Zone" in cols:
            cols.remove("MRC_Zone")

        insert_after = "SIGNAL-Super-MOST-ADXR"
        if insert_after in cols:
            idx = cols.index(insert_after) + 1
            # Insert MRC_Zone first so it lands immediately after the signal
            if "MRC_Zone" in df_stocks.columns:
                cols.insert(idx, "MRC_Zone")
                idx += 1
            # Then insert the rest of the priority cols
            for extra_col in reversed(priority_cols):
                if extra_col in df_stocks.columns:
                    cols.insert(idx, extra_col)
        else:
            head = ["Ticker", "QTY", "VALUE"]
            mrc_zone_block = ["MRC_Zone"] if "MRC_Zone" in df_stocks.columns else []
            cols = head + mrc_zone_block + priority_cols + [
                c for c in cols if c not in tuple(head) + tuple(mrc_zone_block) + tuple(priority_cols)
            ]

        # Move Timeframe and Bar Time to the end
        for move_col in ["Timeframe", "Bar Time"]:
            if move_col in cols:
                cols.remove(move_col)
                cols.append(move_col)

        df_stocks = df_stocks[cols]

        # --- Multi-column sort ---
        sortable_cols = [c for c in df_stocks.columns if df_stocks[c].dtype in ("int64", "float64", "int32", "float32")]
        sort_by = st.multiselect("Sort by (in order of priority)", sortable_cols, default=[], key="stock_sort_cols")
        if sort_by:
            sort_order = st.radio("Sort order", ["Descending", "Ascending"], horizontal=True, key="stock_sort_order")
            df_stocks = df_stocks.sort_values(by=sort_by, ascending=(sort_order == "Ascending"), na_position="last")

        # --- Style MRC_Zone with background colors + emoji prefix ---
        # Soft pastels for the colored cells. We also prepend an emoji so the
        # zone is still recognizable when CSVs/HTML are viewed somewhere that
        # strips the styling (e.g. GitHub renders).
        # Above_Mean / Below_Mean / N/A are intentionally left unstyled (and
        # un-decorated) — only the actionable extremes get attention.
        _MRC_ZONE_EMOJI = {
            "Strong_OB": "🔴",
            "OB":        "🟠",
            "Near_Mean": "🔵",
            "OS":        "🟢",
            "Strong_OS": "🟩",
        }
        _MRC_ZONE_COLORS = {
            "Strong_OB": "background-color: #ff6b6b; color: #1a1a1a;",  # red — at/above R2
            "OB":        "background-color: #ffd699; color: #1a1a1a;",  # light orange — R1→R2
            "Near_Mean": "background-color: #a8c8e8; color: #1a1a1a;",  # blue — fair value
            "OS":        "background-color: #b8e0b8; color: #1a1a1a;",  # light green — S1→S2
            "Strong_OS": "background-color: #5fa86f; color: #ffffff;",  # dark green — at/below S2
        }

        def _decorate_mrc_zone(val: object) -> str:
            """Prepend the legend emoji to the zone label for display."""
            s = str(val) if val is not None else ""
            emoji = _MRC_ZONE_EMOJI.get(s, "")
            return f"{emoji} {s}".strip() if emoji else s

        def _zone_key_from_decorated(val: object) -> str:
            """Strip the leading emoji to recover the raw zone key (for color lookup)."""
            s = str(val) if val is not None else ""
            for emoji in _MRC_ZONE_EMOJI.values():
                if s.startswith(emoji + " "):
                    return s[len(emoji) + 1:]
            return s

        def _color_mrc_zone(val):
            return _MRC_ZONE_COLORS.get(_zone_key_from_decorated(val), "")

        if "MRC_Zone" in df_stocks.columns:
            # Decorate a *display copy* so the underlying df_stocks (used by the
            # fund sub-tables below) stays clean and emoji isn't double-applied.
            df_stocks_display = df_stocks.copy()
            df_stocks_display["MRC_Zone"] = df_stocks_display["MRC_Zone"].map(_decorate_mrc_zone)
            styled = df_stocks_display.style.applymap(_color_mrc_zone, subset=["MRC_Zone"])
            st.dataframe(styled, width="stretch")
        else:
            st.dataframe(df_stocks, width="stretch")

        # -----------------------
        # IO Fund & InvestAnswers sub-tables
        # -----------------------
        # Map list tickers to the Ticker column in df_stocks
        # Some list entries like GOOGL map to GOOG, BTCUSD/LINKUSD are crypto-only (skip)
        _TICKER_ALIAS = {"GOOGL": "GOOG"}
        _CRYPTO_ONLY = {"BTCUSD", "LINKUSD"}

        def _filter_fund_df(df: pd.DataFrame, fund_list: list[str]) -> pd.DataFrame:
            mapped = [_TICKER_ALIAS.get(t, t) for t in fund_list if t not in _CRYPTO_ONLY]
            return df[df["Ticker"].isin(mapped)].copy()

        for label, fund_list in [
            ("📌 BETH Fund", BETH_FUNDS),
            ("📌 IO Fund", IO_FUND),
            ("📌 InvestAnswers", INVESTANSWERS),
            ("📌 Chitra Stocks", CHITRA_TICKERS),
        ]:
            st.divider()
            st.subheader(label)
            df_fund = _filter_fund_df(df_stocks, fund_list)

            if df_fund.empty:
                st.info(f"No matching tickers found for {label}.")
            else:
                # Same sort controls, unique keys per fund
                fund_key = label.replace(" ", "_").replace("📌_", "")
                sortable_fund = [c for c in df_fund.columns if df_fund[c].dtype in ("int64", "float64", "int32", "float32")]
                sort_fund = st.multiselect(
                    "Sort by (in order of priority)",
                    sortable_fund,
                    default=[],
                    key=f"{fund_key}_sort_cols",
                )
                if sort_fund:
                    sort_fund_order = st.radio(
                        "Sort order",
                        ["Descending", "Ascending"],
                        horizontal=True,
                        key=f"{fund_key}_sort_order",
                    )
                    df_fund = df_fund.sort_values(
                        by=sort_fund,
                        ascending=(sort_fund_order == "Ascending"),
                        na_position="last",
                    )
                # Apply same MRC_Zone coloring + emoji as the main table
                if "MRC_Zone" in df_fund.columns:
                    df_fund_display = df_fund.copy()
                    df_fund_display["MRC_Zone"] = df_fund_display["MRC_Zone"].map(_decorate_mrc_zone)
                    styled_fund = df_fund_display.style.applymap(_color_mrc_zone, subset=["MRC_Zone"])
                    st.dataframe(styled_fund, width="stretch")
                else:
                    st.dataframe(df_fund, width="stretch")

                # Note which tickers are crypto-only and not shown
                crypto_only_in_list = [t for t in fund_list if t in _CRYPTO_ONLY]
                if crypto_only_in_list:
                    st.caption(f"ℹ️ Crypto-only tickers (see crypto table): {', '.join(crypto_only_in_list)}")

    except Exception as e:
        st.error(f"Error loading stock signals: {e}")
        st.exception(e)
    # -----------------------
    # Crypto Context block
    # -----------------------
    st.markdown("### 🪙 Crypto Market Context")

    cg_err = None
    total_err = None
    alt_err = None

    try:
        cg = fetch_coingecko_global()
    except Exception as e:
        cg = {"total_mcap_usd": np.nan, "btc_dom": np.nan, "eth_dom": np.nan}
        cg_err = str(e)

    total_hist = None
    try:
        total_hist = fetch_total_mcap_history_coingecko(days=900)
        if not isinstance(total_hist, pd.DataFrame):
            raise ValueError(f"Expected DataFrame from CoinGecko history, got: {type(total_hist)}")
    except Exception as e:
        try:
            total_hist = fetch_total_mcap_history_coinmarketcap(days=900)
        except Exception as e2:
            total_err = f"CoinGecko history failed: {e} | CMC fallback failed: {e2}"

    total_ctx = compute_total_vs_200ma(total_hist) if total_hist is not None else {
        "mcap": np.nan, "ma200": np.nan, "status": "N/A", "days_below": None, "phase": "N/A"
    }

    try:
        alt = fetch_altcoin_season_index()
    except Exception as e:
        alt = {"score": np.nan, "label": "N/A"}
        alt_err = str(e)

    k1, k2, k3 = st.columns(3)
    with k1:
        st.metric("TOTAL (mcap)", fmt_usd_compact(cg.get("total_mcap_usd", np.nan)))
    with k2:
        bd = cg.get("btc_dom", np.nan)
        st.metric("BTC.D", "N/A" if np.isnan(bd) else f"{bd:.2f}%")
    with k3:
        sc = alt.get("score", np.nan)
        st.metric("Altcoin Season", "N/A" if np.isnan(sc) else f"{int(sc)}/100 ({alt.get('label','N/A')})")

    st.markdown("**Filter #2: Total Crypto Market Cap Trend (TOTAL vs 200MA)**")
    if not np.isnan(total_ctx.get("mcap", np.nan)) and not np.isnan(total_ctx.get("ma200", np.nan)):
        st.write(f"- TOTAL: **{fmt_usd_compact(total_ctx['mcap'])}**")
        st.write(f"- 200MA: **{fmt_usd_compact(total_ctx['ma200'])}**")
        st.write(f"- Status: **{total_ctx['status']}**")
        if total_ctx["status"] == "BELOW":
            st.write(f"- Days below 200MA (consecutive): **{total_ctx['days_below']}**")
        st.write(f"- Phase: **{total_ctx['phase']}**")
    else:
        st.write("TOTAL vs 200MA: N/A (history fetch failed or not enough data)")

    st.code(
        "Rule: TOTAL crypto mcap vs 200-day MA\n"
        "🟢 Bull:  TOTAL > 200MA             → Safe to trade crypto\n"
        "🟡 Trans: TOTAL < 200MA (<30 days)  → 50% size, BTC/ETH only\n"
        "🔴 Bear:  TOTAL < 200MA (>30 days)  → Sit out crypto",
        language="text",
    )

    if cg_err:
        st.caption(f"CoinGecko global fetch issue: {cg_err}")
    if total_err:
        st.caption(f"TOTAL history issue: {total_err}")
    if alt_err:
        st.caption(f"Altcoin index issue: {alt_err}")


    st.divider()


    # -----------------------
    # Refresh button + CSV outputs
    # -----------------------
    if st.button("🔄 Refresh signals (recompute + rewrite CSVs)"):
        try: 
            st.info("Refresh clicked — starting compute...")
            with st.spinner("Computing stock signals..."):
                df_stocks = build_stocks_signals_table(
                    STOCK_TICKERS,
                    atr_period=ATR_PERIOD,
                    atr_multiplier=ATR_MULTIPLIER,
                    rsi_period=RSI_PERIOD,
                    vol_lookback=VOL_LOOKBACK,
                    vol_multiplier=VOL_MULTIPLIER,
                    rsi_buy_threshold=RSI_BUY_THRESHOLD,
                    adxr_len=ADXR_LEN,
                    adxr_lenx=ADXR_LENX,
                    adxr_low_threshold=ADXR_LOW_THRESHOLD,
                    adxr_flat_eps=ADXR_FLAT_EPS,
                )
                df_stocks.to_csv(os.path.join(OUTPUTS_DIR, "supertrend_stocks_1d.csv"), index=False)

            with st.spinner("Computing crypto signals + wallet balances..."):
                # NEW: Use the consolidated function that does everything
                df_crypto = build_complete_crypto_table(
                    CRYPTO_TICKERS,
                    gecko_pools=CRYPTO_NOT_FOUND_YAHOO,
                    atr_period=ATR_PERIOD,
                    atr_multiplier=ATR_MULTIPLIER,
                    rsi_period=RSI_PERIOD,
                    vol_lookback=VOL_LOOKBACK,
                    vol_multiplier=VOL_MULTIPLIER,
                    rsi_buy_threshold=RSI_BUY_THRESHOLD,
                    adxr_len=ADXR_LEN,
                    adxr_lenx=ADXR_LENX,
                    adxr_low_threshold=ADXR_LOW_THRESHOLD,
                    adxr_flat_eps=ADXR_FLAT_EPS,
                )
                df_crypto.to_csv(os.path.join(OUTPUTS_DIR, "supertrend_crypto_4h.csv"), index=False)

            st.success("Done. CSVs updated in outputs/.")
        except Exception as e:
            st.error("Refresh failed — here is the exact error:")
            st.exception(e)


    # -----------------------
    # Display Crypto Table
    # -----------------------
    st.subheader("₿ Crypto 4H Signals")
    try:
        # Check CSV age and auto-refresh if older than 1 hour
        csv_exists = CRYPTO_CSV.exists()
        csv_age_minutes = None
        needs_refresh = False
        
        if csv_exists:
            csv_mtime = CRYPTO_CSV.stat().st_mtime
            csv_age_seconds = datetime.now(timezone.utc).timestamp() - csv_mtime
            csv_age_minutes = int(csv_age_seconds / 60)
            
            if csv_age_minutes > 60:  # Older than 1 hour
                needs_refresh = True
                st.warning(f"⚠️ Data is {csv_age_minutes} minutes old (>{csv_age_minutes//60}h). Auto-refreshing...")
        else:
            needs_refresh = True
            st.info("No crypto data found. Computing for the first time...")
        
        # Auto-refresh if needed
        if needs_refresh:
            with st.spinner("Computing crypto signals + wallet balances..."):
                df_crypto = build_complete_crypto_table(
                    CRYPTO_TICKERS,
                    gecko_pools=CRYPTO_NOT_FOUND_YAHOO,
                    atr_period=ATR_PERIOD,
                    atr_multiplier=ATR_MULTIPLIER,
                    rsi_period=RSI_PERIOD,
                    vol_lookback=VOL_LOOKBACK,
                    vol_multiplier=VOL_MULTIPLIER,
                    rsi_buy_threshold=RSI_BUY_THRESHOLD,
                    adxr_len=ADXR_LEN,
                    adxr_lenx=ADXR_LENX,
                    adxr_low_threshold=ADXR_LOW_THRESHOLD,
                    adxr_flat_eps=ADXR_FLAT_EPS,
                )
                df_crypto.to_csv(CRYPTO_CSV, index=False)
                st.success("✅ Crypto data refreshed!")
        else:
            # Read existing CSV
            df_crypto = pd.read_csv(CRYPTO_CSV)
            if csv_age_minutes is not None:
                st.caption(f"📅 Data age: {csv_age_minutes} minutes old")

        # Style ACTION column
        def _style_action(val):
            if isinstance(val, str) and val.startswith("🔴"):
                return "color: red; font-weight: 700;"
            return ""

        # MRC_Zone styling for crypto — same emoji + background as the stocks table.
        # Defined locally so this block is self-contained even though the same
        # maps exist in the stocks branch above.
        _CRYPTO_MRC_EMOJI = {
            "Strong_OB": "🔴", "OB": "🟠",
            "Near_Mean": "🔵",
            "OS": "🟢", "Strong_OS": "🟩",
        }
        _CRYPTO_MRC_COLORS = {
            "Strong_OB": "background-color: #ff6b6b; color: #1a1a1a;",
            "OB":        "background-color: #ffd699; color: #1a1a1a;",
            "Near_Mean": "background-color: #a8c8e8; color: #1a1a1a;",
            "OS":        "background-color: #b8e0b8; color: #1a1a1a;",
            "Strong_OS": "background-color: #5fa86f; color: #ffffff;",
        }

        def _decorate_mrc_zone_crypto(val):
            s = str(val) if val is not None else ""
            e = _CRYPTO_MRC_EMOJI.get(s, "")
            return f"{e} {s}".strip() if e else s

        def _color_mrc_zone_crypto(val):
            s = str(val) if val is not None else ""
            for e in _CRYPTO_MRC_EMOJI.values():
                if s.startswith(e + " "):
                    s = s[len(e) + 1:]
                    break
            return _CRYPTO_MRC_COLORS.get(s, "")

        df_crypto_display = df_crypto.copy()
        if "MRC_Zone" in df_crypto_display.columns:
            df_crypto_display["MRC_Zone"] = df_crypto_display["MRC_Zone"].map(_decorate_mrc_zone_crypto)

        styler = df_crypto_display.style.applymap(_style_action, subset=["ACTION"])
        if "MRC_Zone" in df_crypto_display.columns:
            styler = styler.applymap(_color_mrc_zone_crypto, subset=["MRC_Zone"])
        st.dataframe(styler, use_container_width=True)
        

        # ---------------------------
        # Portfolio Totals
        # ---------------------------
        alt_total = 0.0
        usdc_total = 0.0
        grand_total = 0.0
        alt_pct_total = 0.0

        if "ALT USD Val" in df_crypto.columns:
            alt_total = float(
                pd.to_numeric(df_crypto["ALT USD Val"], errors="coerce")
                .fillna(0.0)
                .sum()
            )

        if "USDC Value" in df_crypto.columns:
            usdc_total = float(
                pd.to_numeric(df_crypto["USDC Value"], errors="coerce")
                .fillna(0.0)
                .sum()
            )

        if "Total Val" in df_crypto.columns:
            grand_total = float(
                pd.to_numeric(df_crypto["Total Val"], errors="coerce")
                .fillna(0.0)
                .sum()
            )
        if grand_total > 0:
            alt_pct_total = (alt_total / grand_total) * 100.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total ALT USD Val", f"${alt_total:,.2f}")
        c2.metric("Total USDC Value", f"${usdc_total:,.2f}")
        c3.metric("Grand Total (ALT + USDC)", f"${grand_total:,.2f}")
        c4.metric("Total ALT %", f"{alt_pct_total:.2f}%")



    except Exception as e:
        st.error(f"Error loading crypto signals: {e}")
        st.exception(e)




if __name__ == "__main__":
    main()