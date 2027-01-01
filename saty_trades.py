#!/usr/bin/env python3
"""
saty_trades.py — every closed SATY trade in two Google Sheets, with summaries.

User, 2026-12-31: "track P&L continuously ... create SATY-CRYPTO-TRADES ... with
all trades and give me summaries on that sheet like [the CC-CSP tab] ... also
SATY-0DTE-TRADES for the 3m live, 10m, 3m+prep ... separate sheets for LIVE and
PAPER ... all paper ones on 1 sheet with a category". And: "we are live only
with ZEC and VIRTUAL - stop any paper references on these".

TWO WORKBOOKS, each with a LIVE tab and a PAPER tab:
  crypto  SATY-CRYPTO-TRADES  LIVE  = real Hyperliquid trades (live.json per coin)
                              PAPER = signal-only coins (not armed: e.g. BTC, ETH).
                                      An armed coin is never listed as paper.
  0dte    SATY-0DTE-TRADES    LIVE  = real SPY options (saty_live, 3-min bot dir)
                              PAPER = every paper bot, Bot column = 10m, 3m, TW,
                                      WR, 3m+Prep (trades.csv per bot dir)

LAYOUT OF EVERY TAB (like cc_csp.py): rows 1-4 summary formulas, row 6 headers,
rows 7+ one row per closed trade, oldest first; to the right a table by
category (coin or bot) and MONTHLY TOTALS, newest first. Both are formulas.

SYNC REWRITES THE TRADE ROWS FROM THE FILES ON PI 1 (the truth), so a re-run is
always safe and nothing is ever double-counted. Don't type in rows 7+.

The service account can't create Drive files, so the user makes the two
workbooks and shares them (Editor) with the same service account as
SATY-BOT-JOURNAL. The IDs live only on Pi 1 (public repo):
~/.config/myTrading/saty-trades-ids.json, set by the verb
`saty_trades crypto <link>` / `saty_trades 0dte <link>`.

    .venv/bin/python saty_trades.py sync          # both books (what the hourly run does)
    .venv/bin/python saty_trades.py show          # print the rows, write nothing
"""
from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

PT = ZoneInfo("America/Los_Angeles")
UTC = timezone.utc
STATE_BASE = Path(os.getenv("MYTRADING_STATE_DIR",
                            Path.home() / ".local" / "state" / "myTrading"))
IDS_FILE = Path(os.getenv("SATY_TRADES_IDS_FILE",
                          Path.home() / ".config" / "myTrading" / "saty-trades-ids.json"))
BOOKS = {"crypto": "SATY-CRYPTO-TRADES", "0dte": "SATY-0DTE-TRADES"}
CRYPTO_COINS = ("VIRTUAL", "BTC", "ETH", "ZEC")
FEE = 0.00045                                  # Hyperliquid taker, per side
FIRST = 7

# tab -> (title, headers, category column name, P&L column name)
TABS = {
    ("crypto", "LIVE"): ("SATY CRYPTO — LIVE trades on Hyperliquid (1x perps)",
                         ["Date PT", "Coin", "Side", "Size", "Entry $", "Avg exit $",
                          "Notional $", "P&L $", "Result", "Opened PT", "Closed PT", "How"],
                         "Coin", "P&L $"),
    ("crypto", "PAPER"): ("SATY CRYPTO — PAPER (coins not live), $1,000 a trade",
                          ["Date PT", "Coin", "Side", "Entry $", "Notional $", "P&L $",
                           "Result", "Opened PT", "Closed PT", "How"],
                          "Coin", "P&L $"),
    ("0dte", "LIVE"): ("SATY 0DTE — LIVE SPY options (3-min bot)",
                       ["Date", "Bot", "Side", "Symbol", "Strike", "Contracts", "Fill $",
                        "Avg exit $", "P&L $", "Result", "Opened ET", "Notes"],
                       "Bot", "P&L $"),
    ("0dte", "PAPER"): ("SATY 0DTE — PAPER bots (SPX levels, option P&L)",
                        ["Date", "Bot", "Side", "Strike", "Contracts", "Entry $", "Exit $",
                         "P&L $", "Result", "Entry at", "Exit at", "Why"],
                        "Bot", "P&L $"),
}


def _col(i: int) -> str:                       # 0 -> A
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _result(p) -> str:
    if p is None or p == "":
        return "?"
    return "Win" if p > 0 else ("Loss" if p < 0 else "Flat")


def _pt(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone(PT).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return ""


def _read(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


# ── the rows (pure: files in, lists out) ─────────────────────────────────
def crypto_dir(coin: str) -> Path:
    return STATE_BASE / f"saty-crypto-{coin.lower()}"


def crypto_live_rows(base: Path | None = None) -> list[list]:
    base = base or STATE_BASE
    rows = []
    for coin in CRYPTO_COINS:
        lt = _read(base / f"saty-crypto-{coin.lower()}" / "live.json") or {}
        for c in lt.get("closed", []):
            if c.get("pnl") is None and not c.get("entry_px"):
                continue                       # a record from before P&L was kept
            out = c.get("out") or ""
            rows.append([_pt(out)[:10], coin, c.get("side", ""), c.get("sz", ""),
                         c.get("entry_px", ""), c.get("exit_px", ""),
                         round(abs(c.get("sz") or 0) * (c.get("entry_px") or 0), 2),
                         c.get("pnl", ""), _result(c.get("pnl")),
                         _pt(c.get("opened") or c.get("at", "")), _pt(out),
                         c.get("why") or c.get("how", "")])
    return sorted(rows, key=lambda r: r[10])


def crypto_paper_rows(base: Path | None = None) -> list[list]:
    """Only coins that are NOT armed: an armed coin is live, never 'paper'."""
    base = base or STATE_BASE
    rows = []
    for coin in CRYPTO_COINS:
        d = base / f"saty-crypto-{coin.lower()}"
        if (d / "live-armed").exists():
            continue
        s = _read(d / "state.json") or {}
        for c in s.get("closed", []):
            rows.append([_pt(c["out"])[:10], coin, c["side"], c["entry"], 1000,
                         c["pnl"], _result(c["pnl"]), _pt(c["at"]), _pt(c["out"]),
                         c.get("how", "")])
    return sorted(rows, key=lambda r: r[8])


def bot_label(dirname: str) -> str:
    """State folder -> the bot's name (saty_bot.state_dir_for)."""
    if dirname == "saty":
        return "10m"
    rest = dirname[len("saty-"):]
    bar, _, kind = rest.partition("-")
    if not kind:
        return bar
    if kind == "prep":
        return f"{bar}+Prep"
    if kind == "wr":
        return "WR"
    if kind.startswith("tw"):
        return "TW"
    return rest


def odte_paper_rows(base: Path | None = None) -> list[list]:
    base = base or STATE_BASE
    rows = []
    for d in sorted(base.glob("saty*")):
        f = d / "trades.csv"
        if d.name.startswith("saty-crypto") or not f.exists():
            continue
        bot = bot_label(d.name)
        try:
            for r in csv.DictReader(f.open()):
                p = float(r["pnl"]) if r.get("pnl") not in (None, "") else None
                rows.append([r.get("date", ""), bot, r.get("side", ""), _num(r.get("strike")),
                             _num(r.get("contracts")), _num(r.get("entry")),
                             _num(r.get("exit")), p if p is not None else "", _result(p),
                             r.get("entry_at", ""), r.get("exit_at", ""), r.get("why", "")])
        except OSError:
            pass
    return sorted(rows, key=lambda r: (r[0], str(r[9])))


def odte_live_rows(base: Path | None = None) -> list[list]:
    base = base or STATE_BASE
    rows = []
    for f in sorted((base / "saty-3m").glob("live-*.json")):
        st = _read(f) or {}
        day = f.stem[len("live-"):]
        for i, t in enumerate(st.get("trades", [])):
            if st.get("open") == i:
                continue                           # still open: not a closed trade
            sold = t.get("sold") or []
            q = sum(x.get("qty", 0) for x in sold)
            avg = round(sum(x["px"] * x["qty"] for x in sold) / q, 2) if q else ""
            p = t.get("pnl")
            rows.append([day, "3m LIVE", t.get("side", ""), t.get("symbol", ""),
                         t.get("strike", ""), (q + t.get("by_hand", 0)) or t.get("want", ""),
                         t.get("fill", ""), avg, p if p is not None else "", _result(p),
                         str(t.get("opened", ""))[11:16],
                         "closed by hand: P&L is the bot's own sales only"
                         if t.get("closed_by_hand") else ""])
    return rows


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x or ""


ROWS = {("crypto", "LIVE"): crypto_live_rows, ("crypto", "PAPER"): crypto_paper_rows,
        ("0dte", "LIVE"): odte_live_rows, ("0dte", "PAPER"): odte_paper_rows}


# ── the sheet layout (formulas) ───────────────────────────────────────────
def layout(book: str, tab: str) -> tuple[dict, int]:
    """range -> values for rows 1-6 and the right-hand tables; returns the
    number of data columns (Month is the column after them)."""
    title, head, cat, pnl = TABS[(book, tab)]
    n = len(head)
    P = _col(head.index(pnl))
    C = _col(head.index(cat))
    R = _col(head.index("Result"))
    M = _col(n)                                  # Month, written with each row
    rng = lambda c: f"{c}{FIRST}:{c}"            # noqa: E731
    Pr, Cr, Rr, Mr = rng(P), rng(C), rng(R), rng(M)
    months = f'IFERROR(COUNTA(UNIQUE(FILTER({Mr},{Mr}<>""))),0)'
    trades = f'COUNTIFS({Rr},"<>")'
    c0 = n + 2                                   # a blank column, then BY <CAT>
    A, B, Cc, D, E = (_col(c0 + i) for i in range(5))
    m0 = c0 + 6
    F, G, H, I = (_col(m0 + i) for i in range(4))
    L = f"{FIRST}:"
    out = {
        "A1:A1": [[title]],
        "A2:J2": [["Total P&L", "Trades", "Wins", "Win %", "Avg / trade", "Best",
                   "Worst", "This month", "Last month", "Months"]],
        "A3:J3": [[f"=SUM({Pr})", f"={trades}", f'=COUNTIFS({Rr},"Win")',
                   f'=IFERROR(COUNTIFS({Rr},"Win")/{trades},0)',
                   f"=IFERROR(SUM({Pr})/{trades},0)", f"=IFERROR(MAX({Pr}),0)",
                   f"=IFERROR(MIN({Pr}),0)",
                   f'=SUMIFS({Pr},{Mr},TEXT(TODAY(),"yyyy-mm"))',
                   f'=SUMIFS({Pr},{Mr},TEXT(EOMONTH(TODAY(),-1),"yyyy-mm"))',
                   f"={months}"]],
        "A4:A4": [["Rows 7+ are rewritten from Pi 1's trade files every hour: don't type "
                   "in them. P&L includes fees" + (" (funding not counted)." if book == "crypto"
                                                   else ".")]],
        f"A6:{M}6": [head + ["Month"]],
        f"{A}5:{A}5": [[f"BY {cat.upper()}"]],
        f"{A}6:{E}6": [[cat, "Trades", "Wins", "Win %", "P&L $"]],
        f"{A}7:{E}7": [[f'=IFERROR(SORT(UNIQUE(FILTER({Cr},{Cr}<>""))),)',
                        f'=ARRAYFORMULA(IF({A}{L}{A}="",,COUNTIFS({Cr},{A}{L}{A})))',
                        f'=ARRAYFORMULA(IF({A}{L}{A}="",,COUNTIFS({Cr},{A}{L}{A},{Rr},"Win")))',
                        f'=ARRAYFORMULA(IF({A}{L}{A}="",,IFERROR({Cc}{L}{Cc}/{B}{L}{B},0)))',
                        f'=ARRAYFORMULA(IF({A}{L}{A}="",,SUMIFS({Pr},{Cr},{A}{L}{A})))']],
        f"{F}5:{F}5": [["MONTHLY TOTALS (newest first)"]],
        f"{F}6:{I}6": [["Month", "Trades", "Wins", "P&L $"]],
        f"{F}7:{I}7": [[f'=IFERROR(SORT(UNIQUE(FILTER({Mr},{Mr}<>"")),1,FALSE),)',
                        f'=ARRAYFORMULA(IF({F}{L}{F}="",,COUNTIFS({Mr},{F}{L}{F})))',
                        f'=ARRAYFORMULA(IF({F}{L}{F}="",,COUNTIFS({Mr},{F}{L}{F},{Rr},"Win")))',
                        f'=ARRAYFORMULA(IF({F}{L}{F}="",,SUMIFS({Pr},{Mr},{F}{L}{F})))']],
    }
    return out, n


def with_month(rows: list[list]) -> list[list]:
    return [r + [str(r[0])[:7]] for r in rows]


# ── Sheets ────────────────────────────────────────────────────────────────
def load_ids() -> dict:
    return _read(IDS_FILE) or {}


def save_id(book: str, sid: str):
    ids = load_ids()
    ids[book] = sid
    IDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    IDS_FILE.write_text(json.dumps(ids, indent=1))
    try:
        IDS_FILE.chmod(0o600)
    except OSError:
        pass


def open_book(sid: str):
    import gspread
    from google.oauth2.service_account import Credentials
    import orders_sheet as osh
    creds = os.getenv("REMOTE_OPS_CREDS",
                      os.getenv("GSHEET_CREDS", "/etc/myTrading/gsheets-ops.json"))
    return gspread.authorize(Credentials.from_service_account_file(
        creds, scopes=osh.SCOPES)).open_by_key(sid)


def write_tab(bk, book: str, tab: str, rows: list[list]) -> int:
    import contextlib
    import gspread
    lay, n = layout(book, tab)
    try:
        ws = bk.worksheet(tab)
        fresh = False
    except gspread.WorksheetNotFound:
        ws = bk.add_worksheet(title=tab, rows=max(500, len(rows) + 50), cols=n + 13)
        fresh = True
    if ws.row_count < len(rows) + FIRST + 20:
        ws.resize(rows=len(rows) + FIRST + 200)
    ws.batch_update([{"range": r, "values": v} for r, v in lay.items()],
                    value_input_option="USER_ENTERED")
    M = _col(n)
    ws.batch_clear([f"A{FIRST}:{M}{ws.row_count}"])
    data = with_month(rows)
    if data:
        ws.update(values=data, range_name=f"A{FIRST}:{M}{FIRST + len(data) - 1}",
                  value_input_option="USER_ENTERED")
    if fresh:
        with contextlib.suppress(Exception):      # cosmetics are best-effort
            c0 = n + 2
            dark = {"backgroundColor": {"red": 0.20, "green": 0.25, "blue": 0.35},
                    "textFormat": {"bold": True, "foregroundColor":
                                   {"red": 1, "green": 1, "blue": 1}}}
            ws.format("A1", {"textFormat": {"bold": True, "fontSize": 12}})
            ws.format(["A2:J2", f"A6:{M}6", f"{_col(c0)}6:{_col(c0 + 4)}6",
                       f"{_col(c0 + 6)}6:{_col(c0 + 9)}6"], dark)
            money = {"numberFormat": {"type": "CURRENCY", "pattern": "$#,##0.00"}}
            ws.format("A3:J3", {"textFormat": {"bold": True, "fontSize": 12}, **money})
            ws.format(["B3:C3", "J3"], {"numberFormat": {"type": "NUMBER", "pattern": "0"}})
            ws.format("D3", {"numberFormat": {"type": "PERCENT", "pattern": "0%"}})
            ws.format("A4", {"textFormat": {"italic": True}})
            ws.format([f"{_col(c0)}5", f"{_col(c0 + 6)}5"], {"textFormat": {"bold": True}})
            head = TABS[(book, tab)][1]
            pc = _col(head.index("P&L $"))
            ws.format([f"{pc}{FIRST}:{pc}", f"{_col(c0 + 4)}{FIRST}:{_col(c0 + 4)}",
                       f"{_col(c0 + 9)}{FIRST}:{_col(c0 + 9)}"], money)
            ws.format(f"{_col(c0 + 3)}{FIRST}:{_col(c0 + 3)}",
                      {"numberFormat": {"type": "PERCENT", "pattern": "0%"}})
            ws.freeze(rows=6)
    return len(rows)


def sync(log=print, opener=open_book) -> list[str]:
    """Rewrite both books from the files. Never raises."""
    out = []
    ids = load_ids()
    for book, name in BOOKS.items():
        sid = ids.get(book)
        if not sid:
            out.append(f"{name}: not set up (saty_trades {book} <sheet link>)")
            continue
        try:
            bk = opener(sid)
            parts = []
            for tab in ("LIVE", "PAPER"):
                rows = ROWS[(book, tab)]()
                write_tab(bk, book, tab, rows)
                pnl = sum(r[TABS[(book, tab)][1].index("P&L $")] or 0 for r in rows
                          if isinstance(r[TABS[(book, tab)][1].index("P&L $")], (int, float)))
                parts.append(f"{tab} {len(rows)} trade(s) ${pnl:,.2f}")
            out.append(f"{name}: " + ", ".join(parts))
        except Exception as e:                           # noqa: BLE001
            out.append(f"{name}: sync failed: {type(e).__name__}: {e}")
    for line in out:
        log(line)
    return out


def main(argv) -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass
    if argv[:1] == ["sync"]:
        sync()
    elif argv[:1] == ["show"]:
        for k, fn in ROWS.items():
            rows = fn()
            print(f"== {BOOKS[k[0]]} {k[1]}: {len(rows)} trade(s)")
            for r in rows[-20:]:
                print("  ", r)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
