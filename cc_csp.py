#!/usr/bin/env python3
"""
cc_csp.py
=========
The CC-CSP tab in the ORDERS book: a ledger of covered calls (CC) and
cash-secured puts (CSP) across SoFi and Schwab, with income analytics.
User, 2026-12-17: "top 5 rows for analytics ... after 10 columns give
monthly totals".

LAYOUT
  rows 1-4   analytics (formulas only)
  row 6      headers;   rows 7+  one line per cash event
  A..L       the trade (typed by `cc_add` or by hand), M = month (formula)
  O..S       monthly totals, newest first (formulas; grows down on its own)

ONE ROW PER CASH EVENT. Selling to open is +premium; buying to close is
-cost. A roll is two rows (BUY the old, SELL the new) with "roll" in Notes.
Expiring or being assigned moves no premium, so it is a Status change on the
original row, not a new row. Month = the trade date's month (cash basis).

    .venv/bin/python cc_csp.py --setup              # lay out the tab (safe to re-run)
    .venv/bin/python cc_csp.py --add "ROW; ROW"     # append trades
    .venv/bin/python cc_csp.py --check "ROW"        # parse only, write nothing

ROW = DATE, ACCT, TICKER, CC|CSP, SELL|BUY, QTY, STRIKE, EXPIRY, PRICE
      [, PREMIUM] [, STATUS] [, NOTES]
  e.g. 2026-01-05, SoFi, AAPL, CSP, SELL, 1, 200, 2026-01-16, 1.25
PREMIUM blank = PRICE x 100 x QTY (+ for SELL, - for BUY). Give the broker's
net amount when you have it (it includes fees).
"""
from __future__ import annotations

import os
import re
import sys
from datetime import date

TAB = os.getenv("GSHEET_CC_CSP_TAB", "CC-CSP")
FIRST = 7                                   # first data row
HEAD = ["Date", "Acct", "Ticker", "Type", "Action", "Qty", "Strike",
        "Expiry", "Price", "Premium $", "Status", "Notes"]
ACCTS = {"SOFI": "SoFi", "SCHWAB": "Schwab"}
STATUSES = {"OPEN": "Open", "CLOSED": "Closed", "EXPIRED": "Expired",
            "ASSIGNED": "Assigned", "ROLLED": "Rolled"}

ROW_HELP = ("ROW = DATE, ACCT, TICKER, CC|CSP, SELL|BUY, QTY, STRIKE, EXPIRY, "
            "PRICE [, PREMIUM] [, STATUS] [, NOTES]  - rows separated by ;\n"
            "e.g. 2026-01-05, SoFi, AAPL, CSP, SELL, 1, 200, 2026-01-16, 1.25")

D = f"{FIRST}:"                              # shorthand for open ranges


def _r(col: str) -> str:
    return f"{col}{FIRST}:{col}"


def layout() -> dict[str, list[list[str]]]:
    """range -> values. Formulas only above row 7 and in M6 / O6:S7, so a
    re-run never touches a typed trade."""
    J, Dd, M, K, B, E = (_r(c) for c in "JDMKBE")
    months = f'IFERROR(COUNTA(UNIQUE(FILTER({M},{M}<>""))),0)'
    return {
        "A1:L1": [["CC / CSP INCOME — covered calls + cash-secured puts",
                   "", "", "", "", "", "", "", "", "", "",
                   "rows 1-4 are formulas: type trades from row 7"]],
        "A2:J2": [["CC total", "CSP total", "ALL total", "Avg / month",
                   "Last month", "This month", "Months", "Open rows",
                   "SoFi total", "Schwab total"]],
        "A3:J3": [[f'=SUMIFS({J},{Dd},"CC")',
                   f'=SUMIFS({J},{Dd},"CSP")',
                   f"=SUM({J})",
                   f"=IFERROR(SUM({J})/{months},0)",
                   f'=SUMIFS({J},{M},TEXT(EOMONTH(TODAY(),-1),"yyyy-mm"))',
                   f'=SUMIFS({J},{M},TEXT(TODAY(),"yyyy-mm"))',
                   f"={months}",
                   f'=COUNTIFS({K},"Open")',
                   f'=SUMIFS({J},{B},"SoFi")',
                   f'=SUMIFS({J},{B},"Schwab")']],
        "A4:A4": [["Premium $ = net cash: + received when selling, − paid to "
                   "buy back. A roll = 2 rows (BUY old, SELL new). Expired / "
                   "assigned = change Status, no new row. Month = trade date."]],
        "A6:L6": [HEAD],
        "M6:M6": [[f'={{"Month";ARRAYFORMULA(IF(A{D}A="",,'
                   f'TEXT(A{D}A,"yyyy-mm")))}}']],
        "O5:O5": [["MONTHLY TOTALS (newest first)"]],
        "O6:S6": [["Month", "CC", "CSP", "Total", "Sells"]],
        "O7:S7": [[f'=IFERROR(SORT(UNIQUE(FILTER({M},{M}<>"")),1,FALSE),)',
                   f'=ARRAYFORMULA(IF(O{D}O="",,SUMIFS({J},{M},O{D}O,{Dd},"CC")))',
                   f'=ARRAYFORMULA(IF(O{D}O="",,SUMIFS({J},{M},O{D}O,{Dd},"CSP")))',
                   f'=ARRAYFORMULA(IF(O{D}O="",,P{D}P+Q{D}Q))',
                   f'=ARRAYFORMULA(IF(O{D}O="",,COUNTIFS({M},O{D}O,{E},"SELL")))']],
    }


# ───────────────────────────────────────────────────────── parsing (pure)
def _num(s: str, what: str) -> float:
    try:
        return float(s.replace("$", "").replace(",", ""))
    except ValueError:
        raise ValueError(f"{what} '{s}' is not a number") from None


def _day(s: str, what: str) -> str:
    s = s.strip()
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", s)
    if m:
        mo, dd, yy = (int(x) for x in m.groups())
        s = f"{yy + 2000 if yy < 100 else yy:04d}-{mo:02d}-{dd:02d}"
    try:
        return date.fromisoformat(s).isoformat()
    except ValueError:
        raise ValueError(f"{what} '{s}' is not a date (use 2026-12-17 or 12/17/26)") from None


def parse_row(text: str) -> list:
    """One ROW (see module doc) -> the 12 sheet cells. Raises ValueError."""
    f = [x.strip() for x in text.split(",")]
    if len(f) < 9:
        raise ValueError(f"need at least 9 fields, got {len(f)}: {text!r}")
    f += [""] * (12 - len(f))
    acct = ACCTS.get(f[1].upper())
    if not acct:
        raise ValueError(f"account '{f[1]}' must be SoFi or Schwab")
    kind = f[3].upper()
    if kind not in ("CC", "CSP"):
        raise ValueError(f"type '{f[3]}' must be CC or CSP")
    act = f[4].upper()
    if act not in ("SELL", "BUY"):
        raise ValueError(f"action '{f[4]}' must be SELL or BUY")
    qty = int(_num(f[5], "qty"))
    price = _num(f[8], "price")
    prem = (_num(f[9], "premium") if f[9] else
            round(price * 100 * qty * (1 if act == "SELL" else -1), 2))
    if (act == "SELL") != (prem >= 0):
        prem = -prem                        # sign follows the action
    status = STATUSES.get((f[10] or ("Open" if act == "SELL" else "Closed")).upper())
    if not status:
        raise ValueError(f"status '{f[10]}' must be one of {', '.join(STATUSES.values())}")
    return [_day(f[0], "date"), acct, f[2].upper().lstrip("$"), kind, act, qty,
            _num(f[6], "strike"), _day(f[7], "expiry"), price, prem, status,
            ", ".join(x for x in f[11:] if x)]


def parse_rows(text: str) -> list[list]:
    return [parse_row(r) for r in re.split(r"[;\n]+", text or "") if r.strip()]


# ───────────────────────────────────────────────────────── sheet
def _book():
    import gspread
    from google.oauth2.service_account import Credentials
    creds = os.getenv("REMOTE_OPS_CREDS",
                      os.getenv("GSHEET_CREDS", "/etc/myTrading/gsheets.json"))
    return gspread.authorize(Credentials.from_service_account_file(
        creds, scopes=["https://www.googleapis.com/auth/spreadsheets"])
    ).open_by_key(os.environ["GSHEET_ORDERS_ID"])


def _sheet(create: bool):
    import gspread
    book = _book()
    try:
        return book.worksheet(TAB)
    except gspread.WorksheetNotFound:
        if not create:
            raise SystemExit(f"no '{TAB}' tab - run cc_setup first")
        return book.add_worksheet(title=TAB, rows=500, cols=20)


def setup(log=print) -> str:
    ws = _sheet(create=True)
    if ws.col_count < 19 or ws.row_count < 200:
        ws.resize(rows=max(ws.row_count, 500), cols=max(ws.col_count, 20))
    ws.batch_update([{"range": r, "values": v} for r, v in layout().items()],
                    value_input_option="USER_ENTERED")
    import contextlib
    with contextlib.suppress(Exception):        # cosmetics are best-effort
        dark = {"backgroundColor": {"red": 0.20, "green": 0.25, "blue": 0.35},
                "textFormat": {"bold": True, "foregroundColor":
                               {"red": 1, "green": 1, "blue": 1}}}
        ws.format("A1:L1", {"textFormat": {"bold": True, "fontSize": 12}})
        ws.format(["A2:J2", "A6:M6", "O6:S6"], dark)
        ws.format("A3:J3", {"textFormat": {"bold": True, "fontSize": 12},
                            "numberFormat": {"type": "CURRENCY",
                                             "pattern": "$#,##0.00"}})
        ws.format("G3", {"numberFormat": {"type": "NUMBER", "pattern": "0"}})
        ws.format("H3", {"numberFormat": {"type": "NUMBER", "pattern": "0"}})
        ws.format("A4", {"textFormat": {"italic": True}})
        ws.format("O5", {"textFormat": {"bold": True}})
        money = {"numberFormat": {"type": "CURRENCY", "pattern": "$#,##0.00"}}
        ws.format(["I7:J", "P7:R"], money)
        ws.format(["A7:A", "H7:H"], {"numberFormat": {"type": "DATE",
                                                      "pattern": "yyyy-mm-dd"}})
        ws.freeze(rows=6)
    n = max(len(ws.col_values(1)) - (FIRST - 1), 0)
    msg = (f"'{TAB}' laid out: analytics rows 1-4, headers row 6, monthly "
           f"totals in O:S. Trade rows already there: {n} (untouched).")
    log(msg)
    return msg


def add(text: str, log=print, ws=None) -> str:
    rows = parse_rows(text)                     # all-or-nothing: parse first
    if not rows:
        raise ValueError("no rows given")
    ws = _sheet(create=False) if ws is None else ws
    have = ws.get(f"A{FIRST}:J{max(ws.row_count, FIRST)}",
                  value_render_option="UNFORMATTED_VALUE") or []
    def key(r):
        # date, acct, ticker, type, action, EXPIRY as text; qty, strike,
        # price, premium as numbers (column H is a date, not a number).
        num = [r[i] for i in (5, 6, 8, 9)]
        return (tuple(str(x).strip().upper() for x in (*r[:5], r[7]))
                + tuple(round(float(str(x).replace("$", "").replace(",", "")), 2)
                        if str(x).strip() else 0.0 for x in num))
    seen = set()
    for r in have:
        if len(r) >= 10 and str(r[0]).strip():
            try:
                r = list(r)
                if isinstance(r[0], (int, float)):    # sheet serial date
                    from datetime import timedelta
                    r[0] = (date(1899, 12, 30) + timedelta(days=int(r[0]))).isoformat()
                if isinstance(r[7], (int, float)):
                    from datetime import timedelta
                    r[7] = (date(1899, 12, 30) + timedelta(days=int(r[7]))).isoformat()
                seen.add(key(r))
            except (ValueError, TypeError):
                pass
    new = [r for r in rows if key(r) not in seen]
    skipped = len(rows) - len(new)
    nxt = FIRST + sum(1 for r in have if r and str(r[0]).strip())
    if new:
        ws.update(values=new, range_name=f"A{nxt}:L{nxt + len(new) - 1}",
                  value_input_option="USER_ENTERED")
    lines = [f"added {len(new)} row(s) to '{TAB}' from row {nxt}"
             + (f"; skipped {skipped} already there" if skipped else "")]
    for r in new:
        lines.append(f"  {r[0]} {r[1]:<6} {r[2]:<5} {r[3]:<3} {r[4]:<4} "
                     f"{r[5]} x {r[6]:g} exp {r[7]} @ {r[8]:g} = {r[9]:+.2f} {r[10]}")
    log("\n".join(lines))
    return "\n".join(lines)


def main(argv) -> int:
    try:
        from pathlib import Path
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass
    if argv[:1] == ["--setup"]:
        setup()
    elif argv[:1] == ["--add"] and len(argv) > 1:
        add(" ".join(argv[1:]))
    elif argv[:1] == ["--check"] and len(argv) > 1:
        for r in parse_rows(" ".join(argv[1:])):
            print(r)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
