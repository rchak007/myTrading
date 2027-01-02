#!/usr/bin/env python3
# =====================================================================
# remote_ops.py — allowlisted remote command channel for Pi 1
# ---------------------------------------------------------------------
# Pi 1 polls an ops Google Sheet, runs ONLY verbs that appear in the
# VERBS allowlist below, and writes the result back into the same row
# so you can read it from your phone.
#
# SECURITY MODEL
#   - The sheet supplies a VERB NAME, never a command string.
#   - Every command is an argv list. shell=True appears nowhere.
#   - Arguments are keys into fixed dicts, never paths, so "../../.env"
#     cannot be smuggled through.
#   - Anything that moves funds, touches tokens.json, or restarts the
#     bot service is deliberately NOT here. Keep it that way.
#
# WHERE WORK GOES
#   NEW COMMANDS GO AT THE TOP, directly under the header. The poller walks
#   down from row 2 and STOPS at the first row that already has a Status —
#   everything below that is history. Insert rows above to queue work; never
#   clear a Status to "reuse" a row.
#
# SHEET LAYOUT (row 1 is the header, written by --init)
#   A Verb  B Args  C Status  D QueuedAt  E StartedAt  F FinishedAt
#   G Secs  H Exit  I Output  J Host
#
# You fill A and B. Pi 1 fills C..J. Never DELETE a row and never clear a
# Status — a stamped row is the boundary marker, and losing it makes the
# poller walk down into history. Archive by copying to another tab.
# =====================================================================
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
HOME = Path.home()
REPO = Path(os.getenv("MYTRADING_REPO", HOME / "github" / "myTrading"))
JOBS_REPO = Path(os.getenv("JOBS_REPO", HOME / "github" / "jobMyTrading"))
BOTS_REPO = Path(os.getenv("BOTS_REPO", HOME / "github" / "botsMyTrading"))

STATE_DIR = Path(os.getenv("REMOTE_OPS_STATE", HOME / ".local" / "state" / "myTrading"))
AUDIT_LOG = STATE_DIR / "remote_ops_audit.log"
OUTPUT_DIR = STATE_DIR / "remote_ops_out"

CREDS_PATH = os.getenv("REMOTE_OPS_CREDS",
                       os.getenv("GSHEET_CREDS", "/etc/myTrading/gsheets.json"))

# Full read/write scope. gsheet_notes.py uses spreadsheets.readonly and
# must keep using it — this module is the only writer.
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

HOST = socket.gethostname()
TS_FMT = "%Y-%m-%d %H:%M:%S %Z"

# ---------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------
START_ROW = 2               # row 1 is the header; new work goes directly below
SCAN_WINDOW = 25            # rows from START_ROW examined each poll, stamped or not
MAX_ROWS_PER_RUN = 5        # a pasted wall of rows cannot stampede the box

# After handing out an authorize URL, watch for the code instead of sleeping
# until the next cron tick. Schwab's authorization code expires in seconds,
# and a once-a-minute poll is slower than that — see _watch_for_code.
AUTH_WATCH_SECS = int(os.getenv("REMOTE_OPS_AUTH_WATCH", "300"))
AUTH_WATCH_EVERY = int(os.getenv("REMOTE_OPS_AUTH_POLL", "4"))
SHEET_OUTPUT_MAX = 1500     # chars kept in column I; full text goes to disk
TAIL_LINES = 120

HEADER = ["Verb", "Args", "Status", "QueuedAt", "StartedAt",
          "FinishedAt", "Secs", "Exit", "Output", "Host"]

# Log keys you may pass to tail_log. The sheet supplies the KEY, this
# dict supplies the path. Add entries here, never in the sheet.
LOGS = {
    # WHERE CRON ACTUALLY WRITES IT — $HOME, not the repo. The crontab line
    # redirects to ~/job_stocks.log and then copies it into the jobMyTrading
    # repo; it never writes one here. Pointing at REPO meant `tail_log
    # stocks` answered "No such file or directory" for the whole of
    # 2026-11-02/03 while a perfectly good log sat in $HOME, which sent the
    # hunt for a 28-hour sheet freeze off in the wrong direction entirely.
    #
    # First existing path wins, so a future crontab that writes into the
    # repo keeps working without another edit.
    "stocks": next((p for p in (HOME / "job_stocks.log",
                                REPO / "job_stocks.log") if p.exists()),
                   HOME / "job_stocks.log"),
    # THE ORDER ENGINE'S OWN LOG. Missing until 2026-10-29, and its absence
    # cost two days: a PBLS row sat with no Status and no Last_Checked while
    # the Orders header kept updating, because the HEADER is written by the
    # signals job and Last_Checked by the engine. Two different jobs, one of
    # them dead, and no way to read the dead one's log without SSH.
    "engine": STATE_DIR / "order_engine.log",
    "prices": STATE_DIR / "prices_cron.log",
    # Where the crypto cron line sends stdout (`> ~/crypto_job.log`,
    # rewritten every hour, so it holds the last run). The repo path below it
    # was never written by anything; kept as a fallback only.
    "crypto": next((p for p in (HOME / "crypto_job.log",
                                REPO / "job_crypto.log") if p.exists()),
                   HOME / "crypto_job.log"),
    "45":     REPO / "job_45.log",
    "ops":    AUDIT_LOG,
    # The SPX 0DTE paper bot (saty_bot.py). Its own log; stdout.log next to
    # it catches anything that dies before the bot's logger is up.
    "saty":   STATE_DIR / "saty" / "bot.log",          # the 10-min bot
    "saty3":  STATE_DIR / "saty-3m" / "bot.log",       # the 3-min bot
    "satytw": STATE_DIR / "saty-3m-tw10" / "bot.log",  # 3-min candles, 10-min ribbon
    "satywr": STATE_DIR / "saty-3m-wr" / "bot.log",    # Wave Rider paper bot
    "satyprep": STATE_DIR / "saty-3m-prep" / "bot.log",  # 3m+Prep paper bot
    "satypre": STATE_DIR / "saty-pre" / "premarket.log",  # saty_premarket.py
    "satycrypto": STATE_DIR / "saty-crypto-virtual" / "run.log",  # saty_crypto.py VIRTUAL
    "satybtc": STATE_DIR / "saty-crypto-btc" / "run.log",          # saty_crypto.py BTC
    "satyeth": STATE_DIR / "saty-crypto-eth" / "run.log",          # saty_crypto.py ETH
    "satyzec": STATE_DIR / "saty-crypto-zec" / "run.log",          # saty_crypto.py ZEC
    "satymail": STATE_DIR / "saty-crypto-digest.log",             # the one crypto email
    "satytrades": STATE_DIR / "saty-trades.log",                  # saty_trades.py sync
}

# Directories you may pass to ls. Same rule: key in, path out.
DIRS = {
    "repo":   REPO,
    "jobs":   JOBS_REPO,
    "bots":   BOTS_REPO,
}

SERVICE = os.getenv("BOT_SERVICE", "mytrading-bot.service")


# ---------------------------------------------------------------------
# Verb allowlist
# ---------------------------------------------------------------------
# Each builder returns a LIST of argv lists, run in order. Output is
# concatenated. Exit code is the first non-zero one.
def _git_pull(_):
    return [["git", "-C", str(REPO), "pull", "--rebase", "--autostash"],
            ["git", "-C", str(REPO), "log", "--oneline", "-5"]]


def _tail_log(arg):
    if arg not in LOGS:
        raise ValueError(f"unknown log key {arg!r}; valid: {', '.join(sorted(LOGS))}")
    return [["tail", "-n", str(TAIL_LINES), str(LOGS[arg])]]


def _ls(arg):
    key = arg or "jobs"
    if key not in DIRS:
        raise ValueError(f"unknown dir key {key!r}; valid: {', '.join(sorted(DIRS))}")
    return [["ls", "-la", str(DIRS[key])]]


def _status(_):
    return [["systemctl", "is-active", SERVICE],
            ["systemctl", "show", SERVICE,
             "--property=ActiveState,SubState,ExecMainStartTimestamp,NRestarts"],
            ["uptime"],
            ["df", "-h", "/"]]


# Packages this channel may upgrade. A NAMED SET, not a free-form argument.
#
# 2026-10-20: Pi 1's yfinance went stale and every download failed with
# "'NoneType' object is not subscriptable" — all 53 tickers, from the first
# call. The signals and price jobs kept running and kept writing nothing, so
# the sheet sat 17 hours out of date while the market was open. Pi 2, on
# yfinance 1.7.0, fetched the same ticker without complaint.
#
# The fix was one pip command, and it needed SSH — which is precisely the
# dependency this channel exists to remove. Chakravarti was away from home
# and could not reach the box.
#
# WHY AN ALLOWLIST. Letting the sheet name any package turns a spreadsheet
# cell into arbitrary code execution on the machine holding the brokerage
# credentials: a typo'd or hostile name is a package install. These are the
# market-data libraries that actually rot, and nothing else.
# hyperliquid-python-sdk (2026-12-31): the VIRTUAL live bot's order client.
PIP_OK = {"yfinance", "curl_cffi", "requests", "pandas", "gspread",
          "hyperliquid-python-sdk"}


def _pip_upgrade(arg):
    """Upgrade one allowlisted package in the repo venv, reporting both versions.

    Prints the version before and after so the sheet shows what changed —
    "already current" and "1.2.3 -> 1.7.0" are different answers, and after
    a silent-failure bug you want the difference stated rather than implied.
    """
    pkg = (arg or "").strip().lower()
    if pkg not in PIP_OK:
        raise ValueError(
            f"{pkg!r} is not upgradable from the sheet; allowed: "
            f"{', '.join(sorted(PIP_OK))}")
    pip = str(REPO / ".venv" / "bin" / "pip")
    return [[pip, "show", pkg],
            [pip, "install", "--upgrade", pkg],
            [pip, "show", pkg]]


def _saty_replay_cmd(arg: str) -> list[str]:
    """`saty_replay [10|3] [YYYY-MM-DD]` -> the replay command. Anything
    else in the argument is ignored rather than passed on."""
    bar, day = "3", None
    for tok in (arg or "").replace(",", " ").split():
        t = tok.upper().removesuffix("MIN").removesuffix("M")
        if t in ("3", "10"):
            bar = t
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", tok):
            day = tok
    cmd = [str(REPO / ".venv" / "bin" / "python"), str(REPO / "saty_replay.py"),
           "--source", "schwab", "--email", "--bar", bar]
    return cmd + (["--date", day] if day else [])


def _overnight_cmd(arg: str) -> list[str]:
    """`schwab_overnight_check [SYMBOL]` -> probe_overnight.py. Only a 1-5
    letter symbol gets through; anything else is dropped."""
    cmd = [str(REPO / ".venv" / "bin" / "python"), str(REPO / "probe_overnight.py")]
    t = (arg or "").strip().upper().lstrip("$")
    return cmd + ([t] if re.fullmatch(r"[A-Z]{1,5}", t) else [])


def _gex_cmd(arg: str) -> list[str]:
    """`gex [SYMBOL] [DAYS]` -> gex_levels.py. Only a 1-5 letter symbol and a
    1-60 day count get through; anything else is dropped, not passed on."""
    sym, days = None, None
    for tok in (arg or "").replace(",", " ").split():
        t = tok.upper().lstrip("$")
        if sym is None and re.fullmatch(r"[A-Z]{1,5}", t):
            sym = t
        elif re.fullmatch(r"\d{1,2}", tok) and 1 <= int(tok) <= 60:
            days = tok
    cmd = [str(REPO / ".venv" / "bin" / "python"), str(REPO / "gex_levels.py"), sym or "SPX"]
    return cmd + ([days] if days else [])


VERBS = {
    # verb        builder      timeout(s)  needs_arg
    "ping":       (lambda a: [["date", "-Is"], ["echo", f"alive on {HOST}"]], 20, False),
    "git_pull":   (_git_pull, 240, False),
    "git_status": (lambda a: [["git", "-C", str(REPO), "status", "--short", "--branch"]], 60, False),
    "git_log":    (lambda a: [["git", "-C", str(REPO), "log", "--oneline", "-15"]], 60, False),
    "status":     (_status, 60, False),
    "disk":       (lambda a: [["df", "-h"]], 30, False),
    "uptime":     (lambda a: [["uptime"], ["free", "-h"]], 30, False),
    "ls":         (_ls, 30, False),
    "tail_log":   (_tail_log, 60, True),
    "cron_check": (lambda a: [["crontab", "-l"]], 30, False),
    # A stale lock is invisible: flock -n exits 1 and says nothing, so every
    # scheduled run after it becomes a no-op with no trace anywhere.
    # HOLDERS FIRST, NOISE LAST. This used to run `ls -la /tmp/` first and
    # the holder check second — and column I keeps only SHEET_OUTPUT_MAX
    # chars, so a /tmp full of systemd-private-* directories pushed the one
    # line that mattered off the end. On 2026-11-02 that hid a stale
    # mytrading_sheet.lock which had silently blocked BOTH the signals job
    # (flock -w 600, gives up quietly) and the prices job (flock -n, skips
    # quietly) for 28 hours. The answer was in the verb's output all along,
    # just past the cut.
    "locks":      (lambda a: [["bash", "-lc",
                               "for f in /tmp/*.lock; do printf '%-34s ' \"$f\"; "
                               "if fuser \"$f\" >/dev/null 2>&1; then "
                               "printf 'HELD by'; fuser -v \"$f\" 2>&1 | tail -n +2; "
                               "else echo '(free)'; fi; done"],
                              ["bash", "-lc",
                               "echo; echo '-- age --'; ls -la /tmp/*.lock"]],
                   30, False),
    "svc_log":    (lambda a: [["journalctl", "-u", SERVICE, "-n", "80",
                               "--no-pager", "--output=short-iso"]], 60, False),
    # 300s: pip on a Pi builds wheels and is slow. svc_log's 60s cap already
    # cost us a FAIL on a journalctl that simply needed longer.
    "pip_upgrade": (_pip_upgrade, 300, True),
    # Read-only: today's SATY map, the live ribbon and an ATM SPXW quote,
    # so the levels can be checked against TradingView. Sends no email.
    # Replay a session through the SATY engine on Schwab's own bars and
    # email it (option prices estimated). `saty_replay 3 2026-12-10`.
    "saty_replay": (lambda a: [_saty_replay_cmd(a)], 300, False),
    # `saty_check 3` checks the 3-min bot's bars; `saty_check tw` the Time Warp one.
    "saty_check": (lambda a: [[str(REPO / ".venv" / "bin" / "python"),
                               str(REPO / "saty_bot.py"), "--check",
                               *_saty_cli(_saty_args(a)[0][0] if (a or "").strip()
                                          else 10)]], 120, False),
    # Read-only GEX (gamma exposure) estimate from Schwab's option chain.
    # Informational; no bot uses it. `gex`, `gex SPY`, `gex SPX 7`.
    "gex": (lambda a: [_gex_cmd(a)], 180, False),
    # Read-only: does Schwab's API cover the 24/5 overnight session (20:00-04:00
    # ET)? 30-min bars with and without extended hours + a quote time.
    "schwab_overnight_check": (lambda a: [_overnight_cmd(a)], 120, False),
    # RUNS ON PI 2, NOT HERE. Pi 1 only acknowledges it, so the row is
    # stamped rather than REJECTED; pi2_ops.py on Pi 2 reads the sheet
    # (viewer-only), sees the stamped row, runs ~/start-claude-sessions.sh
    # there and emails the result. The QueuedAt stamp written here is what
    # Pi 2 keys the request on.
    "wakeup_claude": (lambda a: [["echo", "handed to Pi 2 — it wakes the Claude "
                                  "sessions within ~2 min and emails the result"]],
                      20, False),
}

# Verbs handled in-process rather than via subprocess. They may take a
# free-form argument because nothing here reaches a shell or an argv.
#   verb -> (needs_arg, sensitive)
#
# These were one boolean until `seed` arrived, which needs an argument but
# whose argument is NOT a secret — and which moves money, so the argument is
# exactly what you want in the audit log. Conflating "requires an argument"
# with "must be redacted" would have silently hidden every seed amount.
PY_VERBS = {
    "token_status": (False, False),
    "auth_url":     (False, False),
    "auth_code":    (True,  True),
    # The taostats key for the CRYPTO tab's SUBNET section. Sensitive, so the
    # audit log gets "(redacted)" and the poller blanks column B afterwards —
    # the same handling auth_code has had since October. Read-only market
    # data: it places no orders and moves no money. See _run_taostats_key for
    # why it is one verb for one key rather than a general set_secret.
    "taostats_key": (True,  True),
    "seed":         (True,  False),
    "fence":        (True,  False),
    # The RELEASE side of seeding. Without these the ops sheet could only
    # ever add reserves, never undo one — so an over-fenced account could not
    # be fixed without SSH, which is the thing this channel exists to avoid.
    # Both only REDUCE a reserve: neither moves money nor places an order.
    "withdraw":     (True,  False),
    "close":        (True,  False),
    # Borrowing between tickers. Amounts belong in the audit log for the same
    # reason seed's does: they move money, and the argument IS the record.
    "borrow":        (True, False),
    "return_borrow": (True, False),
    "owe":           (True, False),
    "paid_back":     (True, False),
    # Ask Schwab what became of every SUBMITTED order and write it down.
    # Places nothing, cancels nothing — it only records outcomes — so it is
    # safe to run at any time. The engine also runs it at the top of each
    # cycle; this is for when you want the answer now.
    "reconcile":    (False, False),
    # Refresh the OPTIONS tab on its own. Reads positions and option chains,
    # writes one tab. Places no order and cancels nothing.
    "options":      (False, False),
    # "hey for MSTR tell me covered call what is best way to do today?"
    # Answers in the Status cell; writes nothing and places nothing.
    "cc":           (True,  False),
    "csp":          (True,  False),
    # "here is a position I already hold" -> close it / limit to close at /
    # roll it. Reads a chain, prints text, places nothing.
    "pos":          (True,  False),
    "apply_fills":  (False, False),
    "reserves":     (False, False),
    "tidy_orders":  (False, False),
    "park":         (True,  False),
    "unpark":       (True,  False),
    "parked":       (False, False),
    "orders_columns": (False, False),
    "attend":       (True,  False),
    "attend_list":  (False, False),
    "dash_doc":     (False, False),
    # Rebuild the sheet tabs now instead of waiting for :15 / :50. Launches
    # detached and returns at once — see _run_signals for why it must not
    # block the poller. Places no orders and moves no money; it recomputes
    # signals and rewrites the read-only tabs.
    # SPX 0DTE PAPER bot. None of these can place an order: the bot has no
    # order code path at all. saty_mail_to writes the recipient list to a
    # file on Pi 1 because the repo is public and addresses must not be in it.
    "saty_mail_to": (True,  False),
    # SATY-BOT-JOURNAL's sheet ID, kept only on Pi 1 (saty_journal.py).
    "saty_journal_id": (True, False),
    # SATY-CRYPTO-TRADES / SATY-0DTE-TRADES: every closed trade + summaries
    # (saty_trades.py). Writes only those two sheets; places no order.
    "saty_trades": (False, False),
    # The overnight / pre-market read (saty_premarket.py), on demand.
    "saty_premarket": (False, False),
    "saty_start":   (False, False),
    "saty_on":      (False, False),
    "saty_off":     (False, False),
    "saty_status":  (False, False),
    "saty_restart": (False, False),
    "saty_paper":   (False, False),
    # REAL SPY 0DTE option orders on the 3-min bot (saty_live.py). Arm / disarm
    # only; the bot places the orders.
    "saty_live_on":     (False, False),
    "saty_live_off":    (False, False),
    "saty_live_status": (False, False),
    "saty_live_flat":   (False, False),
    "verbs_doc":    (False, False),
    "orders_doc":   (False, False),
    # CC-CSP income ledger tab (ORDERS book). Not sensitive: the argument is
    # the record. Writes only that tab; never touches orders.
    "cc_setup":     (False, False),
    "cc_add":       (True,  False),
    # Sticky notes. Free text, so the whole of column B after the ticker is
    # the note — never split into fixed fields.
    # Due dates. One date, any number of tickers: "due NVDA AMD MU 12/01".
    # Not sensitive — the argument is the record, like seed's.
    "due":           (True,  False),
    "due_list":      (False, False),
    "note":          (True,  False),
    "note_replace":  (True,  False),
    "note_delete":   (True,  False),
    "notes":         (False, False),
    "run_signals":  (False, False),
    "run_crypto_sheets": (False, False),
    "crypto_saty":  (False, False),
}


# A fat-fingered amount on a phone keyboard is the realistic failure here, not
# a malicious one. Anything above this is far more likely a typo than an
# intention, and the CLI on Pi 1 remains available for a genuinely large seed.
SEED_MAX = float(os.getenv("REMOTE_OPS_SEED_MAX", "100000"))

SEED_USAGE = (
    "seed  ACCT TICKER AMOUNT [POLICY] [TARGET]\n"
    "  e.g.  seed  171 MU 7606.68 TOTAL_CAPITAL 7968.10\n"
    "        seed  885 NOC 5000\n"
    "POLICY is CASH_ONLY (default) or TOTAL_CAPITAL.\n"
    "TOTAL_CAPITAL requires TARGET — the ceiling for that account's position."
)


def _run_seed(arg: str) -> tuple[int, str]:
    """Fence cash to a ticker from the ops sheet, so seeding needs no SSH.

    The ledger stays authoritative: this calls the same cash_reserve.seed()
    the CLI does. The sheet carries the intent, never the balance.
    """
    import cash_reserve

    parts = arg.split()
    if len(parts) < 3:
        return 2, "need at least ACCT TICKER AMOUNT\n\n" + SEED_USAGE

    acct, ticker, raw_amount = parts[0], parts[1], parts[2]
    policy = parts[3].upper() if len(parts) > 3 else "CASH_ONLY"
    raw_target = parts[4] if len(parts) > 4 else None

    try:
        amount = float(raw_amount.replace(",", "").lstrip("$"))
    except ValueError:
        return 2, f"AMOUNT {raw_amount!r} is not a number\n\n" + SEED_USAGE
    if amount <= 0:
        return 2, "AMOUNT must be positive\n\n" + SEED_USAGE
    if amount > SEED_MAX:
        return 2, (f"AMOUNT ${amount:,.2f} exceeds the ops-sheet ceiling of "
                   f"${SEED_MAX:,.2f}. If that was deliberate, seed it from the "
                   f"CLI on Pi 1; if not, check for a stray digit.")

    if policy not in cash_reserve.POLICIES:
        return 2, (f"POLICY {policy!r} unknown — use one of "
                   f"{', '.join(sorted(cash_reserve.POLICIES))}\n\n" + SEED_USAGE)

    target = None
    if raw_target is not None:
        try:
            target = float(raw_target.replace(",", "").lstrip("$"))
        except ValueError:
            return 2, f"TARGET {raw_target!r} is not a number\n\n" + SEED_USAGE
    if policy == "TOTAL_CAPITAL" and target is None:
        return 2, ("TOTAL_CAPITAL needs a TARGET, or the reserve can never "
                   "bind.\n\n" + SEED_USAGE)

    out: list[str] = []
    bal = cash_reserve.seed(acct, ticker, amount, policy=policy,
                            target_capital=target, source="ops_sheet",
                            reason="seeded from ops sheet",
                            log=out.append)
    out.append(f"\nreserve balance for {acct}/{ticker.upper()} is now ${bal:,.2f}")
    out.append("to undo:  withdraw or close, from the CLI on Pi 1")
    return 0, "\n".join(out)


# A taostats key is "tao-" then a UUID then ":" then 8 hex. The pattern is
# the entire security story of the verb below: an argument that does not
# match it is never written anywhere, so this cannot be used to put arbitrary
# text into a file on Pi 1.
_TAO_KEY_RE = re.compile(
    r"^tao-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}:[0-9a-fA-F]{8}$")


def _mask_key(k: str) -> str:
    return f"{k[:8]}…{k[-4:]}" if len(k) > 14 else "…"


def _run_taostats_key(arg: str) -> tuple[int, str]:
    """Install the taostats API key, so the SUBNET section needs no SSH.

    WHY THIS IS NARROW ON PURPOSE
    -----------------------------
    Chakravarti asked for a Pi 1 supply-chain guard (PROJECT_PLAN §9), and a
    general `set_secret` verb would cut straight across it: anyone who can
    edit the ops sheet could overwrite any line of Pi 1's .env, Schwab
    credentials included. So this verb is not that. It:

      * accepts ONE argument shape, `_TAO_KEY_RE`, and writes nothing at all
        if the argument does not match
      * writes ONE file, its own, mode 0600 — never the main .env, which is
        where the credentials that move money live
      * writes ONE line, `TAOSTATS_API_KEY=…`, replacing the file wholesale
        rather than appending to anything
      * carries a read-only market-data key and nothing else. The worst a
        wrong value can do is leave the SUBNET section blank.

    It follows `auth_code`, which has carried a Schwab credential through
    this same channel since October — so the channel is not new, only the
    second thing to use it.

    The key never appears in the output or the audit log: PY_VERBS marks it
    sensitive, which redacts the log, and the poller blanks column B once the
    row is done. What comes back is a masked key, the path, and the result of
    one live call so the sheet can show the key WORKS without showing it.
    """
    import taostats
    dest = taostats.KEY_FILE          # imported, never restated — see there
    key = (arg or "").strip().strip("'\"")
    if not key:
        return 2, ("taostats_key  tao-XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX:"
                   "XXXXXXXX\n\nGet one at taostats.io → API. Read-only "
                   "market data; it places no orders and moves no money.")
    if not _TAO_KEY_RE.match(key):
        # Deliberately does not echo what arrived. The whole point of
        # refusing is that we do not know what it is.
        return 2, (f"that does not look like a taostats key "
                   f"({len(key)} chars) — nothing was written.\n\n"
                   "Expected  tao-<uuid>:<8 hex>, e.g.\n"
                   "  tao-12345678-90ab-cdef-1234-567890abcdef:0a85aa4e\n\n"
                   "Only that exact shape is accepted, so this verb cannot "
                   "write anything else to Pi 1.")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(f"TAOSTATS_API_KEY={key}\n")
        os.chmod(tmp, 0o600)
        tmp.replace(dest)
    except Exception as e:                                  # noqa: BLE001
        return 1, f"could not write {dest}: {type(e).__name__}: {e}"

    out = [f"wrote {_mask_key(key)} to {dest} (mode 0600)"]
    # Say so if something else is SHADOWING the file we just wrote — an
    # existing TAOSTATS_API_KEY in Pi 1's .env, or a key in one of the
    # ~/agents/*/.env files the reader also searches. Without this, the verb
    # would report success while the section kept using an older key, and the
    # only symptom would be numbers that never change.
    try:
        if taostats._api_key() != key:
            out.append("⚠️  the file was written but another source takes "
                       "precedence (TAOSTATS_API_KEY in the environment, or a "
                       "key in ~/agents/*/.env). Remove that one if this is "
                       "the key you want used.")
    except Exception:                                       # noqa: BLE001
        pass

    # Prove it works NOW, from the file, rather than at 02:00 tomorrow when
    # nobody is looking. One call, the same one the daily refresh makes.
    try:
        taostats._MEM = None          # drop any snapshot already in process
        snap = taostats.snapshot(force=True, log=out.append)
        n = len(snap.get("subnets") or {})
        if n:
            out.append(f"✓ verified — {n} subnets cached. The SUBNET section "
                       "fills on the next run_signals.")
        else:
            out.append("⚠️  key written but the call returned nothing. "
                       "Check it at taostats.io.")
            return 1, "\n".join(out)
    except Exception as e:                                  # noqa: BLE001
        out.append(f"⚠️  key written but the test call failed: "
                   f"{type(e).__name__}: {e}")
        return 1, "\n".join(out)
    return 0, "\n".join(out)


OPTION_USAGE = (
    "cc  <TICKER[xN]> ...            best covered call to write today\n"
    "csp <TICKER[xN]> ...            best cash-secured put to write today\n"
    "\n"
    "    cc GOOG              a name Schwab cannot see is fine\n"
    "    cc GOOGx2            ...xN sizes it when it cannot count your shares\n"
    "\n"
    "Reads the live option chain and answers here in the Status cell. It\n"
    "writes nothing, places nothing and cancels nothing.\n"
    "\n"
    "Every strike suggested is ABOVE the current price. Cost basis plays\n"
    "no part - it is a sunk cost, not a reason to hold or sell."
)


def _option_context(tickers: list[str]):
    """(client, {ticker: shares}, {ticker: basis}, short positions). One
    Schwab positions call shared across every ticker asked about."""
    import jobStocksSignals as job
    import orders_sheet as os_
    client = job.get_schwab_client()
    pos, opts = os_.fetch_positions_detailed(client, log=lambda *_: None,
                                             with_options=True)
    shares, basis = {}, {}
    for _i, r in pos.iterrows():
        t = str(r["Ticker"]).upper()
        q = float(r["Qty"] or 0)
        prev = shares.get(t, 0.0)
        shares[t] = prev + q
        if q and shares[t]:
            basis[t] = ((basis.get(t, 0.0) * prev
                         + float(r["Avg_Cost"] or 0) * q) / shares[t])
    return client, shares, basis, opts


def _run_option_advice(arg: str, right: str) -> tuple[int, str]:
    """`cc MSTR` — what covered call to write on MSTR today.

    Chakravarti, 2026-11-17: *"if i still did not put a option call - then
    give me a verb that i can say hey for MSTR tell me covered call what is
    best way to do today?"*

    READ-ONLY BY CONSTRUCTION. It fetches a chain and prints a ladder. The
    one thing it must never do is place the order it is recommending —
    sizing and timing are his, and an ops verb that both advises and acts is
    one typo away from writing calls against shares he meant to keep.
    """
    import options_sheet as osh
    import option_chain as oc

    # TICKER, optionally xContracts:  GOOG   GOOGx2
    # The size override exists because Schwab cannot see a SoFi holding, so
    # for those names it has no idea how many contracts are covered.
    #
    # There is no @basis. Removed 2026-11-18 — Chakravarti: *"Don't need to
    # look at basis .. we just are putting covered call from current price
    # .. strike should be above"*. Cost basis is a sunk cost and played no
    # part in any decision here; carrying it only invited the reader to
    # anchor on it.
    tokens = [t.strip().upper() for t in (arg or "").replace(",", " ").split()
              if t.strip()]
    if not tokens:
        return 2, OPTION_USAGE
    want, bad = [], []
    for tok in tokens:
        m = re.fullmatch(r"([A-Z][A-Z.]{0,5})(?:X([0-9]{1,3}))?", tok)
        if not m:
            bad.append(tok)
            continue
        want.append((m.group(1),
                     int(m.group(2)) if m.group(2) else None))
    if bad:
        return 2, f"not a ticker: {', '.join(bad)}\n\n{OPTION_USAGE}"
    tickers = [t for t, _q in want]

    client, shares, _basis, opts = _option_context(tickers)
    iv_rows = oc.read_iv()
    out = []
    for t, qty_ovr in want:
        chain = oc.fetch_chain(client, t, log=out.append)
        if chain:
            try:
                oc.record_iv(t, oc.atm_iv(chain))
            except Exception:                           # noqa: BLE001
                pass
        # What is already short on this name, so the answer can say the new
        # contract would be ADDITIONAL rather than silently double-covering.
        openp = [f"{abs(float(o['Qty'])):.0f}x {o['expiry']} "
                 f"${o['strike']:,.2f}{o['right']}"
                 for o in opts
                 if str(o.get("underlying", "")).upper() == t
                 and float(o.get("Qty") or 0) < 0
                 and o.get("right") == right]
        out += osh.advise(t, chain, right=right, shares=shares.get(t),
                          qty=qty_ovr, open_positions=openp, iv_rows=iv_rows)
        out.append("")
        out.append("-" * 72)
    out.append("RECOMMENDATION ONLY — nothing was placed and nothing can be. "
               "Enter the order yourself, then add it to the OPTIONS tab "
               "(or let Schwab report it) to track it from there.")
    return 0, "\n".join(out)


POS_USAGE = (
    "pos <TICKER> <STRIKE><C|P> <EXPIRY> [@premium] [xN]\n"
    "\n"
    "    pos MSTR 127C 11/27 @0.54\n"
    "    pos CRWV 60C 2026-11-20 @0.27\n"
    "    pos NVDA 170P 12/19 @2.10 x2\n"
    "\n"
    "Order does not matter after the ticker - each piece is recognised by\n"
    "its shape. @premium is what you SOLD it for; without it you still get\n"
    "the greeks and the roll, but not the profit taken so far.\n"
    "\n"
    "Answers three things and nothing else: close it or not, the limit to\n"
    "close at, and a roll if the strike is threatened. Places nothing."
)


def _run_position_review(arg: str) -> tuple[int, str]:
    """`pos MSTR 127C 11/27 @0.54` - what to do with one you already hold.

    Chakravarti, 2026-11-18: *"if I already hold a position and I give you
    that, then recommend whether if it's enough profit to sell it off, or
    put a limit order to sell at what price, or to roll over if I'm in
    danger of getting called."*

    Deliberately NOT a ladder. He did not ask what else to sell, and a
    second trade inside the answer to a first one is noise.
    """
    import option_chain as oc
    import options_sheet as osh

    try:
        pos = osh.parse_position((arg or "").replace(",", " ").split())
    except ValueError as e:
        return 2, f"{e}\n\n{POS_USAGE}"

    _client, shares, _basis, _opts = _option_context([pos["ticker"]])
    import jobStocksSignals as job
    client = job.get_schwab_client()
    out = []
    chain = oc.fetch_chain(client, pos["ticker"], log=out.append)
    out += osh.review(pos, chain, shares=shares.get(pos["ticker"]),
                      iv_rows=oc.read_iv())
    out.append("")
    out.append("RECOMMENDATION ONLY - nothing was placed and nothing can be.")
    return 0, "\n".join(out)


def _run_options() -> tuple[int, str]:
    """Refresh the OPTIONS tab now instead of waiting for the next cycle."""
    import options_sheet as osh
    import orders_sheet as os_
    import jobStocksSignals as job
    out = []
    client = job.get_schwab_client()
    # write_tab only reads Ticker / Acct / Qty / Avg_Cost off the frame, all
    # of which the raw fetch already has — so the whole positions-table build
    # (signals, orders, reserves, fences) is not needed for one tab.
    pos, opts = os_.fetch_positions_detailed(client, log=out.append,
                                             with_options=True)
    n = osh.write_tab(os_._open_book(), pos, opts, client, log=out.append)
    out.append("")
    out.append(f"OPTIONS tab refreshed — {n} short position(s).")
    return 0, "\n".join(out)


DUE_USAGE = (
    "due  TICKER [TICKER ...] DATE\n"
    "  e.g.  due  NVDA 2026-12-01\n"
    "        due  NVDA AMD MU 12/01      one date, any number of tickers\n"
    "        due  BE 30d                 30d · 4w · 3m · today · tomorrow · eom\n"
    "        due  BE -                   clear it\n\n"
    "The DATE IS LAST. Everything before it is a ticker.\n"
    "Shows on the DUE tab, past due first. Use due_list to read them here.")


def _run_due(arg: str) -> tuple[int, str]:
    """Set a due date on one or many tickers, or list them all.

    THE DATE GOES LAST, and that is the only ordering rule. Chakravarti asked
    for *"a bunch of tickers with space then all get updated"*, so the
    ticker count is variable and the date is the one token whose position can
    be fixed. Taking it from the end means `due NVDA AMD MU 12/01` and
    `due BE 30d` parse by the same rule.

    ALL OR NOTHING. The date is parsed and every ticker is validated BEFORE
    anything is written, so a typo in the fourth symbol does not leave the
    first three dated and the rest not — a half-applied batch is worse than a
    refused one, because nothing on the tab would say it happened.
    """
    import ticker_notes

    parts = (arg or "").split()
    if not parts:
        cur = ticker_notes.due_dates()
        if not cur:
            return 0, "no due dates set.\n\n" + DUE_USAGE
        from datetime import date as _d
        today = _d.today()
        lines = []
        for t, iso in sorted(cur.items()):
            try:
                y, m, dd = (int(x) for x in iso.split("-"))
                n = (_d(y, m, dd) - today).days
                tag = (f"PAST DUE {-n}d" if n < 0 else
                       "DUE TODAY" if n == 0 else f"in {n}d")
            except Exception:                           # noqa: BLE001
                n, tag = 0, "?"
            lines.append((n, f"  {t:<12} {iso}   {tag}"))
        return 0, (f"{len(cur)} due date(s), soonest first:\n"
                   + "\n".join(x for _n, x in sorted(lines)))

    if len(parts) < 2:
        return 2, ("needs at least a ticker and a date — the DATE IS LAST.\n\n"
                   + DUE_USAGE)

    *tickers, when = parts
    try:
        iso = ticker_notes.parse_due(when)
    except ValueError as e:
        return 2, (f"{e}\n\nNothing was written. The date goes LAST — if "
                   f"{when!r} was meant to be a ticker, the date is missing.\n\n"
                   + DUE_USAGE)

    clean, bad = [], []
    for t in tickers:
        t = ticker_notes.tkr(t)
        # Same shape a ticker has everywhere else here. Catches a date typed
        # first, which would otherwise be recorded as a symbol called "12/01".
        if t and t.replace(".", "").replace("-", "").isalnum() and len(t) <= 12:
            clean.append(t)
        else:
            bad.append(t)
    if bad:
        return 2, (f"not valid ticker(s): {', '.join(bad)}. Nothing was "
                   f"written.\n\n" + DUE_USAGE)
    if not clean:
        return 2, "no tickers given. Nothing was written.\n\n" + DUE_USAGE

    out = []
    for t in clean:
        ticker_notes.set_due(t, iso or "-", source="ops", log=lambda *_: None)
        out.append(t)
    what = f"due {iso}" if iso else "due date CLEARED"
    return 0, (f"{len(out)} ticker(s) {what}: {', '.join(out)}\n\n"
               f"The DUE tab is rewritten on the next run_signals.")


def run_pyverb(verb: str, arg: str) -> tuple[int, str]:
    """Dispatch an in-process verb. NEVER raises.

    Every exception becomes an exit code and a message, because the caller has
    already stamped the row RUNNING by the time this is invoked. An escaping
    exception killed the whole poll cycle and left that row looking handled —
    stuck on RUNNING, skipped forever, no error anywhere the user would see,
    and the poller dying again every 10 minutes.

    `auth_url` was the worst case: it is what you reach for when the token has
    expired, which is precisely when everything else is failing too.
    """
    # Belt for running by hand. The cron sources .env before invoking us, but
    # someone at a terminal will not, and schwab_auth reads credentials from
    # the environment only.
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except Exception:
        pass                              # absent dotenv is not fatal

    try:
        return _run_pyverb(verb, arg)
    except Exception as e:
        audit(event="pyverb_error", verb=verb, error=f"{type(e).__name__}: {e}")
        return 1, (f"{type(e).__name__}: {e}\n\n"
                   f"The verb failed but the poller is fine — this row is "
                   f"marked FAIL rather than left stranded on RUNNING.")


def _run_signals() -> tuple[int, str]:
    """Kick off jobStocksSignals and return AT ONCE.

    Chakravarti, 2026-10-14: *"many time when we update the excel sheet we
    need this."* The Dashboard, Positions, Cash and the reserve tables are
    only rebuilt at :15 and :50, Mon-Fri 01-16h, so an edit made at 17:00 is
    invisible until 01:15 the next morning.

    DETACHED, NOT WAITED ON. The job takes 9-10 minutes and run_verb() uses a
    blocking subprocess.run — holding the poller for ten minutes would stall
    every other verb behind it and overlap the next poll. setsid --fork
    returns immediately; the job's own logging is the progress report.

    flock -n, NOT -w. The scheduled run takes the same lock. Queueing behind
    it would mean a second full pass starting the moment the first ended, for
    no benefit — if it is already running, the rebuild he wants is already
    happening. Reported, not silently skipped.
    """
    import shutil
    import subprocess as sp

    lock = Path(os.getenv("MYTRADING_JOB_LOCK", "/tmp/jobmytrading.lock"))
    py = REPO / ".venv" / "bin" / "python"
    job = REPO / "jobStocksSignals.py"
    if not py.exists():
        return 1, f"no interpreter at {py}"
    if not job.exists():
        return 1, f"no {job.name} in {REPO}"
    for tool in ("setsid", "flock"):
        if not shutil.which(tool):
            return 1, f"{tool} is not installed — cannot start detached"

    # Is it already running? flock -n on a subshell that exits immediately
    # tells us without waiting and without disturbing the holder.
    busy = sp.run(["flock", "-n", str(lock), "true"],
                  capture_output=True).returncode != 0
    if busy:
        return 0, ("already running — the job lock is held, so a rebuild is "
                   "in progress right now.\n"
                   "Watch it with:   tail_log  stocks")

    # LAUNCH INTO THE LOG, NOT INTO /dev/null.
    #
    # This used to send stdout and stderr to DEVNULL and then tell the caller
    # "Progress: tail_log stocks" — a log that this launch path could never
    # write. On 2026-11-02 the Dashboard stopped updating after 08:59 and
    # run_signals reported "started" every time; `tail_log stocks` answered
    # "No such file or directory", because the file had never existed. A job
    # that dies on startup looked exactly like a job running fine.
    #
    # The lock was free (flock -n succeeded, or we would have said "already
    # running"), so the job really was launching and really was dying, with
    # the traceback going straight to /dev/null.
    out = LOGS["stocks"]
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        fh = out.open("a", buffering=1)
        bar = "=" * 60
        fh.write(f"\n{bar}\n{now_str()} run_signals (remote_ops)\n")
        fh.flush()
    except Exception:                                    # noqa: BLE001
        fh = None                       # never block the run over logging

    sp.Popen(["setsid", "--fork", "flock", "-n", str(lock),
              str(py), str(job), "--no-push"],
             cwd=str(REPO), stdin=sp.DEVNULL,
             stdout=(fh or sp.DEVNULL), stderr=sp.STDOUT,
             start_new_session=True)
    audit(event="signals_started", verb="run_signals")
    return 0, ("started jobStocksSignals in the background.\n\n"
               "It takes 9-10 minutes and rewrites Positions, Cash, Dashboard "
               "and the reserve tables.\n"
               "This row is DONE as soon as it LAUNCHED — it does not wait "
               "for the job to finish.\n\n"
               "Progress:   tail_log  stocks\n"
               "Finished when that log shows '⏱ Total runtime'.")


def _run_crypto_sheets() -> tuple[int, str]:
    """Rewrite CRYPTO and SATY-Crypto now; same launch shape as _run_signals.

    The hourly crypto cron already does this 24/7 (2026-12-21); this is for
    "right now", e.g. straight after a git_pull. Detached, flock -n on the
    shared job lock, output appended to the crypto log.
    """
    import shutil
    import subprocess as sp

    lock = Path(os.getenv("MYTRADING_JOB_LOCK", "/tmp/jobmytrading.lock"))
    py = REPO / ".venv" / "bin" / "python"
    job = REPO / "crypto_sheets.py"
    if not py.exists():
        return 1, f"no interpreter at {py}"
    if not job.exists():
        return 1, "crypto_sheets.py is not in the repo yet - git_pull first"
    for tool in ("setsid", "flock"):
        if not shutil.which(tool):
            return 1, f"{tool} is not installed — cannot start detached"
    if sp.run(["flock", "-n", str(lock), "true"],
              capture_output=True).returncode != 0:
        return 0, ("busy — the job lock is held (the hourly crypto run or the "
                   "stocks job). Try again in a few minutes, or check: locks")
    out = LOGS["crypto"]
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        fh = out.open("a", buffering=1)
        fh.write(f"\n{'=' * 60}\n{now_str()} run_crypto_sheets (remote_ops)\n")
        fh.flush()
    except Exception:                                    # noqa: BLE001
        fh = None
    sp.Popen(["setsid", "--fork", "flock", "-n", str(lock), str(py), str(job)],
             cwd=str(REPO), stdin=sp.DEVNULL,
             stdout=(fh or sp.DEVNULL), stderr=sp.STDOUT,
             start_new_session=True)
    audit(event="crypto_sheets_started", verb="run_crypto_sheets")
    return 0, ("started: rewriting CRYPTO and SATY-Crypto in the background "
               "(a few minutes).\n\nProgress:   tail_log  crypto\n"
               "Finished when it shows 'crypto sheets: 2/2 tab(s)'.")


# ---------------------------------------------------------------------
# SATY: the SPX 0DTE paper bot
# ---------------------------------------------------------------------
SATY_DIR = STATE_DIR / "saty"                       # the 10-min bot (original)
SATY_LOCK = Path(os.getenv("SATY_LOCK", "/tmp/saty_bot.lock"))
SATY_WINDOW = ("06:00", "12:55")     # Pacific; the bot itself stops at 13:00 PT
SATY_MAX_LAUNCHES = 30               # per day; a crash loop must not run forever
# Two bots since 2026-12-10: the same saty_bot.py on 10-min and on 3-min
# bars, each with its own folder, lock, done-marker and email thread.
# A third since 2026-12-16, "tw": Saty's TIME WARP - 3-min candles with the
# 10-min ribbon (saty_bot.py --bar 3 --warp 10).
# A fourth since 2026-12-22, "wr": WAVE RIDER (wave_rider.py), someone else's
# add-on to Saty's ribbon, paper only, run for comparison (saty_bot.py --bar 3 --wr).
# A fifth since 2026-12-28, "prep": 3m+PREP - the 3-min rules plus Saty's
# pre-market prep (saty_prep.py: VIX pivot, ribbon bias), paper only, never
# live (saty_bot.py --bar 3 --prep).
SATY_BARS = (10, 3, "tw", "wr", "prep")


def _saty_trades(arg: str):
    """saty_trades [crypto|0dte <sheet link or ID>] | sync | blank (status)."""
    import re
    import saty_trades as stx
    toks = (arg or "").split()
    if toks and toks[0].lower() in stx.BOOKS and len(toks) == 2:
        m = (re.search(r"/d/([A-Za-z0-9_-]{20,})", toks[1])
             or re.fullmatch(r"([A-Za-z0-9_-]{20,})", toks[1]))
        if not m:
            return 2, "give the sheet's link or its ID (the part between /d/ and /edit)"
        book = toks[0].lower()
        stx.save_id(book, m.group(1))
        lines = stx.sync()
        bad = [x for x in lines if stx.BOOKS[book] in x and "failed" in x]
        return (1 if bad else 0), (f"{stx.BOOKS[book]} saved on Pi 1. First sync:\n"
                                   + "\n".join(lines)
                                   + ("\nIs the sheet shared (Editor) with the same service "
                                      "account as SATY-BOT-JOURNAL?" if bad else ""))
    if toks[:1] == ["sync"]:
        lines = stx.sync()
        return (1 if any("failed" in x for x in lines) else 0), "\n".join(lines)
    if toks:
        return 2, ("saty_trades crypto <link> | saty_trades 0dte <link> | saty_trades sync | "
                   "saty_trades (status)")
    ids = stx.load_ids()
    out = [f"{name}: {'set' if ids.get(b) else 'NOT set (saty_trades ' + b + ' <link>)'}"
           for b, name in stx.BOOKS.items()]
    for k, fn in stx.ROWS.items():
        rows = fn()
        i = stx.TABS[k][1].index("P&L $")
        pnl = sum(r[i] for r in rows if isinstance(r[i], (int, float)))
        out.append(f"  {stx.BOOKS[k[0]]} {k[1]}: {len(rows)} closed trade(s), ${pnl:,.2f}")
    out.append("Synced every hour at :10 (tail_log satytrades).")
    return 0, "\n".join(out)


def _saty_journal_id(arg: str):
    """Save SATY-BOT-JOURNAL's sheet ID on Pi 1 and prove the bots can open it.
    Takes the ID or the whole link. The repo is public, so the ID lives only
    in ~/.config/myTrading/saty-journal-id."""
    import re
    import saty_journal
    a = (arg or "").strip()
    m = re.search(r"/d/([A-Za-z0-9_-]{20,})", a) or re.fullmatch(r"([A-Za-z0-9_-]{20,})", a)
    if not m:
        cur = saty_journal.sheet_id()
        return 2, ("give the SATY-BOT-JOURNAL link or its ID (the part between "
                   "/d/ and /edit).\n  e.g.  saty_journal_id  "
                   "https://docs.google.com/spreadsheets/d/<ID>/edit\n"
                   f"Now: {'set' if cur else 'not set'}.")
    sid = m.group(1)
    f = saty_journal.ID_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(sid + "\n")
    try:
        f.chmod(0o600)
    except OSError:
        pass
    try:
        j = saty_journal.Journal("check")
        book = j._open()
        tabs = [w.title for w in book.worksheets()]
        return 0, (f"Saved. The SATY bots can open '{book.title}' "
                   f"({len(tabs)} tab(s): {', '.join(tabs)}).\n"
                   "From the next session each bot writes its day there: "
                   "tabs '10m YYYY-MM', '3m YYYY-MM', 'TW YYYY-MM', 'WR YYYY-MM', "
                   "'LIVE YYYY-MM' and 'DAYS YYYY-MM'.")
    except Exception as e:                               # noqa: BLE001
        return 1, (f"Saved, but the bots could NOT open it ({type(e).__name__}: {e}).\n"
                   "Check the sheet is shared as Editor with the ops service account.")


def _saty_key(bar):
    b = str(bar).lower()
    return b if b in ("tw", "wr", "prep") else int(bar)


def _saty_name(bar) -> str:
    b = _saty_key(bar)
    return ("3m/10m Time Warp" if b == "tw" else "3-min Wave Rider" if b == "wr"
            else "3m+Prep" if b == "prep" else f"{bar}-min")


def _saty_cli(bar) -> list[str]:
    b = _saty_key(bar)
    if b == "tw":
        return ["--bar", "3", "--warp", "10"]
    if b == "wr":
        return ["--bar", "3", "--wr"]
    if b == "prep":
        return ["--bar", "3", "--prep"]
    return ["--bar", str(bar)]


def _saty_logkey(bar) -> str:
    b = _saty_key(bar)
    return ("satytw" if b == "tw" else "satywr" if b == "wr"
            else "satyprep" if b == "prep" else ("saty" if b == 10 else f"saty{b}"))


def _saty_configure(bar):
    import saty_bot
    b = _saty_key(bar)
    if b == "tw":
        saty_bot.configure(3, 10)
    elif b == "wr":
        saty_bot.configure(3, wr=True)
    elif b == "prep":
        saty_bot.configure(3, prep=True)
    else:
        saty_bot.configure(int(bar))
    return saty_bot


def _saty_dir(bar) -> Path:
    b = _saty_key(bar)
    if b == "tw":
        return STATE_DIR / "saty-3m-tw10"
    if b == "wr":
        return STATE_DIR / "saty-3m-wr"
    if b == "prep":
        return STATE_DIR / "saty-3m-prep"
    return SATY_DIR if b == 10 else STATE_DIR / f"saty-{b}m"


def _saty_lock(bar) -> Path:
    b = _saty_key(bar)
    if b == "tw":
        return Path("/tmp/saty_bot_3m_tw10.lock")
    if b == "wr":
        return Path("/tmp/saty_bot_3m_wr.lock")
    if b == "prep":
        return Path("/tmp/saty_bot_3m_prep.lock")
    return SATY_LOCK if b == 10 else Path(f"/tmp/saty_bot_{b}m.lock")


def _saty_pattern(bar) -> str:
    """pkill -f regex for one bot. The 10-min one also matches a process
    started before --bar existed (no flag at all). `$` keeps the 3-min
    pattern from also matching the Time Warp bot (--bar 3 --warp 10)."""
    bot = re.escape(str(REPO / "saty_bot.py"))
    b = _saty_key(bar)
    if b == "tw":
        return f"{bot} --bar 3 --warp 10$"
    if b == "wr":
        return f"{bot} --bar 3 --wr$"
    if b == "prep":
        return f"{bot} --bar 3 --prep$"
    return f"{bot}( --bar 10)?$" if b == 10 else f"{bot} --bar {b}$"


def _saty_running(bar: int) -> bool:
    import subprocess as sp
    return sp.run(["flock", "-n", str(_saty_lock(bar)), "true"],
                  capture_output=True).returncode != 0


def _saty_kill(bar: int):
    import subprocess as sp
    sp.run(["pkill", "-f", _saty_pattern(bar)], capture_output=True)


def _saty_args(arg: str) -> tuple[list[int], list[str]]:
    """'3' / '10' / 'tw' pick one bot; anything else is passed on. None = all."""
    bars, rest = [], []
    for tok in (arg or "").replace(",", " ").split():
        t = tok.upper().removesuffix("MIN").removesuffix("M")
        if t.isdigit() and int(t) in SATY_BARS:
            bars.append(int(t))
        elif t in ("TW", "WARP", "TIMEWARP"):
            bars.append("tw")
        elif t in ("WR", "WAVE", "WAVERIDER"):
            bars.append("wr")
        elif t in ("PREP", "3M+PREP", "3+PREP", "3PREP"):
            bars.append("prep")
        else:
            rest.append(tok)
    return ([b for b in SATY_BARS if b in bars] or list(SATY_BARS)), rest


def _saty_launch(bar: int = 10, force: bool = False) -> tuple[int, str]:
    """Start one saty_bot.py detached under its own flock. Same shape as
    _run_signals: setsid --fork, flock -n, return at once."""
    import shutil
    import subprocess as sp
    from datetime import datetime as _dt

    today = _dt.now().date().isoformat()
    py = REPO / ".venv" / "bin" / "python"
    bot = REPO / "saty_bot.py"
    d, lock, name = _saty_dir(bar), _saty_lock(bar), f"SATY {_saty_name(bar)} bot"
    if not bot.exists():
        return 1, "saty_bot.py is not in the repo yet - git_pull first"
    if (d / "disabled").exists() and not force:
        return 0, f"{name} is OFF (saty_on {bar} to enable)"
    if (d / f"done-{today}").exists():
        try:                 # a false 'no session' Done is undone, then we launch
            saty_bot = _saty_configure(bar)
            saty_bot.undo_false_holiday(saty_bot.now_et().date())
        except Exception as e:                           # noqa: BLE001
            print(f"saty {bar}: undo check failed: {type(e).__name__}: {e}")
    if (d / f"done-{today}").exists():
        return 0, f"{name} already finished today's session"
    for tool in ("setsid", "flock"):
        if not shutil.which(tool):
            return 1, f"{tool} is not installed"
    if _saty_running(bar):
        return 0, f"{name} is already running"
    d.mkdir(parents=True, exist_ok=True)
    counter = d / f"launches-{today}"
    try:
        n = int(counter.read_text().strip() or 0)
    except (OSError, ValueError):
        n = 0
    if n >= SATY_MAX_LAUNCHES and not force:
        return 1, (f"{name} launched {n} times today and keeps exiting - "
                   f"not retrying. Look at: tail_log {_saty_logkey(bar)}")
    counter.write_text(str(n + 1))
    fh = (d / "stdout.log").open("a", buffering=1)
    sp.Popen(["setsid", "--fork", "flock", "-n", str(lock), str(py), str(bot),
              *_saty_cli(bar)],
             cwd=str(REPO), stdin=sp.DEVNULL, stdout=fh, stderr=sp.STDOUT,
             start_new_session=True)
    audit(event="saty_started", bar=bar, launch=n + 1)
    return 0, (f"{name} started (launch {n + 1} today). Watch: tail_log "
               f"{_saty_logkey(bar)}")


SATY_PRE_DIR = STATE_DIR / "saty-pre"


def _saty_premarket_launch(tag: str):
    """Run saty_premarket.py detached (it writes the journal)."""
    import shutil
    import subprocess as sp      # 2026-12-28: missing, so every run died here
    for tool in ("setsid", "timeout"):
        if not shutil.which(tool):
            return 1, f"{tool} is not installed"
    py, script = REPO / ".venv" / "bin" / "python", REPO / "saty_premarket.py"
    if not script.exists():
        return 1, "saty_premarket.py is not in the repo yet - git_pull first"
    SATY_PRE_DIR.mkdir(parents=True, exist_ok=True)
    fh = (SATY_PRE_DIR / "premarket.log").open("a", buffering=1)
    fh.write(f"\n=== {tag} ===\n")
    # -u: unbuffered, so the log shows how far it got even if it never ends
    # (2026-12-25 and 12-28: four runs, four empty logs). timeout: a hung
    # run is stopped after 15 min, and its SIGTERM handler prints where.
    sp.Popen(["setsid", "--fork", "timeout", "900", str(py), "-u", str(script)],
             cwd=str(REPO), stdin=sp.DEVNULL, stdout=fh,
             stderr=sp.STDOUT, start_new_session=True)
    audit(event="saty_premarket", tag=tag)
    return 0, ("Pre-market read started: in about a minute SATY-BOT-JOURNAL gets "
               "the night's hourly bars (NIGHT tab) and the read + plan (PRE tab). "
               "Log: tail_log satypre")


def saty_premarket_autostart(now=None) -> None:
    """Weekdays at 05:15 and 06:15 PT (8:15 / 9:15 ET), once each."""
    try:
        from datetime import datetime as _dt
        import saty_premarket
        now = now or _dt.now()
        if now.weekday() >= 5:
            return
        hm = now.strftime("%H:%M")
        for at in saty_premarket.RUN_AT_PT:
            if not (at <= hm < f"{int(at[:2]) + 1:02d}{at[2:]}"):
                continue                       # within the hour after `at` only
            mark = SATY_PRE_DIR / f"done-{now.date().isoformat()}-{at.replace(':', '')}"
            if mark.exists():
                continue
            SATY_PRE_DIR.mkdir(parents=True, exist_ok=True)
            mark.write_text(now.isoformat())
            code, msg = _saty_premarket_launch(f"auto {at} PT")
            print(f"saty premarket {at}: {msg}")
    except Exception as e:                               # noqa: BLE001
        print(f"saty premarket autostart skipped: {type(e).__name__}: {e}")


# ── Saty Multiday on Hyperliquid perps (saty_crypto.py + saty_crypto_live.py) ─
# User 2026-12-31: "Ok let's do multi day with 1 hr chart" (VIRTUAL), then "2
# more addresses - one ... BTC-USDC ... one ... ETH-USDC". One process per coin
# per hour, 24/7, a few minutes after the 1-hour bar closes. Paper always;
# real orders only for a coin whose live is armed (crypto_saty <COIN> live_on).
CRYPTO_COINS = ("VIRTUAL", "BTC", "ETH", "ZEC")
SATY_CRYPTO_DIR = STATE_DIR / "saty-crypto-virtual"
CRYPTO_LOG_KEY = {"VIRTUAL": "satycrypto", "BTC": "satybtc", "ETH": "satyeth", "ZEC": "satyzec"}


def _crypto_dir(coin: str) -> Path:
    return SATY_CRYPTO_DIR if coin == "VIRTUAL" else STATE_DIR / f"saty-crypto-{coin.lower()}"


def _crypto_log(coin: str) -> Path:
    return LOGS[CRYPTO_LOG_KEY[coin]]


def _saty_crypto_launch(tag: str, coin: str = "VIRTUAL"):
    import shutil
    import subprocess as sp
    for tool in ("setsid", "timeout"):
        if not shutil.which(tool):
            return 1, f"{tool} is not installed"
    py, script = REPO / ".venv" / "bin" / "python", REPO / "saty_crypto.py"
    if not script.exists():
        return 1, "saty_crypto.py is not in the repo yet - git_pull first"
    _crypto_dir(coin).mkdir(parents=True, exist_ok=True)
    fh = _crypto_log(coin).open("a", buffering=1)
    fh.write(f"\n--- {tag} ---\n")
    sp.Popen(["setsid", "--fork", "timeout", "300", str(py), "-u", str(script),
              "--coin", coin],
             cwd=str(REPO), stdin=sp.DEVNULL, stdout=fh,
             stderr=sp.STDOUT, start_new_session=True)
    return 0, f"{coin} Multiday run started. Log: tail_log {CRYPTO_LOG_KEY[coin]}"


def saty_crypto_autostart(now=None) -> None:
    """Every hour from :03 (the 1-hour bar has closed), once per hour per coin."""
    from datetime import datetime as _dt
    now = now or _dt.now()
    if now.minute < 3 or not (REPO / "saty_crypto.py").exists():
        return
    hour = now.strftime("%Y-%m-%d %H")
    for coin in CRYPTO_COINS:
        try:
            d = _crypto_dir(coin)
            if (d / "disabled").exists():
                continue
            mark = d / "last-hour"
            try:
                if mark.read_text().strip() == hour:
                    continue
            except OSError:
                pass
            d.mkdir(parents=True, exist_ok=True)
            mark.write_text(hour)
            _saty_crypto_launch(f"auto {hour}", coin)
        except Exception as e:                           # noqa: BLE001
            print(f"saty crypto {coin} autostart skipped: {type(e).__name__}: {e}")


def _hourly_job(name: str, minute: int, argv: list[str], log_name: str, now=None,
                timeout: int = 300) -> bool:
    """Start `argv` (a repo script) once per hour from :`minute`. Detached."""
    import shutil
    import subprocess as sp
    from datetime import datetime as _dt
    now = now or _dt.now()
    if now.minute < minute or not (REPO / argv[0]).exists():
        return False
    for tool in ("setsid", "timeout"):
        if not shutil.which(tool):
            return False
    mark = STATE_DIR / f"{name}-last-hour"
    hour = now.strftime("%Y-%m-%d %H")
    try:
        if mark.read_text().strip() == hour:
            return False
    except OSError:
        pass
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    mark.write_text(hour)
    fh = (STATE_DIR / log_name).open("a", buffering=1)
    fh.write(f"\n--- auto {hour} ---\n")
    sp.Popen(["setsid", "--fork", "timeout", str(timeout),
              str(REPO / ".venv" / "bin" / "python"), "-u", *argv],
             cwd=str(REPO), stdin=sp.DEVNULL, stdout=fh, stderr=sp.STDOUT,
             start_new_session=True)
    return True


def saty_hourly_extras(now=None) -> None:
    """:08 the ONE combined crypto email (after the :03 coin runs); :10 the
    trades sheets (SATY-CRYPTO-TRADES, SATY-0DTE-TRADES) from Pi 1's files."""
    for job in (("saty-crypto-digest", 8, ["saty_crypto.py", "--digest"], "saty-crypto-digest.log"),
                ("saty-trades", 10, ["saty_trades.py", "sync"], "saty-trades.log")):
        try:
            _hourly_job(*job, now=now)
        except Exception as e:                           # noqa: BLE001
            print(f"{job[0]} skipped: {type(e).__name__}: {e}")


def _crypto_status(coin: str) -> list[str]:
    import json as _json
    d = _crypto_dir(coin)
    out = [f"── {coin} Multiday ── hourly runs: "
           f"{'OFF' if (d / 'disabled').exists() else 'on'}; LIVE: "
           f"{'ARMED' if (d / 'live-armed').exists() else 'off'}"]
    try:
        st = _json.loads((d / "state.json").read_text())
    except (OSError, ValueError):
        st = {}
    out.append(f"week {st.get('week', '-')}, last 1-hour bar {st.get('last_bar', '-')} (UTC)")
    p = st.get("pos")
    live_on = (d / "live-armed").exists()
    word = "signal" if live_on else "paper"
    out.append(f"bot {word}: {p['side']} from {p['entry']} since {p['at'][:16]} UTC, "
               f"{p['left']}/{p.get('units', 3)} left" if p else f"bot {word}: flat (no trade)")
    try:
        lt = _json.loads((d / "live.json").read_text())
    except (OSError, ValueError):
        lt = {}
    lo = lt.get("open")
    closed = [c for c in lt.get("closed", []) if c.get("pnl") is not None]
    out.append("LIVE position: " + (f"{lo['side']} {lo['sz']}, {lo['sold']}/{lo.get('units', 3)} sold" if lo else
                                    "none")
               + f"; LIVE closed trades: {len(closed)}, P&L "
               f"${sum(c['pnl'] for c in closed):,.2f} (fees in)")
    if not live_on:
        done = st.get("closed", [])
        out.append(f"paper closed trades: {len(done)}, P&L ${sum(c['pnl'] for c in done):,.2f}")
        for c in done[-3:]:
            out.append(f"  {c['side']} {c['at'][:16]} -> {c['out'][:16]} {c['how']}: ${c['pnl']}")
    for c in closed[-3:]:
        out.append(f"  LIVE {c['side']} {str(c.get('opened') or c['at'])[:16]} -> "
                   f"{str(c.get('out'))[:16]}: ${c['pnl']:+,.2f}")
    return out


def _crypto_saty(arg: str) -> tuple[int, str]:
    import json as _json
    import re as _re
    toks = (arg or "").split()
    coin = "VIRTUAL"
    if toks and toks[0].upper() in CRYPTO_COINS:
        coin, toks = toks[0].upper(), toks[1:]
    elif not toks:
        out = []
        for c in CRYPTO_COINS:
            out += _crypto_status(c) + [""]
        return 0, "\n".join(out).rstrip()
    toks = toks or ["status"]
    if len(toks) == 1 and _re.fullmatch(r"0x[0-9a-fA-F]{40}", toks[0]):
        toks = ["account", toks[0]]          # a bare address = account <address>
    a = toks[0].lower()
    d = _crypto_dir(coin)
    name = f"crypto_saty {coin}"
    if a == "find":
        import saty_crypto_live as scl
        if len(toks) != 2 or not _re.fullmatch(r"0x[0-9a-fA-F]{40}", toks[1]):
            return 2, "crypto_saty find <0x... address>"
        try:
            rows = _json.loads((REPO / "bot_registry.json").read_text())
        except (OSError, ValueError):
            rows = []
        try:
            return 0, "\n".join(scl.find_key(toks[1], rows))
        except Exception as e:                           # noqa: BLE001
            return 1, f"find failed: {type(e).__name__}: {e}"
    if a in ("account", "max", "keyenv", "check", "live_on", "live_off", "flat", "newkey",
             "adopt"):
        import saty_crypto_live as scl
        cfg = scl.load_config(coin)
        if a == "account":
            if len(toks) != 2 or not _re.fullmatch(r"0x[0-9a-fA-F]{40}", toks[1]):
                return 2, f"{name} account <0x... Hyperliquid master address>"
            cfg["account"] = toks[1]
            scl.save_config(cfg)
            return 0, f"{coin} account set ({scl.short(toks[1])}). Next: {name} check"
        if a == "max":
            try:
                cfg["max_usd"] = float(toks[1])
            except (IndexError, ValueError):
                return 2, f"{name} max <dollars per trade>, e.g. {name} max 600"
            scl.save_config(cfg)
            return 0, (f"{coin} max per trade ${cfg['max_usd']:,.0f} (the trade is the smaller "
                       "of this and 95% of the trading balance)")
        if a == "keyenv" and len(toks) in (2, 3) and toks[1].lower() == "bot":
            # a row of bot_registry.json (bots/bot.py): its wallet_env
            asset = (toks[2] if len(toks) == 3 else coin).upper()
            try:
                rows = _json.loads((REPO / "bot_registry.json").read_text())
            except (OSError, ValueError) as e:
                return 1, f"bot_registry.json unreadable ({type(e).__name__})"
            env = next((r.get("wallet_env") for r in rows
                        if str(r.get("asset", "")).upper() == asset), None)
            if not env:
                assets = sorted({str(r.get("asset", "")).upper() for r in rows})
                return 1, (f"no {asset} row in bot_registry.json. Its assets: "
                           f"{', '.join(assets)}. Use: {name} keyenv bot <ASSET>")
            cfg["key_env"] = env
            scl.save_config(cfg)
            return 0, (f"{coin} key var {env} (the {asset} bot's wallet key). "
                       f"Next: {name} check")
        if a == "keyenv":
            if len(toks) != 2 or not _re.fullmatch(r"[A-Z][A-Z0-9_]{2,60}", toks[1]):
                return 2, f"{name} keyenv <NAME of the .env var with the encrypted key>, or keyenv bot [ASSET]"
            cfg["key_env"] = toks[1]
            scl.save_config(cfg)
            return 0, f"{coin} key var {toks[1]}. Next: {name} check"
        if a == "check":
            return 0, "\n".join(scl.check(coin, d))
        if a == "newkey":
            try:
                addr = scl.new_agent(force=len(toks) > 1 and toks[1].lower() == "force",
                                     coin=coin)
            except Exception as e:                       # noqa: BLE001
                return 1, f"newkey: {type(e).__name__}: {e}"
            return 0, (f"{coin} API wallet key made on Pi 1 (encrypted, never shown). Its "
                       f"PUBLIC address:\n{addr}\n\nAt app.hyperliquid.xyz/API, connected with "
                       "the account that holds the USDC: paste this address as the API wallet, "
                       f"name it (e.g. pi1-{coin.lower()}), Authorize, sign. Then: {name} check")
        if a == "live_on":
            lines = scl.check(coin, d)
            bad = [x for x in lines if "NOT" in x or "MISSING" in x]
            if bad:
                return 1, "NOT armed:\n" + "\n".join(lines)
            d.mkdir(parents=True, exist_ok=True)
            (d / "live-armed").write_text("armed\n")
            return 0, (f"{coin} LIVE ARMED: from the next hourly run, a NEW bot signal "
                       f"opens a real 1x position. Off: {name} live_off\n" + "\n".join(lines))
        if a == "live_off":
            (d / "live-armed").unlink(missing_ok=True)
            return 0, (f"{coin} live OFF: no new orders. An open live position is NOT closed "
                       f"by this - {name} flat closes it.")
        if a == "flat":
            try:
                return 0, scl.flat(coin, scl.HL(cfg), d)
            except Exception as e:                       # noqa: BLE001
                return 1, f"flat failed: {type(e).__name__}: {e}"
        if a == "adopt":
            try:
                paper = _json.loads((d / "state.json").read_text())
            except (OSError, ValueError):
                paper = {}
            try:
                ok, msg = scl.adopt(coin, scl.HL(cfg), d, paper)
            except Exception as e:                       # noqa: BLE001
                return 1, f"adopt failed: {type(e).__name__}: {e}"
            return (0 if ok else 1), msg
    if a == "off":
        d.mkdir(parents=True, exist_ok=True)
        (d / "disabled").write_text("off\n")
        return 0, f"{coin} Multiday bot OFF (no more hourly runs)."
    if a == "on":
        (d / "disabled").unlink(missing_ok=True)
        return 0, f"{coin} Multiday bot ON: it runs at the next hour (:03)."
    if a == "run":
        return _saty_crypto_launch("manual", coin)
    if a != "status":
        return 2, ("crypto_saty [VIRTUAL|BTC|ETH|ZEC] then: blank (status), run, off, on, check, "
                   "newkey, live_on, live_off, flat, adopt, account <address>, max <dollars>, "
                   "keyenv <NAME> | keyenv bot [ASSET], find <address>")
    out = _crypto_status(coin)
    try:
        out += ["", "log:"] + _crypto_log(coin).read_text().splitlines()[-6:]
    except OSError:
        pass
    return 0, "\n".join(out)


def saty_autostart() -> None:
    """Called by every poll. Weekdays inside SATY_WINDOW (Pacific), start
    each bot if it isn't running, isn't done for the day and isn't OFF.
    Never raises: the ops channel matters more than the paper bots."""
    try:
        from datetime import datetime as _dt
        now = _dt.now()
        if now.weekday() >= 5:
            return
        hm = now.strftime("%H:%M")
        if not (SATY_WINDOW[0] <= hm <= SATY_WINDOW[1]):
            return
        if not (REPO / "saty_bot.py").exists():
            return
        for bar in SATY_BARS:
            try:
                code, msg = _saty_launch(bar)
                if "started" in msg:
                    print(f"saty autostart: {msg}")
            except Exception as e:                       # noqa: BLE001
                print(f"saty {bar} autostart skipped: {type(e).__name__}: {e}")
    except Exception as e:                               # noqa: BLE001
        print(f"saty autostart skipped: {type(e).__name__}: {e}")


def _saty_status_one(bar: int) -> list[str]:
    import json as _json
    d = _saty_dir(bar)
    out = [f"── {_saty_name(bar)} bot ── running: {'YES' if _saty_running(bar) else 'no'}   "
           f"enabled: {f'no (saty_on {bar})' if (d / 'disabled').exists() else 'yes'}"]
    states = sorted(d.glob("state-*.json"))
    wr = sorted(d.glob("wr-*.json"))
    if wr:
        try:
            w = _json.loads(wr[-1].read_text())
            out.append(f"{wr[-1].stem[3:]}: strike {w.get('strike')}, "
                       f"{len(w.get('events', []))} BUY/SELL event(s)")
            for ev in w.get("events", [])[-4:]:
                out.append(f"  {ev.get('type')} {ev.get('side')} "
                           f"{ev.get('price', ev.get('exit'))} {ev.get('at', ev.get('exit_at'))}"
                           + (f" ({ev.get('why')})" if ev.get("why") else ""))
        except (OSError, ValueError):
            out.append("wave rider state unreadable")
    elif states:
        whole = _json.loads(states[-1].read_text())
        e, meta = whole["engine"], whole.get("meta", {})
        out.append(f"{states[-1].stem[6:]}: phase {e['phase']}, "
                   f"{len(e['steps'])} step(s), {len(e['trades'])} trade(s), "
                   f"emailed through step-line {meta.get('emailed', '?')}")
        for st in e["steps"][-4:]:
            out.append(f"  step {st['n']}: {st['text'][:160]}")
    else:
        out.append("no session state yet")
    try:                     # last mail results, so a silent inbox explains itself
        lines = (d / "bot.log").read_text().splitlines()
        mail = [ln for ln in lines if "saty mail:" in ln][-4:]
        out.append("mail log:" if mail else "mail log: no send attempts logged")
        out += [f"  {ln}" for ln in mail]
    except OSError:
        out.append("mail log: no bot.log yet")
    return out


def _saty_live(verb: str) -> tuple[int, str]:
    """Arm / disarm / show REAL SPY share orders on the 3-min bot."""
    import saty_live as sl_
    d = _saty_dir(3)
    d.mkdir(parents=True, exist_ok=True)
    p = sl_.arm_path(d)
    what = (f"{sl_.CONTRACTS} {sl_.UNDERLYING} 0DTE option contracts in account "
            f"...{sl_.ACCT}, CALL or PUT as the paper trade: 1 sold at 50%, "
            f"1 at 61.8%, the last runs and is sold on its exit (48 EMA close, "
            f"+1 ATR, time stop, flat). Limit orders "
            f"(buy at the ask, sell at the bid). Max {sl_.MAX_LIVE_TRADES} trades / "
            f"{sl_.MAX_LIVE_LOSSES} losses a day.")
    if verb == "saty_live_on":
        p.write_text(json.dumps({"on": True, "since": now_str()}) + "\n")
        return 0, ("🔴 LIVE ON for the 3-min SATY bot: REAL orders.\n" + what +
                   ("\nThe 3-min bot is running and picks this up on its next trade."
                    if _saty_running(3) else
                    "\nThe 3-min bot is not running now; it starts itself at 06:00 PT "
                    "on weekdays (saty_on 3 if it was switched off)."))
    if verb == "saty_live_off":
        p.write_text(json.dumps({"on": False, "since": now_str()}) + "\n")
        return 0, ("LIVE OFF: no new live entries. Contracts already bought are "
                   "still sold by the bot's exits while it runs.")
    if verb == "saty_live_flat":
        from zoneinfo import ZoneInfo
        day = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
        try:
            st = json.loads((d / f"live-{day}.json").read_text())
        except (OSError, ValueError):
            st = {}
        if st.get("open") is None:
            return 0, f"No open live trade today ({day}): nothing to mark as closed."
        t = st["trades"][st["open"]]
        sl_.flat_path(d).write_text(json.dumps({"day": day, "at": now_str()}) + "\n")
        return 0, (f"Marked as closed by hand: {t.get('held')} {t.get('symbol')} "
                   f"(bought ${t.get('fill') or 0:.2f}). The bot will NOT sell it. "
                   + ("It applies this on its next tick (within a minute); "
                      "saty_live_status shows it." if _saty_running(3) else
                      "The 3-min bot isn't running; it applies this when it next "
                      "starts today.")
                   + " Only use this after you have really sold it in ...431.")
    cfg = sl_.armed(d)
    out = [("🔴 LIVE ON" if cfg else "LIVE OFF") + " (3-min bot). " + what]
    for f in sorted(d.glob("live-2*.json"))[-3:]:
        try:
            st = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out.append(f"{f.stem[5:]}: {len(st.get('trades', []))} live trade(s)"
                   + (f", HALTED: {st['halted']}" if st.get("halted") else ""))
        for t in st.get("trades", []):
            if "symbol" not in t:            # an old shares-era record
                continue
            pnl = t.get("pnl")
            out.append(f"   {t.get('side')} {t.get('symbol')}: bought "
                       f"${t.get('fill') or 0:.2f}, holding {t.get('held')}, P&L "
                       f"{pnl if pnl is not None else ('not known' if t.get('closed_by_hand') else 'open')}"
                       + (f", {t['by_hand']} closed by hand" if t.get("by_hand") else "")
                       + (f", order working: {t['order']['instr']}" if t.get("order")
                          else ""))
    return 0, "\n".join(out)


def _run_saty(verb: str, arg: str) -> tuple[int, str]:
    SATY_DIR.mkdir(parents=True, exist_ok=True)
    if verb == "saty_mail_to":
        import saty_mail
        emails = saty_mail.parse_recipients(arg)
        if not emails:
            return 2, ("no valid email address found.\n"
                       "  e.g.  saty_mail_to  you@gmail.com, friend@gmail.com\n"
                       "This REPLACES the list. Only SATY bot emails go to it.")
        saty_mail.MAIL_TO_FILE.parent.mkdir(parents=True, exist_ok=True)
        saty_mail.MAIL_TO_FILE.write_text("\n".join(emails) + "\n")
        try:
            saty_mail.MAIL_TO_FILE.chmod(0o600)
        except OSError:
            pass
        return 0, (f"SATY emails (both bots) will go to {len(emails)} address(es):\n  "
                   + "\n  ".join(emails))
    if verb == "saty_journal_id":
        return _saty_journal_id(arg)
    if verb == "saty_trades":
        return _saty_trades(arg)
    if verb == "saty_premarket":
        return _saty_premarket_launch("verb")
    if verb.startswith("saty_live_"):
        return _saty_live(verb)
    bars, rest = _saty_args(arg)
    which = " and ".join(_saty_name(b) for b in bars)
    if verb == "saty_on":
        for b in bars:
            (_saty_dir(b) / "disabled").unlink(missing_ok=True)
        return 0, (f"SATY {which} bot ON. It starts itself on weekdays from 06:00 PT "
                   "(the next poll inside that window).")
    if verb == "saty_off":
        stopped = []
        for b in bars:
            _saty_dir(b).mkdir(parents=True, exist_ok=True)
            (_saty_dir(b) / "disabled").write_text("off\n")
            if _saty_running(b):
                stopped.append(_saty_name(b))
            _saty_kill(b)
        return 0, (f"SATY {which} bot OFF. It will not auto-start."
                   + (f" Stopped the running {', '.join(stopped)} session."
                      if stopped else ""))
    if verb == "saty_start":
        return 0, "\n".join(_saty_launch(b, force=True)[1] for b in bars)
    if verb == "saty_paper":
        # Ask a running bot for one MANUAL paper trade (1 contract, same
        # exits, reported at the close). Writes a request file only.
        side = (rest[0] if rest else "AUTO").strip().upper()
        if side not in ("CALL", "PUT", "AUTO") or len(rest) > 1:
            return 2, ("saty_paper takes CALL, PUT or nothing (= follow the ribbon), "
                       "and optionally 10, 3, tw or prep for one bot:  saty_paper  PUT 3")
        out = []
        for b in [x for x in bars if x != "wr"]:     # Wave Rider takes no manual trades
            saty_bot = _saty_configure(b)
            day = saty_bot.now_et().date()
            saty_bot.STATE_DIR.mkdir(parents=True, exist_ok=True)
            saty_bot.paper_request_path(day).write_text(side + "\n")
            out.append(f"{_saty_name(b)}: paper {side} requested for {day}. "
                       + ("The bot picks it up within ~30 s." if _saty_running(b) else
                          f"The bot is NOT running - saty_start {b} first; it picks "
                          "the request up when it starts."))
        return 0, "\n".join(out)
    if verb == "saty_restart":
        # Stop the running session and start it again on the current code.
        # Today's steps and trade are kept (state file); unsent steps go out.
        import time as _t
        out = []
        for b in bars:
            _saty_kill(b)
            for _ in range(20):
                if not _saty_running(b):
                    break
                _t.sleep(0.5)
            code, msg = _saty_launch(b, force=True)
            out.append(f"{_saty_name(b)}: stopped the old session; {msg}")
        return 0, "\n".join(out)
    if verb == "saty_status":
        out = []
        try:
            import saty_mail
            out.append(f"recipients: {len(saty_mail.recipients())}")
        except Exception:                                # noqa: BLE001
            pass
        for b in bars:
            out += _saty_status_one(b)
        try:
            import saty_mail
            out.append("gmail login file:")
            out += saty_mail.mail_env_report()
        except Exception as e:                           # noqa: BLE001
            out.append(f"gmail login check failed: {type(e).__name__}")
        return 0, "\n".join(out)
    return 2, f"unknown SATY verb {verb}"


def _run_pyverb(verb: str, arg: str) -> tuple[int, str]:
    import schwab_auth

    if verb == "run_signals":
        return _run_signals()

    if verb == "run_crypto_sheets":
        return _run_crypto_sheets()

    if verb == "crypto_saty":
        return _crypto_saty(arg)

    if verb.startswith("saty_"):
        return _run_saty(verb, arg)

    if verb == "verbs_doc":
        return _write_verbs_doc()

    if verb == "orders_doc":
        import orders_doc
        out = []
        orders_doc.write(log=out.append)
        out.append(f"Open the '{orders_doc.TAB}' tab in the ORDERS book.")
        return 0, "\n".join(out)

    if verb in ("cc_setup", "cc_add"):
        import cc_csp
        out = []
        try:
            if verb == "cc_setup":
                cc_csp.setup(log=out.append)
            else:
                cc_csp.add(arg, log=out.append)
        except ValueError as e:
            return 1, f"nothing written: {e}\n\n{cc_csp.ROW_HELP}"
        return 0, "\n".join(out)

    if verb == "seed":
        return _run_seed(arg)

    if verb == "taostats_key":
        return _run_taostats_key(arg)

    if verb in ("due", "due_list"):
        return _run_due(arg if verb == "due" else "")

    if verb == "options":
        return _run_options()

    if verb in ("cc", "csp"):
        return _run_option_advice(arg, "C" if verb == "cc" else "P")

    if verb == "pos":
        return _run_position_review(arg)

    if verb == "reconcile":
        import jobStocksSignals as job
        import order_engine as eng
        import order_reconcile
        import orders_columns as oco
        out = []
        ws = eng.open_orders_tab()
        updates = order_reconcile.reconcile(
            job.get_schwab_client(), ws=ws, cols=oco.read(ws, log=out.append),
            log=out.append)
        if updates:
            out.append("")
            out.append(f"{len(updates)} order(s) reached a final state:")
            for u in updates:
                out.append(f"  {u['row_id']:<26} {u['state']:<10} {u['note']}")
            out.append("")
            out.append("A chained row whose parent just FILLED arms on the "
                       "next engine cycle.")
        else:
            out.append("nothing changed — no submitted order has finished")
        return 0, "\n".join(out)

    if verb in ("withdraw", "close"):
        import cash_reserve
        parts = arg.split()
        need = 3 if verb == "withdraw" else 2
        if len(parts) < need:
            return 2, (f"need ACCT TICKER{' AMOUNT' if need == 3 else ''}\n"
                       f"  e.g.  {verb}  171 GOOG"
                       + (" 5000" if need == 3 else "") + "\n\n"
                       + ("Releases fenced cash back to the account's free "
                          "pool. The position is untouched."
                          if verb == "withdraw" else
                          "Zeroes the reserve and deactivates the row. "
                          "History is kept."))
        acct, ticker = parts[0], parts[1]
        out = []
        if verb == "withdraw":
            try:
                amount = float(parts[2].replace(",", "").lstrip("$"))
            except ValueError:
                return 2, f"{parts[2]!r} is not an amount"
            bal = cash_reserve.withdraw(acct, ticker, amount,
                                        source="ops_sheet", log=out.append)
        else:
            bal = cash_reserve.close(acct, ticker, source="ops_sheet",
                                     log=out.append)
        out.append(f"\nreserve balance for {acct}/{ticker.upper()} "
                   f"is now ${bal:,.2f}")
        return 0, "\n".join(out)

    # BORROWING, from the sheet. Four verbs, one shape: ACCT TICKER AMOUNT.
    #
    #   borrow         171 MSTR 1000   reserve down, cash freed, Borrowed up
    #   return_borrow  171 MSTR 1000   reserve back up, Borrowed down
    #   owe            171 ALAB 1000   memo only — no cash moves
    #   paid_back      171 ALAB 1000   clears the memo
    #
    # Every one refuses to overdraw, so a typo'd amount is rejected rather
    # than quietly leaving a reserve or a debt that never existed.
    if verb in ("borrow", "return_borrow", "owe", "paid_back"):
        import cash_reserve
        parts = arg.split()
        if len(parts) < 3:
            return 2, (
                f"need ACCT TICKER AMOUNT [COUNTERPARTY]\n"
                f"  e.g.  {verb}  171 MSTR 1000 ALAB\n\n"
                "TICKER is whose reserve moves. COUNTERPARTY is the other "
                "side — the ticker the money went to (borrow) or came from "
                "(return_borrow). Optional, but record it: a loan with no "
                "borrower cannot be paid back to the right place.\n\n"
                + {"borrow": "Takes cash OUT of that ticker's reserve. The "
                             "reserve falls and Free_To_Deploy rises, so you "
                             "can spend it elsewhere. Borrowed records what is "
                             "owed back.",
                   "return_borrow": "Puts borrowed cash back. The reserve rises "
                                    "and Borrowed falls. Refuses more than is "
                                    "actually out on loan.",
                   "owe": "A NOTE on the ticker you bought: this position was "
                          "funded with borrowed money. No cash moves.",
                   "paid_back": "Clears some or all of what a ticker owes. No "
                                "cash moves."}[verb])
        acct, ticker = parts[0], parts[1]
        try:
            amount = float(parts[2].replace(",", "").lstrip("$"))
        except ValueError:
            return 2, f"{parts[2]!r} is not an amount"

        # EVERYTHING AFTER THE AMOUNT IS THE COUNTERPARTY. The ledger has
        # carried a Reason column all along and borrow() has always taken a
        # reason=; the verb simply never passed one, so `borrow 431 SPY
        # 2254.84` recorded that SPY lent the money and nothing about where
        # it went. Chakravarti, 2026-11-03: *"i need to choose which TICKER
        # borrowed right so later i can pay with that?"* — exactly right,
        # and the half of the transaction that was being thrown away.
        other = " ".join(parts[3:]).strip()
        arrow = {"borrow": "lent to", "return_borrow": "returned from",
                 "owe": "owed to", "paid_back": "paid back to"}[verb]
        reason = f"{arrow} {other.upper()}" if other else ""

        out = []
        fn = getattr(cash_reserve, verb)
        try:
            fn(acct, ticker, amount, source="ops_sheet", reason=reason,
               log=out.append)
        except ValueError as e:
            # The guard messages already say what is wrong and by how much, so
            # pass them through rather than wrapping them in something vaguer.
            return 1, str(e)

        key = (acct, ticker)
        out.append(
            f"\n{acct}/{ticker.upper()}: reserve "
            f"${cash_reserve.balance_of(*key):,.2f} · borrowed "
            f"${cash_reserve.outstanding(*key, 'Borrowed'):,.2f} · owed "
            f"${cash_reserve.outstanding(*key, 'Owed'):,.2f}")
        if reason:
            out.append(f"recorded: {ticker.upper()} {reason}")
        else:
            # Say it at the moment it can still be fixed, not later when the
            # loan is outstanding and nobody remembers who took it.
            out.append(f"⚠️  no counterparty recorded — rerun as "
                       f"`{verb} {acct} {ticker.upper()} {amount:g} <TICKER>` "
                       f"if you want to know who to settle with.")
        out.append("Run run_signals to refresh the sheet columns.")
        return 0, "\n".join(out)

    # STICKY NOTES. Free text, so the argument is NOT split beyond the first
    # token — everything after the ticker is the note, spaces and all.
    if verb in ("note", "note_replace", "note_delete", "notes"):
        import ticker_notes

        if verb == "notes":
            return 0, ticker_notes.summary()

        parts = (arg or "").strip().split(None, 1)
        if not parts:
            return 2, (f"need TICKER{' TEXT' if verb != 'note_delete' else ''}\n"
                       f"  e.g.  {verb}  PBLS"
                       + ("  20 shares I never sell, only trade the rest"
                          if verb != "note_delete" else ""))
        ticker = parts[0]
        text = parts[1] if len(parts) > 1 else ""

        out = []
        try:
            if verb == "note":
                ticker_notes.add(ticker, text, source="ops_sheet",
                                 log=out.append)
            elif verb == "note_replace":
                ticker_notes.replace(ticker, text, source="ops_sheet",
                                     log=out.append)
            else:
                ticker_notes.delete(ticker, source="ops_sheet", log=out.append)
        except ValueError as e:
            return 1, str(e)

        out.append("\nRun run_signals to show it on the Dashboard.")
        return 0, "\n".join(out)

    if verb == "fence":
        import cash_reserve
        parts = arg.split()
        if len(parts) < 2:
            return 2, ("need ACCT TICKER\n  e.g.  fence  171 MSTR\n\n"
                       "Registers a ticker you already own. No cash moves now; "
                       "when you later trim or sell it the proceeds are held "
                       "for that ticker instead of becoming free cash.")
        out = []
        bal = cash_reserve.fence(parts[0], parts[1], source="ops_sheet",
                                 log=out.append)
        out.append(f"\nreserve balance for {parts[0]}/{parts[1].upper()} "
                   f"is ${bal:,.2f}")
        return 0, "\n".join(out)

    if verb == "apply_fills":
        import cash_reserve
        import jobStocksSignals as job
        out = []
        fills = cash_reserve.fetch_fills(job.get_schwab_client(), days_back=7,
                                         log=out.append)
        ev = cash_reserve.apply_fills(fills, log=out.append)
        if ev is not None and not ev.empty:
            out.append("")
            out.append(ev[["Account", "Ticker", "Event", "Amount", "Reason"]]
                       .to_string(index=False))
        return 0, "\n".join(out)

    # SORT THE ORDERS TAB. A verb and never automatic: this is the one tab
    # he types into, and a scheduled rewrite would eventually move a row out
    # from under the cursor. It takes the ENGINE's lock, because the engine
    # writes results back by row NUMBER -- sorting between its read and its
    # write would stamp a FILLED onto someone else's order.
    if verb == "dash_doc":
        import dashboard_doc
        out = []
        dashboard_doc.write(log=out.append)
        return 0, "\n".join(out)

    # PARKED RESERVES. A reserve that is sitting in a stock rather than in
    # cash: "I sold NEE, bought 1 QQQ with the money, and that QQQ belongs
    # to NEE until I buy NEE back."
    if verb in ("park", "unpark"):
        import parked
        parts = arg.split()
        if len(parts) < 4:
            return 2, (
                f"need ACCT OWNER VEHICLE QTY\n"
                f"  e.g.  {verb}  922 NEE QQQ 1\n\n"
                "OWNER is whose reserve this is — the ticker you intend to "
                "buy back. VEHICLE is what the money is sitting in. QTY is "
                "SHARES of the vehicle, not dollars: $426 parked in QQQ is "
                "not $426 later, and shares are the honest unit.")
        acct, owner, vehicle = parts[0], parts[1], parts[2]
        try:
            qty = float(parts[3].replace(",", ""))
        except ValueError:
            return 2, f"{parts[3]!r} is not a quantity"
        out = []
        try:
            fn = parked.park if verb == "park" else parked.unpark
            fn(acct, owner, vehicle, qty, reason=" ".join(parts[4:]),
               log=out.append)
        except ValueError as e:
            return 1, str(e)
        out.append(
            f"\n{parked.acct(acct)}/{parked.tkr(owner)} now holds "
            f"{parked.for_owner(acct, owner) or 'nothing'}")
        out.append(
            f"{parked.tkr(vehicle)} is carrying "
            f"{parked.for_vehicle(acct, vehicle) or 'nothing'} "
            f"({parked.owed_qty(acct, vehicle):g} share(s) spoken for)")
        out.append("Run run_signals to refresh the sheet columns.")
        return 0, "\n".join(out)

    # "I have looked at this one." A date, nothing else — the point is to
    # see at a glance which of 140 tickers have had attention and which
    # have been sitting untouched for a month.
    if verb in ("attend", "attend_list"):
        import ticker_notes
        if verb == "attend_list":
            seen = ticker_notes.attended()
            if not seen:
                return 0, "nothing attended to yet"
            rows = sorted(seen.items(), key=lambda kv: kv[1])
            return 0, "\n".join(
                f"  {t:<8} {d}  ({ticker_notes.days_since(t)}d ago)"
                for t, d in rows)
        t = arg.split()[0] if arg.split() else ""
        if not t:
            return 2, "need a TICKER\n  e.g.  attend  NEE"
        out = []
        when = ticker_notes.attend(t, source="ops_sheet", log=out.append)
        out.append(f"{ticker_notes.tkr(t)} marked attended {when}")
        out.append("Run run_signals to show it on the Dashboard.")
        return 0, "\n".join(out)

    # ADD MISSING ORDERS COLUMNS, from the sheet. This existed only as a
    # script run on Pi 1 — and needing SSH to finish a feature is exactly
    # the dependency this channel was built to remove. Chakravarti,
    # 2026-11-13: *"I dont have access to Pi1 for now."*
    #
    # DRY RUN unless the argument is literally "apply", because it inserts
    # columns into the tab he types into.
    if verb == "orders_columns":
        import subprocess as sp
        py = REPO / ".venv" / "bin" / "python"
        cmd = [str(py), str(REPO / "orders_add_columns.py")]
        if (arg or "").strip().lower() == "apply":
            cmd.append("--apply")
        r = sp.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                   timeout=120)
        out = (r.stdout or "") + (r.stderr or "")
        if "--apply" not in cmd:
            out += ("\n\nThis was a DRY RUN. To actually insert:\n"
                    "    orders_columns   apply")
        return r.returncode, out.strip()

    if verb == "parked":
        import parked
        return 0, "\n".join(parked.render())

    if verb == "tidy_orders":
        import orders_tidy
        out = []
        n = orders_tidy.apply(log=out.append)
        return (1 if n < 0 else 0), "\n".join(out)

    if verb == "reserves":
        import cash_reserve
        d = cash_reserve.build_reserves_table(log=lambda *a, **k: None)
        return 0, (d.to_string(index=False) if not d.empty
                   else "(no reserves configured)")

    if verb == "token_status":
        return 0, json.dumps(schwab_auth.status(), indent=2)

    if verb == "auth_url":
        # ORDER MATTERS, AND IT IS NOT THE OBVIOUS ONE.
        #
        # The code Schwab hands back lives about THIRTY SECONDS, counted from
        # the moment you approve. Typing the verb after approving spends most
        # of that budget switching apps. So: arm the row first, approve
        # second, and the only thing left to do on the clock is one paste.
        # Pi 1 is already watching every 4s, so it fires the instant B lands.
        return 0, (
            "⏱  THE CODE DIES ~30 SECONDS AFTER YOU TAP APPROVE.\n"
            "So do step 1 BEFORE you open the link.\n\n"
            "1. Add a row now: column A = auth_code, leave B EMPTY.\n"
            "   (Nothing runs until B is filled, so it can sit there.)\n"
            "2. Open the link below, sign in, approve.\n"
            "   The redirect to 127.0.0.1 WILL fail to load — that is expected.\n"
            "3. Copy the ENTIRE address bar and paste it into that row's B.\n"
            "   Pi 1 picks it up within 4 seconds.\n\n"
            "If it fails, do NOT re-paste the same URL — that code is spent.\n"
            "Run auth_url again for a fresh one.\n\n"
            + schwab_auth.authorize_url()
        )

    if verb == "auth_code":
        # Under the job lock, so this can be done at ANY time. Installing new
        # tokens invalidates the old refresh token; a job mid-refresh would
        # otherwise fail, which used to mean watching the clock before
        # re-authorising.
        # install() takes the job lock itself, so every caller gets it —
        # the ops sheet, the CLI, anything else.
        # SAY WHAT ARRIVED, BEFORE TRYING TO SPEND IT.
        #
        # 2026-10-19: the sheet path failed twice with "Authorization code is
        # invalid, expired or revoked" while the SAME install() called from
        # Pi 1's shell worked. The authorize URL was byte-identical and only
        # two minutes had passed, so neither the URL nor the clock explains
        # it — which leaves what the cell actually contained. A phone paste
        # into Google Sheets can arrive shortened, linkified, or with the
        # query trimmed, and nothing here would have noticed.
        #
        # Redacted to a shape, never the code: length, first/last few chars,
        # and whether the pieces a redirect URL must have are present. A good
        # one measured 76 characters ending '@'.
        shape = []
        try:
            raw = (arg or "").strip()
            shape.append(f"pasted {len(raw)} chars")
            shape.append("has 'code='" if "code=" in raw else "NO 'code=' — "
                         "the cell is not a redirect URL")
            code = schwab_auth.extract_code(raw)
            shape.append(f"code {len(code)} chars, "
                         f"{code[:4]}…{code[-3:]}")
            if len(code) < 40:
                return 1, ("CODE LOOKS TRUNCATED — " + " · ".join(shape) +
                           "\n\nA whole Schwab code is ~76 characters and ends "
                           "'@'. Paste the ENTIRE address bar, not a shortened "
                           "or linkified version of it.")
        except Exception as e:
            return 2, (f"could not read a code out of column B: {e}\n\n"
                       + " · ".join(shape))

        try:
            return 0, schwab_auth.install(arg) + "\n\n[" + " · ".join(shape) + "]"
        except Exception as e:
            # The shape goes on the FAILURE too — that is the case we are
            # trying to diagnose.
            return 1, f"{type(e).__name__}: {e}\n\n[{' · '.join(shape)}]"

    return 2, f"unhandled python verb {verb!r}"


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
def now_str() -> str:
    return datetime.now().astimezone().strftime(TS_FMT)


def safe_arg(verb: str, arg: str) -> str:
    """What may be written to the audit log in place of the raw argument.

    Subprocess verbs take a KEY into a fixed dict, so logging them verbatim
    is safe and useful. In-process verbs are the only ones that accept a
    free-form string, so an argument to any of them may carry a secret —
    an OAuth redirect URL today, something else tomorrow.

    So the default for an in-process verb is REDACT, and a verb must opt out
    explicitly by declaring sensitive=False. A malformed or half-written
    PY_VERBS entry is treated as sensitive too: the failure mode of redacting
    something harmless is an unhelpful log line, while the failure mode of the
    reverse is a credential in a file we keep forever.
    """
    entry = PY_VERBS.get(verb)
    if not arg or entry is None:      # no arg, or a subprocess verb
        return arg
    try:
        sensitive = bool(entry[1])
    except (TypeError, IndexError):   # someone wrote a bare bool, or a 1-tuple
        sensitive = True
    return "(redacted)" if sensitive else arg


def ensure_dirs() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def audit(**fields) -> None:
    """One JSON object per line. Append-only, never rotated by us."""
    fields.setdefault("ts", now_str())
    fields.setdefault("host", HOST)
    ensure_dirs()
    with AUDIT_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(fields, default=str) + "\n")


def spill(row: int, verb: str, text: str) -> Path:
    """Full output to disk so column I can stay short and readable."""
    ensure_dirs()
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    path = OUTPUT_DIR / f"{stamp}_r{row}_{verb}.txt"
    path.write_text(text, encoding="utf-8")
    return path


def shrink(text: str, spill_path: Path) -> str:
    """Keep the TAIL — for logs and git output that is the useful end."""
    if len(text) <= SHEET_OUTPUT_MAX:
        return text
    keep = text[-SHEET_OUTPUT_MAX:]
    return f"[truncated · full output: {spill_path}]\n…\n{keep}"


# ---------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------
def run_verb(verb: str, arg: str) -> tuple[int, str]:
    if verb in PY_VERBS:
        if PY_VERBS[verb][0] and not arg:
            return 2, f"verb '{verb}' requires an argument in column B"
        return run_pyverb(verb, arg)

    builder, timeout, needs_arg = VERBS[verb]

    if needs_arg and not arg:
        return 2, f"verb '{verb}' requires an argument in column B"

    try:
        cmds = builder(arg)
    except ValueError as e:
        return 2, str(e)

    chunks, rc = [], 0
    for argv in cmds:
        chunks.append("$ " + " ".join(argv))
        try:
            p = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                # A missing repo would otherwise make every verb die with a
                # confusing FileNotFoundError about the cwd, not the command.
                cwd=str(REPO if REPO.is_dir() else HOME),
                # No shell. No user-supplied strings in argv.
            )
            out = (p.stdout or "") + (p.stderr or "")
            chunks.append(out.rstrip())
            if p.returncode != 0 and rc == 0:
                rc = p.returncode
        except subprocess.TimeoutExpired:
            chunks.append(f"!! timed out after {timeout}s")
            rc = rc or 124
            break
        except FileNotFoundError as e:
            chunks.append(f"!! not found: {e}")
            rc = rc or 127
            break

    return rc, "\n".join(c for c in chunks if c).strip() or "(no output)"


# ---------------------------------------------------------------------
# Sheet plumbing
# ---------------------------------------------------------------------
# ---------------------------------------------------------------------
# The reference tab
# ---------------------------------------------------------------------
# DOCS LIVE NEXT TO THE CODE, NOT IN THE SHEET.
#
# The ops tab's own header row already carried a cramped sentence listing the
# verbs, and it went stale the moment one was added — nothing made it update.
# Here, a verb without an entry shows up as "(undocumented)" in the generated
# tab, so the gap is visible rather than silent.
#
# (verb, argument, example, what it does)
VERB_DOCS = [
    ("ping", "—", "ping", "Is Pi 1 alive and reading the sheet? Returns the time and hostname."),
    ("status", "—", "status", "Bot service state, uptime and disk in one shot."),
    ("uptime", "—", "uptime", "Load average and free memory. Rising load with nothing running is worth a look."),
    ("disk", "—", "disk", "Free space on every filesystem."),
    ("git_pull", "—", "git_pull", "Pull the latest code, then show the last 5 commits. Run this after any change is pushed."),
    ("git_status", "—", "git_status", "Uncommitted changes and the current branch."),
    ("git_log", "—", "git_log", "The last 15 commits."),
    ("cron_check", "—", "cron_check", "The full crontab — what is scheduled and when."),
    ("svc_log", "—", "svc_log", "Last 80 journal lines for the bot service. Can time out if the box is busy."),
    ("ls", "repo | jobs | bots", "ls  jobs", "Directory listing for one of the three repos."),
    ("locks", "—", "locks", "What is holding each flock, and for how long. A stale lock makes every later run exit SILENTLY — `flock -n` is quiet by design."),
    ("tail_log", "stocks | crypto | 45 | ops | engine | prices | saty | saty3 | satytw | satywr | satyprep | satypre | satycrypto | satybtc | satyeth | satyzec | satymail | satytrades", "tail_log  engine", "Tail a job log. Use this to watch run_signals progress."),
    ("pip_upgrade", "package name", "pip_upgrade  yfinance", "Upgrade one allowlisted library in the venv (yfinance, curl_cffi, requests, pandas, gspread, hyperliquid-python-sdk). Shows the version before and after."),

    ("token_status", "—", "token_status", "Schwab token state and days remaining."),
    ("auth_url", "—", "auth_url", "Start a Schwab re-auth. ⏱ THE CODE DIES ~30s AFTER YOU TAP APPROVE — add the auth_code row with column B EMPTY first, then approve, then paste."),
    ("auth_code", "the whole pasted redirect URL", "auth_code  https://127.0.0.1:8000/?code=C0.b...@&session=...", "Finishes the re-auth. Paste the ENTIRE address bar. A re-pasted code is refused — get a fresh auth_url instead."),
    ("taostats_key", "a taostats API key", "taostats_key  tao-12345678-90ab-cdef-1234-567890abcdef:0a85aa4e", "Installs the key the CRYPTO tab's SUBNET section reads. Only the exact tao-<uuid>:<8hex> shape is accepted and only its own file is written — never .env. Column B is blanked after. Read-only market data: no orders, no money."),

    ("due", "TICKER… then the DATE", "due  NVDA AMD MU 12/01", "Set a due date on one or many tickers — THE DATE IS LAST, everything before it is a ticker. Accepts 2026-12-01, 12/01, 30d, 4w, 3m, today, tomorrow, eom, or '-' to clear. Shows on the DUE tab with past due first, then undated, then the rest."),
    ("due_list", "—", "due_list", "Every due date, soonest first, read right here instead of on the DUE tab."),
    ("cc", "TICKER [TICKER ...]", "cc MSTR", "What covered call to write on this name TODAY. Prints a ladder — the closest strike to delta 0.15 at every expiry out to 60 days, with the premium, the per-contract dollars, the annualised yield and the open interest — then picks one inside your 7-14 day window and says what assignment would actually pay. NEVER suggests a strike below your cost basis, so being called away cannot book a loss. Warns on earnings before expiry, on cheap IV, and on a premium too small to clear commissions. Places nothing."),
    ("csp", "TICKER [TICKER ...]", "csp NVDA", "The same for a cash-secured put: which strike and expiry to sell, and how much cash it ties up. Assignment means BUYING at the strike, so the strike has to be a price you want to own at — the answer says the dollar amount outright. Places nothing."),
    ("pos", "TICKER STRIKE<C|P> EXPIRY [@premium] [xN]", "pos MSTR 127C 11/27 @0.54", "A position you already hold: should you close it, at what limit, and should you roll. Prints how much of the premium you have captured, what buying it back costs now, and a GTC buy-to-close level at 85% captured so you can place one order and stop watching. A roll is offered ONLY when the strike is actually threatened — in the money, or delta past 0.45, or past 0.30 inside gamma week — and it states the net credit or debit outright. Places nothing."),
    ("options", "—", "options", "Rebuild the OPTIONS tab now rather than waiting for the next signals run. Reads your short calls and puts from Schwab, merges the rows you typed by hand (SoFi and anything else no API reaches), pulls one option chain per underlying and writes greeks, P/L, verdicts and roll candidates. Columns A-G of that tab are yours; H onward is regenerated."),
    ("reconcile", "—", "reconcile", "Ask Schwab what became of every SUBMITTED order and record it — FILLED / CANCELLED / REJECTED / EXPIRED, with the filled quantity and average price. Places and cancels nothing. The engine runs this itself each cycle; use it to get the answer now. A chained row arms once its parent reads FILLED."),
    ("run_signals", "—", "run_signals", "Rebuild Positions, Cash, Dashboard and the reserve tables now instead of waiting for the next cron. Returns as soon as it LAUNCHES; watch with tail_log stocks."),
    ("saty_live_on", "—", "saty_live_on", "🔴 REAL ORDERS. Arms the 3-min SATY bot to copy its paper trade with 3 SPY 0DTE option contracts in account ...431, CALL or PUT: buys when it buys, sells 1 at 50%, 1 at 61.8%, sells the runner when it exits (48 EMA close, +1 ATR, time stop, 3:55 flat). Limit orders: buy at the ask, sell at the bid. Max 2 live trades / 2 losses a day. Stays on until saty_live_off."),
    ("saty_live_off", "—", "saty_live_off", "Stop live SPY option entries on the 3-min bot. Contracts already held are still sold by the bot's exits while it runs."),
    ("saty_live_flat", "—", "saty_live_flat", "Tell the 3-min bot you sold today's live SPY option yourself, so it won't try to sell it. It closes the live trade on its next tick (P&L shows 'not known'). Use only after you've really sold it. The bot also checks the real position before every sell, so this just makes it tidy."),
    ("saty_live_status", "—", "saty_live_status","Is live SPY option trading armed, and the last 3 days' live trades (contract, fill, held, P&L, working order, any HALT)."),
    ("crypto_saty", "[VIRTUAL|BTC|ETH|ZEC] then blank (status), run, off, on, check, newkey, live_on, live_off, flat, adopt, account <address>, max <dollars>, keyenv <NAME> or keyenv bot [ASSET], find <address>", "crypto_saty  ZEC adopt", "Saty Multiday bots on Hyperliquid perps, one per coin (VIRTUAL, BTC, ETH, ZEC), each with its OWN Hyperliquid account (saty_crypto.py): weekly ATR levels, 1-hour bars, 1x long for the CALL side, 1x short for the PUT side; 1/4 sold at 50%, 1/4 at 61.8%, 1/4 at 1 ATR, the last 1/4 runs; stop = a 1-hour close through the 48 EMA (sells all that is left). All run themselves every hour 24/7 (:03). A coin that is not armed only tracks its signal ($1,000 paper P&L); an armed coin trades it for real. Put the coin first (no coin = VIRTUAL); a completely blank argument = the status of all of them. run = one run now; off / on = stop / resume the hourly runs. LIVE (saty_crypto_live.py, OFF unless armed, per coin): account <address> (or the bare address) = the Hyperliquid account holding that coin's USDC (stored on Pi 1 only); keyenv bot [ASSET] = sign with that bots/bot.py row's own wallet key (wallet_env in bot_registry.json; ASSET defaults to the coin) - the account must be that wallet; keyenv <NAME> = a .env var with an encrypted key; newkey = make a trade-only API wallet key ON Pi 1 and print only its public address to authorize at app.hyperliquid.xyz/API (newkey force replaces it); max <dollars> = cap per trade (default 600); find <address> = which .env wallet key on Pi 1 belongs to that address (names only, never a key); check = SDK, key, approval, balances - no order; live_on = arm (only if check passes): a NEW signal opens a real 1x isolated position sized 95% of the trading balance (perps value, or the free USDC on a unified account); live_off = no new orders (keeps an open position); flat = close the live position now; adopt = hand a position you opened BY HAND to the bot (no order placed; only if the bot's signal is on the same side - it then sells the parts left and closes on the signal's exit; a manual position is otherwise left alone and blocks new entries). Logs: tail_log satycrypto | satybtc | satyeth | satyzec. Journal: CRYPTO <COIN> tabs in SATY-BOT-JOURNAL. One combined email for all coins (see saty_crypto.py digest); every closed trade goes to SATY-CRYPTO-TRADES (saty_trades)."),
    ("run_crypto_sheets", "—", "run_crypto_sheets", "Rewrite the CRYPTO and SATY-Crypto tabs now. The hourly crypto job already does this every hour, 24/7, weekends included; use this for right now (e.g. after git_pull). No Schwab needed. Returns as soon as it LAUNCHES; watch with tail_log crypto."),
    ("reserves", "—", "reserves", "The whole reserve table: what is fenced, deployed and available per ticker."),
    ("orders_columns", "— or 'apply'", "orders_columns  apply",
     "Add any missing HUMAN columns to the Orders tab (Trigger_ID, "
     "After_Trigger_ID, Trigger_Ticker). DRY RUN with no argument; pass "
     "'apply' to actually insert. Idempotent, and insert_cols shifts cells "
     "RIGHT so no data is at risk. Replaces needing SSH to Pi 1."),
    ("attend", "TICKER", "attend  NEE",
     "Mark a ticker as looked-at today. The date shows in its Dashboard "
     "block, so browsing 140 names you can see which have had attention "
     "and which have sat untouched for a month."),
    ("attend_list", "—", "attend_list",
     "READ-ONLY. Lists every ticker you have attended to, oldest first, "
     "with how long ago. Writes nothing — it was called `attended` for "
     "one commit and read like an action that marks everything."),
    ("park", "ACCT OWNER VEHICLE QTY", "park  922 NEE QQQ 1",
     "Record that shares of VEHICLE are held on OWNER's behalf — you sold "
     "NEE, bought QQQ with the proceeds, and that QQQ belongs to NEE until "
     "you buy NEE back. QTY is SHARES, not dollars: $426 parked in QQQ is "
     "not $426 later, so shares are the honest unit."),
    ("unpark", "ACCT OWNER VEHICLE QTY", "unpark  922 NEE QQQ 1",
     "Release a parcel — you sold the vehicle and the money is going back "
     "to the owner ticker. Refuses to release more than is parked."),
    ("parked", "—", "parked",
     "Every live parcel: which ticker's reserve is sitting in which stock, "
     "and how many shares."),
    ("dash_doc", "—", "dash_doc",
     "Fill the DASHBOARD-DOC tab: what every INDICATORS, ORACLE and "
     "FINANCIALS field means, how to read them together, and the common "
     "traps. Generated from the same structures the Dashboard renders "
     "from, so it cannot drift; undocumented fields are listed at the "
     "bottom."),
    ("tidy_orders", "—", "tidy_orders",
     "Sort the Orders tab: live rows (blank/ARMED/WAITING/TRIGGERED/"
     "SUBMITTED) on top newest-first, finished ones (FILLED/BLOCKED/"
     "EXPIRED/VOID) below. NEVER automatic — it rewrites the one tab you "
     "type into, so it runs only when you ask. Skips with a message if the "
     "order engine is mid-run, because the engine writes results back by "
     "ROW NUMBER. Also reports how stale the statuses are."),
    ("apply_fills", "—", "apply_fills", "Pull recent Schwab fills into the reserve ledger. Idempotent — already-seen fills are skipped."),

    ("seed", "ACCT TICKER AMOUNT", "seed  171 MSTR 5000", "Fence cash for a ticker. It leaves Free_To_Deploy and is held for that name."),
    ("fence", "ACCT TICKER", "fence  171 MSTR", "Register a ticker you already own. No cash moves now; future sale proceeds are held for it instead of becoming free cash."),
    ("withdraw", "ACCT TICKER AMOUNT", "withdraw  171 MSTR 1000", "Release fenced cash back to the free pool. The position is untouched."),
    ("close", "ACCT TICKER", "close  171 MSTR", "Zero the reserve and deactivate the row. History is kept."),

    ("borrow", "ACCT TICKER AMOUNT", "borrow  171 MSTR 1000", "Take cash OUT of that ticker's reserve so you can spend it elsewhere. Seed_Reserved falls, Free_To_Deploy rises, Borrowed records what is owed back. Refuses more than the reserve holds."),
    ("return_borrow", "ACCT TICKER AMOUNT", "return_borrow  171 MSTR 1000", "Put borrowed cash back. Seed_Reserved rises, Borrowed falls. Refuses more than is actually out on loan."),
    ("owe", "ACCT TICKER AMOUNT", "owe  171 ALAB 1000", "A NOTE on the ticker you bought with borrowed money. NO cash moves — this only fills the Owed column."),
    ("paid_back", "ACCT TICKER AMOUNT", "paid_back  171 ALAB 1000", "Clear some or all of what a ticker owes. NO cash moves."),

    ("note", "TICKER then free text", "note  PBLS 20 shares I never sell, only trade the rest", "APPEND a dated line to that ticker's note. Today's date is stamped on the new line; older lines keep their own dates."),
    ("note_replace", "TICKER then free text", "note_replace  PBLS now 25 core shares", "Throw away the existing note and start again. The old text stays in the log — nothing is ever erased."),
    ("note_delete", "TICKER", "note_delete  PBLS", "Clear a ticker's note. It stays in the archive log and can be read back."),
    ("notes", "—", "notes", "Every live note, one ticker per block, with the date each line was written."),
    ("orders_doc", "—", "orders_doc", "Rebuild the howOrdersWork tab in the ORDERS book — every column, both trigger kinds, all four Qty forms, chaining and the status vocabulary."),
    ("wakeup_claude", "—", "wakeup_claude", "Wake the Claude Code sessions on PI 2 (restart any that stopped, re-enable Remote Control). Pi 1 only stamps the row 'handed to Pi 2'; within ~2 min Pi 2 runs ~/start-claude-sessions.sh and EMAILS the per-session result — it cannot write here. Rows older than 30 min are ignored."),
    ("saty_mail_to", "emails, comma-separated", "saty_mail_to  you@gmail.com, friend@gmail.com", "Who gets the SPX 0DTE paper-bot emails. REPLACES the list. Stored only on Pi 1 (the repo is public). Only SATY emails go to these addresses, never account or token alerts."),
    ("saty_premarket", "—", "saty_premarket", "The overnight / pre-market read now (saty_premarket.py; it also runs by itself weekdays at 5:15 and 6:15 AM PT). Reads /ES futures bars (live all night), SPY history bars and the SPY 24H samples, says how far each one reaches, converts the overnight high / low to SPX, places the pre-market on today's ATR levels and writes Saty's two-sided plan (log only). Writes SATY-BOT-JOURNAL: NIGHT YYYY-MM (one row per hour per source, OHLC in its own price and SPX points; each hour once) and PRE YYYY-MM (the read and plan). No email. Read-only, no orders."),
    ("saty_trades", "blank (status) | crypto <sheet link> | 0dte <sheet link> | sync", "saty_trades  crypto https://docs.google.com/spreadsheets/d/<ID>/edit", "Every closed SATY trade in two Google Sheets with summaries, like the CC-CSP tab (saty_trades.py): SATY-CRYPTO-TRADES (LIVE = real Hyperliquid trades with real fills, fees in; PAPER = coins not armed) and SATY-0DTE-TRADES (LIVE = every real SPY 0DTE option trade in account ...431 from Schwab's own fills (trade_history.csv), Who = bot / MANUAL / bot + by hand, one row per round trip, an exercise's stock result included; PAPER = all paper bots, Bot column 10m / 3m / TW / WR / 3m+Prep). Each tab: totals, win %, this / last month, a table by coin or bot, monthly totals. You make each sheet in Drive and share it (Editor) with the same service account as SATY-BOT-JOURNAL; crypto <link> / 0dte <link> saves the ID on Pi 1 only and syncs at once. Rows are rewritten from Pi 1's trade files every hour at :10 - don't type in rows 7+. sync = now. Places no order. Log: tail_log satytrades."),
    ("saty_journal_id", "the SATY-BOT-JOURNAL link (or its ID)", "saty_journal_id  https://docs.google.com/spreadsheets/d/<ID>/edit", "Where the SATY bots write their day for later study (saty_journal.py): one tab per bot per month (10m / 3m / TW / WR / LIVE YYYY-MM) plus DAYS YYYY-MM. Key events only: each emailed step, a checkpoint every 30 min, each ATR level the day reaches, every trade, a day summary. Saves the ID only on Pi 1 (public repo) and checks the bots can open the sheet. Writes nothing to the sheet itself."),
    ("saty_status", "blank, 10, 3, tw, wr or prep", "saty_status", "SPX 0DTE paper bots (10-min, 3-min, tw = Time Warp 3m/10m, wr = Wave Rider, prep = 3m+Prep; add 10, 3, tw, wr or prep for one): running or not, ON/OFF, how many recipients, today's phase, the last 4 steps, how far emails got, the last mail log lines and which Gmail login file Pi 1 found (path and yes/no only)."),
    ("saty_replay", "blank, 3 or 10; optional YYYY-MM-DD", "saty_replay  3 2026-12-10", "Replay a session (default today, 3-min) through the SATY bot's rules on Schwab's own SPX bars and EMAIL it to the SATY list: every step, the bar-by-bar file, and any paper trade it would have taken. Option prices are ESTIMATES (no historical option quotes exist); SPX levels and times are exact. Schwab keeps about 10 days of 1-minute bars. Places nothing."),
    ("cc_setup", "—", "cc_setup", "Lay out the CC-CSP tab in the ORDERS book: analytics in rows 1-4 (CC total, CSP total, all, average per month, last month, this month, open rows, SoFi / Schwab totals), headers in row 6, monthly totals in O:S. Safe to re-run: it rewrites only the headers and formulas, never a trade row."),
    ("cc_add", "rows: DATE, ACCT, TICKER, CC|CSP, SELL|BUY, QTY, STRIKE, EXPIRY, PRICE [, PREMIUM] [, STATUS] [, NOTES]; several rows separated by ;", "cc_add  2026-01-05, SoFi, AAPL, CSP, SELL, 1, 200, 2026-01-16, 1.25", "Append covered-call / cash-secured-put rows to CC-CSP. PREMIUM blank = price x 100 x qty (+ sell, - buy); give the broker's net when you have it. STATUS defaults to Open for SELL, Closed for BUY (others: Expired, Assigned, Rolled). A roll = BUY old + SELL new. All rows are checked first; one bad row writes nothing. A row already in the tab is skipped. Writes only CC-CSP."),
    ("schwab_overnight_check", "blank or SYMBOL", "schwab_overnight_check  NVDA", "Read-only test: does Schwab's API give the 24/5 OVERNIGHT session (8 PM-4 AM ET)? Default META and SPY: 30-min bars of the last 3 days with and without extended hours, counted by session (pre / regular / post / NIGHT), plus the latest quote time. NIGHT > 0 means overnight bars exist. Places nothing."),
    ("gex", "blank or SYMBOL; optional DAYS (1-60)", "gex  SPY 14", "Read-only GEX (gamma exposure) estimate from Schwab's option chain, default SPX over the next 30 days: total net GEX (positive = calmer / pinned, negative = bigger swings), the gamma flip price, call wall, put wall and the biggest strikes. Naive free model: last night's open interest, assumes dealers long calls / short puts. Informational only; no bot uses it. Places nothing."),
    ("saty_check", "blank, 3 or tw", "saty_check  3", "Read-only: today's Saty ATR levels, the live ribbon (10-min; 3-min with 3; tw = 3-min candles vs the 10-min ribbon) and an at-the-money SPXW quote. Compare with TradingView. Sends no email."),
    ("saty_paper", "CALL, PUT or blank; then 10, 3, tw or prep", "saty_paper  PUT 3", "Force ONE manual paper trade now (1 contract, nearest $5 SPXW strike at the mid) in every bot except Wave Rider, or only the 10 / 3 / tw / prep one. Blank side = follow that bot's ribbon. Managed by that bot's exits (10 / 3 / prep: sell at 50% and 61.8%, runner to +1 ATR, 48 EMA stop; tw: its own; 3:55 flat); the 4 PM email shows what was invested and the P&L. Paper only - no order is sent."),
    ("saty_restart", "blank, 10, 3, tw, wr or prep", "saty_restart", "All five bots (10-min, 3-min, tw = 3-min candles + 10-min ribbon Time Warp, wr = Wave Rider paper bot, prep = 3m+Prep paper bot: 3-min rules + Saty's pre-market prep), or only 10 / 3 / tw / wr / prep. Stop the running paper bot and start it again on the latest pulled code. Keeps today's steps and any open paper trade; unsent step emails go out."),
    ("saty_start", "blank, 10, 3, tw, wr or prep", "saty_start  3", "All five bots (10-min, 3-min, tw = 3-min candles + 10-min ribbon Time Warp, wr = Wave Rider paper bot, prep = 3m+Prep paper bot: 3-min rules + Saty's pre-market prep), or only 10 / 3 / tw / wr / prep. Start the paper bot now (it normally starts itself weekdays from 06:00 PT). Paper only: it has no code that can place an order."),
    ("saty_off", "blank, 10, 3, tw, wr or prep", "saty_off  3", "All five bots (10-min, 3-min, tw = 3-min candles + 10-min ribbon Time Warp, wr = Wave Rider paper bot, prep = 3m+Prep paper bot: 3-min rules + Saty's pre-market prep), or only 10 / 3 / tw / wr / prep. Stop the paper bot and keep it from auto-starting."),
    ("saty_on", "blank, 10, 3, tw, wr or prep", "saty_on  3", "All five bots (10-min, 3-min, tw = 3-min candles + 10-min ribbon Time Warp, wr = Wave Rider paper bot, prep = 3m+Prep paper bot: 3-min rules + Saty's pre-market prep), or only 10 / 3 / tw / wr / prep. Let the paper bot auto-start again on weekdays from 06:00 PT."),
    ("verbs_doc", "—", "verbs_doc", "Rebuild this tab from the code. Run it after a new verb is added."),
]

DOC_TAB = os.getenv("GSHEET_VERBS_TAB", "VERBS-howToUse")


def _write_verbs_doc() -> tuple[int, str]:
    """(Re)build the VERBS-howToUse tab from VERB_DOCS and the verb tables."""
    import gspread
    from google.oauth2.service_account import Credentials

    creds = Credentials.from_service_account_file(CREDS_PATH, scopes=SCOPES)
    book = gspread.authorize(creds).open_by_key(os.environ["GSHEET_OPS_ID"])

    known = set(VERBS) | set(PY_VERBS)
    documented = {v for v, *_ in VERB_DOCS}
    # A verb nobody documented still gets a row. Silence would mean the tab
    # looks complete while missing exactly the thing you came to look up.
    extra = [(v, "?", v, "(undocumented — add it to VERB_DOCS in remote_ops.py)")
             for v in sorted(known - documented)]
    gone = sorted(documented - known - {"verbs_doc"})

    rows = [["VERB", "COLUMN B", "EXAMPLE", "WHAT IT DOES"]]
    rows += [list(r) for r in VERB_DOCS if r[0] in known or r[0] == "verbs_doc"]
    rows += [list(r) for r in extra]
    rows.append([])
    rows.append(["HOW TO RUN", "", "",
                 "Type the verb in column A of the ops tab and its argument "
                 "(if any) in column B. Leave C-J empty — Pi 1 fills them in. "
                 "Rows are picked up within a minute."])
    rows.append(["", "", "",
                 f"Generated from remote_ops.py on {now_str()} · "
                 f"{len(known)} verb(s) live. Re-run verbs_doc after a change."])

    try:
        ws = book.worksheet(DOC_TAB)
        ws.clear()
    except gspread.WorksheetNotFound:
        ws = book.add_worksheet(title=DOC_TAB, rows=max(len(rows) + 10, 60),
                                cols=4)

    ws.resize(rows=max(len(rows) + 10, 60), cols=4)
    ws.update(values=rows, range_name=f"A1:D{len(rows)}")
    with contextlib.suppress(Exception):
        ws.format("A1:D1", {"backgroundColor": {"red": 0.20, "green": 0.25,
                                                "blue": 0.35},
                            "textFormat": {"bold": True,
                                           "foregroundColor": {"red": 1.0,
                                                               "green": 1.0,
                                                               "blue": 1.0}}})
        ws.format(f"A2:A{len(rows)}", {"textFormat": {"bold": True}})
        ws.columns_auto_resize(0, 3)
        ws.freeze(rows=1)

    note = f"wrote {len(rows)} row(s) to '{DOC_TAB}'"
    if extra:
        note += f"\n⚠️  {len(extra)} undocumented verb(s): " \
                + ", ".join(v for v, *_ in extra)
    if gone:
        note += f"\n⚠️  documented but no longer a verb: {', '.join(gone)}"
    return 0, note


def open_sheet():
    from google.oauth2.service_account import Credentials
    import gspread

    sid = os.getenv("GSHEET_OPS_ID", "")
    tab = os.getenv("GSHEET_OPS_TAB", "ops")
    if not sid:
        sys.exit("GSHEET_OPS_ID is not set (put it in the systemd unit or .env)")
    if not Path(CREDS_PATH).exists():
        sys.exit(f"service-account key not found at {CREDS_PATH}")

    creds = Credentials.from_service_account_file(CREDS_PATH, scopes=SCOPES)
    return gspread.authorize(creds).open_by_key(sid).worksheet(tab)


def write_back(ws, row: int, values: dict) -> bool:
    """One API call per row update: C..J in a single range write.

    Returns True if the write landed. The caller MUST check this when claiming
    a row: in top-scan mode a non-empty Status is the only thing marking a row
    as handled, so an unwritten claim means the row is re-run on the next poll.
    For `seed` that would fence the money twice.
    """
    order = ["Status", "QueuedAt", "StartedAt", "FinishedAt",
             "Secs", "Exit", "Output", "Host"]
    payload = [[str(values.get(k, "")) for k in order]]
    for attempt in range(3):
        try:
            ws.update(values=payload, range_name=f"C{row}:J{row}")
            return True
        except Exception as e:                       # transient 429/500
            if attempt == 2:
                audit(event="writeback_failed", row=row, error=str(e))
                return False
            time.sleep(2 ** attempt)
    return False


def nudge(ws) -> int:
    """Append an auth_url result row when the refresh token is aging out."""
    import schwab_auth
    st = schwab_auth.status()
    if st.get("state") not in ("RENEW_NOW", "EXPIRED", "MISSING", "UNKNOWN"):
        return 0
    ws.append_row(
        ["", "", f"ACTION: {st['state']}", now_str(), now_str(), now_str(), 0, "-",
         f"Schwab refresh token: {st.get('days_left', '?')} days left.\n"
         f"Tap to re-authorize, then add an auth_code row.\n\n"
         + schwab_auth.authorize_url(), HOST],
        value_input_option="RAW")
    audit(event="nudge", state=st.get("state"), days_left=st.get("days_left"))
    return 1


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Allowlisted remote ops channel for Pi 1")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would run; execute nothing, write nothing")
    ap.add_argument("--verbs", action="store_true", help="print the allowlist and exit")
    ap.add_argument("--init", action="store_true", help="write the header row and exit")
    ap.add_argument("--nudge", action="store_true",
                    help="append a re-auth prompt row if the refresh token is aging out")
    args = ap.parse_args()

    if args.verbs:
        for name, (_, timeout, needs) in sorted(VERBS.items()):
            note = " <arg required>" if needs else ""
            print(f"{name:<12} timeout={timeout}s{note}")
        for name, (needs, secret) in sorted(PY_VERBS.items()):
            print(f"{name:<12} in-process"
                  f"{' <arg required>' if needs else ''}"
                  f"{' <arg redacted in audit log>' if secret else ''}")
        print(f"\nlog keys: {', '.join(sorted(LOGS))}")
        print(f"dir keys: {', '.join(sorted(DIRS))}")
        return 0

    # The SPX 0DTE paper bot starts itself from here: the poller already
    # runs every minute on Pi 1, so no crontab edit and no login is needed.
    if not args.dry_run:
        saty_premarket_autostart()
        saty_autostart()
        saty_crypto_autostart()
        saty_hourly_extras()

    ws = open_sheet()

    if args.init:
        ws.update(values=[HEADER], range_name="A1:J1")
        print("header written to row 1")
        return 0

    if args.nudge:
        print("nudge row appended" if nudge(ws) else "token healthy; no nudge")
        return 0

    rows = ws.get_all_values()
    last_sheet_row = len(rows)

    # ---- Top-scan window, adopted 2026-09-22 -----------------------------
    # Examine the top SCAN_WINDOW rows every poll. A row that already carries
    # a Status is SKIPPED, not a stopping point — anything unstamped below it
    # still runs.
    #
    # Stopping at the first stamped row was the obvious reading of "history
    # sinks down", and it was wrong: with MAX_ROWS_PER_RUN = 5, queueing six
    # commands ran five, and the next poll then hit row 2's OK and stopped —
    # the sixth never ran at all. Same if a run died partway through a batch.
    #
    # This replaced a stored row-number cursor. Inserting a row shifted every
    # number below it, so the cursor silently pointed at the wrong row and new
    # commands above it were never scanned. Nothing points anywhere now.
    #
    # What keeps a row from running twice is that it is CLAIMED before its
    # verb runs, and an unclaimable row is not run at all — see the gate below.
    executed = 0
    for r in range(START_ROW, min(last_sheet_row, START_ROW + SCAN_WINDOW - 1) + 1):
        cells = rows[r - 1] + [""] * (len(HEADER) - len(rows[r - 1]))
        verb = cells[0].strip()
        arg = cells[1].strip()
        status = cells[2].strip()

        if status:
            # Already handled. Skip it and keep looking — a stamped row above
            # must never hide an unstamped one below.
            continue

        if not verb:
            # Blank row above the boundary: spacing between queued commands,
            # or a row typed but not filled in yet. Skip it and keep looking.
            continue

        # A verb whose argument has not been typed yet. Leave the row ALONE —
        # unstamped, so it runs on a later poll once you finish typing. The
        # poller used to stamp FAIL here, burning a row you were mid-way
        # through entering (seen 2026-09-21 on `seed 171 MSTR 7499.84`).
        needs_arg = (PY_VERBS[verb][0] if verb in PY_VERBS
                     else VERBS[verb][2] if verb in VERBS else False)
        if needs_arg and not arg:
            # Skip, do not stop: a row you are still typing must not hold up
            # the ones below it. It stays unstamped and runs on a later poll.
            # The cost is that a later row may run first — acceptable, since
            # the verbs that need an argument (seed, tail_log, auth_code) do
            # not depend on the ones that do not.
            audit(event="awaiting_arg", row=r, verb=verb)
            print(f"row {r}: {verb} is waiting for an argument in column B")
            continue

        if executed >= MAX_ROWS_PER_RUN:
            audit(event="batch_cap", stopped_at=r, cap=MAX_ROWS_PER_RUN)
            break

        if args.dry_run:
            known = verb in VERBS or verb in PY_VERBS
            verdict = "WOULD RUN" if known else "WOULD REJECT"
            print(f"row {r}: {verdict}  {verb} {safe_arg(verb, arg)}".rstrip())
            executed += 1
            continue

        queued = now_str()

        if verb not in VERBS and verb not in PY_VERBS:
            write_back(ws, r, {
                "Status": "REJECTED", "QueuedAt": queued, "StartedAt": queued,
                "FinishedAt": queued, "Secs": 0, "Exit": "-",
                "Output": f"'{verb}' is not in the allowlist. Valid: "
                          f"{', '.join(sorted(set(VERBS) | set(PY_VERBS)))}",
                "Host": HOST,
            })
            # SHAPE ONLY, NEVER THE VALUE. safe_arg cannot help here: it
            # redacts by looking the verb up in PY_VERBS, and this verb is by
            # definition not there, so it returns the argument verbatim.
            #
            # That mattered the moment a secret-bearing verb existed. Queue
            # `taostats_key <key>` on a Pi that has not pulled yet and the
            # old code rejects it as unknown — and used to write the key in
            # clear into an append-only audit log that is kept forever. The
            # one case where we know least about an argument is the one case
            # it was being logged in full.
            audit(event="rejected", row=r, verb=verb,
                  args=f"({len(arg)} chars, not logged)" if arg else "")
            executed += 1
            continue

        # Claim the row first, so a slow verb shows RUNNING on your phone
        # and a crash mid-flight leaves a visible marker rather than a
        # silently re-runnable blank.
        started = now_str()
        claimed = write_back(ws, r, {"Status": "RUNNING", "QueuedAt": queued,
                                     "StartedAt": started, "Host": HOST})
        if not claimed:
            # Could not mark the row. Since a non-empty Status is the ONLY
            # record that a row has been handled, running the verb now would
            # leave it looking untouched and re-runnable — a second `seed`
            # fences the money twice. Stop the batch and retry next poll.
            audit(event="claim_failed", row=r, verb=verb)
            print(f"row {r}: could not claim the row, ran nothing — will retry")
            break
        audit(event="start", row=r, verb=verb, args=safe_arg(verb, arg))

        t0 = time.monotonic()
        rc, output = run_verb(verb, arg)
        secs = round(time.monotonic() - t0, 1)

        path = spill(r, verb, output)
        write_back(ws, r, {
            "Status": "OK" if rc == 0 else "FAIL",
            "QueuedAt": queued,
            "StartedAt": started,
            "FinishedAt": now_str(),
            "Secs": secs,
            "Exit": rc,
            "Output": shrink(output, path),
            "Host": HOST,
        })

        # A secret-bearing argument is wiped from the cell once it is spent.
        # The authorization code is single-use and short-lived, but leaving
        # it sitting in a spreadsheet cell is pointless risk — and the same
        # goes for an API key, which unlike the code does NOT expire.
        #
        # Keyed off the sensitive flag rather than the verb name, since 2026
        # -11-15: it was `verb == "auth_code"`, which meant every future
        # secret-bearing verb silently left its secret on the sheet until
        # someone remembered to add it here. The flag is already declared in
        # PY_VERBS and already drives the audit log; now it drives both.
        if safe_arg(verb, arg or "x") == "(redacted)":
            try:
                ws.update(values=[["(stored)" if verb == "taostats_key"
                                   else "(consumed)"]], range_name=f"B{r}")
            except Exception as e:
                audit(event="redact_failed", row=r, error=str(e))

        audit(event="done", row=r, verb=verb, args=safe_arg(verb, arg), exit=rc,
              secs=secs, spill=str(path))

        executed += 1

        # AFTER auth_url, STAY AWAKE AND WATCH FOR THE CODE.
        #
        # The poller runs once a minute, so a pasted auth_code waited up to 60
        # seconds before Pi 1 even looked at the row. Schwab's authorization
        # code does not live that long: two were lost to exactly this
        # (2026-10-13, 2026-10-19), both reported as "Authorization code is
        # invalid, expired or revoked" after an exchange that itself took
        # 0.8s. The paste was never the problem; the WAIT was.
        #
        # Having just handed out a URL, we know a code is coming. Watching for
        # a few seconds at a time collapses the gap from 60s to ~4s. Bounded,
        # and only ever entered right after auth_url.
        #
        # Safe to hold the process open: the cron invocation takes remote_ops'
        # own lock with -n, so the next minute's run simply skips rather than
        # doubling up.
        if verb == "auth_url" and rc == 0:
            _watch_for_code(ws, deadline=time.monotonic() + AUTH_WATCH_SECS)

    if executed == 0:
        audit(event="idle", sheet_rows=last_sheet_row)
    return 0


def _watch_for_code(ws, deadline: float) -> None:
    """Poll the sheet every few seconds for an armed auth_code row.

    Runs the verb the moment one appears rather than waiting for the next
    cron tick. Never raises: a failure here must not lose the auth_url result
    that has already been written back.
    """
    print(f"watching for auth_code for {AUTH_WATCH_SECS}s "
          f"(every {AUTH_WATCH_EVERY}s) — paste the URL and it goes straight "
          f"through")
    audit(event="auth_watch_start", secs=AUTH_WATCH_SECS)
    while time.monotonic() < deadline:
        time.sleep(AUTH_WATCH_EVERY)
        try:
            rows = ws.get_all_values()
        except Exception as e:
            audit(event="auth_watch_read_failed", error=str(e))
            continue
        for r in range(START_ROW,
                       min(len(rows), START_ROW + SCAN_WINDOW - 1) + 1):
            cells = rows[r - 1] + [""] * (len(HEADER) - len(rows[r - 1]))
            if cells[0].strip() != "auth_code" or cells[2].strip():
                continue                      # not it, or already handled
            arg = cells[1].strip()
            if not arg:
                continue                      # still being typed
            started = now_str()
            if not write_back(ws, r, {"Status": "RUNNING", "QueuedAt": started,
                                      "StartedAt": started, "Host": HOST}):
                audit(event="auth_watch_claim_failed", row=r)
                return
            t0 = time.monotonic()
            rc, output = run_verb("auth_code", arg)
            secs = round(time.monotonic() - t0, 1)
            path = spill(r, "auth_code", output)
            write_back(ws, r, {
                "Status": "OK" if rc == 0 else "FAIL", "QueuedAt": started,
                "StartedAt": started, "FinishedAt": now_str(), "Secs": secs,
                "Exit": rc, "Output": shrink(output, path), "Host": HOST})
            try:
                ws.update(values=[["(consumed)"]], range_name=f"B{r}")
            except Exception as e:
                audit(event="redact_failed", row=r, error=str(e))
            audit(event="auth_watch_done", row=r, exit=rc, secs=secs)
            print(f"row {r}: auth_code handled {secs}s after it appeared")
            return
    audit(event="auth_watch_timeout", secs=AUTH_WATCH_SECS)
    print("no auth_code appeared — back to the normal once-a-minute poll")


if __name__ == "__main__":
    sys.exit(main())