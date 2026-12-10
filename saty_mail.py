#!/usr/bin/env python3
"""
saty_mail.py
============
Email for the SPX 0DTE paper bot. Gmail SMTP, stdlib only, per
~/agents/EMAIL-HOWTO.md: credentials are READ IN PLACE from market-tracker's
.env and never copied; send() never raises.

RECIPIENTS ARE NOT IN THIS FILE. The repo is public. They live in
~/.config/myTrading/saty_mail_to (one address per line or comma-separated),
written on Pi 1 by the `saty_mail_to` ops verb, or in $SATY_MAIL_TO.
Only SATY emails go to this list, never the account / token alerts.

ONE THREAD PER DAY. Every email of a session carries the same subject and an
In-Reply-To/References header pointing at the first, so Gmail stacks the
day's step emails into one conversation. Each email repeats ALL steps so far,
which is what the user asked for: "once step 22 if at all happens email will
have all steps 1-22".
"""
from __future__ import annotations

import os
import re
import smtplib
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
from pathlib import Path

SUBJECT_PREFIX = "[from SATY TRADING]"
FROM_NAME = "SATY 0DTE paper bot"
MAIL_TO_FILE = Path(os.getenv(
    "SATY_MAIL_TO_FILE", Path.home() / ".config" / "myTrading" / "saty_mail_to"))

MAIL_ENV_CANDIDATES = [
    Path(os.environ["GMAIL_ENV_FILE"]) if os.environ.get("GMAIL_ENV_FILE") else None,
    Path.home() / "agents" / "market-tracker" / ".env",
    Path("/home/chakravarti/agents/market-tracker/.env"),
    Path("/home/rchak007/agents/market-tracker/.env"),
    Path(__file__).resolve().parent / ".env",   # myTrading's own (Pi 1 has no market-tracker)
]

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def parse_recipients(text: str) -> list[str]:
    """Commas, spaces or newlines; invalid entries dropped; order kept;
    duplicates removed (case-insensitive)."""
    out, seen = [], set()
    for tok in re.split(r"[,\s;]+", text or ""):
        tok = tok.strip()
        if tok and _EMAIL_RE.match(tok) and tok.lower() not in seen:
            seen.add(tok.lower())
            out.append(tok)
    return out


def recipients() -> list[str]:
    env = os.getenv("SATY_MAIL_TO", "")
    if env.strip():
        return parse_recipients(env)
    try:
        return parse_recipients(MAIL_TO_FILE.read_text())
    except OSError:
        return []


ENV_GLOBS = ["agents/*/.env", "agents/*/*.env", "github/*/.env", "*/.env",
             "*/*/.env"]


def _has_key(p: Path) -> bool:
    try:
        return p.is_file() and "GMAIL_APP_PASSWORD" in p.read_text()
    except OSError:
        return False


def find_mail_env() -> Path | None:
    """The listed paths first, then any .env under home that carries
    GMAIL_APP_PASSWORD (read in place, never copied). 2026-12-07: Pi 1 had
    no market-tracker/.env, so the listed paths alone found nothing."""
    for c in MAIL_ENV_CANDIDATES:
        if c and _has_key(c):
            return c
    home = Path.home()
    for pat in ENV_GLOBS:
        for p in sorted(home.glob(pat)):
            if _has_key(p):
                return p
    return None


def mail_env_report() -> list[str]:
    """Paths and yes/no only - never a value. For saty_status."""
    out = []
    for c in MAIL_ENV_CANDIDATES:
        if c:
            out.append(f"  {c}: {'HAS Gmail password' if _has_key(c) else ('exists, no password' if c.exists() else 'missing')}")
    found = find_mail_env()
    out.append(f"  -> using: {found if found else 'NOTHING FOUND on this Pi'}")
    return out


def _load_mail_env() -> dict:
    path = find_mail_env()
    values = {}
    if path:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                values[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in os.environ.items():
        values.setdefault(k, v)          # file wins, env only fills gaps
    return values


def new_thread_id() -> str:
    return make_msgid(domain="saty-0dte.local")


def send(subject: str, body: str, *, html: str | None = None,
         to: list[str] | None = None,
         thread_id: str | None = None, first: bool = False,
         attachments: list[Path] | None = None, log=print) -> bool:
    """Never raises. True only if every recipient got it.

    first=True: this message IS the thread root (Message-ID = thread_id).
    Otherwise it replies into thread_id.
    """
    to = to if to is not None else recipients()
    env = _load_mail_env()
    address = env.get("GMAIL_ADDRESS", "")
    password = env.get("GMAIL_APP_PASSWORD", "").replace(" ", "")
    if not to:
        log("saty mail: no recipients (queue `saty_mail_to` on the ops sheet)")
        return False
    if not address or not password:
        log("saty mail: missing Gmail credentials")
        return False
    # "[from SATY TRADING - 10 MIN] ..." already carries the prefix.
    if not subject.startswith(SUBJECT_PREFIX[:-1]):
        subject = f"{SUBJECT_PREFIX} {subject}"
    try:
        server = smtplib.SMTP("smtp.gmail.com", 587, timeout=20)
    except Exception as e:                               # noqa: BLE001
        log(f"saty mail: SMTP connect failed: {e}")
        return False
    # ONE message, everyone on the To line, so each person can see who
    # else got it (the user asked 2026-12-07).
    msg = EmailMessage()
    msg["Subject"], msg["To"] = subject, ", ".join(to)
    msg["From"] = formataddr((FROM_NAME, address))
    if thread_id:
        if first:
            msg["Message-ID"] = thread_id
        else:
            msg["Message-ID"] = new_thread_id()
            msg["In-Reply-To"] = thread_id
            msg["References"] = thread_id
    msg.set_content(body)
    if html:
        msg.add_alternative(html, subtype="html")   # phones show this; text is the fallback
    for a in attachments or []:
        try:
            msg.add_attachment(Path(a).read_bytes(), maintype="text",
                               subtype="csv", filename=Path(a).name)
        except OSError as e:
            log(f"saty mail: could not attach {Path(a).name}: {e}")
    with server:
        try:
            server.starttls()
            server.login(address, password)
        except Exception as e:                           # noqa: BLE001
            log(f"saty mail: SMTP login failed: {e}")
            return False
        try:
            refused = server.send_message(msg) or {}
        except Exception as e:                           # noqa: BLE001
            log(f"saty mail: send failed: {e}")
            return False
    for rcpt in to:
        log(f"saty mail: {'REFUSED' if rcpt in refused else 'sent to'} {rcpt}")
    ok = not refused
    return ok
