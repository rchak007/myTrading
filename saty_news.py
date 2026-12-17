#!/usr/bin/env python3
"""
saty_news.py
============
Step 3: is today a big-news day? Official sources only (no AI search: a
wrong date is worse than none).

  * FOMC decision days  - federalreserve.gov/monetarypolicy/fomccalendars.htm
                          (no key; the decision is the LAST day of a meeting)
  * CPI / PPI / jobs / PCE / GDP / Retail Sales - FRED release calendar
                          (FRED_API_KEY, read in place from the same .env files
                          as the Gmail login)
  * anything else (S&P PMI ...) - saty_events.csv in the repo, by hand
                          (added 2026-12-16: Saty lists Retail Sales and S&P PMI
                          as events; FRED has no PMI)

news_today(day) -> (events, note). events is a list like
["08:30 ET CPI"]; note says what was checked or what couldn't be.
"""
from __future__ import annotations

import json
import re
import urllib.request
from datetime import date

import saty_mail

FOMC_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FRED_URL = ("https://api.stlouisfed.org/fred/release/dates?release_id={rid}"
            "&api_key={key}&file_type=json&realtime_start={d}&realtime_end={d}"
            "&include_release_dates_with_no_data=true")
# FRED release id -> (name, usual ET time)
FRED_RELEASES = {
    10: ("CPI", "08:30"),
    46: ("PPI", "08:30"),
    50: ("Jobs report (NFP)", "08:30"),
    54: ("PCE", "08:30"),
    53: ("GDP", "08:30"),
    9: ("Retail Sales", "08:30"),
}
EVENTS_CSV = __import__("pathlib").Path(__file__).resolve().parent / "saty_events.csv"


def manual_events(day: date) -> list[str]:
    """saty_events.csv rows for `day` -> ["09:45 ET S&P PMI (flash)"]."""
    out = []
    try:
        for line in EVENTS_CSV.read_text().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[0] == day.isoformat():
                out.append(f"{parts[1]} ET {parts[2]}")
    except OSError:
        pass
    return out
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], 1)}
UA = {"User-Agent": "Mozilla/5.0 (compatible; saty-paper-bot)"}


def _get(url: str, timeout: int = 15) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def parse_fomc(html: str) -> set[date]:
    """Decision days from the Fed calendar page. '8-9*' -> the 9th;
    'Jan/Feb' + '31-1' -> Feb 1; notation votes are skipped."""
    out = set()
    heads = list(re.finditer(r"(\d{4}) FOMC Meetings", html))
    for i, h in enumerate(heads):
        year = int(h.group(1))
        seg = html[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(html)]
        for month, days in re.findall(
                r"fomc-meeting__month[^>]*>\s*<strong>([^<]+)</strong>.*?"
                r"fomc-meeting__date[^>]*>([^<]+)<", seg, re.S):
            if "notation" in days.lower() or "unscheduled" in days.lower():
                continue
            nums = re.findall(r"\d+", days)
            if not nums:
                continue
            last_month = month.strip().split("/")[-1]
            m = next((v for k, v in MONTHS.items() if k.startswith(last_month[:3])), None)
            if m:
                try:
                    out.add(date(year, m, int(nums[-1])))
                except ValueError:
                    pass
    return out


def fred_key() -> str | None:
    p = None
    for c in saty_mail.MAIL_ENV_CANDIDATES:
        try:
            if c and c.is_file() and "FRED_API_KEY" in c.read_text():
                p = c
                break
        except OSError:
            pass
    if not p:
        return None
    for line in p.read_text().splitlines():
        if line.strip().startswith("FRED_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


def news_today(day: date, log=print) -> tuple[list[str], str]:
    events, checked, missing = [], [], []
    try:
        if day in parse_fomc(_get(FOMC_URL)):
            events.append("14:00 ET FOMC rate decision (2:30 press conference)")
        checked.append("FOMC (federalreserve.gov)")
    except Exception as e:                               # noqa: BLE001
        log(f"news: FOMC calendar failed: {type(e).__name__}: {e}")
        missing.append("FOMC")

    key = fred_key()
    if not key:
        missing.append("CPI/PPI/jobs/PCE/GDP/Retail Sales (no FRED_API_KEY on this Pi)")
    else:
        ok = True
        for rid, (name, t) in FRED_RELEASES.items():
            try:
                d = json.loads(_get(FRED_URL.format(rid=rid, key=key, d=day.isoformat())))
                if any(x.get("date") == day.isoformat() for x in d.get("release_dates", [])):
                    events.append(f"{t} ET {name}")
            except Exception as e:                       # noqa: BLE001
                log(f"news: FRED release {rid} failed: {type(e).__name__}")
                ok = False
        (checked if ok else missing).append("CPI/PPI/jobs/PCE/GDP/Retail Sales (FRED)")
    extra = manual_events(day)
    events += [e for e in extra if e not in events]
    checked.append("saty_events.csv")

    note = "Checked: " + ", ".join(checked) if checked else "Checked: nothing"
    if missing:
        note += ". COULD NOT CHECK: " + ", ".join(missing)
    return sorted(events), note


if __name__ == "__main__":
    import sys
    d = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    ev, note = news_today(d)
    print(d, ev or "no big news", "|", note)
