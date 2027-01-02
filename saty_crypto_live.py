#!/usr/bin/env python3
"""
saty_crypto_live.py
===================
REAL Hyperliquid perp orders for the VIRTUAL Multiday bot (saty_crypto.py).
User, 2026-12-31: "Can you make it live ? Also I'll control with how much USDC
I give .. I'll start with $500 .. let's go live please".

OFF UNLESS ARMED: the `live-armed` file in the bot's state folder, written by
the verb `crypto_saty live_on`, removed by `crypto_saty live_off`.

WHAT IT DOES - after each hourly run it makes the live account match the
bot's signal position (reconcile), never the other way round:
  signal ENTERED on the newest bar, live flat -> open 1x isolated, same side,
      size = perps account value x 95%, capped at max_usd (config)
  signal sold a part (1/4; 1/3 for older)    -> reduce-only close of one part
  signal flat (stop / target / new week)      -> reduce-only close of the rest
  signal entered on an OLDER bar, live flat   -> no entry (never chase) ...
      ... until the newest bar closes past that side's trigger AGAIN (after
      a close back inside the box): then live joins with the parts left
      (saty_crypto.recross)
  a live position this bot did not open       -> left alone, reported
Orders are IOC (immediate-or-cancel) limits 5% through the mid, which is what
the SDK's market_open / market_close send.

CONFIG (Pi 1, NOT the repo - the repo is public):
  ~/.config/myTrading/saty_crypto.json  {"account": "<Hyperliquid master
  address>", "key_env": "<.env var holding the Fernet-encrypted API wallet
  key>", "max_usd": 600}. Written by `crypto_saty account <address>`.
  The API wallet key is decrypted with /etc/myTrading/bot.key, the same way
  bots/bot.py does for HYPE. It is never printed.
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = Path(os.getenv("SATY_CRYPTO_CONFIG",
                        Path.home() / ".config" / "myTrading" / "saty_crypto.json"))
DEFAULT_KEY_ENV = "HL_API_KEY_ENCRYPTED"
# The API wallet ("agent") key MADE ON PI 1 by `crypto_saty newkey`: Fernet-
# encrypted, mode 0600, never printed. Only its PUBLIC address leaves Pi 1;
# the user approves that address at app.hyperliquid.xyz/API. An agent can
# trade but cannot withdraw. Used before the .env var when it exists.
AGENT_FILE = Path(os.getenv("SATY_CRYPTO_AGENT_FILE", CONFIG.parent / "hl_agent.enc"))
DEFAULT_MAX_USD = 600.0
USE = 0.95                          # of account value: leaves room for fees
FEE = 0.00045                       # Hyperliquid taker fee per side
SLIPPAGE = 0.05


def armed(state_dir: Path) -> bool:
    return (state_dir / "live-armed").exists()


# One Hyperliquid account per coin (user 2026-12-31: "2 more addresses - one
# ... BTC-USDC ... one ... ETH-USDC"). VIRTUAL keeps the first files' names.
def config_path(coin: str = "VIRTUAL") -> Path:
    return CONFIG if coin == "VIRTUAL" else CONFIG.with_name(f"saty_crypto_{coin.lower()}.json")


def agent_file(coin: str = "VIRTUAL") -> Path:
    return AGENT_FILE if coin == "VIRTUAL" else AGENT_FILE.with_name(f"hl_agent_{coin.lower()}.enc")


def load_config(coin: str = "VIRTUAL") -> dict:
    try:
        c = json.loads(config_path(coin).read_text())
    except (OSError, ValueError):
        c = {}
    c.setdefault("key_env", DEFAULT_KEY_ENV)
    c.setdefault("max_usd", DEFAULT_MAX_USD)
    c["coin"] = coin
    return c


def save_config(c: dict):
    f = config_path(c.get("coin", "VIRTUAL"))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({k: v for k, v in c.items() if k != "coin"}, indent=1))


def short(addr: str) -> str:
    return f"...{addr[-4:]}" if addr else "(none)"


# ── the SDK (the repo's own hyperliquid.py has the same name) ──────────────
def _sdk():
    mod = sys.modules.get("hyperliquid")
    if mod is not None and not hasattr(mod, "__path__"):
        del sys.modules["hyperliquid"]                   # our dashboard module
    saved = sys.path[:]
    sys.path[:] = [p for p in sys.path
                   if Path(p or ".").resolve() != HERE]
    try:
        from hyperliquid.info import Info
        from hyperliquid.exchange import Exchange
        from hyperliquid.utils import constants
    finally:
        sys.path[:] = saved
    return Info, Exchange, constants


def _fernet():
    from cryptography.fernet import Fernet
    kp = os.getenv("BOT_FERNET_KEY_PATH", "/etc/myTrading/bot.key")
    if not os.path.exists(kp):
        kp = os.getenv("JUPBOT_FERNET_KEY_PATH", "/etc/myTrading/jupbot.key")
    with open(kp, "rb") as f:
        return Fernet(f.read().strip())


def new_agent(force: bool = False, coin: str = "VIRTUAL") -> str:
    """Make a fresh API wallet key on Pi 1; return its PUBLIC address."""
    import eth_account
    af = agent_file(coin)
    if af.exists() and not force:
        raise RuntimeError("an API wallet key already exists (crypto_saty newkey force "
                           "replaces it; the old one stops working here)")
    acct = eth_account.Account.create()
    enc = _fernet().encrypt(acct.key.hex().encode()).decode()
    af.parent.mkdir(parents=True, exist_ok=True)
    tmp = af.with_suffix(".tmp")
    tmp.write_text(enc + "\n")
    os.chmod(tmp, 0o600)
    tmp.replace(af)
    return acct.address


def _api_key(key_env: str, coin: str = "VIRTUAL") -> str:
    af = agent_file(coin)
    if af.exists():
        return _fernet().decrypt(af.read_text().strip().encode()).decode().strip()
    try:
        from dotenv import load_dotenv
        load_dotenv(HERE / ".env")
    except ImportError:
        pass
    enc = (os.getenv(key_env) or "").strip()
    if not enc:
        raise RuntimeError(f"no API wallet key: run crypto_saty newkey (it makes one on "
                           f"Pi 1), then approve its address at app.hyperliquid.xyz/API")
    return _fernet().decrypt(enc.encode()).decode().strip()


def find_key(address: str, registry: list[dict]) -> list[str]:
    """Which encrypted key on Pi 1 belongs to `address`? Tries every
    wallet_env in bot_registry.json plus HL_API_KEY_ENCRYPTED. Prints names
    and matches only, never a key."""
    import eth_account
    try:
        from dotenv import load_dotenv
        load_dotenv(HERE / ".env")
    except ImportError:
        pass
    names: dict[str, list[str]] = {}
    for r in registry:
        if r.get("wallet_env"):
            names.setdefault(r["wallet_env"], []).append(str(r.get("asset", "")).upper())
    names.setdefault(DEFAULT_KEY_ENV, [])
    f = _fernet()
    hits, tried = [], 0
    for env, assets in names.items():
        enc = (os.getenv(env) or "").strip()
        if not enc:
            continue
        try:
            addr = eth_account.Account.from_key(f.decrypt(enc.encode()).decode().strip()).address
        except Exception:                                # noqa: BLE001 (Solana keys etc.)
            continue
        tried += 1
        if addr.lower() == address.lower():
            hits.append(f"MATCH: .env {env} (bot_registry assets: {', '.join(assets) or 'none'})")
    return hits or [f"no key on Pi 1 for {short(address)} ({tried} EVM keys checked). "
                    "Use newkey for this account instead."]


class HL:
    """Real client. Tests pass a fake with the same four methods."""

    def __init__(self, cfg: dict):
        if not cfg.get("account"):
            raise RuntimeError("no account set: crypto_saty account <address>")
        import eth_account
        Info, Exchange, constants = _sdk()
        self.wallet = eth_account.Account.from_key(_api_key(cfg["key_env"], cfg.get("coin", "VIRTUAL")))
        self.account = cfg["account"]
        self.info = Info(constants.MAINNET_API_URL, skip_ws=True)
        self.ex = Exchange(self.wallet, constants.MAINNET_API_URL,
                           account_address=self.account)

    def account_value(self) -> float:
        """Perps account value; on a UNIFIED account (one balance, no Spot /
        Perps split - the user's, 2026-12-31: 'Avail. to Trade 599.32' while
        perps accountValue read 0) the USDC sits in the spot state, so use the
        free USDC there."""
        v = float(self.info.user_state(self.account)["marginSummary"]["accountValue"])
        if v >= 1:
            return v
        for b in self.info.spot_user_state(self.account).get("balances", []):
            if b.get("coin") == "USDC":
                return float(b.get("total", 0)) - float(b.get("hold", 0) or 0)
        return v

    def position(self, coin: str) -> float:
        """Signed size (+ long, - short), 0 if none."""
        for p in self.info.user_state(self.account).get("assetPositions", []):
            if p["position"]["coin"] == coin:
                return float(p["position"]["szi"])
        return 0.0

    def entry_px(self, coin: str) -> float | None:
        """Hyperliquid's average entry price of the open position."""
        for p in self.info.user_state(self.account).get("assetPositions", []):
            if p["position"]["coin"] == coin and p["position"].get("entryPx"):
                return float(p["position"]["entryPx"])
        return None

    def open(self, coin: str, is_buy: bool, sz: float):
        self.ex.update_leverage(1, coin, is_cross=False)
        return self.ex.market_open(coin, is_buy, sz, slippage=SLIPPAGE)

    def close(self, coin: str, sz: float | None = None):
        return self.ex.market_close(coin, sz=sz, slippage=SLIPPAGE)

    def sz_decimals(self, coin: str) -> int:
        for a in self.info.meta()["universe"]:
            if a["name"] == coin:
                return int(a["szDecimals"])
        raise RuntimeError(f"{coin} is not a Hyperliquid perp")


def _filled(resp) -> tuple[bool, str]:
    """(ok, text) from an order response."""
    try:
        if resp.get("status") != "ok":
            return False, str(resp)[:300]
        st = resp["response"]["data"]["statuses"][0]
        if "filled" in st:
            f = st["filled"]
            return True, f"filled {f.get('totalSz')} at {f.get('avgPx')}"
        return False, str(st)[:300]
    except Exception:                                    # noqa: BLE001
        return False, str(resp)[:300]


def _fill(resp) -> tuple[float, float | None]:
    """(size, average price) actually filled; (0, None) if unknown."""
    try:
        f = resp["response"]["data"]["statuses"][0]["filled"]
        return abs(float(f["totalSz"])), float(f["avgPx"])
    except Exception:                                    # noqa: BLE001
        return 0.0, None


def _note_exit(op: dict, resp, sz_hint: float | None = None):
    sz, px = _fill(resp)
    if px is not None:
        op.setdefault("exits", []).append([sz or (sz_hint or 0), px])


def closed_record(op: dict, out: str | None, how: str) -> dict:
    """The closed live trade with its real P&L (fees in, funding not), or
    pnl None when a price is missing (closed by hand on Hyperliquid)."""
    rec = dict(op, out=out, how=how)
    e = op.get("entry_px")
    ex = op.get("exits") or []
    got = sum(z for z, _ in ex)
    if e and ex and got >= 0.999 * float(op.get("sz") or 0):
        sign = 1 if op["side"] == "LONG" else -1
        gross = sum((px - e) * z * sign for z, px in ex)
        fees = FEE * (e * got + sum(px * z for z, px in ex))
        rec["exit_px"] = round(sum(px * z for z, px in ex) / got, 6)
        rec["pnl"] = round(gross - fees, 2)
        rec["fees"] = round(fees, 2)
    else:
        rec["pnl"] = None
    return rec


def _floor(x: float, dec: int) -> float:
    m = 10 ** dec
    return math.floor(x * m) / m


# ── reconcile ──────────────────────────────────────────────────────────────
def load_live(state_dir: Path) -> dict:
    try:
        return json.loads((state_dir / "live.json").read_text())
    except (OSError, ValueError):
        return {}


def save_live(state_dir: Path, lt: dict):
    tmp = state_dir / "live.tmp"
    tmp.write_text(json.dumps(lt, indent=1))
    tmp.replace(state_dir / "live.json")


def reconcile(paper: dict, newest_bar: str | None, coin: str, hl, state_dir: Path,
              cfg: dict, log=print) -> list[str]:
    """Make the live account follow the bot's signal position. Returns plain-text
    lines for the email / log. Never raises."""
    out: list[str] = []
    try:
        lt = load_live(state_dir)
        op = lt.get("open")
        pos = paper.get("pos")
        live = hl.position(coin)

        if op and live == 0:
            out.append(f"LIVE: the {op['side']} is no longer on Hyperliquid (closed by hand "
                       "or liquidated); the bot forgets it")
            lt.setdefault("closed", []).append(
                closed_record(op, newest_bar, "closed on Hyperliquid by hand (or liquidated)"))
            lt["open"] = op = None
        elif not op and live != 0:
            out.append(f"LIVE: Hyperliquid has a {coin} position ({live}) this bot did not "
                       "open: left alone, no new entries until it is gone "
                       f"(crypto_saty {coin} adopt hands it to the bot when its signal is on that side)")
            save_live(state_dir, lt)
            return out

        # the signal is flat, or on a different trade -> close what is left
        if op and (pos is None or pos["at"] != op["at"]):
            resp = hl.close(coin)
            ok, txt = _filled(resp)
            out.append(f"LIVE EXIT {op['side']}: reduce-only close of the rest: {txt}")
            if ok:
                _note_exit(op, resp, op["sz"] - sum(z for z, _ in op.get("exits", [])))
                rec = closed_record(op, newest_bar, txt)
                lt.setdefault("closed", []).append(rec)
                if rec.get("pnl") is not None:
                    out.append(f"LIVE P&L on this {op['side']}: ${rec['pnl']:+,.2f} (fees in)")
                lt["open"] = op = None
            else:
                out.append("LIVE: the close did NOT fill - it is retried next hour; "
                           "crypto_saty flat closes it now")

        # the signal sold parts -> sell the same parts
        if op and pos and pos["at"] == op["at"]:
            n = int(pos.get("units", 3))
            want_sold = n - pos["left"]
            while op["sold"] < want_sold:
                resp = hl.close(coin, op["unit"])
                ok, txt = _filled(resp)
                out.append(f"LIVE SOLD 1/{n} of the {op['side']}: {txt}")
                if ok:
                    _note_exit(op, resp, op["unit"])
                if not ok:
                    out.append("LIVE: that sale did NOT fill - retried next hour")
                    break
                op["sold"] += 1

        # a fresh signal entry on the newest bar -> open; or the signal already
        # holds a side and the newest bar crossed the trigger again -> join it
        fresh = bool(pos) and pos["at"] == newest_bar
        rejoin = bool(pos) and not fresh and newest_bar is not None \
            and paper.get("recross") == newest_bar
        if pos and not op and (fresh or rejoin):
            n = int(pos.get("units", 3))
            left = n if fresh else max(1, int(pos.get("left", n)))
            if hl.position(coin) != 0:
                out.append("LIVE: not entering, Hyperliquid still shows a position")
            else:
                value = hl.account_value()
                usd = min(value * USE, float(cfg.get("max_usd", DEFAULT_MAX_USD)))
                px = pos["entry"] if fresh else float(paper.get("last_close") or pos["entry"])
                dec = hl.sz_decimals(coin)
                sz = _floor(usd / px, dec)
                unit = _floor(sz / left, dec)
                if rejoin:
                    out.append(f"LIVE: the bot's {pos['side']} signal (from {pos['at'][:16]} UTC) "
                               f"crossed its trigger again this hour - live joins it now "
                               f"({left}/{n} left)")
                if usd < 30 or unit <= 0:
                    out.append(f"LIVE: account value ${value:,.2f} is too small to trade "
                               "(is the USDC in the Perps balance?)")
                else:
                    resp = hl.open(coin, pos["side"] == "LONG", sz)
                    ok, txt = _filled(resp)
                    out.append(f"LIVE ENTRY {pos['side']} 1x {sz} {coin} (~${sz * px:,.0f} "
                               f"of ${value:,.2f}): {txt}")
                    if ok:
                        fz, fpx = _fill(resp)
                        lt["open"] = op = {"side": pos["side"], "at": pos["at"], "sz": fz or sz,
                                           "unit": unit, "units": n, "sold": n - left, "entry_px": fpx or px,
                                           "opened": newest_bar}
                        if rejoin:
                            lt["open"]["joined"] = newest_bar
        elif pos and not op and pos["at"] != newest_bar and not lt.get("skipped") == pos["at"]:
            out.append(f"LIVE: the bot's {pos['side']} signal came on an older bar "
                       f"({pos['at'][:16]} UTC); live does not chase it - it joins the next "
                       f"time price crosses the trigger again, or the next new entry")
            lt["skipped"] = pos["at"]
        save_live(state_dir, lt)
    except Exception as e:                               # noqa: BLE001
        out.append(f"LIVE ERROR: {type(e).__name__}: {e}")
    for line in out:
        log(line)
    return out


def flat(coin: str, hl, state_dir: Path) -> str:
    """Close any live position now (the verb crypto_saty flat)."""
    lt = load_live(state_dir)
    if hl.position(coin) == 0:
        lt["open"] = None
        save_live(state_dir, lt)
        return f"no live {coin} position"
    resp = hl.close(coin)
    ok, txt = _filled(resp)
    if ok:
        op = lt.get("open")
        if op:
            _note_exit(op, resp, op["sz"] - sum(z for z, _ in op.get("exits", [])))
            lt.setdefault("closed", []).append(closed_record(op, now_iso(), "crypto_saty flat"))
        lt["open"] = None
    save_live(state_dir, lt)
    return f"close {coin}: {txt}"


def adopt(coin: str, hl, state_dir: Path, paper: dict) -> tuple[bool, str]:
    """Hand a position opened by hand to the bot (the verb crypto_saty adopt).
    Places NO order. Only allowed when the bot's signal holds the SAME side, so
    the bot manages it from there exactly as if it had opened it: it sells the
    parts the signal still has left, and closes on the signal's exit."""
    lt = load_live(state_dir)
    live = hl.position(coin)
    if lt.get("open"):
        return False, f"the bot already manages a {coin} {lt['open']['side']} - nothing to adopt"
    if live == 0:
        return False, f"no {coin} position on Hyperliquid - nothing to adopt"
    side = "LONG" if live > 0 else "SHORT"
    pos = paper.get("pos")
    if not pos:
        return False, (f"NOT adopted: the bot's {coin} signal is flat right now (no trade), so "
                       f"it would sell your {side} at once. Keep managing it by hand; the bot "
                       f"takes the next new {coin} setup itself")
    if pos["side"] != side:
        return False, (f"NOT adopted: your position is {side} but the bot's signal is "
                       f"{pos['side']}. Close it by hand or with crypto_saty {coin} flat")
    n = int(pos.get("units", 3))
    left = max(1, int(pos.get("left", n)))
    size = abs(live)
    unit = _floor(size / left, hl.sz_decimals(coin))
    if unit <= 0:
        return False, f"NOT adopted: {size} {coin} is too small to split into {left} parts"
    epx = None
    try:
        epx = hl.entry_px(coin)
    except Exception:                                    # noqa: BLE001
        pass
    lt["open"] = {"side": side, "at": pos["at"], "sz": size, "unit": unit,
                  "units": n, "sold": n - left, "adopted": now_iso(), "opened": now_iso(),
                  "entry_px": epx}
    save_live(state_dir, lt)
    return True, (f"ADOPTED your {coin} {side} of {size}: the bot now manages it with its "
                  f"{side} signal (from {pos['at'][:16]} UTC at {pos['entry']:.6g}, {left}/{n} left). "
                  f"It sells {unit} per remaining part and closes the rest on the signal's exit. "
                  f"No order placed now. This happens only while armed (crypto_saty {coin} live_on)")


def check(coin: str, state_dir: Path) -> list[str]:
    """Everything needed for live, without placing an order."""
    cfg = load_config(coin)
    out = [f"{coin} armed: {'YES' if armed(state_dir) else 'no'}",
           f"account: {short(cfg.get('account', ''))}  key: "
           f"{'made on Pi 1 (newkey)' if agent_file(coin).exists() else '.env ' + cfg['key_env']}  "
           f"max per trade: ${float(cfg['max_usd']):,.0f}"]
    try:
        _sdk()
        out.append("SDK: installed")
    except ImportError:
        out.append("SDK: MISSING -> pip_upgrade hyperliquid-python-sdk")
        return out
    try:
        hl = HL(cfg)
        out.append(f"API wallet key: decrypts OK (API wallet {hl.wallet.address})")
        role = hl.info.post("/info", {"type": "userRole", "user": hl.wallet.address})
        master = ((role or {}).get("data") or {}).get("user", "")
        if hl.wallet.address.lower() == cfg["account"].lower():
            out.append("key: the account's OWN wallet key (as the Base bot uses it) - "
                       "OK for Hyperliquid, no API wallet needed")
        elif role.get("role") == "agent" and master.lower() == cfg["account"].lower():
            out.append("API wallet: approved for this account")
        else:
            out.append(f"API wallet: NOT approved for this account (role {role.get('role')}, "
                       f"master {short(master)}). At app.hyperliquid.xyz/API, connected with "
                       "the account that holds the USDC, authorize the API wallet address "
                       "above")
        v = hl.account_value()
        out.append(f"Trading balance (perps value, or the USDC on a unified account): ${v:,.2f} "
                   f"-> next trade ~${min(v * USE, float(cfg['max_usd'])):,.2f}")
        try:
            sp = {b["coin"]: float(b["total"]) for b in
                  hl.info.spot_user_state(cfg["account"]).get("balances", [])}
            out.append(f"Spot USDC: ${sp.get('USDC', 0):,.2f}")
        except Exception as e:                           # noqa: BLE001
            out.append(f"Spot USDC: unknown ({type(e).__name__})")
        out.append(f"{coin} position now: {hl.position(coin)}")
    except Exception as e:                               # noqa: BLE001
        out.append(f"NOT READY: {type(e).__name__}: {e}")
    return out


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
