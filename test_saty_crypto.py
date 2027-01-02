#!/usr/bin/env python3
"""test_saty_crypto.py — VIRTUAL Multiday paper bot rules, with made-up bars."""
import json
from datetime import datetime, timedelta, timezone

import saty_crypto as c

UTC = timezone.utc
# Levels: prev close 1.00, weekly ATR 0.10 -> trigger 1.0236 / 0.9764,
# 50% 1.05 / 0.95, 61.8% 1.0618 / 0.9382, 1 ATR 1.10 / 0.90.
LV = {"prev_close": 1.0, "atr": 0.1, "week": "2026-W53",
      "levels": {k: (1 + f * 0.1, 1 - f * 0.1) for k, f in c.sl.FIBS.items()}}
T0 = datetime(2026, 12, 29, 0, tzinfo=UTC)               # Tue, week 53


def bar(i, close, high=None, low=None, open_=None):
    return {"t": T0 + timedelta(hours=i), "open": open_ or close,
            "high": high or close, "low": low or close, "close": close}


def rising(n=80, to=1.03):
    """Closes climbing to `to`: the ribbon is stacked bull."""
    return [0.95 + (to - 0.95) * k / (n - 1) for k in range(n)]


def enter_long():
    s = {"week": "2026-W53", "armed": {"LONG": True, "SHORT": True}}
    closes = rising()
    ev = c.on_bar(s, bar(80, closes[-1]), closes, LV)
    return s, closes, ev


def test_long_entry_on_trigger_close_with_stacked_ribbon():
    s, _, ev = enter_long()
    assert [e["kind"] for e in ev] == ["ENTRY"]
    assert s["pos"]["side"] == "LONG" and s["pos"]["left"] == 4 and s["pos"]["units"] == 4
    assert not s["armed"]["LONG"]                        # one entry until re-armed


def test_no_entry_inside_the_box_or_past_618():
    s = {"week": "2026-W53", "armed": {"LONG": True, "SHORT": True}}
    assert c.on_bar(s, bar(80, 1.01), rising(to=1.01), LV) == []
    assert c.on_bar(s, bar(81, 1.07), rising(to=1.07), LV) == []     # already past 61.8%
    assert s.get("pos") is None


def test_quarters_50_618_1atr_then_the_runner_rides_to_the_48_ema():
    s, closes, _ = enter_long()
    e = s["pos"]["entry"]
    ev = c.on_bar(s, bar(81, 1.06, high=1.065), closes + [1.06], LV)
    assert [x["kind"] for x in ev] == ["SOLD", "SOLD"]
    assert s["pos"]["left"] == 2
    ev = c.on_bar(s, bar(82, 1.09, high=1.10), closes + [1.06, 1.09], LV)
    assert [x["kind"] for x in ev] == ["SOLD"] and "runner" in ev[0]["text"]
    assert s["pos"]["left"] == 1                         # no exit at +1 ATR any more
    ev = c.on_bar(s, bar(83, 1.15, high=1.16), closes + [1.06, 1.09, 1.15], LV)
    assert ev == [] and s["pos"]["left"] == 1            # the runner keeps running
    ev = c.on_bar(s, bar(84, 0.97, low=0.97), closes + [1.06, 1.09, 1.15, 0.97], LV)
    assert ev[-1]["kind"] == "EXIT" and "48 EMA" in ev[-1]["text"] and s["pos"] is None
    q = c.NOTIONAL / e / 4
    want = ((1.05 - e) + (1.0618 - e) + (1.10 - e) + (0.97 - e)) * q
    got = s["closed"][-1]["pnl"]
    assert abs(got - want) < 2.0, (got, want)            # fees only


def test_a_position_from_before_the_change_keeps_its_thirds():
    s, closes, _ = enter_long()
    s["pos"].pop("units"); s["pos"]["left"] = 3          # as saved by the old code
    ev = c.on_bar(s, bar(81, 1.09, high=1.10), closes + [1.09], LV)
    assert [x["kind"] for x in ev] == ["SOLD", "SOLD"] and s["pos"]["left"] == 1
    assert "1/3" in ev[0]["text"]


def test_48_ema_close_is_the_stop():
    s, closes, _ = enter_long()
    ev = c.on_bar(s, bar(81, 0.97, low=0.97), closes + [0.97], LV)
    assert ev[-1]["kind"] == "EXIT" and "48 EMA" in ev[-1]["text"]
    assert s["closed"][-1]["pnl"] < 0


def test_short_mirror():
    s = {"week": "2026-W53", "armed": {"LONG": True, "SHORT": True}}
    closes = [1.05 - 0.08 * k / 79 for k in range(80)]   # falling to 0.97
    ev = c.on_bar(s, bar(80, closes[-1]), closes, LV)
    assert ev and ev[0]["kind"] == "ENTRY" and s["pos"]["side"] == "SHORT"
    ev = c.on_bar(s, bar(81, 0.96, low=0.949), closes + [0.96], LV)
    assert [x["kind"] for x in ev] == ["SOLD"]           # 50% only
    assert ev[0]["pnl"] > 0


def test_new_week_keeps_the_trade_on_its_own_levels():
    s, closes, _ = enter_long()
    far = {k: (v[0] + 1, v[1] - 1) if isinstance(v, tuple) else v for k, v in LV["levels"].items()}
    lv2 = dict(LV, week="2027-W01", levels=far)          # next week's levels are far away
    ev = c.on_bar(s, bar(200, 1.06, high=1.065), closes + [1.06], lv2)
    assert s["pos"] is not None and s["week"] == "2027-W01"
    assert not any(e["kind"] == "EXIT" for e in ev) and "carries" in ev[1]["text"]
    assert [e["kind"] for e in ev].count("SOLD") == 2    # sold at the entry week's 50% / 61.8%
    ev = c.on_bar(s, bar(201, 0.97, low=0.97), closes + [1.06, 0.97], lv2)
    assert ev[-1]["kind"] == "EXIT" and "48 EMA" in ev[-1]["text"]


def test_rearm_after_close_back_inside_box():
    s, closes, _ = enter_long()
    c.on_bar(s, bar(81, 0.97), closes + [0.97], LV)      # stopped out
    assert c.on_bar(s, bar(82, 1.03), closes + [0.97, 1.03], LV) == []  # not armed
    c.on_bar(s, bar(83, 1.0), closes + [0.97, 1.03, 1.0], LV)          # inside -> re-arm
    assert s["armed"]["LONG"]


def test_week_key_is_iso_monday_utc():
    assert c.week_key(datetime(2026, 12, 27, 23, tzinfo=UTC)) == "2026-W52"   # Sunday
    assert c.week_key(datetime(2026, 12, 28, 0, tzinfo=UTC)) == "2026-W53"    # Monday


def test_candles_drop_the_forming_bar():
    now = datetime(2026, 12, 31, 17, 30, tzinfo=UTC)
    ms = lambda d: int(d.timestamp() * 1000)
    raw = [{"t": ms(now - timedelta(hours=2, minutes=30)), "T": ms(now - timedelta(hours=1, minutes=30)) - 1,
            "o": "1", "h": "1", "l": "1", "c": "1"},
           {"t": ms(now - timedelta(minutes=30)), "T": ms(now + timedelta(minutes=30)) - 1,
            "o": "1", "h": "1", "l": "1", "c": "1"}]
    assert len(c.candles("VIRTUAL", "1h", 1, now, post=lambda b: raw)) == 1


def test_run_respects_off_switch(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "STATE_DIR", tmp_path)
    (tmp_path / "disabled").write_text("off")
    msgs = []
    assert c.run(post=lambda b: [], log=msgs.append) == [] and "OFF" in msgs[0]


def test_autostart_once_per_hour(monkeypatch, tmp_path):
    import remote_ops as ro
    calls = []
    monkeypatch.setattr(ro, "SATY_CRYPTO_DIR", tmp_path)
    monkeypatch.setattr(ro, "CRYPTO_COINS", ("VIRTUAL",))
    monkeypatch.setattr(ro, "_saty_crypto_launch", lambda tag, coin="VIRTUAL": calls.append(tag) or (0, ""))
    t = datetime(2026, 12, 31, 10, 2)
    ro.saty_crypto_autostart(t)                          # :02 -> too early
    ro.saty_crypto_autostart(t.replace(minute=3))
    ro.saty_crypto_autostart(t.replace(minute=20))       # same hour -> no
    ro.saty_crypto_autostart(t.replace(hour=11, minute=4))
    assert len(calls) == 2
    (tmp_path / "disabled").write_text("off")
    ro.saty_crypto_autostart(t.replace(hour=12, minute=4))
    assert len(calls) == 2


def test_verb_is_documented():
    import remote_ops as ro
    assert "crypto_saty" in ro.PY_VERBS
    assert any(d[0] == "crypto_saty" for d in ro.VERB_DOCS)


# ── live (saty_crypto_live.py) with a fake Hyperliquid ──────────────────────
import saty_crypto_live as scl

OK = {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "1", "avgPx": "1"}}]}}}


class FakeHL:
    def __init__(self, value=500.0, fill=True):
        self.value, self.pos, self.calls, self.fill = value, 0.0, [], fill

    def account_value(self): return self.value
    def position(self, coin): return self.pos
    def sz_decimals(self, coin): return 1

    def open(self, coin, is_buy, sz):
        self.calls.append(("open", is_buy, sz))
        if not self.fill:
            return {"status": "ok", "response": {"data": {"statuses": [{"error": "no"}]}}}
        self.pos = sz if is_buy else -sz
        return OK

    def close(self, coin, sz=None):
        self.calls.append(("close", sz))
        if not self.fill:
            return {"status": "err"}
        if sz is None:
            self.pos = 0.0
        else:
            self.pos += -sz if self.pos > 0 else sz
        return OK


def _paper(side="SHORT", left=3, at="2026-12-31T16:00:00+00:00", entry=0.25):
    return {"pos": {"side": side, "entry": entry, "at": at, "left": left}}


def test_live_entry_sized_by_account_value_and_capped(tmp_path):
    hl = FakeHL(value=500)
    scl.reconcile(_paper(), "2026-12-31T16:00:00+00:00", "VIRTUAL", hl, tmp_path, {"max_usd": 600})
    kind, is_buy, sz = hl.calls[0]
    assert kind == "open" and not is_buy and sz == 1900.0        # 475 / 0.25
    hl2 = FakeHL(value=5000)
    (tmp_path / "b").mkdir()
    scl.reconcile(_paper(), "2026-12-31T16:00:00+00:00", "VIRTUAL", hl2, tmp_path / "b", {"max_usd": 600})
    assert hl2.calls[0][2] == 2400.0                             # capped at $600


def test_live_thirds_then_exit(tmp_path):
    hl = FakeHL(value=500)
    at = "2026-12-31T16:00:00+00:00"
    scl.reconcile(_paper(), at, "VIRTUAL", hl, tmp_path, {})
    scl.reconcile(_paper(left=2), "2026-12-31T17:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    scl.reconcile(_paper(left=1), "2026-12-31T18:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    assert hl.calls[1:] == [("close", 633.3), ("close", 633.3)]
    scl.reconcile({"pos": None}, "2026-12-31T19:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    assert hl.calls[-1] == ("close", None) and hl.pos == 0
    assert scl.load_live(tmp_path)["open"] is None


def test_live_never_chases_an_old_entry(tmp_path):
    hl = FakeHL()
    lines = scl.reconcile(_paper(), "2026-12-31T20:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    assert hl.calls == [] and "does not chase" in lines[0]


def test_recross_marks_a_new_trigger_cross_while_the_signal_holds():
    from datetime import datetime, UTC
    t = lambda h: datetime(2027, 1, 1, h, tzinfo=UTC)
    s = {"pos": {"side": "SHORT", "at": "2026-12-31T16:00:00+00:00"},
         "lv": {"trigger_dn": 0.2864, "trigger_up": 0.3398}}
    bars = [{"t": t(17), "close": 0.2873}, {"t": t(18), "close": 0.2849}]
    assert c.recross(s, bars) == t(18).isoformat()
    assert c.recross(s, [{"t": t(17), "close": 0.2840}, bars[1]]) is None   # already below
    assert c.recross({**s, "pos": None}, bars) is None
    fresh = {**s, "pos": {"side": "SHORT", "at": t(18).isoformat()}}
    assert c.recross(fresh, bars) is None                                    # that is an entry


def test_live_joins_a_held_signal_on_a_recross(tmp_path):
    hl = FakeHL(value=500)
    bar = "2027-01-01T18:00:00+00:00"
    p = _paper(left=2)
    p.update(recross=bar, last_close=0.25)
    lines = scl.reconcile(p, bar, "VIRTUAL", hl, tmp_path, {})
    assert hl.calls == [("open", False, 1900.0)] and "joins" in lines[0]
    op = scl.load_live(tmp_path)["open"]
    assert op["unit"] == 950.0 and op["sold"] == 1 and op["at"] == p["pos"]["at"]
    scl.reconcile(_paper(left=1), "2027-01-01T19:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    assert hl.calls[-1] == ("close", 950.0)


def test_live_leaves_a_foreign_position_alone(tmp_path):
    hl = FakeHL()
    hl.pos = 100.0
    lines = scl.reconcile(_paper(), "2026-12-31T16:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    assert hl.calls == [] and "did not" in lines[0]


def test_live_unfilled_entry_is_not_recorded(tmp_path):
    hl = FakeHL(fill=False)
    scl.reconcile(_paper(), "2026-12-31T16:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    assert scl.load_live(tmp_path).get("open") is None


def test_live_too_small_account(tmp_path):
    hl = FakeHL(value=10)
    lines = scl.reconcile(_paper(), "2026-12-31T16:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    assert hl.calls == [] and "too small" in lines[0]


def test_run_only_trades_live_when_armed(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "STATE_DIR", tmp_path)
    called = []
    monkeypatch.setattr(scl, "reconcile", lambda *a, **k: called.append(1) or [])
    now = datetime(2026, 12, 31, 17, 5, tzinfo=UTC)

    def post(body):
        iv = body["req"]["interval"]
        step = 3600 if iv == "1h" else 86400
        n = 300 if iv == "1h" else 800
        end = int(now.timestamp()) // step * step
        return [{"t": (end - (n - k) * step) * 1000, "T": (end - (n - k - 1) * step) * 1000 - 1,
                 "o": "1", "h": "1.01", "l": "0.99", "c": "1"} for k in range(n)]
    c.run(now, post=post, log=lambda m: None, live=FakeHL())
    assert called == []
    (tmp_path / "live-armed").write_text("armed")
    c.run(now.replace(hour=18), post=post, log=lambda m: None, live=FakeHL())
    assert called == [1]


def test_bare_address_sets_the_account(monkeypatch, tmp_path):
    import remote_ops as ro
    monkeypatch.setattr(scl, "CONFIG", tmp_path / "cfg.json")
    addr = "0x" + "ab" * 20
    code, msg = ro._crypto_saty(addr)
    assert code == 0 and scl.load_config()["account"] == addr


def test_newkey_makes_an_encrypted_key_and_shows_only_the_address(monkeypatch, tmp_path):
    try:
        import eth_account                               # noqa: F401  (Pi 1 has it)
    except ImportError:
        return
    from cryptography.fernet import Fernet
    kf = tmp_path / "bot.key"
    kf.write_bytes(Fernet.generate_key())
    monkeypatch.setenv("BOT_FERNET_KEY_PATH", str(kf))
    monkeypatch.setattr(scl, "AGENT_FILE", tmp_path / "hl_agent.enc")
    addr = scl.new_agent()
    assert addr.startswith("0x") and len(addr) == 42
    import eth_account
    key = scl._api_key("UNUSED")
    assert eth_account.Account.from_key(key).address == addr
    assert key not in (tmp_path / "hl_agent.enc").read_text()
    assert oct((tmp_path / "hl_agent.enc").stat().st_mode)[-3:] == "600"
    try:
        scl.new_agent()
        assert False, "must refuse to overwrite"
    except RuntimeError:
        pass


def test_unified_account_sizes_from_spot_usdc():
    class Info:
        def user_state(self, a): return {"marginSummary": {"accountValue": "0.0"}}
        def spot_user_state(self, a): return {"balances": [{"coin": "USDC", "total": "599.32", "hold": "0.0"}]}
    hl = scl.HL.__new__(scl.HL)
    hl.info, hl.account = Info(), "0x" + "0" * 40
    assert hl.account_value() == 599.32


def test_autostart_runs_each_coin(monkeypatch, tmp_path):
    import remote_ops as ro
    calls = []
    monkeypatch.setattr(ro, "SATY_CRYPTO_DIR", tmp_path / "v")
    monkeypatch.setattr(ro, "STATE_DIR", tmp_path)
    monkeypatch.setattr(ro, "_saty_crypto_launch", lambda tag, coin="VIRTUAL": calls.append(coin) or (0, ""))
    ro.saty_crypto_autostart(datetime(2026, 12, 31, 10, 5))
    assert calls == ["VIRTUAL", "BTC", "ETH", "ZEC"]
    (tmp_path / "saty-crypto-btc" / "disabled").write_text("off")
    ro.saty_crypto_autostart(datetime(2026, 12, 31, 11, 5))
    assert calls[4:] == ["VIRTUAL", "ETH", "ZEC"]


def test_coin_first_in_the_verb(monkeypatch, tmp_path):
    import remote_ops as ro
    monkeypatch.setattr(scl, "CONFIG", tmp_path / "saty_crypto.json")
    addr = "0x" + "cd" * 20
    assert ro._crypto_saty(f"BTC {addr}")[0] == 0
    assert scl.load_config("BTC")["account"] == addr
    assert "account" not in scl.load_config("VIRTUAL")
    assert (tmp_path / "saty_crypto_btc.json").exists()
    assert scl.agent_file("ETH").name == "hl_agent_eth.enc"


def test_configure_sets_the_coin_folder():
    c.configure("BTC")
    try:
        assert c.COIN == "BTC" and c.STATE_DIR.name == "saty-crypto-btc" and "BTC" in c.tab()
    finally:
        c.configure("VIRTUAL")


def test_find_key_names_only(monkeypatch, tmp_path):
    try:
        import eth_account
    except ImportError:
        return
    from cryptography.fernet import Fernet
    kf = tmp_path / "bot.key"
    k = Fernet.generate_key()
    kf.write_bytes(k)
    monkeypatch.setenv("BOT_FERNET_KEY_PATH", str(kf))
    acct = eth_account.Account.create()
    monkeypatch.setenv("BTC_KEY_ENC", Fernet(k).encrypt(acct.key.hex().encode()).decode())
    out = scl.find_key(acct.address, [{"asset": "cbBTC", "wallet_env": "BTC_KEY_ENC"}])
    assert out[0].startswith("MATCH: .env BTC_KEY_ENC") and acct.key.hex() not in out[0]
    assert "no key" in scl.find_key("0x" + "1" * 40, [])[0]


def test_adopt_hand_opened_long_then_managed(tmp_path):
    hl = FakeHL()
    hl.pos = 0.52
    hl.sz_decimals = lambda coin: 2
    ok, msg = scl.adopt("ZEC", hl, tmp_path, _paper("LONG", left=3))
    assert ok and "ADOPTED" in msg and hl.calls == []          # no order placed
    op = scl.load_live(tmp_path)["open"]
    assert op["unit"] == 0.17 and op["sold"] == 0
    scl.reconcile(_paper("LONG", left=2), "2026-12-31T17:00:00+00:00", "ZEC", hl, tmp_path, {})
    assert hl.calls == [("close", 0.17)]                       # sells a third
    scl.reconcile({"pos": None}, "2026-12-31T18:00:00+00:00", "ZEC", hl, tmp_path, {})
    assert hl.calls[-1] == ("close", None) and hl.pos == 0.0   # paper exit closes the rest


def test_adopt_after_a_third_already_sold(tmp_path):
    hl = FakeHL()
    hl.pos = 0.34
    hl.sz_decimals = lambda coin: 2
    ok, _ = scl.adopt("ZEC", hl, tmp_path, _paper("LONG", left=2))
    op = scl.load_live(tmp_path)["open"]
    assert ok and op["sold"] == 1 and op["unit"] == 0.17


def test_adopt_refused(tmp_path):
    hl = FakeHL()
    assert not scl.adopt("ZEC", hl, tmp_path, _paper())[0]                  # nothing open
    hl.pos = 0.52
    ok, msg = scl.adopt("ZEC", hl, tmp_path, {"pos": None})
    assert not ok and "flat" in msg                                          # paper flat
    hl.pos = -0.52
    ok, msg = scl.adopt("ZEC", hl, tmp_path, _paper("LONG"))
    assert not ok and "SHORT" in msg                                         # wrong side
    assert scl.load_live(tmp_path).get("open") is None and hl.calls == []


# ── live P&L, the one combined email, the trades sheet ─────────────────────
def _okfill(sz, px):
    return {"status": "ok", "response": {"data": {"statuses": [
        {"filled": {"totalSz": str(sz), "avgPx": str(px)}}]}}}


class PxHL(FakeHL):
    """FakeHL that fills at a set price."""
    px = 0.25

    def open(self, coin, is_buy, sz):
        super().open(coin, is_buy, sz)
        return _okfill(sz, self.px)

    def close(self, coin, sz=None):
        q = abs(self.pos) if sz is None else sz
        super().close(coin, sz)
        return _okfill(q, self.px)


def test_live_pnl_from_real_fills(tmp_path):
    hl = PxHL()
    scl.reconcile(_paper(), "2026-12-31T16:00:00+00:00", "VIRTUAL", hl, tmp_path, {"max_usd": 600})
    hl.px = 0.20                                     # short: price falls = profit
    scl.reconcile(_paper(left=2), "2026-12-31T17:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    lines = scl.reconcile({"pos": None}, "2026-12-31T18:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    c = scl.load_live(tmp_path)["closed"][-1]
    # 1900 short at 0.25, all out at 0.20: +95 gross, fees 0.045% of 475 + 380
    assert c["entry_px"] == 0.25 and c["exit_px"] == 0.2
    assert c["pnl"] == round(95 - 0.00045 * (475 + 380), 2)
    assert any("LIVE P&L" in x for x in lines)
    assert not any("paper" in x for x in lines)


def test_digest_one_email_all_live_coins(tmp_path):
    import saty_crypto as sc
    for coin, px in (("ZEC", 1020.0), ("VIRTUAL", 0.28)):
        d = tmp_path / f"saty-crypto-{coin.lower()}"
        d.mkdir()
        (d / "live-armed").write_text("armed")
        (d / "state.json").write_text(json.dumps({"week": "2026-W53", "last_close": px,
                                                  "lv": {"trigger_up": 1, "trigger_dn": 0.5,
                                                         "full_up": 2, "full_dn": 0.1}}))
        (d / "live.json").write_text(json.dumps({"closed": [
            {"side": "LONG", "at": "2026-12-29T16:00:00+00:00", "out": "2026-12-31T04:00:00+00:00",
             "pnl": 12.5, "sz": 0.5, "entry_px": 863}]}))
    (tmp_path / "saty-crypto-zec" / "outbox.json").write_text(json.dumps([
        {"t": "2026-12-31T04:00:00+00:00", "kind": "EXIT", "text": "+1 ATR target: sold the last 1/3"}]))
    sent = []
    now = datetime(2026, 12, 31, 5, 8, tzinfo=sc.UTC)          # 9 PM PT: not the daily hour
    ok = sc.digest(now, send=lambda *a, **k: sent.append((a, k)) or True, base=tmp_path,
                   coins=("VIRTUAL", "ZEC", "BTC"), log=lambda *_: None)
    assert ok and len(sent) == 1
    (subject, text), kw = sent[0]
    assert "CRYPTO LIVE" in subject and "ZEC" in kw["html"] and "VIRTUAL" in kw["html"]
    assert "+$25.00" in kw["html"] or "$+25.00" in kw["html"]  # total of both coins
    assert "paper" not in text.lower()
    assert not (tmp_path / "saty-crypto-zec" / "outbox.json").exists()
    # no news and not the daily hour -> nothing
    assert not sc.digest(now, send=lambda *a, **k: sent.append(1) or True, base=tmp_path,
                         coins=("VIRTUAL", "ZEC"), log=lambda *_: None)
    # 6 AM PT -> the daily summary, once
    morning = datetime(2026, 12, 31, 14, 8, tzinfo=sc.UTC)
    assert sc.digest(morning, send=lambda *a, **k: True, base=tmp_path, coins=("ZEC",),
                     log=lambda *_: None)
    assert not sc.digest(morning, send=lambda *a, **k: True, base=tmp_path, coins=("ZEC",),
                         log=lambda *_: None)


def test_trades_rows(tmp_path):
    import saty_trades as stx
    z = tmp_path / "saty-crypto-zec"
    z.mkdir()
    (z / "live-armed").write_text("armed")
    (z / "state.json").write_text(json.dumps({"closed": [
        {"side": "LONG", "entry": 1, "at": "2026-12-29T16:00:00+00:00",
         "out": "2026-12-30T16:00:00+00:00", "how": "x", "pnl": 5}]}))
    (z / "live.json").write_text(json.dumps({"closed": [
        {"side": "LONG", "at": "2026-12-29T16:00:00+00:00", "out": "2026-12-31T04:00:00+00:00",
         "sz": 0.5, "entry_px": 863.0, "exit_px": 950.0, "pnl": 43.1, "how": "filled"}]}))
    b = tmp_path / "saty-crypto-btc"
    b.mkdir()
    (b / "state.json").write_text(json.dumps({"closed": [
        {"side": "SHORT", "entry": 1, "at": "2026-12-29T16:00:00+00:00",
         "out": "2026-12-30T16:00:00+00:00", "how": "x", "pnl": -3}]}))
    live = stx.crypto_live_rows(tmp_path)
    paper = stx.crypto_paper_rows(tmp_path)
    assert [r[1] for r in live] == ["ZEC"] and live[0][7] == 43.1 and live[0][8] == "Win"
    assert [r[1] for r in paper] == ["BTC"]          # an armed coin is never paper
    for name, bot in (("saty", "10m"), ("saty-3m", "3m"), ("saty-3m-prep", "3m+Prep"),
                      ("saty-3m-wr", "WR"), ("saty-3m-tw10", "TW")):
        d = tmp_path / name
        d.mkdir()
        (d / "trades.csv").write_text("date,side,strike,contracts,entry,exit,pnl,why\n"
                                      "2026-12-30,CALL,6900,2,3.1,4.2,220,target\n")
        assert stx.bot_label(name) == bot
    (tmp_path / "saty-3m" / "live-2026-12-30.json").write_text(json.dumps({"open": None, "trades": [
        {"side": "CALL", "symbol": "SPY x", "strike": 690, "want": 3, "fill": 1.0,
         "sold": [{"qty": 3, "px": 2.0}], "pnl": 300.0, "opened": "2026-12-30T10:00:00"}]}))
    assert {r[1] for r in stx.odte_paper_rows(tmp_path)} == {"10m", "3m", "3m+Prep", "WR", "TW"}
    lr = stx.odte_live_rows(tmp_path)
    assert lr[0][5] == 3 and lr[0][7] == 2.0 and lr[0][8] == 300.0
    lay, n = stx.layout("0dte", "PAPER")
    assert "Total P&L" in lay["A2:J2"][0] and any("BY BOT" in str(v) for v in lay.values())
    assert stx.with_month([["2026-12-30", "x"]])[0][-1] == "2026-12"


def test_trades_verb_documented():
    import remote_ops as ro
    assert "saty_trades" in ro.PY_VERBS
    assert any(d[0] == "saty_trades" for d in ro.VERB_DOCS)


def test_odte_live_rows_from_schwab_fills(tmp_path):
    import saty_trades as stx
    f = tmp_path / "trade_history.csv"
    f.write_text(
        "Filled_At,Acct,Ticker,Side,Qty,Price,Amount,Asset,Source,Row_ID,Order_ID,Ref\n"
        "2026-11-02T15:00:00,431,SPY   261102P00600000,BUY,2,1.00,-201.30,OPTION,,,,1\n"
        "2026-11-02T16:00:00,431,SPY   261102P00600000,SELL,2,1.50,298.70,OPTION,,,,2\n"
        "2026-11-02T17:00:00,431,SPY   261102P00600000,BUY,1,1.00,-100.65,OPTION,,,,3\n"
        "2026-11-02T18:00:00,431,SPY   261102P00600000,SELL,1,0.50,49.35,OPTION,,,,4\n"
        "2026-11-03T15:00:00,431,SPY   261103C00610000,BUY,1,1.00,-100.66,OPTION,,,,5\n"
        "2026-11-05T15:00:00,431,SPY,SELL,100,605.00,60498.50,EQUITY,,,,6\n"
        "2026-11-03T15:00:00,999,SPY   261103C00610000,BUY,1,1.00,-100.66,OPTION,,,,7\n"
        "2026-11-03T15:00:00,431,SPY   261120C00610000,BUY,1,1.00,-100.66,OPTION,,,,8\n")
    d = tmp_path / "saty-3m"
    d.mkdir()
    (d / "live-2026-11-02.json").write_text(json.dumps({"open": None, "trades": [
        {"symbol": "SPY   261102P00600000", "sold": [{"qty": 2, "px": 1.5}]}]}))
    rows = stx.odte_live_rows(tmp_path, history=f)
    assert [(r[0], r[1], r[8]) for r in rows] == [
        ("2026-11-02", "bot", 97.4),                  # two round trips on one contract
        ("2026-11-02", "bot", -51.3),
        ("2026-11-03", "MANUAL", round(-100.66 + 60498.50 - 61000, 2))]   # exercised at 610
    assert "EXERCISED" in rows[2][11]
    assert stx.occ("SPY   261231P00726000") == ("SPY", "2026-12-31", "PUT", 726.0)


def test_trades_newest_on_top():
    import saty_trades as stx
    rows = [["2026-12-23", "a"], ["2026-12-28", "b"], ["2026-12-28", "c"], ["2026-12-31", "d"]]
    assert [r[1] for r in stx.newest_first(rows)] == ["d", "c", "b", "a"]


def test_live_sells_quarters_and_keeps_the_runner(tmp_path):
    hl = FakeHL(value=500)
    at = "2026-12-31T16:00:00+00:00"
    p = lambda left: {"pos": {"side": "SHORT", "entry": 0.25, "at": at, "left": left, "units": 4}}
    scl.reconcile(p(4), at, "VIRTUAL", hl, tmp_path, {})
    assert scl.load_live(tmp_path)["open"]["unit"] == 475.0     # 1900 / 4
    for k, left in enumerate((3, 2, 1)):
        scl.reconcile(p(left), f"2026-12-31T{17 + k}:00:00+00:00", "VIRTUAL", hl, tmp_path, {})
    assert hl.calls[1:] == [("close", 475.0)] * 3 and hl.pos == -475.0   # runner still open
