#!/usr/bin/env python3
"""
test_reserve_funding.py
=======================
Buying a ticker whose reserve is partly PARKED in another stock: cash first,
then just enough parked shares, then the buy once the sale has filled.
2026-12-08, VST in 171 with 1 SPY parked and the rest in cash.

Runs against a throwaway state folder - never the real ledgers.
"""
import os
import sys
import tempfile
from pathlib import Path

_STATE = tempfile.mkdtemp()
os.environ["MYTRADING_STATE_DIR"] = _STATE          # before any import below
os.environ["REMOTE_OPS_STATE"] = _STATE
sys.path.insert(0, "/home/chakravarti/github/myTrading")

import cash_reserve as cr        # noqa: E402
import order_engine as eng       # noqa: E402
import order_intent as oc        # noqa: E402
import parked as pk              # noqa: E402
import reserve_funding as rf     # noqa: E402

QUIET = lambda *_: None          # noqa: E731
SPY = 722.05


def _fresh():
    """Empty parked log, reserve ledger and config. They live at the default
    paths, which all point into the throwaway state folder."""
    for f in (pk.PARKED_PATH, cr.LEDGER_PATH, cr.CONFIG_PATH, rf.FUNDING_PATH):
        f.unlink(missing_ok=True)
    return Path(_STATE)


def _vst(d, seed=1169.26, cash_at_park=723.87):
    led, conf = cr.LEDGER_PATH, cr.CONFIG_PATH
    cr.seed("171", "VST", seed, log=QUIET)
    pk.park("171", "VST", "SPY", 1, cash=cash_at_park, log=QUIET)
    return led, conf


def _held(d):
    return rf.parcels("171", "VST", {"SPY": SPY}, pk.PARKED_PATH)


# ------------------------------------------------------------------ plan
def test_cash_part_subtracts_what_the_parked_shares_cost():
    d = _fresh()
    led, _ = _vst(d)
    held = _held(d)
    assert held[0]["cost"] == 723.87 and held[0]["value"] == SPY
    assert round(rf.cash_part(cr.balance_of("171", "VST", ledger_path=led), held), 2) == 445.39


def test_small_buy_uses_cash_only():
    d = _fresh()
    led, _ = _vst(d)
    p = rf.plan("$400", cr.balance_of("171", "VST", ledger_path=led), _held(d))
    assert p["sells"] == [] and p["budget"] == 400.0
    assert "no parked shares needed" in p["note"]


def test_reserve_sells_the_spy_after_spending_cash():
    d = _fresh()
    led, _ = _vst(d)
    p = rf.plan("RESERVE", cr.balance_of("171", "VST", ledger_path=led), _held(d))
    assert p["sells"] == [{"vehicle": "SPY", "shares": 1, "price": SPY,
                           "cost": 723.87}]
    assert p["budget"] == round(445.39 + SPY, 2)


def test_fifty_percent_is_half_of_cash_plus_parked():
    d = _fresh()
    led, _ = _vst(d)
    p = rf.plan("50%", cr.balance_of("171", "VST", ledger_path=led), _held(d))
    assert p["budget"] == round((445.39 + SPY) / 2, 2)     # 583.72 > 445.39 cash
    assert p["sells"][0]["shares"] == 1


def test_twenty_percent_stays_in_cash():
    d = _fresh()
    led, _ = _vst(d)
    p = rf.plan("20%", cr.balance_of("171", "VST", ledger_path=led), _held(d))
    assert p["sells"] == []


def test_dollars_above_the_whole_reserve_are_refused():
    d = _fresh()
    led, _ = _vst(d)
    try:
        rf.plan("$5000", cr.balance_of("171", "VST", ledger_path=led), _held(d))
    except rf.FundingError as e:
        assert "more than the whole reserve" in str(e)
    else:
        raise AssertionError("expected FundingError")


def test_only_as_many_shares_as_needed_are_sold():
    d = _fresh()
    led = cr.LEDGER_PATH
    cr.seed("171", "VST", 3000 + 4 * 700, log=QUIET)
    pk.park("171", "VST", "SPY", 4, cash=4 * 700, path=pk.PARKED_PATH, log=QUIET)
    held = rf.parcels("171", "VST", {"SPY": 720.0}, pk.PARKED_PATH)
    p = rf.plan("$4000", cr.balance_of("171", "VST", ledger_path=led), held)
    assert p["sells"][0]["shares"] == 2          # $1,000 short -> 2 x $720
    assert p["budget"] == 4000.0


def test_park_without_cash_is_valued_at_today():
    d = _fresh()
    pk.park("171", "VST", "SPY", 1, path=pk.PARKED_PATH, log=QUIET)
    assert rf.parcel_cost("171", "VST", "SPY", 700.0, pk.PARKED_PATH) == 700.0


# ---------------------------------------------------------------- settle
def test_settle_unparks_and_books_the_gain_once():
    d = _fresh()
    led, _ = _vst(d)
    funding = rf.FUNDING_PATH
    sell = {"vehicle": "SPY", "shares": 1, "price": SPY, "cost": 723.87}
    rf.record("R1", "R1.fund1", "171", "VST", sell, 1167.44, 445.39, path=funding)
    plan = rf.read_plan("R1", path=funding)
    fills = {"R1.fund1": rf.fill_from_note("Schwab says FILLED · 1 share(s) @ 730.0000")}
    assert fills["R1.fund1"] == (1.0, 730.0)
    for _ in range(2):                                   # idempotent
        rf.settle(plan, fills, parked_path=pk.PARKED_PATH, ledger_path=led, log=QUIET)
    assert pk.outstanding("171", "VST", "SPY", pk.PARKED_PATH) == 0
    # 1169.26 + (730 - 723.87) = 1175.39, and it is ALL cash now.
    assert round(cr.balance_of("171", "VST", ledger_path=led), 2) == 1175.39
    assert round(rf.cash_part(1175.39, []), 2) == 1175.39


# ---------------------------------------------------------- order_intent
def _row(**kw):
    base = {"Row_ID": "2026-12-08-VST-01", "Acct": "171", "Ticker": "VST",
            "Side": "BUY", "Close_Is": "HL HH", "Qty": "50%"}
    base.update(kw)
    return base


def test_percent_qty_is_accepted_on_a_buy():
    n = oc.normalize(_row())
    assert n["Qty"] == "50%" and oc.qty_kind(n["Qty"]) == "percent"


def test_percent_qty_is_refused_on_a_sell_and_out_of_range():
    for bad in (_row(Side="SELL"), _row(Qty="0%"), _row(Qty="150%")):
        try:
            oc.normalize(bad)
        except oc.IntentError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_percent_qty_passes_validation_guards():
    n = oc.normalize(_row())
    eng.cfg.ACCOUNT_ALLOWLIST.add("171")
    assert eng.check_guards(n, None, 0, 0.0, None) is None


# ----------------------------------------------------- parked protection
def test_a_sheet_sell_cannot_eat_the_parked_share():
    _fresh()
    pk.park("171", "VST", "SPY", 1, log=QUIET)
    n = {"Acct": "171", "Ticker": "SPY", "Trigger_Ticker": ""}
    assert "PARKED" in eng.parked_block(n, 3, 3)       # 3 held, 1 parked
    assert eng.parked_block(n, 2, 3) is None
    assert eng.parked_block(dict(n, _funding=True), 3, 3) is None
    # the old hand-made round trip: SELL SPY watching VST
    assert eng.parked_block(dict(n, Trigger_Ticker="VST"), 3, 3) is None


# ----------------------------------------------------- engine plumbing
def test_funding_plan_needs_the_ticker_fenced():
    _fresh()
    pk.park("171", "VST", "SPY", 1, log=QUIET)
    n = oc.normalize(_row(Qty="RESERVE"))
    got = eng.funding_plan(None, n, prices={"SPY": SPY}, balance=0)
    assert "NO_RESERVE" in got["error"]


def test_funding_plan_is_none_when_nothing_is_parked():
    _fresh()
    n = oc.normalize(_row(Qty="RESERVE"))
    assert eng.funding_plan(None, n, prices={}, balance=100) is None


def test_ambiguous_submit_is_not_marked_safe_to_retry():
    """submit() returned (None, False, msg): the caller read msg as
    'certainly not placed' and could have sent the order twice."""
    class Inner:
        def place_order(self, h, body):
            raise TimeoutError("read timed out")

        def linked_accounts(self):
            class R:
                def json(self):
                    return [{"accountNumber": "xxxxx171", "hashValue": "H"}]
            return R()
    old = eng._unwrap
    eng._unwrap = lambda c: Inner()
    try:
        n = {"Acct": "171", "Ticker": "VST", "Side": "BUY", "Qty": "1.00",
             "Limit_Price": "150.00"}
        oid, note, certain = eng.submit(None, n, "idem", log=QUIET)
    finally:
        eng._unwrap = old
    assert oid is None and "SUBMIT_UNKNOWN" in note and certain is False


# ------------------------------------------------- end to end, faked broker
class _WS:
    def col_values(self, i):
        return [""] * 8 + ["2026-12-08-VST-01"]

    def batch_update(self, *a, **k):
        pass

    def format(self, *a, **k):
        pass


def _run_engine(rows, *, fill_px=None, calls=None):
    """One main() cycle with Schwab and the sheet faked; the ledgers are real
    files in the throwaway state folder."""
    import types
    import order_reconcile
    import orders_columns as oco
    sys.modules["jobStocksSignals"] = types.SimpleNamespace(
        get_schwab_client=lambda: object())

    def reconcile(client, ws=None, cols=None, log=print):
        out = []
        if fill_px is None:
            return out
        for oid, prev in order_reconcile.pending(eng.read_ledger()).items():
            if ".fund" in prev["row_id"]:
                eng.append_ledger(dict(prev, state="FILLED",
                                       note=f"Schwab says FILLED · {float(prev['qty']):g} "
                                            f"share(s) @ {fill_px:.4f}"))
                out.append(prev["row_id"])
        return out

    def submit(client, n, idem, log=print, conflicts=None):
        calls.append((n["Side"], n["Ticker"], float(n["Qty"])))
        return f"OID{len(calls)}", f"placed, Schwab order OID{len(calls)}", False

    patches = {
        (eng, "open_orders_tab"): lambda: _WS(),
        (oco, "read"): lambda ws, log=print: oco.Columns(
            ["Row_ID", "Status", "Status_Date", "Engine_Note", "Validation",
             "Last_Checked", "Trigger_ID", "After_Trigger_ID"]),
        (eng, "read_rows"): lambda ws, cols=None: [dict(r) for r in rows],
        (order_reconcile, "reconcile"): reconcile,
        (eng, "account_state"): lambda c, log=print: {
            "positions": {("171", "SPY"): 1.0}, "held": {("171", "SPY"): 1.0},
            "cash": {"171": 5000.0}, "tickers": {"SPY", "VST"}},
        (eng, "daily_close"): lambda c, t, log=print: (150.0, ""),
        (eng, "cross_check"): lambda close, t, log=print: None,
        (eng, "structure_of"): lambda t: ("HL", "2026-12-09"),
        (eng, "price_quotes"): lambda c, syms: {s: {"SPY": 730.0, "VST": 150.0}[s]
                                                for s in syms},
        (eng, "submit"): submit,
        (eng.cfg, "LIVE_TRADING"): True,
        (eng.cfg, "ACCOUNT_ALLOWLIST"): {"171"},
        (eng.cfg, "KILL_SWITCH"): Path(_STATE) / "no-such-kill-switch",
        (sys, "argv"): ["order_engine", "--force-time"],
        (eng, "_log"): QUIET,
    }
    old = {k: getattr(*k) for k in patches}
    try:
        for (obj, name), v in patches.items():
            setattr(obj, name, v)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            return eng.main()
    finally:
        for (obj, name), v in old.items():
            setattr(obj, name, v)


def test_end_to_end_sell_spy_then_buy_vst_with_all_the_cash():
    _fresh()
    eng.cfg.LEDGER.unlink(missing_ok=True)
    _vst(Path(_STATE))                       # $1,169.26 reserve, 1 SPY @ 723.87
    rows = [{"Row_ID": "2026-12-08-VST-01", "_sheet_row": 9, "Date": "2026-12-08",
             "Acct": "171", "Ticker": "VST", "Side": "BUY", "Close_Is": "HL HH",
             "Trigger_Price": "", "Limit_Price": "", "Qty": "RESERVE",
             "Expires_On": "", "Trigger_ID": "", "After_Trigger_ID": "",
             "Trigger_Ticker": ""}]
    calls = []
    # 1. HL fires: cash $445.39 is not enough, so 1 SPY is sold. No VST yet.
    _run_engine(rows, calls=calls)
    assert calls == [("SELL", "SPY", 1.0)], calls
    st = eng.latest_states(eng.read_ledger())
    assert st["2026-12-08-VST-01"]["state"] == "FUNDING"
    # 2. Sale still resting: nothing new happens.
    _run_engine(rows, calls=calls)
    assert len(calls) == 1
    # 3. SPY sells at 730: unparked, +6.13 gain to VST, then BUY 7 VST @ 150.
    _run_engine(rows, fill_px=730.0, calls=calls)
    assert calls[1] == ("BUY", "VST", 7.0), calls
    assert pk.outstanding("171", "VST", "SPY") == 0
    assert round(cr.balance_of("171", "VST"), 2) == 1175.39
    st = eng.latest_states(eng.read_ledger())
    assert st["2026-12-08-VST-01"]["state"] == "SUBMITTED"
    # 4. Never twice.
    _run_engine(rows, fill_px=730.0, calls=calls)
    assert len(calls) == 2, calls


def test_end_to_end_small_dollar_buy_leaves_the_spy_alone():
    _fresh()
    eng.cfg.LEDGER.unlink(missing_ok=True)
    _vst(Path(_STATE))
    rows = [{"Row_ID": "2026-12-08-VST-01", "_sheet_row": 9, "Date": "2026-12-08",
             "Acct": "171", "Ticker": "VST", "Side": "BUY", "Close_Is": "HL",
             "Trigger_Price": "", "Limit_Price": "", "Qty": "$400",
             "Expires_On": "", "Trigger_ID": "", "After_Trigger_ID": "",
             "Trigger_Ticker": ""}]
    calls = []
    _run_engine(rows, calls=calls)
    assert calls == [("BUY", "VST", 2.0)], calls       # $400 / 150 = 2
    assert pk.outstanding("171", "VST", "SPY") == 1


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"  ok  {name}")
            except Exception as e:                       # noqa: BLE001
                fails += 1
                print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{fails} failure(s)")
    sys.exit(1 if fails else 0)
