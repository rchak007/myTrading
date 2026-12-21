#!/usr/bin/env python3
"""
test_crypto_sheets.py
=====================
The hourly 24/7 CRYPTO + SATY-Crypto pass: no Schwab, never raises, and one
tab failing does not cost the other. Network-free: the sheet and the
signal builder are stubbed.
"""
import sys

import pandas as pd

sys.path.insert(0, "/home/chakravarti/github/myTrading")
import crypto_sheets as cs      # noqa: E402
import orders_sheet as o        # noqa: E402


class _Patch:
    """Swap attributes for the duration of a with-block."""
    def __init__(self, *triples):
        self.triples, self.saved = triples, []

    def __enter__(self):
        for obj, name, val in self.triples:
            self.saved.append((obj, name, getattr(obj, name)))
            setattr(obj, name, val)

    def __exit__(self, *exc):
        for obj, name, val in reversed(self.saved):
            setattr(obj, name, val)


def _run(book_fn, sig_fn, crypto_fn, saty_fn, tickers=("BTC-USD",)):
    logs = []
    with _Patch((cs, "_load_env", lambda *a, **k: None),
                (o, "_open_book", book_fn),
                (o, "crypto_tickers", lambda: list(tickers)),
                (cs, "build_crypto_signals", sig_fn),
                (o, "write_crypto_dashboard", crypto_fn),
                (o, "write_saty_crypto", saty_fn)):
        n = cs.run(log=logs.append)
    return n, logs


SIG = pd.DataFrame([{"Ticker": "BTC-USD"}])


def test_writes_both_tabs_with_an_empty_positions_frame():
    seen = {}

    def crypto(book, positions, log=print, **kw):
        seen["cols"] = list(positions.columns)
        seen["empty"] = positions.empty
        seen["sig"] = kw.get("signals_df")
        return 1

    n, _ = _run(lambda: "BOOK", lambda t, log=print: SIG, crypto,
                lambda book, log=print: True)
    assert n == 2, n
    assert seen["empty"] and seen["cols"] == o.POSITIONS_COLS
    assert seen["sig"] is SIG


def test_a_crypto_failure_still_writes_saty_crypto():
    calls = []

    def boom(*a, **k):
        raise RuntimeError("yahoo down")

    n, logs = _run(lambda: "BOOK", boom, lambda *a, **k: 1,
                   lambda book, log=print: calls.append(book) or True)
    assert n == 1, n
    assert calls == ["BOOK"]
    assert any("CRYPTO skipped" in m for m in logs), logs


def test_no_sheet_means_no_writes_and_no_raise():
    def nobook():
        raise RuntimeError("GSHEET_ORDERS_ID is not set")

    called = []
    n, logs = _run(nobook, lambda *a, **k: SIG,
                   lambda *a, **k: called.append(1),
                   lambda *a, **k: called.append(2))
    assert n == 0 and not called
    assert any("cannot open the sheet" in m for m in logs), logs


def test_env_loader_does_not_override(tmp=None):
    import os
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    (d / ".env").write_text("# c\nCS_TEST_A=from_file\nexport CS_TEST_B='b'\n")
    os.environ["CS_TEST_A"] = "already"
    os.environ.pop("CS_TEST_B", None)
    cs._load_env(d / ".env")
    assert os.environ["CS_TEST_A"] == "already"
    assert os.environ.get("CS_TEST_B") == "b", os.environ.get("CS_TEST_B")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"  ok  {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL  {name}: {e}")
    print(f"\n{fails} failure(s)")
    sys.exit(1 if fails else 0)
