"""Tests for cc_csp.py parsing and layout (no sheet)."""
import cc_csp as c


def test_parse_sell_computes_premium_and_defaults_open():
    r = c.parse_row("1/5/26, sofi, $aapl, csp, sell, 1, 200, 2026-01-16, 1.25")
    assert r[:5] == ["2026-01-05", "SoFi", "AAPL", "CSP", "SELL"]
    assert r[9] == 125.0 and r[10] == "Open" and r[7] == "2026-01-16"


def test_broker_net_wins_and_buy_is_negative():
    assert c.parse_row("2026-01-05, SoFi, AAPL, CC, SELL, 1, 210, 2026-01-16, 1.00, 99.35")[9] == 99.35
    r = c.parse_row("2026-01-09, Schwab, AAPL, CC, BUY, 2, 210, 2026-01-16, 0.40, , , roll")
    assert r[9] == -80.0 and r[10] == "Closed" and r[11] == "roll"
    assert c.parse_row("2026-01-09, Schwab, AAPL, CC, BUY, 1, 210, 2026-01-16, 0.4, 40.65")[9] == -40.65


def test_bad_rows_raise_and_several_rows_split():
    for bad in ("2026-01-05, Fidelity, AAPL, CC, SELL, 1, 200, 2026-01-16, 1",
                "2026-01-05, SoFi, AAPL, PUT, SELL, 1, 200, 2026-01-16, 1",
                "2026-13-05, SoFi, AAPL, CC, SELL, 1, 200, 2026-01-16, 1",
                "2026-01-05, SoFi, AAPL, CC, SELL, 1, 200, 2026-01-16, 1, , Maybe",
                "2026-01-05, SoFi, AAPL"):
        try:
            c.parse_row(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    rows = c.parse_rows("2026-01-05, SoFi, AAPL, CC, SELL, 1, 200, 2026-01-16, 1;"
                        " 2026-01-06, SoFi, MSFT, CSP, SELL, 1, 400, 2026-01-16, 2")
    assert [r[2] for r in rows] == ["AAPL", "MSFT"]


def test_layout_keeps_formulas_off_trade_rows():
    lay = c.layout()
    for rng in lay:
        top = int("".join(ch for ch in rng.split(":")[0] if ch.isdigit()))
        assert top <= c.FIRST, rng
        if top == c.FIRST:
            assert rng.startswith("O"), rng     # only the monthly block
    assert lay["A6:L6"][0][0] == "Date" and len(lay["A6:L6"][0]) == 12


def test_verbs_wired():
    import remote_ops as r
    assert r.PY_VERBS["cc_add"] == (True, False)
    docs = {v for v, *_ in r.VERB_DOCS}
    assert {"cc_setup", "cc_add"} <= docs


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"{len(fns)} passed")
