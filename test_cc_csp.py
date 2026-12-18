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


class _FakeWS:
    """Just enough of a gspread worksheet: rows come back the way the sheet
    returns them with UNFORMATTED_VALUE (dates as serial numbers)."""
    row_count = 500

    def __init__(self, rows):
        self.rows, self.writes = rows, []

    def get(self, rng, value_render_option=None):
        return self.rows

    def update(self, values, range_name, value_input_option=None):
        self.writes.append((range_name, values))


def test_add_skips_rows_already_in_the_sheet():
    # 2026-01-05 = serial 46027, 2026-01-16 = 46038 (Sheets' 1899-12-30 epoch)
    ws = _FakeWS([[46027, "SoFi", "AAPL", "CSP", "SELL", 1, 200, 46038, 1.25, 125, "Open"]])
    out = c.add("2026-01-05, SoFi, AAPL, CSP, SELL, 1, 200, 2026-01-16, 1.25; "
                "2026-01-06, SoFi, MSFT, CC, SELL, 1, 400, 2026-01-16, 2.00",
                log=lambda *_: None, ws=ws)
    assert "added 1" in out and "skipped 1" in out
    (rng, vals), = ws.writes
    assert rng == "A8:L8" and vals[0][2] == "MSFT"


def test_add_to_an_empty_sheet_starts_at_row_7():
    ws = _FakeWS([])
    c.add("2026-01-06, SoFi, MSFT, CC, SELL, 1, 400, 2026-01-16, 2.00",
          log=lambda *_: None, ws=ws)
    assert ws.writes[0][0] == "A7:L7"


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
