"""Tests for gex_levels.py (pure maths, no broker)."""
from datetime import datetime

import gex_levels as g

NOW = datetime(2026, 12, 17, 11, 0, tzinfo=g.ET)


def _c(right, strike, oi, iv=20.0, expiry="2026-12-24", gamma=None):
    T = g.years_to_expiry(expiry, NOW)
    gm = gamma if gamma is not None else g.bs_gamma(6800, strike, T, iv / 100)
    return {"right": right, "strike": float(strike), "oi": oi, "iv": iv,
            "expiry": expiry, "gamma": gm}


def test_bs_gamma_peaks_at_the_money():
    T = 7 / 365
    atm = g.bs_gamma(6800, 6800, T, 0.2)
    assert atm > g.bs_gamma(6800, 6600, T, 0.2)
    assert atm > g.bs_gamma(6800, 7000, T, 0.2)
    assert g.bs_gamma(6800, 6800, 0, 0.2) == 0.0


def test_calls_positive_puts_negative_and_walls():
    cs = [_c("C", 6900, 5000), _c("C", 6850, 1000),
          _c("P", 6700, 6000), _c("P", 6750, 500)]
    by = g.gex_by_strike(cs, 6800)
    assert by[6900]["call"] > 0 and by[6900]["put"] == 0
    assert by[6700]["put"] < 0
    s = g.summary(cs, 6800, NOW)
    assert s["call_wall"] == 6900 and s["put_wall"] == 6700


def test_gamma_flip_sits_between_put_and_call_heavy_strikes():
    # puts heavy below, calls heavy above -> total turns positive going up
    cs = [_c("P", 6700, 8000), _c("C", 6900, 8000)]
    flip = g.gamma_flip(cs, 6800, NOW)
    assert flip is not None and 6700 < flip < 6900
    assert g.total_gex_at(cs, 6650, NOW) < 0 < g.total_gex_at(cs, 6950, NOW)


def test_zero_dte_share_and_report_ends_with_summary():
    cs = [_c("C", 6800, 3000, expiry="2026-12-17"), _c("P", 6700, 1000)]
    s = g.summary(cs, 6800, NOW)
    assert s["total_0dte"] > 0
    txt = g.report("SPX", s)
    assert "Gamma flip" in txt and txt.rstrip().endswith("model flow.")


def test_no_open_interest_is_ignored():
    assert g.gex_by_strike([_c("C", 6800, 0)], 6800) == {}


def test_ops_verb_args_are_filtered():
    import remote_ops as r
    assert r._gex_cmd("")[-1] == "SPX"
    assert r._gex_cmd("spy 14")[-2:] == ["SPY", "14"]
    assert r._gex_cmd("$SPX 7")[-2:] == ["SPX", "7"]
    cmd = r._gex_cmd("SPY 999 extra")
    assert cmd[-1] == "SPY" and "999" not in cmd and "EXTRA" not in cmd
    assert "gex" in r.VERBS and any(v == "gex" for v, *_ in r.VERB_DOCS)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"{len(fns)} passed")
