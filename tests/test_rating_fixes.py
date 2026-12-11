"""Tests for the accuracy fixes: rule selection without the final test, the extended
Squeeze Play II-A never voting, GEX levels in the adjusted-price basis, and the calendar
blocks used by the rating-weight tuning."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atrade.config import DEFAULTS
from atrade.signals import Signal

S = dict(DEFAULTS)


# ------------------------------------------------ item 4: only_passed_rules ----

def _walk(n=1000, seed=1):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    o = c * (1 + rng.normal(0, 0.002, n))
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.005, "Low": np.minimum(o, c) * 0.995,
                         "Close": c, "Volume": 1e6}, index=idx)


def _rules(df, s):
    from atrade.validation import blocks
    h = int(s["judge_period"])
    n = len(df); o = df["Open"].to_numpy(); c = df["Close"].to_numpy()
    blk = blocks(n, s)
    a_v, b_v = blk["Validation"]; a_f, b_f = blk["Final test"]
    fwd = np.full(n, np.nan)
    fwd[: n - h] = c[h:] / o[1: n - h + 1] - 1          # (a hindsight rule, only to build a test case)
    good = [Signal("good", "trend", "crossover", 1, int(t)) for t in range(a_v, b_v - h - 1) if fwd[t] > 0.02]
    bad = [Signal("bad", "trend", "crossover", 1, int(t)) for t in range(a_v, b_v - h - 1) if fwd[t] < -0.02]
    late = [Signal("final only", "trend", "crossover", 1, int(t)) for t in range(a_f, b_f - h - 1) if fwd[t] > 0.02]
    return {"good": good, "bad": bad, "final only": late}, b_v


def test_only_passed_rules_chosen_before_final_test():
    from atrade.analysis import select_passed_rules
    df = _walk()
    by_rule, b_v = _rules(df, S)
    allowed = select_passed_rules(by_rule, df, S)
    assert "good" in allowed
    assert "bad" not in allowed
    assert "final only" not in allowed           # great on the final test, but no evidence before it
    # wreck every price from the start of the Final test on: the selection must not change
    df2 = df.copy()
    rng = np.random.default_rng(7)
    k = len(df2) - b_v
    for col in ("Open", "High", "Low", "Close"):
        df2.iloc[b_v:, df2.columns.get_loc(col)] = df2[col].to_numpy()[b_v:] * rng.uniform(0.3, 3.0, k)
    assert select_passed_rules(by_rule, df2, S) == allowed


def test_analyze_only_passed_rules_ignores_final_test(monkeypatch):
    """End to end: analyze() must take `allowed` from select_passed_rules (Validation),
    not from the Final-test pass table."""
    import atrade.analysis as A
    from atrade.demo import demo_prices
    seen = {}
    real = A.select_passed_rules

    def spy(by_rule, df, s, *a, **k):
        out = real(by_rule, df, s, *a, **k)
        seen["allowed"] = out
        return out

    monkeypatch.setattr(A, "select_passed_rules", spy)
    s = dict(S); s["only_passed_rules"] = True
    px = demo_prices().iloc[-1500:]
    r = A.analyze("DEMO", s, prices=px, calendar=px.index)
    assert "allowed" in seen and r["allowed"] == seen["allowed"]


# ---------------------------------------- item 9a: extended II-A never votes ----

def test_extended_sp2a_never_votes_even_when_enabled():
    from atrade.cleaning import clean
    from atrade.demo import demo_prices, demo_sentiment
    from atrade.sentiment import sentiment_signals
    df, _, _ = clean(demo_prices(), S)
    ser = demo_sentiment(df.index)
    for enable in (False, True):
        s = dict(S); s["sp2a_extended_enable"] = enable
        sigs, status = sentiment_signals(ser, df, s)
        ext = [g for g in sigs if "tuned)" in g.rule]
        assert ext, "the extended systems should still be computed (back-test rows)"
        assert all(g.kind == "benchmark" for g in ext)
        st = [x for x in status if "tuned)" in x["system"]]
        assert st and not any(x["votes"] for x in st)


# ------------------------------------------------- item 8: GEX price basis ----

def test_gex_levels_converted_across_a_split():
    from atrade.gex import to_adjusted_basis
    # a 2:1 split between day 1 and day 2; adjusted closes are 100 throughout
    raw_close = np.array([200.0, 200.0, 100.0, 100.0, np.nan])
    adj_close = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    lv = {"put_wall_price": np.array([190.0, 190.0, 95.0, 95.0, 95.0]),
          "call_wall_price": np.array([210.0, 220.0, 105.0, 110.0, 110.0]),
          "gex_flip": np.array([198.0, 198.0, 99.0, 99.0, 99.0]),
          "call_wall_gex": np.array([5.0, 5.0, 5.0, 5.0, 5.0])}
    out = to_adjusted_basis(lv, adj_close, raw_close)
    np.testing.assert_allclose(out["put_wall_price"][:4], [95, 95, 95, 95])
    np.testing.assert_allclose(out["call_wall_price"][:4], [105, 110, 105, 110])
    np.testing.assert_allclose(out["gex_flip"][:4], [99, 99, 99, 99])
    assert np.isnan(out["put_wall_price"][4]) and np.isnan(out["gex_flip"][4])   # no factor -> no level
    np.testing.assert_array_equal(out["call_wall_gex"], lv["call_wall_gex"])     # dollar GEX unchanged


def test_gex_dividend_adjustment_small_factor():
    from atrade.gex import to_adjusted_basis
    out = to_adjusted_basis({"put_wall_price": np.array([100.0])}, np.array([99.0]), np.array([100.0]))
    assert out["put_wall_price"][0] == pytest.approx(99.0)


def test_load_gex_uses_traded_close_with_later_splits(monkeypatch, tmp_path):
    import atrade.config as C
    import atrade.data as D
    dates = pd.bdate_range("2026-06-01", periods=4)
    (tmp_path / "price_data").mkdir()
    # Close_raw is split-adjusted as of the download (Yahoo); a 2:1 split on day 2
    pd.DataFrame({"Close_raw": [50.0, 50.0, 50.0, 50.0], "Splits": [0.0, 0.0, 2.0, 0.0]},
                 index=pd.Index(dates, name="date")).to_parquet(tmp_path / "price_data" / "XYZ.parquet")
    monkeypatch.setattr(C, "ROOT", tmp_path)
    raw = D.traded_closes("XYZ", dates)
    np.testing.assert_allclose(raw, [100, 100, 50, 50])

    summ = pd.DataFrame({"spot": [100.0, 100.0, 50.0, 50.0], "gex_flip": [98.0, 98.0, 49.0, 49.0],
                         "call_wall_price": [110.0, 110.0, 55.0, 55.0], "call_wall_gex": 1.0,
                         "put_wall_price": [90.0, 90.0, 45.0, 45.0], "put_wall_gex": -1.0}, index=dates)
    monkeypatch.setattr(D, "_store_summary", lambda t: summ)
    adj = np.array([49.0, 49.0, 49.5, 50.0])                     # split- and dividend-adjusted
    lv = D.load_gex("XYZ", dates, adj)
    np.testing.assert_allclose(lv["put_wall_price"], [90 * 0.49, 90 * 0.49, 45 * 0.99, 45.0])
    np.testing.assert_allclose(lv["gex_flip"], [98 * 0.49, 98 * 0.49, 49 * 0.99, 49.0])
    raw_lv = D.load_gex("XYZ", dates)                            # old behaviour without adj_close
    np.testing.assert_allclose(raw_lv["put_wall_price"], [90, 90, 45, 45])


# --------------------------------------- item 2: calendar blocks for tuning ----

def test_calendar_blocks_shared_by_all_stocks():
    from atrade.research import calendar_bounds, date_blocks
    all_days = pd.bdate_range("2010-01-04", periods=100)
    long_stock, late_stock = all_days, all_days[70:]
    bounds = calendar_bounds(np.concatenate([long_stock.values, late_stock.values]), S)
    assert bounds == (all_days[60], all_days[80])               # 60/20/20 of the union of dates
    b_long = date_blocks(long_stock, bounds)
    assert b_long == {"Training": (0, 60), "Validation": (60, 80), "Final test": (80, 100), "Whole history": (0, 100)}
    b_late = date_blocks(late_stock, bounds)
    # listed on day 70: no Training at all, Validation = days 70-79, Final test = days 80-99
    assert b_late == {"Training": (0, 0), "Validation": (0, 10), "Final test": (10, 30), "Whole history": (0, 30)}
    # the late stock's Final test starts on the same calendar day as everyone else's
    assert late_stock[b_late["Final test"][0]] == long_stock[b_long["Final test"][0]]


def test_tune_weights_reads_dates(monkeypatch, tmp_path):
    import atrade.research as R
    work = tmp_path / "work"; (work / "stocks").mkdir(parents=True)
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2005-01-03", periods=600)
    for name, d in (("AAA", days), ("BBB", days[300:])):
        n = len(d)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        sc = pd.DataFrame({"T": rng.uniform(-1, 1, n), "R": rng.uniform(-1, 1, n), "S": rng.uniform(-1, 1, n),
                           "close": c, "open": c, "date": d})
        sc.to_parquet(work / "stocks" / f"{name}_scores.parquet")
    monkeypatch.setattr(R, "WORK", work)
    saved = {}
    monkeypatch.setattr(R, "save_table", lambda *a, **k: None)
    monkeypatch.setattr(R, "save_json", lambda obj, name: saved.setdefault(name, obj))
    out = R.tune_weights(dict(S), log=lambda *a: None, step=0.5, cuts=(0.3,))
    assert out["validation_starts"] == str(days[360].date())
    assert out["final_test_starts"] == str(days[480].date())
    assert "stocks_split_by_fraction" not in out
