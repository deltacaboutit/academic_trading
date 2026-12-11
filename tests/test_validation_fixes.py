"""Checks for three validation fixes:
  * overlap-robust (Newey-West) p-values in the buy-and-hold tests,
  * next-open entries in rule_daily_excess / rating_performance,
  * Holm correction across rules in the pass table.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from atrade import validation as V
from atrade.signals import Signal


def _sig(idx, direction, rule="R"):
    return Signal(rule=rule, group="trend", kind="crossover", direction=direction, idx=idx)


# ---------------------------------------------------------------- HAC test

def test_hac_reduces_to_welch_for_h1():
    rng = np.random.default_rng(0)
    x = rng.normal(0.001, 0.02, 80); y = rng.normal(0.0, 0.02, 300)
    t_n, p_n = V._welch(x, y)
    t_h, p_h = V._hac_welch(x, y, h=1)
    assert t_h == pytest.approx(t_n, rel=1e-10)
    assert p_h == pytest.approx(p_n, rel=1e-8)
    assert V.hac_var_of_mean(x, h=1) == pytest.approx(np.var(x, ddof=1) / len(x))


def test_hac_se_larger_for_overlapping_returns():
    rng = np.random.default_rng(1)
    h = 10
    d = rng.normal(0, 0.01, 2000)
    ov = np.convolve(d, np.ones(h), "valid")        # overlapping 10-day sums: positively autocorrelated
    naive = np.var(ov, ddof=1) / len(ov)
    hac = V.hac_var_of_mean(ov, h=h)
    assert hac > 4 * naive                          # true ratio is about h = 10
    # sparse, non-overlapping observations (spaced >= h days apart) get no correction
    t = np.arange(0, 20 * len(d[:100]), 20)
    assert V.hac_var_of_mean(d[:100], t, h=h) == pytest.approx(np.var(d[:100], ddof=1) / 100)


def test_hac_false_positive_rate_near_alpha():
    """i.i.d. daily noise, overlapping 10-day returns: no rule has an edge. The naive
    Welch test 'finds' an edge far too often; the HAC test stays near 5%."""
    rng = np.random.default_rng(2)
    h, n_days, sims = 10, 600, 200
    naive = hac = 0
    for _ in range(sims):
        d = rng.normal(0, 0.01, n_days + h)
        mk = np.convolve(d, np.ones(h), "valid")[:n_days]          # market: every day's h-day return
        # a 'rule' that signals on a random run of consecutive days (clustered, overlapping trades)
        start = rng.integers(0, n_days - 120)
        ti = np.arange(start, start + 120)
        x = mk[ti]
        tm = np.arange(n_days)
        naive += V._welch(x, mk)[1] < 0.05
        hac += V._hac_welch(x, mk, ti, tm, h)[1] < 0.05
    assert hac / sims < 0.10
    assert naive / sims > 0.15
    assert naive > 2 * hac


def test_evaluate_rules_columns_unchanged():
    rng = np.random.default_rng(3)
    n = 400
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = c * np.exp(rng.normal(0, 0.003, n))
    df = pd.DataFrame({"Open": o, "Close": c})
    sigs = {"R": [_sig(i, 1 if i % 2 else -1) for i in range(5, n - 30, 7)]}
    s = {"split_train": 0.6, "split_valid": 0.2, "cost_one_way": 0.001, "spread_one_way": 0.0005,
         "holding_periods": [1, 10]}
    res = V.evaluate_rules(sigs, df, s)
    for col in ("t", "p", "p_buy", "p_sell", "p_buy_minus_sell"):
        assert col in res
    assert res["p"].between(0, 1).all()


# ---------------------------------------------------------------- next-open timing

def _gap_series():
    # flat prices, then a 10% overnight gap up on day 6 (after a buy signal at the close of day 5)
    close = np.full(12, 100.0); open_ = np.full(12, 100.0)
    close[6:] = 110.0; open_[6:] = 110.0
    return open_, close


def test_rule_daily_excess_does_not_earn_overnight_gap():
    open_, close = _gap_series()
    sigs = {"R": [_sig(5, 1)]}
    ex = V.rule_daily_excess(sigs, close, 3, 0.0, 0, len(close), open_=open_)
    bh = np.zeros(len(close)); bh[1:] = np.diff(np.log(close))
    strat = ex["R"].to_numpy() + bh
    assert strat.sum() == pytest.approx(0.0, abs=1e-12)      # the gap is not captured
    # the old close-to-close version wrongly captures it
    with pytest.warns(DeprecationWarning):
        old = V.rule_daily_excess(sigs, close, 3, 0.0, 0, len(close))
    assert (old["R"].to_numpy() + bh).sum() == pytest.approx(np.log(1.1))


def test_rule_daily_excess_intraday_move_is_earned_and_costs():
    # signal at close of day 2; open of day 3 = 100, close of day 3 = 105, then flat
    close = np.array([100, 100, 100, 105, 105, 105, 105, 105.0]); open_ = np.array([100, 100, 100, 100, 105, 105, 105, 105.0])
    ex = V.rule_daily_excess({"R": [_sig(2, 1)]}, close, 2, 0.004, 0, len(close), open_=open_)
    bh = np.zeros(len(close)); bh[1:] = np.diff(np.log(close))
    strat = ex["R"].to_numpy() + bh
    assert strat.sum() == pytest.approx(np.log(1.05) - 0.004)   # intraday gain, two one-way costs of 0.002


def test_rule_daily_excess_no_signals_is_minus_buy_and_hold():
    rng = np.random.default_rng(5)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200)))
    o = c * np.exp(rng.normal(0, 0.004, 200))
    ex = V.rule_daily_excess({"R": []}, c, 10, 0.003, 50, 200, open_=o)
    bh = np.zeros(200); bh[1:] = np.diff(np.log(c))
    assert np.allclose(ex["R"].to_numpy(), -bh[50:200])


def test_rating_performance_next_open():
    open_, close = _gap_series()
    rating = np.zeros(len(close), int); rating[5:] = 1           # turns 'buy' at the close of day 5
    perf = V.rating_performance(rating, close, 0, len(close), 0.0, open_=open_)
    assert perf["total_return"] == pytest.approx(0.0, abs=1e-12)
    assert perf["buy_and_hold"] == pytest.approx(np.log(1.1))
    # always long from the start: equals buy-and-hold except the very first overnight leg
    rng = np.random.default_rng(4)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    o = c * np.exp(rng.normal(0, 0.004, 300))
    p = V.rating_performance(np.ones(300, int), c, 0, 300, 0.0, open_=o)
    assert p["total_return"] == pytest.approx(p["buy_and_hold"] - np.log(o[1] / c[0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        V.rating_performance(np.ones(300, int), c, 0, 300, 0.0, open_=o)   # no warning with open_


# ---------------------------------------------------------------- Holm

def _res(ps, ns=None, beat=True):
    ns = ns or [50] * len(ps)
    return pd.DataFrame({"rule": [f"R{i}" for i in range(len(ps))], "h": 10, "block": "Final test",
                         "n": ns, "mean_net": 0.02 if beat else 0.0, "mean_market": 0.01,
                         "hit_rate": 0.5, "p": ps})


S = {"judge_period": 10, "alpha": 0.05}


def test_holm_adjust_values():
    adj = V.holm_adjust([0.01, 0.02, 0.04])
    assert np.allclose(adj, [0.03, 0.04, 0.04])
    adj = V.holm_adjust([0.04, np.nan, 0.01, 0.03])
    assert np.isnan(adj[1])
    assert np.allclose(adj[[2, 3, 0]], [0.03, 0.06, 0.06])


def test_pass_table_holm_only_first_passes():
    # Holm with 3 tests: 0.01 <= 0.05/3 passes; 0.03 > 0.05/2 stops the procedure
    t = V.pass_table(_res([0.01, 0.03, 0.04]), S)
    assert list(t["verdict"]) == ["Passed (steps 2 and 7)", "Not passed", "Not passed"]
    assert "p" in t and "p_holm" in t
    assert list(t["p"]) == [0.01, 0.03, 0.04]                   # raw p kept


def test_pass_table_holm_stepdown_and_family():
    # 0.01, 0.02, 0.04 all pass Holm (0.01<=.0167, 0.02<=.025, 0.04<=.05) though only one passes Bonferroni
    t = V.pass_table(_res([0.01, 0.02, 0.04]), S)
    assert (t["verdict"] == "Passed (steps 2 and 7)").all()
    # adding 22 useless rules (25 in total) stops the 0.02 and 0.04 rules from passing
    t = V.pass_table(_res([0.01, 0.02, 0.04] + [0.5] * 22), S)
    assert list(t["verdict"][:3]) == ["Not passed"] * 3          # 0.01*25 = 0.25
    # rules with too few signals are not part of the family
    t = V.pass_table(_res([0.01, 0.02, 0.04, 0.001], ns=[50, 50, 50, 2]), S)
    assert t["verdict"].iloc[3] == "Too few signals" and np.isnan(t["p_holm"].iloc[3])
    assert (t["verdict"][:3] == "Passed (steps 2 and 7)").all()


def test_full_pass_table_still_works():
    t = V.full_pass_table(_res([0.01, 0.03, 0.04]), S, None)
    assert "p_holm" in t and "step 2 + 7" in t
    assert list(t["verdict"]) == ["Bootstrap not run", "Not passed", "Not passed"]
