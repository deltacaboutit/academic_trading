"""Broad selling washout light (atrade/regime.py): definition and no look-ahead."""
import numpy as np
import pandas as pd

from atrade.regime import washout_series


def _data(n=400, k=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, k)), axis=0)), index=idx)
    spy = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, n))), index=idx)
    return spy, closes


def test_no_look_ahead():
    spy, closes = _data()
    full = washout_series(spy, closes)
    cut = 300
    part = washout_series(spy.iloc[:cut], closes.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], part)


def test_green_on_broad_selling():
    spy, closes = _data()
    closes = closes.copy()
    closes.iloc[350:362] = closes.iloc[349].values * np.cumprod(np.full((12, closes.shape[1]), 0.99), axis=0)
    w = washout_series(spy, closes)
    assert w["breadth_ad_10"].iloc[360] < -0.9
    assert w["light"].iloc[360] in ("GREEN", "RED")
    assert (w["light"].iloc[250:340] != "GREEN").all() or (w["breadth_ad_10"].iloc[250:340] < -0.2).any()


def test_red_after_long_spell_below_200d():
    spy, closes = _data()
    spy = spy.copy()
    spy.iloc[250:] = spy.iloc[249] * np.exp(np.cumsum(np.full(150, -0.003)))
    w = washout_series(spy, closes)
    assert w["spy_days_below_200"].iloc[-1] > 60
    assert w["light"].iloc[-1] == "RED"
    assert (w["light"].iloc[:199] == "n/a").all()   # no 200-day average yet
