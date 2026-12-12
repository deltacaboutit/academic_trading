"""Agent A shared loader: panel features + A_ derived features + outcomes incl. depth benchmark."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from research.buy_timing.lib import bt

AF = bt.CACHE / "A_feats.parquet"

PANEL_COLS = ["tix", "ret_1", "ret_5", "ret_20", "ret_60", "dd_20", "dd_60", "dd_252", "atr_pct",
              "dist_sma20_atr", "dist_sma50_atr", "dist_sma200_atr", "rsi_2", "rsi_14", "bb_z20",
              "rvol_10", "rvol_60", "vol_ratio_10_60", "vol_z50", "clv", "gap", "range_z20",
              "reversal_candle", "consec_down", "failed_bd_20", "failed_bd_60", "days_since_60low",
              "breadth_a50", "breadth_ad_10", "breadth_nhnl", "vix_pct_252", "vix_term", "vix_chg_5",
              "spy_dd_252", "spy_above_200", "rel_sec_20", "sec_ret_20", "sector_a50", "updown_vol_10",
              "downvol_chg_20", "higher_low", "cmf_20", "log_dvol_20"]


def load(extra_a=None, panel_cols=PANEL_COLS):
    P = bt.load_panel(panel_cols)
    A = pd.read_parquet(AF, columns=extra_a)
    for c in A.columns:
        P[c] = A[c].to_numpy()
    return P


def prev(P: pd.DataFrame, col: str, k: int = 1) -> np.ndarray:
    """Value of col k rows earlier in the same stock (NaN across ticker starts)."""
    x = P[col].shift(k).to_numpy(float)
    x[P["tix"].to_numpy() < k] = np.nan
    return x


def split_of(dates: pd.Series) -> np.ndarray:
    d = dates.to_numpy()
    lab = np.full(len(d), "", dtype=object)
    lab[(d >= np.datetime64("2001-10-01")) & (d <= np.datetime64("2016-06-30"))] = "Train"
    lab[(d >= np.datetime64("2017-01-01")) & (d <= np.datetime64("2020-12-31"))] = "Validation"
    return lab


def short(tab: pd.DataFrame, hs=(20, 60, 120)) -> pd.DataFrame:
    cols = ["name", "split", "horizon", "n", "alpha", "t_alpha", "alpha_dd", "t_alpha_dd", "ex_spy",
            "ex_sector", "hit", "mae", "too_early"]
    t = tab[tab["horizon"].isin(hs)][cols].copy()
    return t
