"""Agent E (discovery): build the modelling data set of BOTTOM CANDIDATES.

Candidate = dd_60 <= -10% OR dd_252 <= -15% (known at the close of t).
Target    = alpha_dd_60 = fwd_ret_60 - fwd_dbase_60 (depth-matched benchmark from bt._outcomes()).
Test rows (date >= 2021-07-01) are kept with FEATURES ONLY: every outcome is set to NaN, so nothing
in this file can leak the sealed Test period. Saved to cache/E_cand.parquet (git-ignored).

    python -m research.buy_timing.scripts.E_data
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt

DROP = {"price_raw", "vix3m", "log_dvol_20"}          # price levels / era-trending series
TEST_START = pd.Timestamp("2021-07-01")
OUT = bt.CACHE / "E_cand.parquet"


def features() -> list[str]:
    return [c for c in bt.feature_columns() if c not in DROP] + ["dvol_rank"]


def build():
    feats = [c for c in bt.feature_columns() if c not in DROP]
    P = bt.load_panel(feats + ["log_dvol_20", "sector"])
    P["row"] = np.arange(len(P), dtype=np.int64)
    P["dvol_rank"] = P.groupby("date")["log_dvol_20"].rank(pct=True).astype("float32")
    P = P.drop(columns=["log_dvol_20"])
    cand = ((P["dd_60"] <= -0.10) | (P["dd_252"] <= -0.15)).to_numpy()
    P = P[cand].reset_index(drop=True)
    gc.collect()
    out = bt._outcomes()
    rows = P["row"].to_numpy()
    for c in ["fwd_ret_20", "fwd_ret_60", "fwd_ret_120", "fwd_dbase_20", "fwd_dbase_60", "fwd_dbase_120",
              "fwd_base_60"]:
        P[c] = out[c].to_numpy()[rows]
    for h in (20, 60, 120):
        P[f"y{h}"] = (P[f"fwd_ret_{h}"] - P[f"fwd_dbase_{h}"]).astype("float32")
    test = (P["date"] >= TEST_START).to_numpy()
    for c in [c for c in P.columns if c.startswith("fwd_") or c in ("y20", "y60", "y120")]:
        P.loc[test, c] = np.nan
    cal = bt.calendar()
    P["dix"] = np.searchsorted(cal.values, P["date"].values).astype(np.int32)   # trading-day index
    P.to_parquet(OUT, index=False)
    print(f"candidates: {len(P):,} of {len(cand):,} rows ({cand.mean():.1%}); saved {OUT}")


if __name__ == "__main__":
    build()
