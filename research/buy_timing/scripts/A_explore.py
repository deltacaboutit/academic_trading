"""Agent A, step 1 (exploration, TRAIN ONLY): which exhaustion / mean-reversion features add
forward return BEYOND drawdown depth?  Universe = stock-days already in a dip (dd_60 <= -10%),
every row (no de-dup), Train dates up to 2016-06 (purge).  For each feature: quintile means of
alpha_dd (ret - same-year same-dd_252-bucket mean) at 20/60/120 days and the Q5-Q1 spread with a
Newey-West t on monthly spreads.  Output: results/A_explore_quintiles.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.A_common import load, split_of

FEATS = ["A_drop1_atr", "A_drop3_atr", "A_drop5_atr", "A_drop10_atr", "A_vz_max5", "A_vz_mean5", "A_dvol5",
         "A_rng_max5", "A_gap_min5", "A_cl_age20", "A_lo_age20", "A_cpos", "A_rv10_rel_max20", "A_rvspike20",
         "A_rvpeak_age", "A_ret5_xs", "A_ret20_xs", "A_idio5_atr", "vol_z50", "clv", "gap", "range_z20",
         "rsi_2", "rsi_14", "bb_z20", "dist_sma20_atr", "dist_sma50_atr", "dist_sma200_atr", "consec_down",
         "vol_ratio_10_60", "breadth_a50", "breadth_ad_10", "vix_pct_252", "vix_term", "spy_dd_252",
         "rel_sec_20", "sector_a50", "updown_vol_10", "downvol_chg_20", "cmf_20", "days_since_60low",
         "dd_60", "dd_252", "ret_20", "ret_60", "log_dvol_20"]


def main():
    P = load()
    O = bt._outcomes()
    lab = split_of(P["date"])
    uni = (lab == "Train") & (P["dd_60"].to_numpy() <= -0.10)
    print("universe rows", uni.sum())
    D = P.loc[uni].copy()
    for h in (20, 60, 120):
        D[f"ad{h}"] = (O[f"fwd_ret_{h}"] - O[f"fwd_dbase_{h}"]).to_numpy()[uni]
    D["mon"] = D["date"].dt.to_period("M")
    rows = []
    for f in FEATS:
        x = D[f]
        ok = x.notna()
        if x[ok].nunique() < 5:
            q = x.rank(method="dense")
        else:
            q = pd.qcut(x.rank(method="first"), 5, labels=False) + 1
        for h in (20, 60, 120):
            col = f"ad{h}"
            g = D.loc[ok].groupby(q[ok])[col].mean()
            m = D.loc[ok].assign(q=q[ok]).groupby(["mon", "q"])[col].mean().unstack()
            spread = (m[m.columns.max()] - m[m.columns.min()]).dropna().to_numpy()
            rows.append({"feature": f, "h": h, **{f"Q{int(k)}": v for k, v in g.items()},
                         "spread": spread.mean(), "t_spread": bt.nw_tstat(spread, int(np.ceil(h / 21)) + 1),
                         "q1_range": f"{x[q == q.min()].min():.3g}..{x[q == q.min()].max():.3g}",
                         "q5_range": f"{x[q == q.max()].min():.3g}..{x[q == q.max()].max():.3g}"})
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / "A_explore_quintiles.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(R[R.h == 60].round(4).to_string())


if __name__ == "__main__":
    main()
