"""Agent A, step 2 (exploration, TRAIN ONLY): interactions. Within short-term oversold dips
(dd_60 <= -10% and a mean-reversion trigger), does EXHAUSTION evidence (volume, range, gap, close
location, stabilisation, market washout) change alpha_dd?  Tercile means (row-level, every row,
Train to 2016-06) with a NW t on the monthly T3-T1 spread.  Output: results/A_explore_interact.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.A_common import load, split_of

COND = ["A_vrel_max5", "A_vz_max5", "A_dvol5", "A_rng_max5", "A_gap_min5", "A_cpos", "clv", "A_cl_age20",
        "A_lo_age20", "consec_down", "A_rv10_rel_max20", "A_rvspike20", "breadth_a50", "breadth_ad_10",
        "vix_term", "vix_pct_252", "sector_a50", "A_ret5_xs", "A_idio5_atr", "rel_sec_20", "dd_252",
        "dist_sma200_atr", "log_dvol_20", "reversal_candle", "higher_low", "updown_vol_10"]


def main():
    P = load()
    O = bt._outcomes()
    lab = split_of(P["date"])
    base = (lab == "Train") & (P["dd_60"].to_numpy() <= -0.10)
    trig = {"rsi2<10": P["rsi_2"].to_numpy() < 10,
            "drop5<=-2.5atr": P["A_drop5_atr"].to_numpy() <= -2.5,
            "bbz<=-2": P["bb_z20"].to_numpy() <= -2.0}
    rows = []
    for tn, tm in trig.items():
        uni = base & tm
        D = P.loc[uni].copy()
        for h in (20, 60, 120):
            D[f"ad{h}"] = (O[f"fwd_ret_{h}"] - O[f"fwd_dbase_{h}"]).to_numpy()[uni]
        D["mon"] = D["date"].dt.to_period("M")
        for f in COND:
            x = D[f]
            ok = x.notna()
            if x[ok].nunique() <= 3:
                q = x
            else:
                q = pd.qcut(x.rank(method="first"), 3, labels=False) + 1
            for h in (20, 60, 120):
                col = f"ad{h}"
                g = D.loc[ok].groupby(q[ok])[col].agg(["mean", "size"])
                m = D.loc[ok].assign(q=q[ok]).groupby(["mon", "q"])[col].mean().unstack()
                sp = (m[m.columns.max()] - m[m.columns.min()]).dropna().to_numpy()
                rows.append({"trigger": tn, "n": int(ok.sum()), "feature": f, "h": h,
                             **{f"T{k}": v for k, v in g["mean"].items()},
                             "spread": sp.mean() if len(sp) else np.nan,
                             "t": bt.nw_tstat(sp, int(np.ceil(h / 21)) + 1),
                             "cuts": f"{x[q == q.min()].max():.3g}/{x[q == q.max()].min():.3g}"})
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / "A_explore_interact.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    for tn in trig:
        print(tn)
        print(R[(R.h == 60) & (R.trigger == tn)].drop(columns=["trigger"]).round(4).to_string())


if __name__ == "__main__":
    main()
