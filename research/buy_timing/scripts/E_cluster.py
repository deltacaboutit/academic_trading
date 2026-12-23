"""Agent E, H14: bottom-type clustering.

Episode = the day a stock's close first falls 15% or more below its 60-day high (dd_60 crosses
-15%; the same event as the CIO baseline decline_15pct_from_60d_high). Each episode is described
by speed, volume path, volatility path, shock and market context at that close. Clusters are fitted
with k-means on standardised descriptors:
  * walk-forward check: fit on 2001-2008 episodes, assign 2009-2016 episodes to the nearest centroid,
    compare per-cluster alpha_dd_60 in both halves (a cluster "type" is useful only if its alpha sign
    and rank hold out of sample);
  * final: fit on all Train episodes (purged), assign Validation episodes, score with bt.evaluate.

    python -m research.buy_timing.scripts.E_cluster
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from research.buy_timing.lib import bt

DESC = {
    "full": ["days_since_252h", "ret_5", "ret_20", "dd_252", "vol_z50", "updown_vol_20", "downvol_chg_20",
             "obv_slope_20", "vol_ratio_10_60", "atr_pct", "gap", "range_z20", "rel_sec_20", "sec_ret_20",
             "spy_dd_252", "vix_pct_252", "breadth_a50"],
    "stock_only": ["days_since_252h", "ret_5", "ret_20", "dd_252", "vol_z50", "updown_vol_20",
                   "downvol_chg_20", "vol_ratio_10_60", "atr_pct", "gap", "rel_sec_20"],
}
KS = (3, 4, 5, 6, 8)


def episodes():
    cols = sorted(set(sum(DESC.values(), [])) | {"tix", "dd_60"})
    P = bt.load_panel(cols)
    prev = P["dd_60"].shift(1)
    prev[P["tix"].to_numpy() == 0] = np.nan
    ev = (P["dd_60"] <= -0.15) & (prev > -0.15)
    E = P[ev.to_numpy()].copy()
    E["row"] = np.flatnonzero(ev.to_numpy())
    out = bt._outcomes()
    E["y60"] = out["fwd_ret_60"].to_numpy()[E["row"]] - out["fwd_dbase_60"].to_numpy()[E["row"]]
    E.loc[E["date"] >= "2021-07-01", "y60"] = np.nan          # Test sealed
    return E, len(P)


def zfit(X):
    mu, sd = np.nanmedian(X, 0), np.nanstd(X, 0)
    sd[sd == 0] = 1
    return mu, sd


def zapply(X, mu, sd):
    Z = (X - mu) / sd
    Z = np.clip(np.nan_to_num(Z, nan=0.0), -4, 4)
    return Z


def main():
    E, n = episodes()
    tr = (E["date"] <= "2016-08-01").to_numpy()   # ~120 trading-day purge before Validation
    h1 = (E["date"] <= "2008-08-01").to_numpy()   # first half, purged before 2009
    h2 = ((E["date"] >= "2009-01-01") & (E["date"] <= "2016-08-01")).to_numpy()
    va = ((E["date"] >= "2017-01-01") & (E["date"] <= "2021-06-30")).to_numpy()
    rows, saved = [], {}
    for dname, cols in DESC.items():
        X = E[cols].to_numpy(float)
        for k in KS:
            # walk-forward: fit 2001-2008, assess 2009-2016
            mu, sd = zfit(X[h1])
            km = KMeans(k, n_init=10, random_state=0).fit(zapply(X[h1], mu, sd))
            lab = km.predict(zapply(X, mu, sd))
            a1 = pd.Series(E["y60"].to_numpy()[h1]).groupby(lab[h1]).mean()
            a2 = pd.Series(E["y60"].to_numpy()[h2]).groupby(lab[h2]).mean()
            c2 = pd.Series(lab[h2]).value_counts()
            rho = a1.rank().corr(a2.rank()) if k > 2 else np.nan
            best = int(a1.idxmax())
            rows.append({"desc": dname, "k": k, "rank_corr_h1_h2": rho, "best_h1": best,
                         "best_alpha_h1": a1[best], "best_alpha_h2": a2.get(best, np.nan),
                         "spread_h1": a1.max() - a1.min(), "spread_h2_same_order": a2.get(best, np.nan)
                         - a2.get(int(a1.idxmin()), np.nan),
                         "alpha_h1": json.dumps({int(i): round(float(v), 4) for i, v in a1.items()}),
                         "alpha_h2": json.dumps({int(i): round(float(v), 4) for i, v in a2.items()}),
                         "n_h2": json.dumps({int(i): int(v) for i, v in c2.items()})})
            # final fit on all Train episodes (for the Validation step), centroids in original units
            mu, sd = zfit(X[tr])
            kmf = KMeans(k, n_init=10, random_state=0).fit(zapply(X[tr], mu, sd))
            saved[f"{dname}_k{k}"] = {"cols": cols, "mu": mu.tolist(), "sd": sd.tolist(),
                                      "centers": kmf.cluster_centers_.tolist()}
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / "E_cluster_wf.csv", index=False, float_format="%.4f")
    print(R[["desc", "k", "rank_corr_h1_h2", "best_alpha_h1", "best_alpha_h2", "spread_h1",
             "spread_h2_same_order"]].to_string())
    (bt.BT_DIR / "models").mkdir(exist_ok=True)
    json.dump(saved, open(bt.BT_DIR / "models" / "E_clusters_all.json", "w"))
    return E, n, saved


if __name__ == "__main__":
    main()
