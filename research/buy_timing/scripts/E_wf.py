"""Agent E, H13/H19: purged expanding-window walk-forward on Train years 2009..2016.

For each config and year Y: fit on candidate rows dated <= (first trading day of Y) - 1 - PURGE,
every SUB-th trading day; predict every candidate row of year Y. Metrics: mean daily rank IC
vs alpha_dd_60, mean alpha_dd_60 of the daily top / bottom decile, and of rows above a GLOBAL
threshold = 90th percentile of the model's predictions on its own training rows.

    python -m research.buy_timing.scripts.E_wf [config_names...]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts import E_common as C

BASE = dict(kind="lgbm", target="clip", lr=0.03, n_est=300, leaves=15, mcs=1000)
CONFIGS = {
    "lgb_base": {},
    "lgb_leaves7": dict(leaves=7),
    "lgb_leaves31": dict(leaves=31),
    "lgb_leaves63": dict(leaves=63, mcs=500),
    "lgb_mcs200": dict(mcs=200),
    "lgb_mcs3000": dict(mcs=3000),
    "lgb_nest150": dict(n_est=150),
    "lgb_nest600": dict(n_est=600),
    "lgb_huber": dict(objective="huber"),
    "lgb_rank": dict(target="rank"),
    "lgb_sign": dict(target="sign"),
    "lgb_nomarket": dict(feats="nomarket"),
    "lgb_marketonly": dict(feats="marketonly"),
    "ridge": dict(kind="ridge", alpha=100.0),
    "knn50": dict(kind="knn", k=50, feats="knn"),
    "knn200": dict(kind="knn", k=200, feats="knn"),
    "knn1000": dict(kind="knn", k=1000, feats="knn"),
    "lgb_y120": dict(y="y120"),
    "lgb_y20": dict(y="y20"),
    # added after the single-feature IC check showed dvol_rank (liquidity/size) is the top feature with a
    # negative sign in 15/15 Train years: inside today's S&P 500, the small names of the past are the
    # future index joiners (survivorship), so size is excluded from every model below.
    "lgb_nosize": dict(feats="nosize"),
    "lgb_nosize_rank": dict(feats="nosize", target="rank"),
    "lgb_nosize_leaves31": dict(feats="nosize", leaves=31),
    "ridge_nosize": dict(kind="ridge", alpha=100.0, feats="nosize"),
    "lgb_nosize_nomarket": dict(feats="nosize_nomarket"),
}
# kNN analog space: a compact, interpretable description of the setup (depth, speed, volatility,
# volume, location, market context); chosen a priori, not by search.
KNN_FEATS = ["dd_60", "dd_252", "ret_5", "ret_20", "rsi_14", "rvol_20", "vol_ratio_10_60", "vol_z50",
             "updown_vol_20", "dist_sma200_atr", "rel_sec_20", "days_since_252h", "vix_pct_252",
             "spy_dd_252", "breadth_a50"]


def feats_for(cfg):
    allf = C.features()
    f = cfg.get("feats", "all")
    if f == "all":
        return allf
    if f == "nosize":
        return [x for x in allf if x != "dvol_rank"]
    if f == "nosize_nomarket":
        return [x for x in allf if x != "dvol_rank" and x not in C.MARKET]
    if f == "nomarket":
        return [x for x in allf if x not in C.MARKET]
    if f == "marketonly":
        return C.MARKET + ["dd_60", "dd_252"]
    if f == "knn":
        return KNN_FEATS
    raise ValueError(f)


def run(name, D, cal):
    cfg = {**BASE, **CONFIGS[name]}
    feats = feats_for(cfg)
    years = D["date"].dt.year.to_numpy()
    dix = D["dix"].to_numpy()
    rows = []
    for Y in C.WF_YEARS:
        first = np.searchsorted(cal.values, np.datetime64(f"{Y}-01-01"))
        fit = dix <= first - 1 - C.PURGE
        pm = years == Y
        model, pred = C.fit_predict(D, feats, cfg, fit, pm)
        # global threshold from in-sample predictions on (subsampled) training rows
        tm = fit & (dix % (C.SUB * 4) == 0)
        thr = float(np.nanpercentile(model.predict(D.loc[tm, feats].to_numpy(np.float32)), 90))
        r = C.fold_metrics(D, pred, pm, thr)
        rows.append({"config": name, "year": Y, **r})
    return pd.DataFrame(rows)


def main(names):
    cal = bt.calendar()
    cols = ["date", "dix", "y60"] + list(dict.fromkeys(C.features() + ["y20", "y120"]))
    D = C.load(cols)
    D = D[D["date"] <= C.TRAIN_END].reset_index(drop=True)
    outp = bt.RESULTS / "E_wf_folds.csv"
    old = pd.read_csv(outp) if outp.exists() else pd.DataFrame()
    for n in names:
        t0 = time.time()
        R = run(n, D, cal)
        old = pd.concat([old[old.get("config", pd.Series(dtype=str)) != n] if len(old) else old, R])
        old.to_csv(outp, index=False, float_format="%.5f")
        s = R.mean(numeric_only=True)
        print(f"{n:16s} IC {s.ic:+.4f} (yrs+ {int((R.ic > 0).sum())}/8)  top10 {s.top10_y:+.4f}  "
              f"bot10 {s.bot10_y:+.4f}  all {s.all_y:+.4f}  thr {s.thr_y:+.4f} share {s.thr_share:.2f}  "
              f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CONFIGS))
