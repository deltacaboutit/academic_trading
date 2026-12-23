"""Agent E, H13/H19: final model for a chosen config.

1. Stitched out-of-sample predictions on Train years 2009-2016 (purged expanding walk-forward), so the
   "Train" rows of every table below are genuinely out of sample (2001-2008 have no prediction).
2. ONE fit on all Train candidates (training rows end 120 trading days before 2017-01-01), predict
   Validation (and Test rows' FEATURES only; Test outcomes are never touched here).
3. Save the model (models/E_<cfg>.pkl) and the fixed thresholds (models/E_<cfg>.json).
4. Save predictions to cache/E_pred_<cfg>.parquet (row = panel row number).

    python -m research.buy_timing.scripts.E_model lgb_base
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts import E_common as C
from research.buy_timing.scripts.E_wf import BASE, CONFIGS, feats_for

MODELS = bt.BT_DIR / "models"


def main(name: str):
    cfg = {**BASE, **CONFIGS[name]}
    feats = feats_for(cfg)
    cal = bt.calendar()
    D = C.load(["row", "date", "dix", "y20", "y60", "y120"] + feats)
    years = D["date"].dt.year.to_numpy()
    dix = D["dix"].to_numpy()
    pred = np.full(len(D), np.nan)
    wf_thr = {}
    for Y in C.WF_YEARS:
        first = np.searchsorted(cal.values, np.datetime64(f"{Y}-01-01"))
        fit = (dix <= first - 1 - C.PURGE)
        pm = years == Y
        model, p = C.fit_predict(D, feats, cfg, fit, pm)
        pred[pm] = p[pm]
        tm = fit & (dix % (C.SUB * 4) == 0)
        ins = model.predict(D.loc[tm, feats].to_numpy(np.float32))
        wf_thr[Y] = {q: float(np.nanpercentile(ins, q)) for q in (80, 90, 95, 97.5, 99)}
        print("wf", Y, flush=True)
    first = np.searchsorted(cal.values, np.datetime64("2017-01-01"))
    fit = dix <= first - 1 - C.PURGE
    pm = D["date"].to_numpy() >= np.datetime64("2017-01-01")
    model, p = C.fit_predict(D, feats, cfg, fit, pm)
    pred[pm] = p[pm]
    tm = fit & (dix % (C.SUB * 4) == 0)
    ins = model.predict(D.loc[tm, feats].to_numpy(np.float32))
    thr = {str(q): float(np.nanpercentile(ins, q)) for q in (80, 90, 95, 97.5, 99)}
    MODELS.mkdir(exist_ok=True)
    pickle.dump({"model": model, "features": feats, "cfg": cfg}, open(MODELS / f"E_{name}.pkl", "wb"))
    json.dump({"config": name, "cfg": cfg, "features": feats,
               "candidate_rule": "dd_60 <= -0.10 or dd_252 <= -0.15",
               "extra_feature": "dvol_rank = percentile rank of log_dvol_20 across all panel stocks on the date",
               "final_fit_rows": "candidate rows dated <= 120 trading days before 2017-01-01, every 5th trading day (dix % 5 == 0)",
               "thresholds_final_model_insample_pct": thr,
               "wf_thresholds": {str(k): v for k, v in wf_thr.items()}},
              open(MODELS / f"E_{name}.json", "w"), indent=1)
    out = pd.DataFrame({"row": D["row"].to_numpy(), "date": D["date"].to_numpy(), "dix": dix, "pred": pred})
    # per-row threshold applicable to that row (walk-forward year's model for Train, final for later)
    for q in (80, 90, 95, 97.5, 99):
        t = np.full(len(D), thr[str(q)])
        for Y, v in wf_thr.items():
            t[years == Y] = v[q]
        out[f"thr{q}"] = t
    out.to_parquet(bt.CACHE / f"E_pred_{name}.parquet", index=False)
    print("saved", name, thr)


if __name__ == "__main__":
    main(sys.argv[1])
