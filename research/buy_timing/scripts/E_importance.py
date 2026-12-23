"""Agent E: what drives the lgb_nosize model.

1. Permutation importance, OUT OF SAMPLE: walk-forward fold models for 2013..2016 (purged), each
   feature shuffled within the predicted year; drop in mean daily rank IC vs alpha_dd_60.
2. Mean |TreeSHAP| contribution (LightGBM pred_contrib) of the final Train model on Train rows.
3. A depth-3 surrogate tree fitted to the final model's predictions on Train rows (describes the
   model's main interactions in readable if/then form; it is not a new model).

    python -m research.buy_timing.scripts.E_importance
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text

from research.buy_timing.lib import bt
from research.buy_timing.scripts import E_common as C
from research.buy_timing.scripts.E_wf import BASE, CONFIGS, feats_for


def daily_ic(dix, p, y):
    T = pd.DataFrame({"d": dix, "p": p, "y": y}).dropna()
    r = T.groupby("d")[["p", "y"]].rank()
    return r.assign(d=T["d"]).groupby("d").corr().xs("p", level=1)["y"].mean()


def main(name="lgb_nosize"):
    cfg = {**BASE, **CONFIGS[name]}
    feats = feats_for(cfg)
    cal = bt.calendar()
    D = C.load(["date", "dix", "y60"] + feats)
    D = D[D["date"] <= C.TRAIN_END].reset_index(drop=True)
    years, dix = D["date"].dt.year.to_numpy(), D["dix"].to_numpy()
    rng = np.random.default_rng(0)
    imp = {f: [] for f in feats}
    for Y in (2013, 2014, 2015, 2016):
        first = np.searchsorted(cal.values, np.datetime64(f"{Y}-01-01"))
        fit = dix <= first - 1 - C.PURGE
        pm = (years == Y) & (dix % 2 == 0)
        model, _ = C.fit_predict(D, feats, cfg, fit, np.zeros(len(D), bool))
        X = D.loc[pm, feats].to_numpy(np.float32)
        y, dd = D.loc[pm, "y60"].to_numpy(), dix[pm]
        base = daily_ic(dd, model.predict(X), y)
        for j, f in enumerate(feats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            imp[f].append(base - daily_ic(dd, model.predict(Xp), y))
        print("perm", Y, f"base IC {base:.4f}", flush=True)
    m = pickle.load(open(bt.BT_DIR / "models" / f"E_{name}.pkl", "rb"))["model"]
    S = D[(dix % 10 == 0)]
    Xs = S[feats].to_numpy(np.float32)
    contrib = m.predict(Xs, pred_contrib=True)[:, :-1]
    R = pd.DataFrame({"feature": feats, "perm_ic_drop": [np.mean(imp[f]) for f in feats],
                      "perm_years_pos": [np.mean(np.array(imp[f]) > 0) for f in feats],
                      "mean_abs_shap": np.abs(contrib).mean(0),
                      "shap_corr_with_value": [pd.Series(contrib[:, j]).corr(pd.Series(Xs[:, j]), method="spearman")
                                               for j in range(len(feats))]})
    R = R.sort_values("perm_ic_drop", ascending=False)
    R.to_csv(bt.RESULTS / f"E_importance_{name}.csv", index=False, float_format="%.5f")
    print(R.head(25).round(4).to_string())
    top = R["feature"].head(12).tolist()
    pred = m.predict(Xs)
    sur = DecisionTreeRegressor(max_depth=3, min_samples_leaf=2000).fit(S[top].fillna(S[top].median()), pred)
    txt = export_text(sur, feature_names=top, decimals=3)
    print(txt)
    open(bt.RESULTS / f"E_surrogate_{name}.txt", "w").write(txt)


if __name__ == "__main__":
    main()
