"""Agent A: predictive model for the CAPITULATION bottom type (fit on Train only, judged on Validation).

Candidate universe (a stock is in a dip and short-term oversold):  dd_60 <= -10%  AND  rsi_2 < 10.
Two small linear models on standardised features (scaler + coefficients fitted on Train rows dated
2001-10..2016-06, every row):
  * RIDGE  : target = alpha_dd_60 (fwd_ret_60 - same-year same-dd_252-bucket mean), winsorised 1/99%.
  * LOGIT  : target = "good capitulation entry" = alpha_dd_60 > 0 AND fwd_mae_20 > -5%
             (paid off beyond depth without first sinking more than 5%).
Features: stock exhaustion (A_drop5_atr, A_drop1_atr, log A_vrel_max5, A_dvol5, A_rng_max5, A_gap_min5,
A_cpos, A_lo_age20, A_cl_age20, A_rv10_rel_max20, A_rvspike20, A_idio5_atr, A_ret5_xs, rel_sec_20,
dd_252, dd_60, rsi_2, bb_z20) + market (breadth_a50, breadth_ad_10, vix_pct_252, sector_a50) + 4 interactions
with the washout dummy W = breadth_a50 < 0.25 (W, W*log vrel, W*idio, W*lo_age20). log_dvol_20 (size /
liquidity) is deliberately EXCLUDED: in a today's-S&P-500 universe "small then" mostly means "grew into
the index later", a survivorship artefact. Missing values -> Train median.
Signal = score above the Train 80th / 90th percentile of the candidate universe (thresholds frozen on Train).
Outputs: results/A_model_coefs.csv, results/A_model_scores.parquet (row-aligned, only used for evaluation),
results/A_variants.csv rows (group MODEL).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

from research.buy_timing.lib import bt
from research.buy_timing.scripts.A_common import load, split_of

PC = ["tix", "dd_60", "dd_252", "rsi_2", "bb_z20", "rel_sec_20", "breadth_a50", "breadth_ad_10",
      "vix_pct_252", "sector_a50"]
AC = ["A_drop5_atr", "A_drop1_atr", "A_vrel_max5", "A_dvol5", "A_rng_max5", "A_gap_min5", "A_cpos",
      "A_lo_age20", "A_cl_age20", "A_rv10_rel_max20", "A_rvspike20", "A_idio5_atr", "A_ret5_xs"]


def design(P: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=P.index)
    for c in AC + PC[1:]:
        X[c] = P[c].astype(float)
    X["A_vrel_max5"] = np.log(X["A_vrel_max5"].clip(lower=0.05))
    W = (P["breadth_a50"] < 0.25).astype(float)
    X["W"] = W
    X["W_x_lvrel"] = W * X["A_vrel_max5"]
    X["W_x_idio"] = W * X["A_idio5_atr"]
    X["W_x_loage"] = W * X["A_lo_age20"]
    return X


def main():
    P = load(AC, PC)
    O = bt._outcomes()
    lab = split_of(P["date"])
    cand = (P["dd_60"].to_numpy() <= -0.10) & (P["rsi_2"].to_numpy() < 10)
    ad = (O["fwd_ret_60"] - O["fwd_dbase_60"]).to_numpy()
    good = ((ad > 0) & (O["fwd_mae_20"].to_numpy() > -0.05)).astype(float)
    X = design(P)
    tr = cand & (lab == "Train") & ~np.isnan(ad)
    va = cand & (lab == "Validation") & ~np.isnan(ad)
    med = X[tr].median()
    Xf = X.fillna(med)
    mu, sd = Xf[tr].mean(), Xf[tr].std().replace(0, 1)
    Z = ((Xf - mu) / sd).to_numpy()
    lo, hi = np.nanpercentile(ad[tr], [1, 99])
    y = np.clip(ad, lo, hi)
    ridge = Ridge(alpha=100.0).fit(Z[tr], y[tr])
    logit = LogisticRegression(C=0.1, max_iter=500).fit(Z[tr], good[tr])
    coefs = pd.DataFrame({"feature": X.columns, "ridge_coef_per_sd": ridge.coef_, "logit_coef_per_sd": logit.coef_[0]})
    coefs.to_csv(bt.RESULTS / "A_model_coefs.csv", index=False, float_format="%.5f")
    print(coefs.round(4).to_string())
    s_r = np.full(len(P), np.nan); s_l = np.full(len(P), np.nan)
    s_r[cand] = ridge.predict(Z[cand]); s_l[cand] = logit.predict_proba(Z[cand])[:, 1]
    for nm, s, tgt in (("ridge", s_r, ad), ("logit", s_l, good)):
        for part, m in (("Train", tr), ("Validation", va)):
            ic = spearmanr(s[m], ad[m]).correlation
            auc = roc_auc_score(good[m], s[m])
            print(f"{nm} {part}: rank IC vs alpha_dd_60 = {ic:+.3f}, AUC(good entry) = {auc:.3f}, n={m.sum()}")
    pd.DataFrame({"score_ridge": s_r.astype("float32"), "score_logit": s_l.astype("float32")}).to_parquet(
        bt.RESULTS / "A_model_scores.parquet")
    parts = []
    for nm, s in (("ridge", s_r), ("logit", s_l)):
        for q in (80, 90):
            th = np.nanpercentile(s[tr], q)
            m = cand & (s >= th)
            name = f"MODEL_{nm}_top{100 - q}pct"
            t = bt.evaluate(m, name)
            t.insert(1, "group", "MODEL")
            parts.append(t)
            print(name, f"threshold={th:.5f}")
        mw = cand & (s >= np.nanpercentile(s[tr], 80)) & (P["breadth_a50"].to_numpy() >= 0.25)
        t = bt.evaluate(mw, f"MODEL_{nm}_top20pct_nowash"); t.insert(1, "group", "MODEL"); parts.append(t)
    t = bt.evaluate(cand, "MODEL_candidate_universe"); t.insert(1, "group", "MODEL"); parts.append(t)
    T = pd.concat(parts, ignore_index=True)
    old = pd.read_csv(bt.RESULTS / "A_variants.csv")
    old = pd.concat([old[~old["name"].isin(T["name"])], T], ignore_index=True)
    old.to_csv(bt.RESULTS / "A_variants.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
