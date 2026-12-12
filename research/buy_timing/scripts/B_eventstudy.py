"""Agent B -- Experiment 1 (descriptive) + feature screen (Train only).

(a) Event study around EVENTUAL 60-day closing lows (look-ahead label lab_low60: the close is the
    lowest of t-60..t+60) that occur in a real decline (dd_252 <= -20% on the low day). Description
    only: the label uses the future, so nothing here is a tradable signal.
(b) Causal screen: within the candidate-setup universe (dd_252 <= -15% and close below SMA50) on
    Train dates, month-end cross-sections, Fama-MacBeth regressions of alpha_dd_60 (fwd_ret_60 minus
    the same-year, same-depth-bucket average) on each buying-pressure feature, alone and with
    controls for short-term reversal and depth (ret_5, ret_20, dd_60, dd_252, rvol_20).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.B_common import RES, load_custom

FEATS = ["downvol_chg_20", "downvol_slope_20", "updown_vol_20", "updown_vol_10", "cmf_20", "ad_chg_20",
         "ad_div_20", "obv_slope_20", "clv", "vol_z50", "rs_chg_10", "rel_sec_20", "rel_spy_20",
         "vol_ratio_10_60", "avwap_low60_atr", "dist_sma50_atr", "higher_low", "dist_swing_low_atr",
         "rsi_14", "ret_20"]
CFEATS = ["downvol_rel_10", "upvol_rel_10", "upvol_chg_20", "tr_ratio_10_60", "ll_ad_div", "ll_obv_div",
          "dist_swing_high_atr", "lab_low60"]
CONTROLS = ["ret_5", "ret_20", "dd_60", "dd_252", "rvol_20"]


def event_study(P: pd.DataFrame):
    tix = P["tix"].to_numpy()
    lab = (P["lab_low60"].to_numpy() > 0.5) & (P["dd_252"].to_numpy() <= -0.20) & \
          (P["date"].to_numpy() <= np.datetime64("2016-12-31")) & (P["date"].to_numpy() >= np.datetime64("2002-06-01"))
    ev = np.flatnonzero(lab)
    print("events (eventual 60d lows in >=20% drawdowns, Train):", len(ev))
    cols = ["downvol_chg_20", "downvol_rel_10", "upvol_rel_10", "updown_vol_10", "cmf_20", "ad_div_20",
            "obv_slope_20", "rs_chg_10", "rel_sec_20", "vol_ratio_10_60", "tr_ratio_10_60", "vol_z50",
            "dist_sma50_atr", "avwap_low60_atr"]
    offs = [-40, -30, -20, -15, -10, -5, -3, -1, 0, 1, 3, 5, 10, 20]
    n = len(P)
    rows = []
    for k in offs:
        j = ev + k
        ok = (j >= 0) & (j < n)
        j = j[ok]
        same = tix[j] == tix[ev[ok]] + k
        j = j[same]
        rows.append({"offset": k, **{c: float(np.nanmean(P[c].to_numpy()[j])) for c in cols}})
    E = pd.DataFrame(rows).set_index("offset")
    # reference: all Train rows in the setup universe (dd_252 <= -20%, below SMA50)
    ref = (P["dd_252"] <= -0.20) & (P["dist_sma50_atr"] < 0) & (P["date"] <= "2016-12-31")
    E.loc["ref_setup"] = [float(np.nanmean(P.loc[ref, c])) for c in cols]
    E.loc["ref_all"] = [float(np.nanmean(P.loc[P["date"] <= "2016-12-31", c])) for c in cols]
    E.to_csv(RES / "event_study_low60.csv", float_format="%.4f")
    print(E.round(3).T.to_string())
    return E


def fama_macbeth(P: pd.DataFrame, y: np.ndarray):
    d = P["date"]
    setup = (P["dd_252"] <= -0.15) & (P["dist_sma50_atr"] < 0) & (d <= "2016-08-01") & (d >= "2002-01-01")
    me = d.dt.to_period("M")
    last = d.groupby(me).transform("max")
    m = setup & (d == last) & ~np.isnan(y)
    S = P.loc[m].copy()
    S["y"] = y[m.to_numpy()]
    S["month"] = me[m]
    print("FM sample rows", len(S), "months", S["month"].nunique())
    out = []
    feats = [f for f in FEATS + CFEATS if f != "lab_low60" and f not in CONTROLS]
    for f in feats:
        for ctrl in (False, True):
            X_cols = [f] + (CONTROLS if ctrl else [])
            coefs = []
            for _, g in S.groupby("month"):
                g = g[X_cols + ["y"]].dropna()
                if len(g) < 25:
                    continue
                X = g[X_cols].to_numpy(float)
                X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
                X = np.column_stack([np.ones(len(X)), X])
                b = np.linalg.lstsq(X, g["y"].to_numpy(float), rcond=None)[0]
                coefs.append(b[1])
            c = np.array(coefs)
            out.append({"feature": f, "controls": ctrl, "months": len(c), "coef_per_sd": c.mean(),
                        "t_nw": bt.nw_tstat(c, 3)})
    F = pd.DataFrame(out)
    F.to_csv(RES / "fm_screen_alpha_dd60_train.csv", index=False, float_format="%.5f")
    print(F.pivot(index="feature", columns="controls", values=["coef_per_sd", "t_nw"]).round(4).to_string())
    return F


def quintiles(P, y):
    d = P["date"]
    setup = (P["dd_252"] <= -0.15) & (P["dist_sma50_atr"] < 0) & (d <= "2016-08-01")
    rows = []
    mon = d.dt.to_period("M")
    for f in ["downvol_chg_20", "updown_vol_20", "cmf_20", "ad_div_20", "upvol_rel_10", "downvol_rel_10",
              "rs_chg_10", "vol_ratio_10_60", "tr_ratio_10_60", "clv"]:
        x = P[f].where(setup)
        q = x.groupby(d).rank(pct=True)          # cross-sectional quintile per day (causal)
        qq = np.ceil(q * 5).clip(1, 5)
        for k in range(1, 6):
            mm = (qq == k).to_numpy() & ~np.isnan(y)
            mser = pd.Series(y[mm]).groupby(mon[mm].to_numpy()).mean()
            rows.append({"feature": f, "quintile": k, "n": int(mm.sum()), "alpha_dd60": mser.mean(),
                         "t": bt.nw_tstat(mser.to_numpy(), 4)})
    Q = pd.DataFrame(rows)
    Q.to_csv(RES / "quintiles_alpha_dd60_train.csv", index=False, float_format="%.5f")
    print(Q.pivot(index="feature", columns="quintile", values="alpha_dd60").round(4).to_string())


def main():
    P = bt.load_panel(["tix"] + FEATS + [c for c in CONTROLS if c not in FEATS] + ["dd_252"])
    C = load_custom(CFEATS)
    for c in CFEATS:
        P[c] = C[c].to_numpy()
    del C
    event_study(P)
    out = bt._outcomes()
    y = (out["fwd_ret_60"] - out["fwd_dbase_60"]).to_numpy(float)
    fama_macbeth(P, y)
    quintiles(P, y)


if __name__ == "__main__":
    main()
