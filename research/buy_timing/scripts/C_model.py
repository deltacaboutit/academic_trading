"""Agent C: predictive model for the relative-strength bottom type.

Universe ("RS-bottom type" rows): the stock is below its 200-day average (absolute weakness) while its
market or sector is in a correction (SPY or sector ETF >= 10% below its 252-day high), and it is
holding up relative to its sector (within-sector rank of 20-day relative return >= 0.5 AND rank of
return since the sector peak >= 0.5).

Model: LightGBM regression (1 thread) of 60-day alpha_dd (fwd_ret_60 - fwd_dbase_60: target only)
on point-in-time features. Honest Train-period predictions come from expanding-window refits by
calendar year (fit on years < y with a 120-trading-day purge, predict year y, 2006-2016). The
Validation predictions come from one fit on all of Train (purged). Signal = prediction above the
80th percentile of the out-of-sample Train-period predictions (a fixed number). Also a ridge
(linear) version as a check.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from research.buy_timing.lib import bt
from research.buy_timing.scripts.C_common import load, run, RES

FEATS = ["rel_spy_20", "rel_spy_60", "rel_sec_20", "rel_sec_60", "rs_chg_10", "beta_60", "downcap_60",
         "dd_60", "dd_252", "dd_rel_252", "dist_sma200_atr", "dist_sma50_atr", "rvol_60", "ret_20",
         "ret_60", "ret_252", "spy_dd_252", "vix_pct_252", "breadth_a50", "sector_a50",
         "rsi_14", "vol_z50", "updown_vol_20", "cmf_20", "atr_pct", "spy_ret_20"]
CFE = ["sec_dd_252", "rel_spy_peak", "rel_sec_peak", "cap_spy_peak", "sec_ret_60", "sec_share_60",
       "rk_rel_spy_peak", "rk_rel_sec_peak", "rk_sec20", "rk_sec20_l10", "rk_spy20", "rk_dvol", "rk_dd252"]
P = load(["sector", "tix"] + FEATS)
O = bt._outcomes()
y = (O["fwd_ret_60"] - O["fwd_dbase_60"]).to_numpy(np.float32)
U = ((P["dist_sma200_atr"] < 0) & ((P["spy_dd_252"] <= -0.10) | (P["sec_dd_252"] <= -0.10))
     & (P["rk_sec20"] >= 0.5) & (P["rk_rel_sec_peak"] >= 0.5)).to_numpy()
X = P[FEATS + CFE].to_numpy(np.float32)
dates = P["date"].to_numpy()
cal = bt.calendar()
year = P["date"].dt.year.to_numpy()


def purge_end(first_day):
    """Last date whose 60-day... we purge 120 trading days before first_day (uniform, as bt)."""
    b = np.searchsorted(cal.values, np.datetime64(first_day))
    return cal[max(0, b - 1 - bt.PURGE_DAYS)]


def fit_lgb(m):
    ok = m & ~np.isnan(y)
    # subsample every 3rd eligible row to save time/memory and reduce overlap
    ii = np.flatnonzero(ok)[::3]
    mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=400,
                            subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                            num_threads=1, verbose=-1)
    mdl.fit(X[ii], y[ii])
    return mdl


def fit_ridge(m):
    ok = m & ~np.isnan(y)
    ii = np.flatnonzero(ok)[::3]
    Z = X[ii]
    mu = np.nanmean(Z, 0)
    sd = np.nanstd(Z, 0) + 1e-9
    Zs = np.nan_to_num((Z - mu) / sd)
    r = Ridge(alpha=100.0).fit(Zs, np.clip(y[ii], -1, 1))
    return lambda A: r.predict(np.nan_to_num((A - mu) / sd))


def oos_predictions(kind):
    pred = np.full(len(P), np.nan, np.float32)
    for yr in range(2006, 2017):
        end = purge_end(f"{yr}-01-01")
        tr = U & (dates <= np.datetime64(end))
        te = U & (year == yr)
        f = fit_lgb(tr).predict if kind == "lgb" else fit_ridge(tr)
        pred[te] = f(X[te])
        print(kind, yr, int(tr.sum()), int(te.sum()), flush=True)
    end = purge_end("2017-01-01")
    tr = U & (dates <= np.datetime64(end))
    mdl = fit_lgb(tr) if kind == "lgb" else None
    f = mdl.predict if kind == "lgb" else fit_ridge(tr)
    va = U & (dates >= np.datetime64("2017-01-01")) & (dates <= np.datetime64("2021-06-30"))
    pred[va] = f(X[va])
    if kind == "lgb":
        imp = pd.Series(mdl.feature_importances_, index=FEATS + CFE).sort_values(ascending=False)
        imp.to_csv(RES / "model_lgb_importance.csv")
        print(imp.head(15).to_string())
    return pred


if __name__ == "__main__":
    print("RS-type rows:", int(U.sum()), "Train:", int((U & (year <= 2016)).sum()))
    run(U, "C_RSB_type_all", "RSB_model", note="RS-bottom type universe, no model")
    for kind in ("lgb", "ridge"):
        pred = oos_predictions(kind)
        tr_oos = pred[U & (year >= 2006) & (year <= 2016)]
        cut = float(np.nanquantile(tr_oos, 0.8))
        print(kind, "cutoff (80th pct of OOS Train preds):", cut)
        np.save(RES / f"model_{kind}_pred.npy", pred)
        sig = U & (pred >= cut)
        run(sig, f"C_RSB_{kind}_top20", "RSB_model", note=f"cut={cut:.5f}; OOS-by-year Train preds from 2006")
        bot = U & (pred <= float(np.nanquantile(tr_oos, 0.2)))
        run(bot, f"C_RSB_{kind}_bottom20", "RSB_model", note="bottom quintile of predictions (control)")
