"""Agent E shared helpers: load the candidate set, purged expanding walk-forward, models."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.E_data import OUT, features

TRAIN_END = pd.Timestamp("2016-12-31")
VAL_START, VAL_END = pd.Timestamp("2017-01-01"), pd.Timestamp("2021-06-30")
PURGE = 120           # trading days dropped from the end of every training window (>= longest target)
WF_YEARS = list(range(2009, 2017))
SUB = 5               # fit on every 5th trading day (memory + overlap)

MARKET = ["spy_dd_252", "spy_above_200", "spy_ret_20", "spy_rvol_20", "vix", "vix_pct_252", "vix_chg_5",
          "vix_rel_50", "vix_term", "baa10y", "baa10y_chg_20", "t10y2y", "breadth_a50", "breadth_a200",
          "breadth_nhnl", "breadth_ad_10"]


def load(cols=None) -> pd.DataFrame:
    D = pd.read_parquet(OUT, columns=cols)
    return D


def winsor(y, lo, hi):
    return np.clip(y, lo, hi)


def make_model(cfg: dict):
    kind = cfg.get("kind", "lgbm")
    if kind == "lgbm":
        import lightgbm as lgb
        p = dict(objective=cfg.get("objective", "regression"), learning_rate=cfg.get("lr", 0.03),
                 n_estimators=cfg.get("n_est", 300), num_leaves=cfg.get("leaves", 15),
                 min_child_samples=cfg.get("mcs", 1000), subsample=0.5, subsample_freq=1,
                 colsample_bytree=0.7, reg_lambda=1.0, n_jobs=2, verbose=-1, random_state=cfg.get("seed", 0))
        if cfg.get("objective") == "huber":
            p["alpha"] = 0.15
        return lgb.LGBMRegressor(**p)
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=cfg.get("alpha", 100.0)))
    if kind == "knn":
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             KNeighborsRegressor(n_neighbors=cfg.get("k", 200), weights="uniform", n_jobs=2))
    raise ValueError(kind)


def target(D: pd.DataFrame, cfg: dict, train_mask: np.ndarray) -> np.ndarray:
    y = D[cfg.get("y", "y60")].to_numpy(float)
    t = cfg.get("target", "clip")
    if t == "clip":
        lo, hi = np.nanpercentile(y[train_mask], [1, 99])
        return winsor(y, lo, hi)
    if t == "rank":   # cross-sectional percentile within the date (WHICH dips only)
        return D.assign(_y=y).groupby("dix")["_y"].rank(pct=True).to_numpy() - 0.5
    if t == "sign":
        return (y > 0).astype(float) - 0.5
    raise ValueError(t)


def fit_predict(D: pd.DataFrame, feats: list[str], cfg: dict, fit_mask: np.ndarray, pred_mask: np.ndarray):
    """Fit on fit_mask rows (subsampled every SUB-th trading day, target non-missing), predict pred_mask."""
    y = target(D, cfg, fit_mask)
    m = fit_mask & (D["dix"].to_numpy() % SUB == 0) & ~np.isnan(y)
    model = make_model(cfg)
    X = D.loc[m, feats].to_numpy(np.float32)
    if cfg.get("kind") == "knn" and m.sum() > cfg.get("knn_max", 60000):     # keep kNN tractable
        idx = np.flatnonzero(m)
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(idx), cfg.get("knn_max", 60000), replace=False))
        X, yy = X[keep], y[idx[keep]]
    else:
        yy = y[m]
    model.fit(X, yy)
    pred = np.full(len(D), np.nan)
    if pred_mask.any():
        pred[pred_mask] = model.predict(D.loc[pred_mask, feats].to_numpy(np.float32))
    return model, pred


def fold_metrics(D: pd.DataFrame, pred: np.ndarray, mask: np.ndarray, thr: float | None = None) -> dict:
    T = pd.DataFrame({"dix": D["dix"].to_numpy()[mask], "p": pred[mask], "y": D["y60"].to_numpy()[mask]}).dropna()
    T = T[T["dix"] % 1 == 0]
    ic = T.groupby("dix").apply(lambda g: g["p"].rank().corr(g["y"].rank()) if len(g) >= 10 else np.nan,
                                include_groups=False).dropna()
    T["q"] = T.groupby("dix")["p"].rank(pct=True)
    top = T[T["q"] > 0.9]["y"].mean()
    bot = T[T["q"] <= 0.1]["y"].mean()
    res = {"ic": ic.mean(), "ic_t": ic.mean() / ic.std() * np.sqrt(len(ic) / 60) if len(ic) > 2 else np.nan,
           "top10_y": top, "bot10_y": bot, "all_y": T["y"].mean(), "n": len(T)}
    if thr is not None:
        s = T["p"] > thr
        res.update({"thr_y": T.loc[s, "y"].mean(), "thr_share": s.mean()})
    return res
