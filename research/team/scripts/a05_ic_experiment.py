"""Agent 5 (data scientist) - research only, touches no production file.

Question: is there ANY predictable signal in the engine's forward-model features
for the next-20-day CROSS-SECTIONAL relative return?

Design (fixed before looking at results; every configuration is reported):
  * Sample: 60 stocks drawn at random (seed 5) from options_data/universe.txt
    (today's S&P 500 members -> survivorship bias, results biased upward).
  * Features: atrade.forward_features.build_features (price/volume + sector/market
    clues, VIX; no options - only 6 months exist). Sector fund = the stock's
    *metadata* sector in price_data/info.csv mapped to its SPDR ETF, so no
    price-derived whole-history sector choice (ACCURACY_REVIEW 9c). The metadata
    is today's classification (mild hindsight, documented).
  * Baseline single factors: 12-1 momentum, 1-month reversal, 60-day volatility
    (low volatility = high score).
  * Target: open(t+21)/open(t+1) - 1 (signal at close t, entry next open, 20
    trading days held), ranked across stocks on each date (relative return).
  * Grid: every 5th trading day (SPY calendar). Features ranked across stocks per
    date to [-0.5, 0.5]; missing -> 0 (the cross-sectional median).
  * Walk-forward: expanding window, yearly steps, test years 2008..2026. A
    training row is used only if its target window ENDS before the test year
    starts (exact purge of ~21 trading days).
  * Models: ridge (alpha = 0.01 * n_train, fixed a priori) and a small
    hand-written gradient-boosted tree model (depth 2, 150 trees, lr 0.05,
    32 bins, min leaf 300, 50% row subsampling), each on two feature sets:
    A = engine features, B = A + the three baseline factors.
  * Metric: rank IC = Spearman correlation between prediction and realised
    forward return across stocks on each test date, averaged; Newey-West (HAC)
    t-stat with 5 lags (dates are 5 days apart, targets 20 days long).
  * Money check: every 4th grid date (non-overlapping 20-day holds) hold the
    top 12 of 60 stocks by score, equal weight, vs. equal weight in all; 0.10%
    per unit traded. Long-only.
Runs on <= 2 cores.  Output: research/team/scripts/out/a05_*.csv/json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("ATRADE_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from atrade import data as D                       # noqa: E402
from atrade import forward_features as FF          # noqa: E402
from atrade import sectors as S                    # noqa: E402
from atrade.cleaning import clean                  # noqa: E402
from atrade.config import DEFAULTS                 # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
H = 20
STEP = 5
N_STOCKS = 60
SEED = 5
SECTOR_MAP = {"Technology": "XLK", "Healthcare": "XLV", "Financial Services": "XLF",
              "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP", "Energy": "XLE",
              "Utilities": "XLU", "Industrials": "XLI", "Basic Materials": "XLB",
              "Real Estate": "XLRE", "Communication Services": "XLC"}
FACTORS = ["f_mom12_1", "f_rev1m", "f_lowvol60"]


def sample_tickers():
    names = [x.strip().upper() for x in (ROOT / "options_data" / "universe.txt").read_text().splitlines() if x.strip()]
    names = [n for n in names if n not in S.SECTOR_ETFS and n not in ("SPY", "QQQ", "IWM")
             and (ROOT / "price_data" / f"{n}.parquet").exists()]
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(sorted(names), N_STOCKS, replace=False).tolist())


def one_stock(t, info, sector_closes, spy, vix):
    raw = D.repo_prices(t)
    if raw is None or len(raw) < 400:
        return None
    df, _, _ = clean(raw, dict(DEFAULTS))
    etf = SECTOR_MAP.get(info.get(t))
    etf_close = sector_closes.get(etf) if etf else None
    sent = {"vix": vix.reindex(df.index).to_numpy(float)}
    f = FF.build_features(df, t, gex=None, sentiment=sent, sector_etf_close=etf_close, market_close=spy)
    c = df["Close"]
    o = df["Open"].to_numpy(float)
    f["f_mom12_1"] = (c.shift(21) / c.shift(252) - 1).to_numpy()
    f["f_rev1m"] = -(c / c.shift(21) - 1).to_numpy()
    f["f_lowvol60"] = -c.pct_change().rolling(60).std().to_numpy()
    n = len(df)
    fwd = np.full(n, np.nan)
    end = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    idx = df.index.values
    ok = np.arange(n) + H + 1 < n
    ii = np.where(ok)[0]
    fwd[ii] = o[ii + H + 1] / o[ii + 1] - 1
    end[ii] = idx[ii + H + 1]
    f["fwd"] = fwd
    f["fwd_end"] = end
    f["ticker"] = t
    f.index.name = "date"
    return f.reset_index()


def build_panel():
    cache = OUT / "a05_panel.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    info = pd.read_csv(ROOT / "price_data" / "info.csv").set_index("ticker")["sector"].to_dict()
    sector_closes = S.load_sector_closes()
    spy = S._close("SPY")
    vix = D.repo_prices("_VIX")["Close"]
    vix.index = pd.DatetimeIndex(vix.index).normalize()
    parts = []
    for i, t in enumerate(sample_tickers()):
        p = one_stock(t, info, sector_closes, spy, vix)
        if p is not None:
            parts.append(p)
        print(f"  {i + 1}/{N_STOCKS} {t}", flush=True)
    panel = pd.concat(parts, ignore_index=True)
    grid = pd.DatetimeIndex(spy.index).normalize()[::STEP]
    panel["date"] = pd.DatetimeIndex(panel["date"]).normalize()
    panel = panel[panel["date"].isin(grid)].reset_index(drop=True)
    panel.to_parquet(cache)
    return panel


def xs_rank(panel, cols):
    g = panel.groupby("date")
    out = pd.DataFrame(index=panel.index)
    for c in cols:
        r = g[c].rank(pct=True)
        cnt = g[c].transform("count")
        out[c] = np.where(cnt >= 2, r - 0.5, np.nan)
    return out.fillna(0.0)


# ------------------------------------------------------------ models -------
def ridge_fit(X, y, alpha):
    Xc = np.c_[np.ones(len(X)), X]
    A = Xc.T @ Xc + alpha * np.diag(np.r_[0.0, np.ones(X.shape[1])])
    return np.linalg.solve(A, Xc.T @ y)


def ridge_pred(w, X):
    return np.c_[np.ones(len(X)), X] @ w


class TinyGBM:
    """Least-squares gradient boosting with depth-2 trees on 32 quantile bins."""

    def __init__(self, n_trees=150, lr=0.05, bins=32, min_leaf=300, subsample=0.5, seed=0):
        self.n_trees, self.lr, self.bins, self.min_leaf, self.sub = n_trees, lr, bins, min_leaf, subsample
        self.rng = np.random.default_rng(seed)

    def _bin(self, X):
        return np.column_stack([np.clip(np.searchsorted(self.edges[j], X[:, j], side="right"), 0, self.bins - 1)
                                for j in range(X.shape[1])]).astype(np.int16)

    def _best_split(self, B, g, rows):
        best = (0.0, None, None)
        gs, n = g[rows].sum(), len(rows)
        for j in range(B.shape[1]):
            b = B[rows, j]
            cs = np.cumsum(np.bincount(b, weights=g[rows], minlength=self.bins))
            cn = np.cumsum(np.bincount(b, minlength=self.bins))
            nl, nr = cn[:-1], n - cn[:-1]
            ok = (nl >= self.min_leaf) & (nr >= self.min_leaf)
            if not ok.any():
                continue
            sl, sr = cs[:-1], gs - cs[:-1]
            gain = np.where(ok, sl ** 2 / np.maximum(nl, 1) + sr ** 2 / np.maximum(nr, 1) - gs ** 2 / n, -np.inf)
            k = int(np.argmax(gain))
            if gain[k] > best[0]:
                best = (gain[k], j, k)
        return best

    def fit(self, X, y):
        self.edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.bins + 1)[1:-1])) for j in range(X.shape[1])]
        B = self._bin(X)
        self.f0 = float(y.mean())
        pred = np.full(len(y), self.f0)
        self.trees = []
        for _ in range(self.n_trees):
            g = y - pred
            rows = np.where(self.rng.random(len(y)) < self.sub)[0]
            _, j, k = self._best_split(B, g, rows)
            if j is None:
                break
            tree = {"j": j, "k": k, "kids": []}
            for side in (B[rows, j] <= k, B[rows, j] > k):
                r2 = rows[side]
                _, j2, k2 = self._best_split(B, g, r2)
                if j2 is None:
                    tree["kids"].append((None, None, g[r2].mean(), g[r2].mean()))
                else:
                    lm = B[r2, j2] <= k2
                    tree["kids"].append((j2, k2, g[r2[lm]].mean(), g[r2[~lm]].mean()))
            self.trees.append(tree)
            pred += self.lr * self._tree_pred(tree, B)
        return self

    @staticmethod
    def _tree_pred(tree, B):
        left = B[:, tree["j"]] <= tree["k"]
        out = np.empty(len(B))
        for side, (j2, k2, vl, vr) in zip((left, ~left), tree["kids"]):
            if j2 is None:
                out[side] = vl
            else:
                out[side] = np.where(B[side, j2] <= k2, vl, vr)
        return out

    def predict(self, X):
        B = self._bin(X)
        p = np.full(len(X), self.f0)
        for t in self.trees:
            p += self.lr * self._tree_pred(t, B)
        return p


# ------------------------------------------------------------ stats --------
def nw_t(x, lags=5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan, n
    e = x - x.mean()
    v = e @ e / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        v += 2 * w * (e[L:] @ e[:-L]) / n
    return float(x.mean() / np.sqrt(v / n)), n


def daily_ic(dates, score, fwd):
    df = pd.DataFrame({"d": dates, "s": score, "y": fwd}).dropna()
    df = df[df.groupby("d")["y"].transform("count") >= 20]
    return df.groupby("d").apply(lambda g: g["s"].rank().corr(g["y"].rank()), include_groups=False)


def portfolio(dates, tick, score, fwd, top=12, cost=0.001):
    df = pd.DataFrame({"d": dates, "t": tick, "s": score, "y": fwd}).dropna()
    ud = np.array(sorted(df["d"].unique()))[::H // STEP]
    rows, prev = [], {}
    for d in ud:
        g = df[df["d"] == d]
        if len(g) < 20:
            continue
        pick = g.nlargest(top, "s")
        w = {t: 1 / top for t in pick["t"]}
        turn = sum(abs(w.get(k, 0) - prev.get(k, 0)) for k in set(w) | set(prev))
        r_p = pick["y"].mean() - cost * turn
        rows.append({"date": d, "port": r_p, "ew": g["y"].mean(), "turnover": turn})
        prev = w
    r = pd.DataFrame(rows)
    r["excess"] = r["port"] - r["ew"]
    return r


def summarize_port(r):
    if r.empty:
        return {}
    ex = r["excess"].to_numpy()
    t, n = nw_t(ex, lags=1)
    ppy = 252 / H
    return {"n_periods": n, "excess_ann_pct": 100 * ex.mean() * ppy, "excess_t": t,
            "port_ann_pct": 100 * r["port"].mean() * ppy, "ew_ann_pct": 100 * r["ew"].mean() * ppy,
            "avg_turnover": float(r["turnover"].mean()), "hit_rate": float((ex > 0).mean())}


def main():
    panel = build_panel()
    feat_cols = [c for c in panel.columns if c not in ("date", "ticker", "fwd", "fwd_end") and c not in FACTORS]
    R = xs_rank(panel, feat_cols + FACTORS)
    # market-wide clues (vix_z, market_trend) are identical across stocks on a date -> constant after ranking
    nonconst = [c for c in feat_cols if R[c].abs().sum() > 0 and panel.groupby("date")[c].nunique().median() > 1]
    dropped = sorted(set(feat_cols) - set(nonconst))
    feat_cols = nonconst
    y_rank = panel.groupby("date")["fwd"].rank(pct=True) - 0.5
    dates = panel["date"].to_numpy()
    fwd = panel["fwd"].to_numpy()
    fwd_end = pd.to_datetime(panel["fwd_end"]).to_numpy()
    sets = {"A_engine": feat_cols, "B_engine+factors": feat_cols + FACTORS}
    preds = {f"{m}_{k}": np.full(len(panel), np.nan) for m in ("ridge", "gbm") for k in sets}
    gbm_imp = {}
    for yr in range(2008, 2027):
        start = np.datetime64(f"{yr}-01-01")
        stop = np.datetime64(f"{yr + 1}-01-01")
        tr = (fwd_end < start) & np.isfinite(y_rank.to_numpy()) & ~pd.isna(fwd_end)
        te = (dates >= start) & (dates < stop)
        if te.sum() == 0:
            continue
        ytr = y_rank.to_numpy()[tr]
        for k, cols in sets.items():
            Xtr, Xte = R.loc[tr, cols].to_numpy(), R.loc[te, cols].to_numpy()
            w = ridge_fit(Xtr, ytr, 0.01 * len(ytr))
            preds[f"ridge_{k}"][te] = ridge_pred(w, Xte)
            g = TinyGBM(seed=yr).fit(Xtr, ytr)
            preds[f"gbm_{k}"][te] = g.predict(Xte)
            if yr == 2026:
                cnt = pd.Series([cols[t["j"]] for t in g.trees]).value_counts()
                gbm_imp[k] = cnt.head(8).to_dict()
                gbm_imp[k + "_ridge_coef"] = dict(sorted(zip(cols, np.round(w[1:], 4)), key=lambda x: -abs(x[1]))[:8])
        print(f"fold {yr}: train {tr.sum()} test {te.sum()}", flush=True)

    scores = dict(preds)
    for f in FACTORS:
        scores[f] = R[f].to_numpy()
    single = {c: R[c].to_numpy() for c in feat_cols}

    periods = {"WF_2008_2026": (np.datetime64("2008-01-01"), np.datetime64("2027-01-01")),
               "Test_2021-07_end": (np.datetime64("2021-07-01"), np.datetime64("2027-01-01")),
               "2008_2016": (np.datetime64("2008-01-01"), np.datetime64("2017-01-01")),
               "2017_2021-06": (np.datetime64("2017-01-01"), np.datetime64("2021-07-01"))}
    rows = []
    port_rows = []
    for name, sc in list(scores.items()) + [(f"single:{c}", v) for c, v in single.items()]:
        for pn, (a, b) in periods.items():
            m = (dates >= a) & (dates < b) & np.isfinite(sc)
            ic = daily_ic(dates[m], sc[m], fwd[m])
            t, n = nw_t(ic.to_numpy(), 5)
            rows.append({"score": name, "period": pn, "mean_ic": float(ic.mean()), "ic_sd": float(ic.std()),
                         "hac_t": t, "n_dates": n, "share_pos": float((ic > 0).mean())})
            if not name.startswith("single:"):
                pr = portfolio(dates[m], panel["ticker"].to_numpy()[m], sc[m], fwd[m])
                port_rows.append({"score": name, "period": pn, **summarize_port(pr)})
    ic_tab = pd.DataFrame(rows)
    from scipy import stats as sst
    ic_tab["p_two_sided"] = 2 * sst.norm.sf(ic_tab["hac_t"].abs())
    wf = ic_tab["period"] == "WF_2008_2026"
    from atrade.edge_stats import holm
    ic_tab.loc[wf, "holm_p_all_configs"] = holm(ic_tab.loc[wf, "p_two_sided"].to_numpy())
    ic_tab.to_csv(OUT / "a05_ic_table.csv", index=False)
    pt = pd.DataFrame(port_rows)
    pt.to_csv(OUT / "a05_portfolio_table.csv", index=False)
    meta = {"n_stocks": int(panel["ticker"].nunique()), "tickers": sorted(panel["ticker"].unique().tolist()),
            "n_rows": int(len(panel)), "features_used": feat_cols, "dropped_constant_xs": dropped,
            "n_configs_scored": int(ic_tab.loc[wf, "score"].nunique()),
            "n_model_configs": len(preds), "gbm_split_counts_2026_fold": gbm_imp}
    (OUT / "a05_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    pd.set_option("display.width", 200)
    print(ic_tab[~ic_tab["score"].str.startswith("single:")].round(4).to_string())
    print(ic_tab[wf & ic_tab["score"].str.startswith("single:")].sort_values("mean_ic").round(4).to_string())
    print(pt.round(3).to_string())
    print(json.dumps(meta, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
