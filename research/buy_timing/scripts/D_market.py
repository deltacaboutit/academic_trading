"""Agent D step 2 (survivorship-free): forward SPY / QQQ / IWM / sector-ETF returns conditional on the
same causal regime states. Benchmark = the average over ALL trading days of the same split (not the
same calendar year, see the bias note in D_regime.md). NW t-stat (lags = h) of the difference, from an
OLS of the forward return on a 0/1 regime dummy over all split days."""
import math
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import D_common as C

SECT = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]  # full-history SPDRs
SPLITS = {"Train": ("2001-10-01", "2016-12-31"), "Validation": ("2017-01-01", "2021-06-30")}
PURGE = 120


def nw_diff(y, d, lags):
    """OLS y = a + b d ; return b and its Newey-West t."""
    ok = ~np.isnan(y)
    y, d = y[ok], d[ok].astype(float)
    if d.sum() < 5 or (1 - d).sum() < 5:
        return np.nan, np.nan
    X = np.column_stack([np.ones_like(d), d])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b[1], b[1] / math.sqrt(V[1, 1])


def split_mask(idx, name):
    cal = bt.calendar()
    lo, hi = SPLITS[name]
    m = (idx >= lo) & (idx <= hi)
    nxt = {"Train": "2017-01-01", "Validation": "2021-07-01"}[name]
    b = np.searchsorted(cal.values, np.datetime64(nxt))
    pos = np.searchsorted(cal.values, idx.values)
    return m & (pos <= b - 1 - PURGE)


def main():
    D = C.dates()
    G = C.regime_groups(D)
    D["fwd_SECT_20"] = D[[f"fwd_{s}_20" for s in SECT]].mean(1)
    D["fwd_SECT_60"] = D[[f"fwd_{s}_60" for s in SECT]].mean(1)
    D["fwd_SECT_120"] = D[[f"fwd_{s}_120" for s in SECT]].mean(1)
    rows = []
    for sp in SPLITS:
        sm = split_mask(D.index, sp)
        Ds = D[sm]
        for gname, lab in G.items():
            lab = lab[sm].astype(str)
            for lv in sorted(lab.unique()):
                d = (lab == lv).to_numpy()
                if d.sum() < 20 or lv == "n/a":
                    continue
                # number of distinct episodes = runs of consecutive regime days (gap > 20 days splits)
                pos = np.flatnonzero(d)
                n_ep = 1 + int((np.diff(pos) > 20).sum())
                for asset in ["SPY", "QQQ", "IWM", "SECT"]:
                    for h in (20, 60, 120):
                        y = Ds[f"fwd_{asset}_{h}"].to_numpy(float)
                        b, t = nw_diff(y, d, h)
                        yy = y[d]
                        rows.append({"split": sp, "group": gname, "level": lv, "asset": asset, "horizon": h,
                                     "days": int(d.sum()), "share_days": d.mean(), "episodes": n_ep,
                                     "mean_fwd": np.nanmean(yy), "all_days_mean": np.nanmean(y),
                                     "diff": b, "t_nw": t, "hit": np.nanmean(yy > 0),
                                     "p10": np.nanpercentile(yy, 10) if (~np.isnan(yy)).sum() > 5 else np.nan})
    R = pd.DataFrame(rows)
    R.to_csv(C.OUT / "market_conditional.csv", index=False, float_format="%.5f")

    # sector ETF conditional on its own sector breadth (sector_a50), date x sector
    P = bt.load_panel(["sector", "sector_a50"])
    sa = P.groupby(["date", "sector"], observed=True)["sector_a50"].first().unstack()
    del P
    m = {"Technology": "XLK", "Healthcare": "XLV", "Financial Services": "XLF", "Consumer Cyclical": "XLY",
         "Consumer Defensive": "XLP", "Industrials": "XLI", "Energy": "XLE", "Utilities": "XLU",
         "Basic Materials": "XLB"}
    rows = []
    for sp in SPLITS:
        sm = split_mask(D.index, sp)
        for h in (20, 60, 120):
            ys, ds, labs = [], [], []
            for sec, etf in m.items():
                x = sa[sec].reindex(D.index)[sm]
                y = D[f"fwd_{etf}_{h}"][sm]
                lab = C.cut(x.to_numpy(), [-1, .2, .4, .6, .8, 2], ["a<20%", "b20-40", "c40-60", "d60-80", "e>80"])
                ys.append(y.to_numpy(float)); labs.append(lab)
            Y = np.concatenate(ys); L = np.concatenate(labs)
            for lv in ["a<20%", "b20-40", "c40-60", "d60-80", "e>80"]:
                d = L == lv
                # pooled panel; NW on the stacked series is approximate (lags=h within each sector block)
                b, t = nw_diff(Y, d, h)
                rows.append({"split": sp, "horizon": h, "sector_a50": lv, "obs": int(d.sum()),
                             "mean_fwd": np.nanmean(Y[d]), "all_mean": np.nanmean(Y), "diff": b, "t_nw_approx": t})
    pd.DataFrame(rows).to_csv(C.OUT / "market_sector_breadth.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
