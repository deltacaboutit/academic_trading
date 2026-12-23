"""Agent F (event-driven / behavioural): shock definitions and post-shock behaviour features.

Every quantity at row t uses rows <= t of the same stock (lags only), so it is known at the close
of t. A "shock" is an observable price/volume proxy for news (we have NO earnings dates).
"""
import math
import numpy as np
import pandas as pd
from research.buy_timing.lib import bt

PCOLS = ["tix", "ret_1", "ret_5", "ret_252", "gap", "vol_z50", "rvol_60", "dd_252", "dd_60",
         "dist_sma200_atr", "sector", "beta_60"]
_D = {}


def data():
    if "P" in _D:
        return _D["P"], _D["X"]
    P = bt.load_panel(PCOLS)
    X = pd.read_parquet(bt.CACHE / "F_ohlcv.parquet")
    code = P["ticker"].cat.codes.to_numpy()
    _D.update(P=P, X=X, code=code)
    a = {k: X[k].to_numpy(np.float64) for k in X.columns}
    a["code"] = code
    _D["a"] = a
    # derived same-day quantities
    a["r1"] = P["ret_1"].to_numpy(np.float64)
    a["spy_r1"] = a["spyC"] / sh(a["spyC"], 1) - 1
    a["sec_r1"] = a["secC"] / sh(a["secC"], 1) - 1
    a["idio1"] = a["r1"] - a["sec_r1"]
    a["vprior"] = sh(P["rvol_60"].to_numpy(np.float64), 1) / math.sqrt(252)
    a["z1"] = a["r1"] / a["vprior"]
    a["zgap"] = P["gap"].to_numpy(np.float64) / a["vprior"]
    a["z5"] = P["ret_5"].to_numpy(np.float64) / (sh(P["rvol_60"].to_numpy(np.float64), 5) * math.sqrt(5 / 252))
    a["volz"] = P["vol_z50"].to_numpy(np.float64)
    a["gap"] = P["gap"].to_numpy(np.float64)
    # cross-sectional ranks by date (known at close t)
    g = P.groupby("date", observed=True)
    a["rs252_pct"] = g["ret_252"].rank(pct=True).to_numpy(np.float64)
    rv_lag = pd.Series(a["vprior"])
    a["rv_pct"] = rv_lag.groupby(P["date"].to_numpy()).rank(pct=True).to_numpy()
    return P, X


def arr(k):
    data()
    return _D["a"][k]


def sh(x, k):
    """x shifted k rows forward in time within the same ticker (value from k rows earlier)."""
    code = _D["code"]
    x = np.asarray(x, dtype=np.float64)
    if k == 0:
        return x.copy()
    out = np.full(len(x), np.nan)
    out[k:] = x[:-k]
    bad = np.ones(len(x), bool)
    bad[k:] = code[k:] != code[:-k]
    out[bad] = np.nan
    return out


def shb(m, k):
    return np.nan_to_num(sh(m.astype(float), k)) > 0.5


def date_share(m):
    """Share of stocks (with data that day) for which m is True, broadcast to rows."""
    P = _D["P"]
    s = pd.Series(m.astype(float)).groupby(P["date"].to_numpy()).transform("mean")
    return s.to_numpy()


def _count_new_lows(Ld, lows):
    run, cnt = Ld.copy(), np.zeros(len(Ld))
    for j in range(lows.shape[0] - 1, -1, -1):        # oldest -> newest
        nl = lows[j] < run
        cnt += nl
        run = np.fmin(run, lows[j])
    return cnt


def post(shock, k):
    """Post-shock behaviour measured at row t for a shock k rows earlier (k>=1). All lags."""
    a = _D["a"]
    L, C, H, V, X = a["L"], a["C"], a["H"], a["V"], a["secC"]
    s = shb(shock, k)
    Ld, Cd, Hd, Vd, Cpre, Xd = (sh(L, k), sh(C, k), sh(H, k), sh(V, k), sh(C, k + 1), sh(X, k))
    lows = np.vstack([sh(L, j) for j in range(k)])
    closes = np.vstack([sh(C, j) for j in range(k)])
    vols = np.vstack([sh(V, j) for j in range(k)])
    with np.errstate(invalid="ignore", divide="ignore"):
        minL = lows.min(0)
        res = {
            "s": s,
            "held_low": minL >= Ld,                    # no trade below the shock-day low (H15)
            "held_close": closes.min(0) >= Cd,         # no close below the shock-day close
            "n_newlow": _count_new_lows(Ld, lows),
            "undercut": minL / Ld - 1,                 # depth of any undercut of the shock low (<=0 = undercut)
            "recov": (C - Cd) / (Cpre - Cd),           # share of the shock-day loss retraced
            "post_ret": C / Cd - 1,
            "volfade": vols.mean(0) / Vd,              # post-shock average volume / shock-day volume
            "rs_post": (C / Cd - 1) - (X / Xd - 1),    # stock vs sector since the shock close
            "above_mid": C > (Hd + Ld) / 2,
        }
        if k >= 3:
            lr = np.diff(np.log(closes[::-1]), axis=0)  # oldest->newest returns inside the window
            res["rv_norm"] = lr.std(0, ddof=1) / sh(a["vprior"], k)   # post vol / pre-shock vol
    return res


def show(tab, hs=(20, 60, 120), extra=()):
    cols = ["name", "split", "horizon", "n", "alpha", "t_alpha", "alpha_dd", "t_alpha_dd", "ex_spy",
            "ex_sector", "hit", "mae", "too_early"] + list(extra)
    t = tab[tab["horizon"].isin(hs)][cols].copy()
    for c in ["alpha", "alpha_dd", "ex_spy", "ex_sector", "hit", "mae", "too_early"]:
        t[c] = (t[c] * 100).round(2)
    for c in ["t_alpha", "t_alpha_dd"]:
        t[c] = t[c].round(2)
    return t.to_string(index=False)


def brief(tab, name):
    """One-line summary row for variant logs."""
    r = {"name": name}
    for sp in ("Train", "Validation"):
        for h in (20, 60, 120):
            x = tab[(tab.horizon == h) & (tab.split == sp)]
            if len(x):
                x = x.iloc[0]
                p = "tr" if sp == "Train" else "va"
                r[f"{p}_n"] = int(x["n"])
                r[f"{p}_a{h}"] = x["alpha"]
                r[f"{p}_add{h}"] = x["alpha_dd"]
                r[f"{p}_tdd{h}"] = x["t_alpha_dd"]
    return r


def log_variants(rows, path):
    df = pd.DataFrame(rows)
    import os
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False, float_format="%.5f")
    return df
