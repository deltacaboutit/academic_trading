"""Agent G (Alpha Detective): ONE shared yardstick helper for any signal mask.

For every kept signal (bt de-duplication, entry next open, 0.2% round-trip cost) and horizon h:

  alpha     = ret - same stock, same calendar year mean            (bt, "random day in that stock/year")
  alpha_dd  = ret - all stocks, same calendar YEAR, same dd_252 bucket   (bt bar)
  alpha_sd  = ret - all stocks, same DATE, same dd_252 bucket       (pure stock selection; no market timing)
  timing    = alpha_dd - alpha_sd = sdbase - dbase                  (the part of alpha_dd that is only
                                                                     "this was a good DAY to buy dipped stocks")
  ex_spy    = (ret - cost) - SPY return over the same window        (absolute, survivor-flattered)
  spy_fair  = SPY return over the same window - mean SPY return over ALL days of the same split
              (survivorship-free market timing, no same-calendar-year artefact)

t-statistics: Newey-West on the series of MONTHLY means (lags ceil(h/21)+1), exactly as bt.
Concentration: n_months, n_episodes (signal dates more than 20 trading days apart start a new
episode), top3m (share of signals in the 3 busiest months), ep_pos (share of episodes whose mean
alpha_dd is > 0).

Splits/purge are bt's (uniform 120-day purge before each boundary). Test rows are only returned when
reveal_test=True, and every such call is logged by bt._log_test.

Sanity: score(all True) gives alpha_dd ~ 0, alpha_sd ~ 0, timing ~ 0 (see __main__).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt

H = (20, 60, 120)
_C: dict = {}


def outcomes() -> pd.DataFrame:
    """bt._outcomes() plus fwd_sdbase_h (same date x same depth bucket mean) and fwd_spyfair_h."""
    out = bt._outcomes()
    if "fwd_sdbase_60" not in out:
        bucket = pd.cut(out["dd_252"], bt.DD_BUCKETS, labels=False)
        for h in H:
            out[f"fwd_sdbase_{h}"] = out.groupby([out["date"], bucket])[f"fwd_ret_{h}"].transform("mean").astype("float32")
        d = out.drop_duplicates("date")[["date"] + [f"fwd_spy_{h}" for h in H]].set_index("date")
        sp = np.full(len(d), "", dtype=object)
        for name, lo, hi in bt.SPLITS:
            sp[(d.index >= lo) & (d.index <= hi)] = name
        for h in H:
            s = d[f"fwd_spy_{h}"]
            fair = s - s.groupby(sp).transform("mean")
            out[f"fwd_spyfair_{h}"] = out["date"].map(fair).to_numpy(np.float32)
    return out


def liquid_mask() -> np.ndarray:
    """Large/liquid proxy: top half of the cross-section by 20-day dollar volume on that date."""
    if "liq" not in _C:
        P = bt.load_panel(["log_dvol_20"])
        _C["liq"] = (P.groupby("date")["log_dvol_20"].rank(pct=True) >= 0.5).to_numpy()
        del P
    return _C["liq"]


def kept_index(mask, dedup_days: int = 20) -> np.ndarray:
    out = outcomes()
    m = bt._to_mask(mask)
    idx = np.flatnonzero(m)
    if dedup_days > 1 and len(idx):
        codes = out["ticker"].cat.codes.to_numpy()[idx]
        idx = idx[bt._dedup(codes, out["tix"].to_numpy()[idx], dedup_days)]
    return idx


def _nw(x: pd.Series, months: np.ndarray, h: int):
    m = x.groupby(months).mean().sort_index()
    return float(m.mean()), bt.nw_tstat(m.to_numpy(), math.ceil(h / 21) + 1)


def episodes(dates: pd.Series, gap: int = 20) -> np.ndarray:
    """Episode id per signal: signal dates (trading-day positions) more than `gap` days apart."""
    cal = bt.calendar()
    pos = np.searchsorted(cal.values, dates.to_numpy())
    u = np.unique(pos)
    eid = np.r_[0, np.cumsum(np.diff(u) > gap)]
    return eid[np.searchsorted(u, pos)]


def _metrics(S: pd.DataFrame, h: int, cost: float = bt.COST_RT) -> dict:
    r = S[f"fwd_ret_{h}"].to_numpy(float)
    a = pd.Series(r - S[f"fwd_base_{h}"].to_numpy(float))
    add = pd.Series(r - S[f"fwd_dbase_{h}"].to_numpy(float))
    asd = pd.Series(r - S[f"fwd_sdbase_{h}"].to_numpy(float))
    tim = add - asd
    exs = pd.Series(r - cost - S[f"fwd_spy_{h}"].to_numpy(float))
    spf = pd.Series(S[f"fwd_spyfair_{h}"].to_numpy(float))
    mon = S["date"].dt.to_period("M").to_numpy()
    ep = episodes(S["date"])
    epm = add.groupby(ep).mean()
    row = {"n": len(S), "n_months": len(np.unique(mon)), "n_episodes": int(len(np.unique(ep))),
           "top3m": pd.Series(mon).value_counts().iloc[:3].sum() / len(S) if len(S) else np.nan,
           "ep_pos": float((epm > 0).mean()) if len(epm) else np.nan,
           "mean_ret": np.nanmean(r) - cost, "hit": float(np.nanmean(r - cost > 0)),
           "mae": np.nanmean(S[f"fwd_mae_{h}"].to_numpy(float))}
    for k, x in (("alpha", a), ("alpha_dd", add), ("alpha_sd", asd), ("timing", tim), ("ex_spy", exs),
                 ("spy_fair", spf)):
        mm, t = _nw(x, mon, h)
        row[k] = float(np.nanmean(x))
        row[k + "_m"] = mm
        row["t_" + k] = t
    return row


def score(mask, name: str, horizons=H, splits=("Train", "Validation"), reveal_test: bool = False,
          dedup_days: int = 20, note: str = "", groups: dict | None = None) -> pd.DataFrame:
    """Tidy table, one row per (group level) x split x horizon. groups: {gname: array aligned to
    PANEL rows} (e.g. regime labels or a stress filter label) evaluated on the kept signals."""
    if "Test" in splits and not reveal_test:
        raise ValueError("Test requested without reveal_test=True")
    if reveal_test:
        bt._log_test(name, note, "G_common.score")
    out = outcomes()
    idx = kept_index(mask, dedup_days)
    S = out.iloc[idx].reset_index(drop=True)
    G = {"all": np.full(len(idx), "all", dtype=object)}
    for g, lab in (groups or {}).items():
        G[g] = np.asarray(lab, dtype=object)[idx]
    rows = []
    for h in horizons:
        lab = bt._split_labels(S["date"], "uniform", h)
        ok = S[f"fwd_ret_{h}"].notna().to_numpy() & S[f"fwd_base_{h}"].notna().to_numpy()
        for sp in splits:
            for gname, gl in G.items():
                for lv in pd.unique(gl[(lab == sp) & ok]):
                    k = (lab == sp) & ok & (gl == lv)
                    if k.sum() < 5:
                        continue
                    rows.append({"name": name, "group": gname, "level": lv, "split": sp, "horizon": h,
                                 **_metrics(S[k], h)})
    return pd.DataFrame(rows)


def monthly_series(mask, col: str = "alpha_dd", h: int = 60, split: str = "Validation",
                   dedup_days: int = 20) -> pd.Series:
    """Monthly mean of a yardstick for one split (no Test)."""
    assert split != "Test"
    out = outcomes()
    idx = kept_index(mask, dedup_days)
    S = out.iloc[idx].reset_index(drop=True)
    lab = bt._split_labels(S["date"], "uniform", h)
    S = S[(lab == split) & S[f"fwd_ret_{h}"].notna().to_numpy()]
    r = S[f"fwd_ret_{h}"].to_numpy(float)
    ref = {"alpha_dd": "fwd_dbase_", "alpha_sd": "fwd_sdbase_", "alpha": "fwd_base_"}[col]
    x = pd.Series(r - S[f"{ref}{h}"].to_numpy(float))
    return x.groupby(S["date"].dt.to_period("M").to_numpy()).mean().sort_index()


# -------------------------------------------------- survivorship-free market (ETF) timing ----
ETF_LIST = ["SPY", "QQQ", "IWM", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]


def _etf_fwd() -> pd.DataFrame:
    if "etf" not in _C:
        D = pd.read_parquet(bt.CACHE / "D_dates.parquet", columns=[f"fwd_{t}_{h}" for t in ETF_LIST for h in H])
        for h in H:
            D[f"fwd_SECT_{h}"] = D[[f"fwd_{s}_{h}" for s in ETF_LIST[3:]]].mean(axis=1)
        _C["etf"] = D
    return _C["etf"]


def _split_of_dates(idx: pd.DatetimeIndex) -> np.ndarray:
    """bt splits with the uniform 120-day purge (date level)."""
    cal = bt.calendar()
    pos = np.searchsorted(cal.values, idx.values)
    lab = np.full(len(idx), "", dtype=object)
    for k, (name, lo, hi) in enumerate(bt.SPLITS):
        m = (idx >= lo) & (idx <= hi)
        if k + 1 < len(bt.SPLITS):
            b = np.searchsorted(cal.values, bt.SPLITS[k + 1][1].to_datetime64())
            m &= pos <= b - 1 - bt.PURGE_DAYS
        lab[m] = name
    return lab


def nw_diff(y, d, lags):
    """OLS y = a + b*d over ALL days of the split; b and its Newey-West t (lags = h)."""
    ok = ~np.isnan(y)
    y, d = y[ok], d[ok].astype(float)
    if d.sum() < 3 or (1 - d).sum() < 3:
        return np.nan, np.nan
    X = np.column_stack([np.ones_like(d), d])
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    V = XtX @ S @ XtX
    return float(b[1]), float(b[1] / math.sqrt(V[1, 1])) if V[1, 1] > 0 else np.nan


def etf_timing(day_flag: pd.Series, name: str, splits=("Train", "Validation"), reveal_test: bool = False,
               assets=("SPY", "QQQ", "IWM", "SECT"), note: str = "") -> pd.DataFrame:
    """Date-level signal (bool Series indexed by date): forward ETF return on flagged days minus the
    all-days mean of the split (gross of cost; one 0.2% round trip would lower it by 0.2 points)."""
    if "Test" in splits and not reveal_test:
        raise ValueError("Test requested without reveal_test=True")
    if reveal_test:
        bt._log_test(name, note, "G_common.etf_timing")
    D = _etf_fwd()
    f = day_flag.reindex(D.index).fillna(False).to_numpy(bool)
    lab = _split_of_dates(D.index)
    rows = []
    for sp in splits:
        sm = lab == sp
        pos = np.flatnonzero(f[sm])
        ne = (1 + int((np.diff(pos) > 20).sum())) if len(pos) else 0
        for a in assets:
            for h in H:
                y = D[f"fwd_{a}_{h}"].to_numpy(float)[sm]
                ok = ~np.isnan(y)
                b, t = nw_diff(y, f[sm], h)
                rows.append({"name": name, "split": sp, "asset": a, "horizon": h, "days": int((f[sm] & ok).sum()),
                             "episodes": ne, "diff_vs_all_days": b, "t_nw": t,
                             "mean_fwd": float(np.nanmean(y[f[sm]])) if f[sm].any() else np.nan,
                             "all_days_mean": float(np.nanmean(y)),
                             "hit": float(np.nanmean(y[f[sm]] > 0)) if f[sm].any() else np.nan})
    return pd.DataFrame(rows)


def fmt(df: pd.DataFrame, cols=None) -> str:
    cols = cols or ["name", "group", "level", "split", "horizon", "n", "n_months", "n_episodes", "top3m",
                    "alpha", "t_alpha", "alpha_dd", "t_alpha_dd", "alpha_sd", "t_alpha_sd", "timing",
                    "ex_spy", "spy_fair", "t_spy_fair", "hit"]
    t = df[[c for c in cols if c in df]].copy()
    for c in ["alpha", "alpha_dd", "alpha_sd", "timing", "ex_spy", "spy_fair", "hit", "top3m"]:
        if c in t:
            t[c] = (t[c] * 100).round(2)
    for c in [c for c in t if c.startswith("t_")]:
        t[c] = t[c].round(2)
    return t.to_string(index=False)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    n = len(outcomes())
    allm = np.ones(n, bool)
    print("Sanity: every stock, every day (20-day de-dup) -> alpha_dd, alpha_sd, timing should be ~0")
    print(fmt(score(allm, "ALL_DAYS_dedup20")))
    print(fmt(score(allm, "ALL_DAYS_nodedup", dedup_days=0, horizons=(60,))))
