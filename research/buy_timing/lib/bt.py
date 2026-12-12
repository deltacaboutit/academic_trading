"""Evaluation library for the "Alpha through superior buy timing" program (research only).

    from research.buy_timing.lib import bt
    P = bt.load_panel(["dd_60", "rsi_2"])          # canonical row order (ticker, date)
    sig = (P["dd_60"] < -0.10) & (P["rsi_2"] < 10) # boolean Series aligned to P
    tab = bt.evaluate(sig, "dd10_rsi2")            # Train + Validation only
    bt.regime_breakdown(sig, "dd10_rsi2", horizon=60)
    bt.portfolio_sim(sig, hold=60, max_positions=20)

Conventions
* A signal on row (t, ticker) = decision at the CLOSE of t; entry at the OPEN of t+1
  (outcomes in the panel are already measured that way).
* Outcome columns are prefixed fwd_ (fwd_ret_60 etc.) and must NEVER be used to build a signal;
  features (ret_60, dd_60, ...) are known at the close of t. bt.feature_columns() lists them.
* PRIMARY metric "entry-timing alpha" = fwd_ret_h - fwd_base_h, where base_h is the same stock's average
  ret_h over all entry days of the same calendar year (what a random entry that year earned).
* t_alpha is a Newey-West t-statistic (lags = ceil(h/21)+1) on the series of MONTHLY averages of
  signal-level alpha (months grouped by signal date); alpha_monthly is the mean it tests. `alpha`
  is the plain signal-weighted mean, which crash months with many signals can dominate.
* Costs: 0.2% round trip (cost=0.002) is subtracted from ret_h AND from base_h, so it cancels in
  the primary metric; it is NOT subtracted from SPY / sector returns, so excess vs SPY / sector
  is conservative (net stock vs gross ETF).
* Splits: Train 2001-10..2016-12-31, Validation 2017-01-01..2021-06-30, Test 2021-07-01..end.
  Purge: by default ("uniform") every signal dated within the last 120 trading days before a
  boundary is dropped at every horizon (so no window crosses into the next split and the sample
  is the same for all horizons). purge="horizon" drops only signals whose own h-day window
  crosses the boundary.
* TEST DISCIPLINE: Test is excluded unless reveal_test=True; every such call is logged to
  research/buy_timing/test_log.csv.
"""
from __future__ import annotations

import csv
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import panel as _panel

BT_DIR = _panel.BT
PANEL_PATH = _panel.PANEL_PATH
CACHE = _panel.CACHE
RESULTS = BT_DIR / "results"
TEST_LOG = BT_DIR / "test_log.csv"
REGISTRY = BT_DIR / "registry.csv"

HORIZONS = (5, 10, 20, 60, 120)
COST_RT = 0.002
PURGE_DAYS = 120
SPLITS = [("Train", pd.Timestamp("2001-10-01"), pd.Timestamp("2016-12-31")),
          ("Validation", pd.Timestamp("2017-01-01"), pd.Timestamp("2021-06-30")),
          ("Test", pd.Timestamp("2021-07-01"), pd.Timestamp("2100-01-01"))]
EPISODES = {"GFC 2008-09": ("2008-01-01", "2009-12-31"),
            "Covid 2020": ("2020-02-01", "2020-12-31"),
            "Bear 2022": ("2022-01-01", "2022-12-31")}
REGISTRY_COLS = ["experiment_id", "agent", "hypothesis", "variants_tried", "best_variant",
                 "train_alpha_60", "val_alpha_60", "t_val", "status", "notes"]

_OUTCOME_COLS = (["date", "ticker", "tix", "fwd_ttp", "spy_above_200", "vix", "spy_dd_252", "dd_252"]
                 + [f"fwd_{p}_{h}" for h in HORIZONS for p in ("ret", "spy", "sector", "mae", "mfe", "base")])
_CACHE: dict = {}


# ------------------------------------------------------------------ loading ----

def load_panel(columns=None) -> pd.DataFrame:
    """Load the panel (or a column subset; date and ticker always included) in canonical order
    (sorted by ticker, then date). Row i of every call refers to the same (date, ticker)."""
    if columns is not None:
        columns = list(dict.fromkeys(["date", "ticker"] + list(columns)))
    return pd.read_parquet(PANEL_PATH, columns=columns)


def feature_columns() -> list[str]:
    """Columns that are known at the close of t (everything except ids and the fwd_* outcomes)."""
    import pyarrow.parquet as pq
    names = pq.read_schema(PANEL_PATH).names
    return [c for c in names if c not in ("date", "ticker", "tix", "sector") and not c.startswith("fwd_")]


def outcome_columns() -> list[str]:
    import pyarrow.parquet as pq
    return [c for c in pq.read_schema(PANEL_PATH).names if c.startswith("fwd_")]


DD_BUCKETS = [-np.inf, -0.5, -0.4, -0.3, -0.2, -0.1, -0.05, np.inf]


def _outcomes() -> pd.DataFrame:
    """Outcome columns plus the depth-matched benchmark fwd_dbase_h: the average fwd_ret_h of ALL
    stocks on all days of the same calendar year whose drawdown from the 252-day high (dd_252, known
    at t) is in the same bucket (DD_BUCKETS). alpha_dd = ret - dbase therefore measures what a signal
    adds BEYOND "this stock is already down X%". It is the survivorship guard: in a universe of
    today's survivors, deep drawdowns always recovered, so plain dip-buying looks better than it was;
    conditioning on depth removes most of that. Like fwd_base_h it is a benchmark, never a feature."""
    if "out" not in _CACHE:
        out = load_panel(_OUTCOME_COLS)
        bucket = pd.cut(out["dd_252"], DD_BUCKETS, labels=False)
        year = out["date"].dt.year
        for h in HORIZONS:
            out[f"fwd_dbase_{h}"] = out.groupby([year, bucket])[f"fwd_ret_{h}"].transform("mean").astype("float32")
        _CACHE["out"] = out
    return _CACHE["out"]


def calendar() -> pd.DatetimeIndex:
    if "cal" not in _CACHE:
        _CACHE["cal"] = pd.read_parquet(CACHE / "prices_close.parquet", columns=["SPY"]).index
    return _CACHE["cal"]


def _split_labels(dates: pd.Series, purge: str, h: int) -> np.ndarray:
    """Split name per signal date, '' if purged (window would cross into the next split)."""
    cal = calendar()
    d = dates.to_numpy()
    lab = np.full(len(d), "", dtype=object)
    pos = np.searchsorted(cal.values, d)            # trading-day index of the signal date
    for k, (name, lo, hi) in enumerate(SPLITS):
        m = (d >= lo.to_datetime64()) & (d <= hi.to_datetime64())
        if k + 1 < len(SPLITS):
            b = np.searchsorted(cal.values, SPLITS[k + 1][1].to_datetime64())   # first day of next split
            gap = PURGE_DAYS if purge == "uniform" else h
            m &= pos <= b - 1 - gap
        lab[m] = name
    return lab


def _to_mask(signal) -> np.ndarray:
    """Accept a boolean array/Series aligned to load_panel() rows, a Series with a (date, ticker)
    MultiIndex, or a DataFrame with 'date' and 'ticker' columns."""
    out = _outcomes()
    n = len(out)
    if isinstance(signal, pd.DataFrame):
        key = pd.MultiIndex.from_frame(out[["date", "ticker"]].astype({"ticker": str}))
        want = pd.MultiIndex.from_arrays([pd.to_datetime(signal["date"]), signal["ticker"].astype(str)])
        return key.isin(want)
    if isinstance(signal, pd.Series) and isinstance(signal.index, pd.MultiIndex):
        key = pd.MultiIndex.from_frame(out[["date", "ticker"]].astype({"ticker": str}))
        s = signal.copy()
        s.index = pd.MultiIndex.from_arrays([pd.to_datetime(s.index.get_level_values(0)),
                                             s.index.get_level_values(1).astype(str)])
        return s.reindex(key).fillna(False).to_numpy(bool)
    a = np.asarray(signal)
    if a.shape != (n,):
        raise ValueError(f"signal must have length {n} (panel rows) or be (date, ticker)-indexed")
    return np.nan_to_num(a.astype(float)).astype(bool)


def _dedup(codes: np.ndarray, tix: np.ndarray, n: int) -> np.ndarray:
    keep = np.zeros(len(codes), bool)
    lc, lt = -1, -(10 ** 9)
    for i in range(len(codes)):
        c, t = codes[i], tix[i]
        if c != lc or t - lt >= n:
            keep[i] = True
            lc, lt = c, t
    return keep


def signal_rows(signal, dedup_days: int = 20) -> pd.DataFrame:
    """Kept signal rows (after per-stock de-duplication) with all outcome columns."""
    out = _outcomes()
    m = _to_mask(signal)
    idx = np.flatnonzero(m)
    if dedup_days and dedup_days > 1 and len(idx):
        codes = out["ticker"].cat.codes.to_numpy()[idx]
        idx = idx[_dedup(codes, out["tix"].to_numpy()[idx], dedup_days)]
    return out.iloc[idx].reset_index(drop=True)


# ------------------------------------------------------------------ metrics ----

def nw_tstat(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    T = len(x)
    if T < 3:
        return np.nan
    e = x - x.mean()
    s = e @ e / T
    for l in range(1, min(lags, T - 1) + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / T
    return float(x.mean() / math.sqrt(s / T)) if s > 0 else np.nan


def _metrics(S: pd.DataFrame, h: int, cost: float) -> dict:
    r = S[f"fwd_ret_{h}"].to_numpy(float) - cost
    b = S[f"fwd_base_{h}"].to_numpy(float) - cost
    spy = S[f"fwd_spy_{h}"].to_numpy(float)
    sec = S[f"fwd_sector_{h}"].to_numpy(float)
    a = r - b
    ad = r - (S[f"fwd_dbase_{h}"].to_numpy(float) - cost)
    mon = S["date"].dt.to_period("M")
    monthly = pd.Series(a).groupby(mon.to_numpy()).mean().sort_index().to_numpy()
    monthly_dd = pd.Series(ad).groupby(mon.to_numpy()).mean().sort_index().to_numpy()
    r60 = S["fwd_ret_60"].to_numpy(float) - cost
    mae20 = S["fwd_mae_20"].to_numpy(float)
    ok60 = ~np.isnan(r60) & ~np.isnan(mae20)
    pos60 = ok60 & (r60 > 0)
    early = ok60 & (mae20 < -0.10) & (r60 > 0)
    ttp = S["fwd_ttp"].to_numpy(float)
    return {
        "n": len(S), "n_stocks": S["ticker"].nunique(), "n_months": len(monthly),
        "mean_ret": np.nanmean(r), "median_ret": np.nanmedian(r),
        "mean_spy": np.nanmean(spy),
        "ex_spy": np.nanmean(r - spy), "ex_sector": np.nanmean(r - sec),
        "alpha": np.nanmean(a), "median_alpha": np.nanmedian(a),
        "alpha_monthly": float(np.nanmean(monthly)) if len(monthly) else np.nan,
        "t_alpha": nw_tstat(monthly, math.ceil(h / 21) + 1),
        "alpha_dd": np.nanmean(ad), "t_alpha_dd": nw_tstat(monthly_dd, math.ceil(h / 21) + 1),
        "hit": np.nanmean(r > 0), "p_beat_spy": np.nanmean(r > spy), "p_beat_base": np.nanmean(r > b),
        "mae": np.nanmean(S[f"fwd_mae_{h}"]), "mfe": np.nanmean(S[f"fwd_mfe_{h}"]),
        "ttp_median": np.nanmedian(ttp) if (~np.isnan(ttp)).any() else np.nan,
        "recovered_120": np.mean(~np.isnan(ttp)),
        "too_early": early.sum() / ok60.sum() if ok60.any() else np.nan,
        "too_early_of_winners": early.sum() / pos60.sum() if pos60.any() else np.nan,
    }


def _log_test(name: str, note: str, func: str):
    new = not TEST_LOG.exists()
    with open(TEST_LOG, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "experiment_id", "function", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), name, func, note])


def _table(S: pd.DataFrame, name: str, horizons, cost, purge, reveal_test, group_cols=()) -> pd.DataFrame:
    rows = []
    for h in horizons:
        lab = _split_labels(S["date"], purge, h)
        valid = (lab != "") & S[f"fwd_ret_{h}"].notna().to_numpy() & S[f"fwd_base_{h}"].notna().to_numpy()
        if not reveal_test:
            valid &= lab != "Test"
        T = S[valid].assign(split=lab[valid])
        keys = ["split"] + list(group_cols)
        for k, g in T.groupby(keys, observed=True, sort=False):
            k = k if isinstance(k, tuple) else (k,)
            rows.append({"name": name, **dict(zip(keys, k)), "horizon": h, **_metrics(g, h, cost)})
    df = pd.DataFrame(rows)
    if len(df):
        order = {s[0]: i for i, s in enumerate(SPLITS)}
        df = df.sort_values(["horizon", "split"], key=lambda c: c.map(order) if c.name == "split" else c,
                            kind="stable").reset_index(drop=True)
    return df


def evaluate(signal, name: str, dedup_days: int = 20, horizons=HORIZONS, cost: float = COST_RT,
             purge: str = "uniform", reveal_test: bool = False, note: str = "") -> pd.DataFrame:
    """Tidy table: one row per split x horizon. Test only with reveal_test=True (logged)."""
    if reveal_test:
        _log_test(name, note, "evaluate")
    S = signal_rows(signal, dedup_days)
    return _table(S, name, horizons, cost, purge, reveal_test)


def _vix_terciles() -> tuple[float, float]:
    """VIX tercile cut-offs fixed on Train-period trading days (not on the evaluated sample)."""
    out = _outcomes()
    v = out.drop_duplicates("date").set_index("date")["vix"]
    v = v[(v.index >= SPLITS[0][1]) & (v.index <= SPLITS[0][2])]
    return float(v.quantile(1 / 3)), float(v.quantile(2 / 3))


def regime_breakdown(signal, name: str, horizon: int = 60, dedup_days: int = 20, cost: float = COST_RT,
                     purge: str = "uniform", reveal_test: bool = False, note: str = "") -> pd.DataFrame:
    """Primary-metric table by regime at the signal date: SPY vs 200d SMA, VIX tercile (cut-offs
    from Train), SPY drawdown bucket, and named episodes."""
    if reveal_test:
        _log_test(name, note, "regime_breakdown")
    S = signal_rows(signal, dedup_days)
    lo, hi = _vix_terciles()
    S["spy_200"] = np.where(S["spy_above_200"].isna(), "n/a",
                            np.where(S["spy_above_200"] > 0.5, "SPY>200d", "SPY<200d"))
    S["vix_tercile"] = pd.cut(S["vix"], [-np.inf, lo, hi, np.inf],
                              labels=[f"low<{lo:.1f}", "mid", f"high>{hi:.1f}"]).astype(str)
    S["spy_dd"] = pd.cut(S["spy_dd_252"], [-np.inf, -0.20, -0.10, -0.05, np.inf],
                         labels=["<-20%", "-20..-10%", "-10..-5%", ">-5%"]).astype(str)
    ep = np.full(len(S), "other", dtype=object)
    for k, (a, b) in EPISODES.items():
        ep[(S["date"] >= a).to_numpy() & (S["date"] <= b).to_numpy()] = k
    S["episode"] = ep
    parts = []
    for col in ("spy_200", "vix_tercile", "spy_dd", "episode"):
        t = _table(S, name, (horizon,), cost, purge, reveal_test, group_cols=(col,))
        t = t.rename(columns={col: "regime"})
        t.insert(2, "regime_type", col)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- baselines ----

def baseline_signals() -> dict:
    P = load_panel(["tix", "dd_60", "dd_252", "dist_sma20_atr", "dist_sma50_atr", "brk_hi10"])
    first = P["tix"].to_numpy() == 0
    prev = P.shift(1)
    prev[first] = np.nan
    sig = {"buy_every_day": pd.Series(True, index=P.index)}
    for x in (5, 10, 15):
        sig[f"decline_{x}pct_from_60d_high"] = (P["dd_60"] <= -x / 100) & (prev["dd_60"] > -x / 100)
    for n in (20, 50):
        c = f"dist_sma{n}_atr"
        sig[f"cross_above_sma{n}"] = (P[c] > 0) & (prev[c] <= 0)
    sig["confirmed_reversal_dd15_hi10"] = ((prev["dd_252"] <= -0.15) & (P["brk_hi10"] > 0.5)
                                           & (prev["brk_hi10"] < 0.5))
    return sig


def baselines(save: bool = True, dedup_days: int = 20) -> pd.DataFrame:
    """CIO's simple alternatives, same evaluator, Train + Validation only."""
    parts = []
    for name, s in baseline_signals().items():
        parts.append(evaluate(s, name, dedup_days=dedup_days))
        if name == "buy_every_day":
            parts.append(evaluate(s, "buy_every_day_nodedup", dedup_days=0))
    df = pd.concat(parts, ignore_index=True)
    if save:
        RESULTS.mkdir(exist_ok=True)
        df.to_csv(RESULTS / "baselines.csv", index=False, float_format="%.5f")
    return df


# ---------------------------------------------------------------- portfolio ----

def _prices():
    if "px" not in _CACHE:
        o = pd.read_parquet(CACHE / "prices_open.parquet")
        c = pd.read_parquet(CACHE / "prices_close.parquet")
        _CACHE["px"] = (o, c, c.ffill())
    return _CACHE["px"]


def _rf(index) -> pd.Series:
    sys.path.insert(0, str(_panel.ROOT))
    from research.raw_return_timing.engine import load_rf
    return pd.Series(load_rf(index), index=index)


def _perf(r: pd.Series, spy: pd.Series, rf: pd.Series, traded: pd.Series, eq: pd.Series, npos: pd.Series) -> dict:
    yrs = len(r) / 252
    cagr = (1 + r).prod() ** (1 / yrs) - 1
    scagr = (1 + spy).prod() ** (1 / yrs) - 1
    ex = r - rf
    curve = (1 + r).cumprod()
    scurve = (1 + spy).cumprod()
    return {"start": r.index[0].date(), "end": r.index[-1].date(), "years": round(yrs, 2),
            "cagr": cagr, "spy_cagr": scagr, "excess_cagr": cagr - scagr,
            "sharpe": ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan,
            "spy_sharpe": (spy - rf).mean() / (spy - rf).std() * np.sqrt(252),
            "max_dd": (curve / curve.cummax() - 1).min(),
            "spy_max_dd": (scurve / scurve.cummax() - 1).min(),
            "turnover_per_yr": traded.sum() / eq.mean() / yrs,
            "avg_positions": npos.mean()}


def portfolio_sim(signals, hold: int = 60, max_positions: int = 20, cost: float = 0.001,
                  score=None, seed: int = 0, reveal_test: bool = False, note: str = "",
                  name: str = "portfolio", return_daily: bool = False):
    """Long-only, equal-slot portfolio; idle cash sits in SPY (so excess vs SPY = timing+selection).

    A signal at the close of t buys at the OPEN of t+1 with 1/max_positions of current equity
    (taken from the SPY sleeve), held `hold` trading days and sold at the close of day t+hold
    (the same window as ret_h); proceeds go back into SPY at that close. A stock already held is
    not bought again. When more signals than free slots: highest `score` first (Series aligned
    like the signal), else random order (seed). `cost` per side on stock trades; SPY sleeve trades
    are free (a slight flattering of the strategy vs SPY that is small at 0.1%/side * turnover).
    """
    if reveal_test:
        _log_test(name, note, "portfolio_sim")
    out = _outcomes()
    m = _to_mask(signals)
    S = out.loc[m, ["date", "ticker"]].copy()
    S["ticker"] = S["ticker"].astype(str)
    rng = np.random.default_rng(seed)
    S["score"] = (np.asarray(score, float)[m] if score is not None else rng.random(len(S)))
    O, C, Cf = _prices()
    cal = C.index
    S = S[S["date"].isin(cal)]
    by_day = {d: g.sort_values("score", ascending=False)["ticker"].tolist()
              for d, g in S.groupby("date")}
    col = {t: i for i, t in enumerate(C.columns)}
    Ov, Cv, Cfv = O.to_numpy(float), C.to_numpy(float), Cf.to_numpy(float)
    spyO, spyC = Ov[:, col["SPY"]], Cv[:, col["SPY"]]
    start = int(np.argmax(~np.isnan(spyC)))
    spy_val = 1.0
    pos = {}                       # ticker -> [value, entry_index, column]
    eq = np.full(len(cal), np.nan)
    traded = np.zeros(len(cal))
    npos = np.zeros(len(cal))
    eq[start] = 1.0
    for i in range(start + 1, len(cal)):
        # overnight: close i-1 -> open i
        spy_val *= spyO[i] / spyC[i - 1]
        for p in pos.values():
            o = Ov[i, p[2]]
            if not np.isnan(o):
                p[0] *= o / Cfv[i - 1, p[2]]
                p[3] = o
            else:
                p[3] = Cfv[i - 1, p[2]]
        equity_open = spy_val + sum(p[0] for p in pos.values())
        # entries from signals decided at the close of i-1
        cands = by_day.get(cal[i - 1], [])
        for t in cands:
            if len(pos) >= max_positions:
                break
            j = col.get(t)
            if j is None or t in pos or np.isnan(Ov[i, j]):
                continue
            size = min(equity_open / max_positions, spy_val)
            if size <= 0:
                break
            spy_val -= size
            traded[i] += size
            pos[t] = [size * (1 - cost), i, j, Ov[i, j]]
        # intraday: open i -> close i
        spy_val *= spyC[i] / spyO[i]
        for t, p in pos.items():
            p[0] *= Cfv[i, p[2]] / p[3]
        # exits at the close of entry_day + hold - 1
        for t in [t for t, p in pos.items() if i >= p[1] + hold - 1]:
            v = pos.pop(t)[0]
            traded[i] += v
            spy_val += v * (1 - cost)
        npos[i] = len(pos)
        eq[i] = spy_val + sum(p[0] for p in pos.values())
    E = pd.Series(eq, index=cal).iloc[start:]
    r = E.pct_change().iloc[1:]
    spy_r = pd.Series(spyC, index=cal).iloc[start:].pct_change().iloc[1:]
    rf = _rf(r.index)
    tr, npos_s = pd.Series(traded, index=cal).loc[r.index], pd.Series(npos, index=cal).loc[r.index]
    rows = []
    for sname, lo, hi in SPLITS:
        if sname == "Test" and not reveal_test:
            continue
        k = (r.index >= lo) & (r.index <= hi)
        if k.sum() < 20:
            continue
        rows.append({"name": name, "split": sname,
                     **_perf(r[k], spy_r[k], rf[k], tr[k], E.loc[r.index][k], npos_s[k])})
    res = pd.DataFrame(rows)
    return (res, E) if return_daily else res


# ----------------------------------------------------------------- registry ----

def log_experiment(experiment_id: str, agent: str, hypothesis: str, variants_tried, best_variant: str,
                   train_alpha_60: float, val_alpha_60: float, t_val: float, status: str, notes: str = ""):
    """Append one row to research/buy_timing/registry.csv (count EVERY variant you tried)."""
    new = not REGISTRY.exists()
    with open(REGISTRY, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(REGISTRY_COLS)
        w.writerow([experiment_id, agent, hypothesis, variants_tried, best_variant,
                    f"{train_alpha_60:.5f}", f"{val_alpha_60:.5f}", f"{t_val:.3f}", status, notes])


def pick(tab: pd.DataFrame, horizon: int, split: str, col: str = "alpha") -> float:
    """Convenience: one number from an evaluate() table."""
    x = tab[(tab["horizon"] == horizon) & (tab["split"] == split)][col]
    return float(x.iloc[0]) if len(x) else np.nan


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    b = baselines()
    print(b[b["horizon"].isin([20, 60, 120])][["name", "split", "horizon", "n", "alpha", "t_alpha",
                                                 "ex_spy", "hit", "too_early"]].round(4).to_string())
