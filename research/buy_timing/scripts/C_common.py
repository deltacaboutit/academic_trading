"""Agent C shared helpers: load features + outcomes (row-aligned), episode detection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.C_features import etf_close, linked, ETF, OUT as CFEAT

AGENT = "C_relative_strength"
RES = bt.RESULTS / "C"
RES.mkdir(parents=True, exist_ok=True)
PANEL_COLS = ["sector", "tix", "ret_20", "ret_60", "ret_252", "rel_spy_20", "rel_spy_60", "rel_sec_20",
              "rel_sec_60", "rs_chg_10", "beta_60", "downcap_60", "dd_60", "dd_252", "dd_rel_252",
              "dist_sma200_atr", "dist_sma50_atr", "spy_dd_252", "sec_ret_20", "rvol_60", "log_dvol_20",
              "breadth_a50", "sector_a50", "vix_pct_252"]


def load(cols=PANEL_COLS):
    P = bt.load_panel(cols)
    F = pd.read_parquet(CFEAT)
    for c in F.columns:
        P[c] = F[c].to_numpy()
    return P


def split_of(d) -> str:
    d = pd.Timestamp(d)
    for name, lo, hi in bt.SPLITS:
        if lo <= d <= hi:
            return name
    return ""


def episodes(series: pd.Series, thr: float, reset: float = -0.05, start=None, end=None):
    """Causal episode triggers: first close where dd_252 <= thr after dd was above `reset`.
    Uses only data up to the trigger date."""
    dd = series / series.rolling(252, min_periods=1).max() - 1
    armed, out = True, []
    for d, v in dd.items():
        if armed and v <= thr:
            out.append(d)
            armed = False
        elif not armed and v > reset:
            armed = True
    out = pd.DatetimeIndex(out)
    if start is not None:
        out = out[out >= pd.Timestamp(start)]
    if end is not None:
        out = out[out <= pd.Timestamp(end)]
    return out, dd


def last_dev_date() -> pd.Timestamp:
    """Last signal date usable without touching Test at 120d horizons (uniform purge)."""
    cal = bt.calendar()
    b = np.searchsorted(cal.values, bt.SPLITS[2][1].to_datetime64())
    return cal[b - 1 - bt.PURGE_DAYS]


def fmt(df, nd=4):
    return df.round(nd).to_string()


def add_xs_bench(O: pd.DataFrame, horizons=(20, 60, 120)) -> pd.DataFrame:
    """Supplementary DATE-matched benchmarks (benchmarks only, never features):
    fwd_xs_h   = mean fwd_ret_h of all stocks with a signal-able row on the same date
    fwd_xsdd_h = mean fwd_ret_h of all stocks on the same date in the same dd_252 bucket (bt.DD_BUCKETS).
    Rationale: bt's alpha_dd matches depth within the calendar YEAR; inside a crash year the shallow
    buckets' benchmark is dominated by pre-crash dates (bad forward returns) and deep buckets' by dates
    near the low, which flatters any 'resilient stock during a correction' signal. Date matching removes
    that market-timing component and leaves the pure cross-sectional effect."""
    bucket = pd.cut(O["dd_252"], bt.DD_BUCKETS, labels=False)
    for h in horizons:
        O[f"fwd_xs_{h}"] = O.groupby("date")[f"fwd_ret_{h}"].transform("mean").astype("float32")
        O[f"fwd_xsdd_{h}"] = O.groupby([O["date"], bucket])[f"fwd_ret_{h}"].transform("mean").astype("float32")
    return O


def xs_eval(mask, name: str, dedup_days: int = 20, horizons=(20, 60, 120)) -> pd.DataFrame:
    """Supplementary table on the same kept rows as bt.evaluate (same de-dup, same uniform purge,
    Train + Validation only): xs_alpha (vs same-date mean) and xsdd_alpha (vs same-date same-depth)."""
    O = bt._outcomes()
    if "fwd_xs_60" not in O.columns:
        add_xs_bench(O)
    m = bt._to_mask(mask)
    idx = np.flatnonzero(m)
    if dedup_days and len(idx):
        codes = O["ticker"].cat.codes.to_numpy()[idx]
        idx = idx[bt._dedup(codes, O["tix"].to_numpy()[idx], dedup_days)]
    S = O.iloc[idx].reset_index(drop=True)
    rows = []
    for h in horizons:
        lab = bt._split_labels(S["date"], "uniform", h)
        for sp in ("Train", "Validation"):
            g = S[(lab == sp) & S[f"fwd_ret_{h}"].notna().to_numpy()]
            if len(g) == 0:
                continue
            mon = g["date"].dt.to_period("M").to_numpy()
            r = {"name": name, "split": sp, "horizon": h, "n": len(g)}
            for k in ("xs", "xsdd"):
                a = (g[f"fwd_ret_{h}"] - g[f"fwd_{k}_{h}"]).to_numpy(float)
                mm = pd.Series(a).groupby(mon).mean().sort_index().to_numpy()
                r[f"{k}_alpha"] = np.nanmean(a)
                r[f"t_{k}"] = bt.nw_tstat(mm, int(np.ceil(h / 21)) + 1)
            rows.append(r)
    return pd.DataFrame(rows)


VARIANTS_CSV = RES / "variants.csv"
KEYCOLS = ["name", "split", "horizon", "n", "n_stocks", "alpha", "t_alpha", "alpha_dd", "t_alpha_dd",
           "ex_spy", "ex_sector", "hit", "p_beat_spy", "mae", "mfe", "ttp_median", "too_early"]


def run(mask, name: str, hypothesis: str, log: bool = True, note: str = "", dedup_days: int = 20,
        verbose: bool = True) -> pd.DataFrame:
    """bt.evaluate (+ supplementary date-matched alphas) at 20/60/120; append to results/C/variants.csv;
    log the variant in registry.csv (one row per variant)."""
    tab = bt.evaluate(mask, name, dedup_days=dedup_days, horizons=(5, 10, 20, 60, 120))
    xs = xs_eval(mask, name, dedup_days=dedup_days)
    tab = tab.merge(xs.drop(columns=["n"]), on=["name", "split", "horizon"], how="left")
    tab.insert(1, "hypothesis", hypothesis)
    hdr = not VARIANTS_CSV.exists()
    tab.to_csv(VARIANTS_CSV, mode="a", header=hdr, index=False, float_format="%.5f")
    if log:
        g = lambda sp, c: bt.pick(tab, 60, sp, c)
        dd = (f"alpha_dd60 train {g('Train','alpha_dd'):+.4f} (t {g('Train','t_alpha_dd'):.2f}) "
              f"val {g('Validation','alpha_dd'):+.4f} (t {g('Validation','t_alpha_dd'):.2f}); "
              f"xsdd60 train {g('Train','xsdd_alpha'):+.4f} val {g('Validation','xsdd_alpha'):+.4f}; "
              f"n train {g('Train','n'):.0f} val {g('Validation','n'):.0f}")
        bt.log_experiment(name, AGENT, hypothesis, 1, name, g("Train", "alpha"), g("Validation", "alpha"),
                          g("Validation", "t_alpha"), "explored", (note + " | " + dd).strip(" |"))
    if verbose:
        t = tab[tab.horizon.isin([20, 60, 120])]
        print(t[["name", "split", "horizon", "n", "alpha", "t_alpha", "alpha_dd", "t_alpha_dd", "xs_alpha",
                 "t_xs", "xsdd_alpha", "t_xsdd", "ex_spy", "ex_sector", "hit"]].round(4).to_string(header=False),
              flush=True)
    return tab
