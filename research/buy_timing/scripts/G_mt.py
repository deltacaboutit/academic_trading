"""Agent G step 4: multiple-testing correction (Train / Validation only; Test is not used here).

(1) Registry-wide bounds: Bonferroni / Sidak over every logged variant (sum of variants_tried), with a
    small-sample correction (Student t with df = signal months - 1) because monthly NW t-statistics
    from 8-15 months are badly overstated.
(2) Block-bootstrap Romano-Wolf StepM (studentised max-t, which also gives White's Reality Check
    p-value for the best variant) on CALENDAR-TIME monthly series: for every rebuildable variant, the
    monthly mean alpha in months with signals and 0 in months without (no position = no alpha).
    Universe = all finalists + controls + B H17 models + D light states + one-dimensional parameter
    sweeps of the finalists that can be rebuilt exactly from panel columns (the visible part of the
    search). Circular blocks of 3 months, 2000 draws, same month indices for all series.

    python -m research.buy_timing.scripts.G_mt   -> results/G/mt_*.csv
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
from scipy import stats

from research.buy_timing.lib import bt
from research.buy_timing.scripts import G_common as G
from research.buy_timing.scripts.G_step1 import load_masks

RES = bt.RESULTS / "G"
H = 60


def sweeps() -> dict:
    """1-D sweeps around finalists, rebuilt from panel / agent caches (signals only)."""
    P = bt.load_panel(["tix", "dd_20", "dd_60", "dd_252", "rsi_2", "breadth_a50", "breadth_ad_10", "vix_pct_252",
                       "dist_sma50_atr", "downvol_chg_20", "rally_252low", "ret_1", "ret_252", "spy_dd_252"])
    A = pd.read_parquet(bt.CACHE / "A_feats.parquet", columns=["A_vrel_max5", "A_lo_age20"])
    tix = P["tix"].to_numpy()
    r2 = P["rsi_2"].to_numpy()

    def lag(x, k):
        y = np.r_[np.full(k, np.nan), x[:-k]]
        y[tix < k] = np.nan
        return y
    S = {}
    dip = P["dd_60"].to_numpy() <= -0.10
    vr = A["A_vrel_max5"].to_numpy()
    b50 = P["breadth_a50"].to_numpy()
    for c in (0.15, 0.20, 0.30, 0.35):
        S[f"sw_A_F1_breadth{c}"] = dip & (r2 < 5) & (vr < 1.5) & (b50 < c)
    for c in (2, 10, 15):
        S[f"sw_A_F1_rsi{c}"] = dip & (r2 < c) & (vr < 1.5) & (b50 < 0.25)
    S["sw_A_F1_vrel1.25"] = dip & (r2 < 5) & (vr < 1.25) & (b50 < 0.25)
    S["sw_A_F1_novol"] = dip & (r2 < 5) & (b50 < 0.25)
    lo = A["A_lo_age20"].to_numpy()
    for k in (1, 2, 5, 7):
        S[f"sw_A_F2_k{k}"] = dip & (lag(r2, k) < 5) & (lo >= k) & (b50 < 0.25)
    base = (P["dd_252"].to_numpy() <= -0.15) & (P["dist_sma50_atr"].to_numpy() < 0)
    dv = P["downvol_chg_20"].to_numpy()
    d20 = P["dd_20"].to_numpy()
    for c in (0.0, -0.1, -0.2, -0.4):
        S[f"sw_B_F1_dv{c}"] = base & (d20 <= -0.08) & (dv < c)
    for c in (-0.05, -0.12, -0.15):
        S[f"sw_B_F1_dd20{c}"] = base & (d20 <= c) & (dv < -0.3)
    rally = P["rally_252low"].to_numpy()
    cand = dip | (P["dd_252"].to_numpy() <= -0.15)
    for c in (0.8, 1.2, 1.5):
        S[f"sw_E_F2_rally{c}"] = cand & (rally > c)
    rk = P.groupby("date")["ret_252"].rank(pct=True).to_numpy()
    sdd = P["spy_dd_252"].to_numpy()
    for c in (0.7, 0.9):
        S[f"sw_C_F1_rank{c}"] = (sdd <= -0.10) & (rk >= c)
    for c in (-0.15, -0.20):
        S[f"sw_C_F1_spydd{c}"] = (sdd <= c) & (rk >= 0.8)
    r1 = P["ret_1"].to_numpy()
    X = pd.read_parquet(bt.CACHE / "F_ohlcv.parquet", columns=["spyC", "secC"])
    spy1 = X["spyC"].to_numpy() / lag(X["spyC"].to_numpy(), 1) - 1
    sec1 = X["secC"].to_numpy() / lag(X["secC"].to_numpy(), 1) - 1
    broad = (sec1 <= -0.01) | (spy1 <= -0.01)
    for c in (-0.04, -0.06, -0.08):
        S[f"sw_F_WB_drop{c}"] = (r1 <= c) & broad & (rk >= 0.7)
    for c in (0.6, 0.8):
        S[f"sw_F_WB_rank{c}"] = (r1 <= -0.05) & broad & (rk >= c)
    L = pd.read_parquet(bt.CACHE / "G_light.parquet")["light"]
    D = pd.read_parquet(bt.CACHE / "D_dates.parquet", columns=["breadth_ad_10", "spy_days_below_200"])
    v2 = (r2 < 10) & (P["dd_60"].to_numpy() < -0.10)
    dates = pd.DatetimeIndex(P["date"])
    for c in (-0.10, -0.15, -0.25, -0.30):
        g = ((D["breadth_ad_10"] < c) & ~(D["spy_days_below_200"] > 60)).reindex(dates).fillna(False).to_numpy()
        S[f"sw_D_V2_GREEN{c}"] = v2 & g
    del P, A, X
    gc.collect()
    return S


def calendar_series(mask, col, split) -> pd.Series:
    out = G.outcomes()
    idx = G.kept_index(mask)
    Sx = out.iloc[idx]
    lab = bt._split_labels(Sx["date"], "uniform", H)
    Sx = Sx[(lab == split) & Sx[f"fwd_ret_{H}"].notna().to_numpy()]
    ref = {"alpha_dd": "fwd_dbase_", "alpha_sd": "fwd_sdbase_"}[col]
    x = Sx[f"fwd_ret_{H}"].to_numpy(float) - Sx[f"{ref}{H}"].to_numpy(float)
    return pd.Series(x).groupby(Sx["date"].dt.to_period("M").to_numpy()).mean()


def month_index(split) -> pd.PeriodIndex:
    out = G.outcomes()
    d = out["date"].drop_duplicates()
    lab = bt._split_labels(d, "uniform", H)
    return pd.PeriodIndex(d[lab == split].dt.to_period("M").unique()).sort_values()


def stepm(Xm: pd.DataFrame, B=2000, block=3, seed=0) -> pd.DataFrame:
    """Romano-Wolf StepM with studentised statistics; circular block bootstrap over months.
    H0_k: mean_k <= 0. Returns stepdown-adjusted p-values (p_rw); p of the max is White's RC."""
    X = Xm.to_numpy(float)
    T, K = X.shape
    mu = X.mean(0)
    sd = X.std(0, ddof=1)
    sd[sd == 0] = np.nan
    tstat = np.sqrt(T) * mu / sd
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    boot = np.empty((B, K))
    Xc = X - mu
    for b in range(B):
        st = rng.integers(0, T, nb)
        ii = (st[:, None] + np.arange(block)[None, :]).ravel()[:T] % T
        Y = Xc[ii]
        boot[b] = np.sqrt(T) * Y.mean(0) / sd
    order = np.argsort(-np.nan_to_num(tstat, nan=-99))
    padj = np.full(K, np.nan)
    active = list(order)
    prev = 0.0
    for k in order:
        mx = np.nanmax(boot[:, active], axis=1)
        p = float((mx >= tstat[k]).mean())
        prev = max(prev, p)
        padj[k] = prev
        active.remove(k)
        if not active:
            break
    single = np.array([(boot[:, j] >= tstat[j]).mean() for j in range(K)])
    return pd.DataFrame({"variant": Xm.columns, "T_months": T, "mean_monthly_calendar": mu, "t_iid": tstat,
                         "p_single_boot": single, "p_romano_wolf": padj}).sort_values("t_iid", ascending=False)


def registry_bounds():
    r = pd.read_csv(bt.REGISTRY)
    N = int(r["variants_tried"].sum())
    T1 = pd.read_csv(RES / "step1_trainval.csv")
    v = T1[(T1.group == "all") & (T1.horizon == H) & (T1.split == "Validation") & (T1.role != "control")]
    rows = []
    for _, x in v.iterrows():
        prim = "alpha_sd" if x["role"] == "selection" else "alpha_dd"
        t, df = x["t_" + prim], max(int(x["n_months"]) - 1, 1)
        sgn = -1 if x["role"] in ("wait", "caution") else 1
        p_norm = 1 - stats.norm.cdf(sgn * t)
        p_t = 1 - stats.t.cdf(sgn * t, df)
        rows.append({"finalist": x["name"], "primary": prim, "val_t": t, "val_months": x["n_months"],
                     "p_normal": p_norm, "p_student_df_months": p_t,
                     "bonferroni_N": N, "bonf_pass_normal": p_norm * N < 0.05, "bonf_pass_student": p_t * N < 0.05,
                     "sidak_expected_max_t": np.sqrt(2 * np.log(N)),
                     "bonf_pass_N_eff_100_student": p_t * 100 < 0.05})
    return pd.DataFrame(rows), N, r


def main():
    M = load_masks()
    keep = [k for k in M if not k.startswith("E_F1_pkl") and k not in ("D_V1_RED", "D_V2_RED", "F_GAP_WAIT",
                                                                       "E_REF_candidates", "F_CTRL_rs70_everyday")]
    U = {k: M[k] for k in keep}
    U.update(sweeps())
    del M
    gc.collect()
    print("variants in bootstrap universe:", len(U), flush=True)
    res = []
    for split in ("Train", "Validation"):
        months = month_index(split)
        for col in ("alpha_dd", "alpha_sd"):
            cols = {}
            for k, m in U.items():
                s = calendar_series(m, col, split)
                cols[k] = s.reindex(months).fillna(0.0)
            Xm = pd.DataFrame(cols, index=months)
            Xm = Xm.loc[:, Xm.abs().sum() > 0]
            R = stepm(Xm)
            R.insert(0, "split", split)
            R.insert(1, "yardstick", col)
            res.append(R)
            print(split, col, "K =", Xm.shape[1], "T =", Xm.shape[0], flush=True)
            print(R.head(12).round(4).to_string(index=False), flush=True)
    R = pd.concat(res, ignore_index=True)
    R.to_csv(RES / "mt_stepm.csv", index=False, float_format="%.5f")
    B, N, r = registry_bounds()
    B.to_csv(RES / "mt_registry_bounds.csv", index=False, float_format="%.6f")
    print("registry variants N =", N)
    print(B.round(5).to_string(index=False))
    # empirical spread of Validation t across the registry (all agents mix alpha / alpha_dd / xsdd t's)
    t = r["t_val"].dropna()
    print("registry Validation t: n", len(t), "share |t|>=2:", round((t.abs() >= 2).mean(), 3),
          "share t>=3:", round((t >= 3).mean(), 3), "max", t.max())


if __name__ == "__main__":
    main()
