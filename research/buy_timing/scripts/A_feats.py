"""Agent A (capitulation / selling exhaustion): derived point-in-time features.

Every feature on row (t, ticker) uses the stock's own OHLCV through the CLOSE of t only
(trailing windows, shifts into the past). Rows are aligned to bt.load_panel() order.
Output: research/buy_timing/cache/A_feats.parquet (git-ignored cache).

Run:  python -m research.buy_timing.scripts.A_feats

Feature definitions (n-day windows count the stock's own clean rows and include t):
  A_drop1_atr, A_drop3_atr, A_drop5_atr, A_drop10_atr : (C_t / C_{t-k} - 1) / atr_pct_t
        (k-day return in units of today's ATR%; ATR = Wilder ATR(14), same as the panel)
  A_vz_max5     : max of vol_z50 over the last 5 days (panel definition of vol_z50)
  A_vz_mean5    : mean of vol_z50 over the last 5 days
  A_vrel        : V_t / mean(V over the last 50 days incl. t)  (relative volume, "2.5x")
  A_vrel_max5   : max of A_vrel over the last 5 days
  A_dvol5       : sum of V on down days (C_t < C_{t-1}) over the last 5 days / (5 * mean V over 50)
  A_rng_max5    : max of range_z20 over the last 5 days
  A_gap_min5    : min of the open gap (O_t/C_{t-1}-1) over the last 5 days
  A_cl_age20    : bars since the lowest CLOSE of the last 20 days (0 = today is the low; latest if tied)
  A_lo_age20    : bars since the lowest LOW of the last 20 days
  A_lo_age60    : bars since the lowest LOW of the last 60 days
  A_cpos        : (C - L) / (H - L), close location in today's range (0 = at the low)
  A_clmx        : CLIMAX DAY flag = C_t < C_{t-1} AND vol_z50_t >= 2 AND A_drop5_atr_t <= -2.5
  A_clmx_age    : bars since the latest climax day (0 = today), NaN if none in the last 60 bars
  A_clmx_cpos   : close location (C-L)/(H-L) on that latest climax day
  A_clmx_hold   : 1 if no LOW since the climax day (days climax+1..t) undercut the climax-day low
  A_clmx_ret    : C_t / C_climax - 1
  A_rv10_rel_max20 : rvol_10_t / max(rvol_10 over the last 20 days)
  A_rvspike20   : max of vol_ratio_10_60 over the last 20 days
  A_rvpeak_age  : bars since the max of rvol_10 over the last 20 days
  A_ret5_xs, A_ret20_xs : cross-sectional percentile rank of ret_5 / ret_20 among all panel
                  stocks on date t (0 = worst loser) -- same-date data only
  A_spy_ret5    : SPY 5-day return (on the stock's dates, SPY re-indexed)
  A_idio5       : ret_5 - beta_60 * A_spy_ret5 (idiosyncratic 5-day return)
  A_idio5_atr   : A_idio5 / atr_pct
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from research.buy_timing.lib import bt, panel

OUT = bt.CACHE / "A_feats.parquet"


def per_ticker(d: pd.DataFrame, spyC: pd.Series) -> pd.DataFrame:
    O, H, L, C, V = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    f = pd.DataFrame(index=d.index)
    pc = C.shift(1)
    tr = pd.concat([H - L, (H - pc).abs(), (L - pc).abs()], axis=1).max(axis=1)
    atr = panel.wilder(tr, 14)
    atr_pct = atr / C
    for k in (1, 3, 5, 10):
        f[f"A_drop{k}_atr"] = (C / C.shift(k) - 1) / atr_pct
    lv = np.log(V)
    vz = (lv - lv.rolling(50).mean()) / lv.rolling(50).std()
    f["A_vz_max5"] = vz.rolling(5).max()
    f["A_vz_mean5"] = vz.rolling(5).mean()
    vrel = V / V.rolling(50).mean()
    f["A_vrel"] = vrel
    f["A_vrel_max5"] = vrel.rolling(5).max()
    down = C < pc
    f["A_dvol5"] = (V * down).rolling(5).sum() / (5 * V.rolling(50).mean())
    rng = (H - L) / C
    rz = (rng - rng.shift(1).rolling(20).mean()) / rng.shift(1).rolling(20).std()
    f["A_rng_max5"] = rz.rolling(5).max()
    f["A_gap_min5"] = (O / pc - 1).rolling(5).min()
    f["A_cl_age20"] = panel.age_of_extreme(C.to_numpy(), 20, "min")
    f["A_lo_age20"] = panel.age_of_extreme(L.to_numpy(), 20, "min")
    f["A_lo_age60"] = panel.age_of_extreme(L.to_numpy(), 60, "min")
    cpos = ((C - L) / (H - L)).to_numpy()
    f["A_cpos"] = cpos
    clmx = (down & (vz >= 2) & (f["A_drop5_atr"] <= -2.5)).to_numpy()
    f["A_clmx"] = clmx.astype(float)
    n = len(d)
    age = np.full(n, np.nan); ccp = np.full(n, np.nan); hold = np.full(n, np.nan); cret = np.full(n, np.nan)
    Lv, Cv = L.to_numpy(), C.to_numpy()
    last = -10 ** 9; lowc = np.nan; minlow_after = np.inf
    for i in range(n):
        if clmx[i]:
            last = i; lowc = Lv[i]; minlow_after = np.inf
        elif last >= 0:
            minlow_after = min(minlow_after, Lv[i])
        if i - last <= 60:
            age[i] = i - last
            ccp[i] = cpos[last]
            hold[i] = 1.0 if minlow_after >= lowc else 0.0
            cret[i] = Cv[i] / Cv[last] - 1
    f["A_clmx_age"], f["A_clmx_cpos"], f["A_clmx_hold"], f["A_clmx_ret"] = age, ccp, hold, cret
    lr = np.log(C).diff()
    rv10 = lr.rolling(10).std() * np.sqrt(252)
    rv60 = lr.rolling(60).std() * np.sqrt(252)
    f["A_rv10_rel_max20"] = rv10 / rv10.rolling(20).max()
    f["A_rvspike20"] = (rv10 / rv60).rolling(20).max()
    f["A_rvpeak_age"] = panel.age_of_extreme(rv10.fillna(-1).to_numpy(), 20, "max")
    s = spyC.reindex(d.index)
    f["A_spy_ret5"] = s / s.shift(5) - 1
    return f


def build():
    P = bt.load_panel(["ret_5", "ret_20", "beta_60", "atr_pct"])
    spyC = panel.load_etf("SPY")["Close"]
    parts = []
    for t in P["ticker"].cat.categories:
        d = panel.load_stock(t)
        if d is None:
            continue
        f = per_ticker(d, spyC)
        f.index.name = "date"
        f = f.reset_index()
        f.insert(1, "ticker", t)
        parts.append(f.astype({c: "float32" for c in f.columns if c.startswith("A_")}))
    F = pd.concat(parts, ignore_index=True)
    key = P[["date", "ticker"]].astype({"ticker": str})
    F = key.merge(F, on=["date", "ticker"], how="left")
    assert len(F) == len(P) and (F["date"].to_numpy() == P["date"].to_numpy()).all()
    F["A_ret5_xs"] = P.groupby("date")["ret_5"].rank(pct=True).astype("float32")
    F["A_ret20_xs"] = P.groupby("date")["ret_20"].rank(pct=True).astype("float32")
    F["A_idio5"] = (P["ret_5"] - P["beta_60"] * F["A_spy_ret5"]).astype("float32")
    F["A_idio5_atr"] = (F["A_idio5"] / P["atr_pct"]).astype("float32")
    F.drop(columns=["date", "ticker"]).to_parquet(OUT)
    print("rows", len(F), "nan share:\n", F.isna().mean().round(3).to_string())


if __name__ == "__main__":
    build()
