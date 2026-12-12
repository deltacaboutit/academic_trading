"""Agent A: formal variant runs through the shared harness (bt.evaluate, Train + Validation only).

python -m research.buy_timing.scripts.A_run H1 H2 ...   (groups to run; default all)
Every variant's full table is appended to results/A_variants.csv; one registry row per group.
Signals are LEVEL conditions; bt's 20-day per-stock de-duplication keeps the first day of each
episode (so a condition that stays true fires again only after 20 trading days).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.A_common import load, prev

PCOLS = ["tix", "dd_60", "dd_252", "rsi_2", "bb_z20", "dist_sma20_atr", "vol_ratio_10_60", "failed_bd_20",
         "failed_bd_60", "breadth_a50", "breadth_ad_10", "vix_pct_252", "vix_term", "rel_sec_20", "clv",
         "gap", "spy_above_200", "log_dvol_20", "sector_a50"]
ACOLS = ["A_drop1_atr", "A_drop5_atr", "A_vrel", "A_vrel_max5", "A_dvol5", "A_rng_max5", "A_gap_min5",
         "A_cpos", "A_cl_age20", "A_lo_age20", "A_clmx", "A_clmx_age", "A_clmx_hold", "A_rv10_rel_max20",
         "A_rvspike20", "A_ret5_xs", "A_ret20_xs", "A_idio5_atr"]
OUT = bt.RESULTS / "A_variants.csv"


def groups(P):
    g = {c: P[c].to_numpy(float) for c in PCOLS + ACOLS if c in P}
    dip = g["dd_60"] <= -0.10
    wash = g["breadth_a50"] < 0.25           # market washout: < 25% of stocks above their 50-day SMA
    nowash = g["breadth_a50"] >= 0.25
    G = {}
    # ---------------- H1 volume-confirmed washout ---------------------------------------------
    d5, vr, cp = g["A_drop5_atr"], g["A_vrel_max5"], g["A_cpos"]
    H1 = {}
    H1["H1_base_d2.5_v2.5_c0.5"] = (d5 <= -2.5) & (vr >= 2.5) & (cp >= 0.5)
    for x in (2.0, 3.5, 5.0):
        H1[f"H1_d{x}_v2.5_c0.5"] = (d5 <= -x) & (vr >= 2.5) & (cp >= 0.5)
    for v in (1.5, 2.0, 3.5):
        H1[f"H1_d2.5_v{v}_c0.5"] = (d5 <= -2.5) & (vr >= v) & (cp >= 0.5)
    H1["H1_d2.5_v2.5_cany"] = (d5 <= -2.5) & (vr >= 2.5)
    H1["H1_d2.5_v2.5_c0.67"] = (d5 <= -2.5) & (vr >= 2.5) & (cp >= 0.67)
    H1["H1_ctrl_d2.5_novol_c0.5"] = (d5 <= -2.5) & (cp >= 0.5)
    H1["H1_ctrl_d2.5_LOWvol<1.5_c0.5"] = (d5 <= -2.5) & (vr < 1.5) & (cp >= 0.5)
    H1["H1_ctrl_d2.5_LOWvol<1.5_cany"] = (d5 <= -2.5) & (vr < 1.5)
    H1["H1_base+wash"] = H1["H1_base_d2.5_v2.5_c0.5"] & wash
    H1["H1_base+nowash"] = H1["H1_base_d2.5_v2.5_c0.5"] & nowash
    H1["H1_base+dip15"] = H1["H1_base_d2.5_v2.5_c0.5"] & (g["dd_60"] <= -0.15)
    H1["H1_lowvol+wash"] = (d5 <= -2.5) & (vr < 1.5) & wash
    G["H1"] = H1
    # ---------------- H2 volatility normalisation vs buying the spike --------------------------
    H2 = {}
    sp, rr, la = g["A_rvspike20"], g["A_rv10_rel_max20"], g["A_lo_age20"]
    vrt = g["vol_ratio_10_60"]
    H2["H2_spike_buy_at_spike_s1.8"] = dip & (vrt >= 1.8)
    H2["H2_spike_buy_at_spike_s1.8_lowtoday"] = dip & (vrt >= 1.8) & (la == 0)
    H2["H2_norm_s1.8_r0.75_k5"] = dip & (sp >= 1.8) & (rr <= 0.75) & (la >= 5)
    for r in (0.6, 0.9):
        H2[f"H2_norm_s1.8_r{r}_k5"] = dip & (sp >= 1.8) & (rr <= r) & (la >= 5)
    for k in (3, 10):
        H2[f"H2_norm_s1.8_r0.75_k{k}"] = dip & (sp >= 1.8) & (rr <= 0.75) & (la >= k)
    for s in (1.5, 2.2):
        H2[f"H2_norm_s{s}_r0.75_k5"] = dip & (sp >= s) & (rr <= 0.75) & (la >= 5)
    H2[f"H2_spike_buy_at_spike_s1.5"] = dip & (vrt >= 1.5)
    H2[f"H2_spike_buy_at_spike_s2.2"] = dip & (vrt >= 2.2)
    H2["H2_norm_s1.8_r0.75_k5+wash"] = H2["H2_norm_s1.8_r0.75_k5"] & wash
    H2["H2_spike_s1.8+wash"] = H2["H2_spike_buy_at_spike_s1.8"] & wash
    G["H2"] = H2
    # ---------------- H3 failed breakdown vs MA cross -----------------------------------------
    H3 = {}
    f60, f20 = g["failed_bd_60"] > 0.5, g["failed_bd_20"] > 0.5
    H3["H3_fbd60"] = f60
    H3["H3_fbd20"] = f20
    H3["H3_fbd60_dip"] = f60 & dip
    H3["H3_fbd60_dip15"] = f60 & (g["dd_60"] <= -0.15)
    H3["H3_fbd60_vol1.5"] = f60 & (g["A_vrel"] >= 1.5)
    H3["H3_fbd60_LOWvol<1"] = f60 & (g["A_vrel"] < 1.0)
    H3["H3_fbd60_wash"] = f60 & wash
    H3["H3_fbd60_nowash"] = f60 & nowash
    H3["H3_fbd20_dip_wash"] = f20 & dip & wash
    G["H3"] = H3
    # ---------------- H4 short-term losers x volume x market washout --------------------------
    H4 = {}
    l5, l20, dv = g["A_ret5_xs"] <= 0.05, g["A_ret20_xs"] <= 0.05, g["A_dvol5"]
    hv, lv = dv >= 1.3, dv < 0.9
    H4["H4_L5"] = l5
    H4["H4_L5_hivol"] = l5 & hv
    H4["H4_L5_lovol"] = l5 & lv
    H4["H4_L5_wash"] = l5 & wash
    H4["H4_L5_nowash"] = l5 & nowash
    H4["H4_L5_hivol_wash"] = l5 & hv & wash
    H4["H4_L5_lovol_wash"] = l5 & lv & wash
    H4["H4_L5_hivol_nowash"] = l5 & hv & nowash
    H4["H4_L5_lovol_nowash"] = l5 & lv & nowash
    H4["H4_L20"] = l20
    H4["H4_L20_hivol_wash"] = l20 & hv & wash
    H4["H4_L20_lovol_wash"] = l20 & lv & wash
    G["H4"] = H4
    # ---------------- Mean reversion x exhaustion (A_MR) --------------------------------------
    MR = {}
    r2 = g["rsi_2"] < 5
    idio_small = g["A_idio5_atr"] >= -1.0     # 5-day drop mostly explained by beta x market
    MR["MR_dip_rsi2<5"] = dip & r2
    MR["MR_dip_rsi2<5_wash"] = dip & r2 & wash
    MR["MR_dip_rsi2<5_nowash"] = dip & r2 & nowash
    MR["MR_dip_rsi2<5_closelow<0.25"] = dip & r2 & (cp < 0.25)
    MR["MR_dip_rsi2<5_closehigh>=0.5"] = dip & r2 & (cp >= 0.5)
    MR["MR_dip_rsi2<5_nogap>-1%"] = dip & r2 & (g["A_gap_min5"] > -0.01)
    MR["MR_dip_rsi2<5_gap<=-3%"] = dip & r2 & (g["A_gap_min5"] <= -0.03)
    MR["MR_dip_rsi2<5_lowvol<1.5"] = dip & r2 & (vr < 1.5)
    MR["MR_dip_rsi2<5_hivol>=2.5"] = dip & r2 & (vr >= 2.5)
    MR["MR_dip_rsi2<5_idiosmall"] = dip & r2 & idio_small
    MR["MR_dip_rsi2<5_idiobig<-2"] = dip & r2 & (g["A_idio5_atr"] < -2.0)
    MR["MR_dip_rsi2<5_idiosmall_wash"] = dip & r2 & idio_small & wash
    MR["MR_dip_bbz<-2_wash"] = dip & (g["bb_z20"] <= -2) & wash
    MR["MR_dip_d5<-2.5_wash"] = dip & (d5 <= -2.5) & wash
    MR["MR_dip_sma20<-3atr_wash"] = dip & (g["dist_sma20_atr"] <= -3) & wash
    MR["MR_dip_rsi2<5_idiosmall_lowvol_wash"] = dip & r2 & idio_small & (vr < 1.5) & wash
    MR["MR_dip_rsi2<5_stab_k3"] = dip & (prev(P, "rsi_2", 3) < 5) & (la >= 3)
    MR["MR_dip_rsi2<5_stab_k3_wash"] = MR["MR_dip_rsi2<5_stab_k3"] & wash
    G["MR"] = MR
    # ---------------- Climax vs after stabilisation (CL) --------------------------------------
    CL = {}
    age, hold = g["A_clmx_age"], g["A_clmx_hold"]
    CL["CL_k0_climaxday"] = g["A_clmx"] > 0.5
    for k in (1, 2, 3, 5, 10):
        CL[f"CL_k{k}_held"] = (age == k) & (hold > 0.5)
        CL[f"CL_k{k}_broke"] = (age == k) & (hold < 0.5)
    CL["CL_k0_climaxday_wash"] = CL["CL_k0_climaxday"] & wash
    CL["CL_k5_held_wash"] = CL["CL_k5_held"] & wash
    G["CL"] = CL
    # ---------------- market washout entries (context for every finalist) ---------------------
    MW = {}
    MW["MW_all_stocks_wash<0.25"] = wash
    MW["MW_dip_wash"] = dip & wash
    MW["MW_all_breadth<0.15"] = g["breadth_a50"] < 0.15
    MW["MW_dip_wash_vixterm>1"] = dip & wash & (g["vix_term"] > 1.0)
    G["MW"] = MW
    # ---------------- finalist sensitivity sweeps (one dimension at a time) --------------------
    FQ, FS = {}, {}
    def quiet(b=0.25, r=5, v=1.5, i=-1.0, wmask=None):
        w = (g["breadth_a50"] < b) if wmask is None else wmask
        return dip & (g["rsi_2"] < r) & (g["A_idio5_atr"] >= i) & (vr < v) & w
    FQ["FQ_base_b.25_r5_v1.5_i-1"] = quiet()
    for b in (0.15, 0.20, 0.30, 0.35):
        FQ[f"FQ_b{b}"] = quiet(b=b)
    for r in (2, 10, 15):
        FQ[f"FQ_r{r}"] = quiet(r=r)
    for v in (1.25, 2.0, 99):
        FQ[f"FQ_v{v}"] = quiet(v=v)
    for i in (-0.5, -1.5, -99):
        FQ[f"FQ_i{i}"] = quiet(i=i)
    FQ["FQ_vixpct>=0.9"] = quiet(wmask=g["vix_pct_252"] >= 0.9)
    FQ["FQ_vixterm>1"] = quiet(wmask=g["vix_term"] > 1.0)
    FQ["FQ_nowash"] = quiet(wmask=g["breadth_a50"] >= 0.25)
    FQ["FQ_dip15"] = quiet() & (g["dd_60"] <= -0.15)
    G["FQ"] = FQ
    r3 = {k: prev(P, "rsi_2", k) for k in (1, 2, 3, 5, 7)}
    def stab(k=3, b=0.25, r=5, wmask=None):
        w = (g["breadth_a50"] < b) if wmask is None else wmask
        return dip & (r3[k] < r) & (la >= k) & w
    FS["FS_base_k3_b.25_r5"] = stab()
    for k in (1, 2, 5, 7):
        FS[f"FS_k{k}"] = stab(k=k)
    for b in (0.15, 0.20, 0.30, 0.35):
        FS[f"FS_b{b}"] = stab(b=b)
    for r in (2, 10, 15):
        FS[f"FS_r{r}"] = stab(r=r)
    FS["FS_vixpct>=0.9"] = stab(wmask=g["vix_pct_252"] >= 0.9)
    FS["FS_vixterm>1"] = stab(wmask=g["vix_term"] > 1.0)
    FS["FS_nowash"] = stab(wmask=g["breadth_a50"] >= 0.25)
    FS["FS_lowvol<1.5"] = stab() & (vr < 1.5)
    FS["FS_idiosmall"] = stab() & (g["A_idio5_atr"] >= -1.0)
    FS["FS_k3_now_not_low_rsi2_any"] = dip & (la >= 3) & (g["A_cl_age20"] >= 3) & (r3[3] < 5) & wash
    G["FS"] = FS
    return G


def run(names):
    P = load(ACOLS, ["tix"] + PCOLS[1:])
    G = groups(P)
    del P
    old = pd.read_csv(OUT) if OUT.exists() else None
    for gname in names:
        parts = []
        for vname, m in G[gname].items():
            t = bt.evaluate(m, vname, horizons=(5, 10, 20, 60, 120))
            t.insert(1, "group", gname)
            parts.append(t)
            s = t[t.horizon.isin([20, 60, 120])]
            print(vname, " | ".join(f"{r.split[:1]}{r.horizon}: n={r.n} a={r.alpha:+.4f}({r.t_alpha:+.1f}) "
                                    f"add={r.alpha_dd:+.4f}({r.t_alpha_dd:+.1f})" for r in s.itertuples()), flush=True)
        T = pd.concat(parts, ignore_index=True)
        if old is not None:
            old = old[~old["name"].isin(T["name"])]
            old = pd.concat([old, T], ignore_index=True)
        else:
            old = T
        old.to_csv(OUT, index=False, float_format="%.5f")


if __name__ == "__main__":
    run(sys.argv[1:] or ["H1", "H2", "H3", "H4", "MR", "CL", "MW"])
