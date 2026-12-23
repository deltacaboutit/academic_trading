"""Agent B -- round 2: controls for the best H5 variant (quiet decline), sensitivity sweeps, and
combinations of buying-pressure evidence (CIO experiment 7)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.buy_timing.scripts.B_common import run, short
from research.buy_timing.scripts.B_rules import load


def variants(P):
    S15 = (P.dd_252 <= -0.15) & (P.dist_sma50_atr < 0)
    V = {"H5": {}, "COMBO": {}}
    h5 = V["H5"]
    # control: price near lows without the volume condition, and the opposite (selling volume rising)
    h5["B_h5c_nearlow_only"] = S15 & (P.dd_20 <= -0.08)
    h5["B_h5c_nearlow_dvchg_gt0.2"] = S15 & (P.dd_20 <= -0.08) & (P.downvol_chg_20 > 0.2)
    # 1-D sweeps around the best
    for x in (-0.05, -0.12, -0.15):
        h5[f"B_h5_dvchg-0.2_dd20le{x}"] = S15 & (P.dd_20 <= x) & (P.downvol_chg_20 < -0.2)
    for y in (0.0, -0.1, -0.3, -0.4):
        h5[f"B_h5_dvchg{y}_nearlow"] = S15 & (P.dd_20 <= -0.08) & (P.downvol_chg_20 < y)
    for dd in (-0.10, -0.25):
        Sx = (P.dd_252 <= dd) & (P.dist_sma50_atr < 0)
        h5[f"B_h5_dvchg-0.2_nearlow_dd252le{dd}"] = Sx & (P.dd_20 <= -0.08) & (P.downvol_chg_20 < -0.2)
    # whole-volume contraction instead of down-day volume (is it about SELLERS or just quiet?)
    h5["B_h5_quiet_allvol_nearlow"] = S15 & (P.dd_20 <= -0.08) & (P.vol_z50 < -0.5)
    h5["B_h5_quiet_both_nearlow"] = S15 & (P.dd_20 <= -0.08) & (P.downvol_chg_20 < -0.2) & (P.upvol_chg_20 < 0)
    h5["B_h5_dvchg-0.2_upvolup_nearlow"] = S15 & (P.dd_20 <= -0.08) & (P.downvol_chg_20 < -0.2) & (P.upvol_chg_20 > 0)
    # ---- combinations (exp 7): count of independent buying-pressure clues inside setup & near lows ----
    clues = pd.concat([
        (P.downvol_chg_20 < -0.2),          # sellers' volume shrinking
        (P.ad_div_20 > 0.3),                # money flow better than price
        (P.rel_sec_20 > 0),                 # beating its sector
        (P.upvol_chg_20 > 0.3),             # buyers' volume rising
        (P.ll_ad_div > 0) & (P.bars_since_sl_conf <= 10),   # A/D higher at a lower low
    ], axis=1).sum(axis=1)
    base = S15 & (P.dd_20 <= -0.08)
    c = V["COMBO"]
    for k in (1, 2, 3):
        c[f"B_combo_nearlow_clues_ge{k}"] = base & (clues >= k)
    c["B_combo_nearlow_clues_eq0"] = base & (clues == 0)
    c["B_combo_S15_clues_ge3"] = S15 & (clues >= 3)
    c["B_combo_dvchg_relsec_nearlow"] = base & (P.downvol_chg_20 < -0.2) & (P.rel_sec_20 > 0)
    c["B_combo_dvchg_addiv_nearlow"] = base & (P.downvol_chg_20 < -0.2) & (P.ad_div_20 > 0.3)
    c["B_combo_dvchg_failedbd60"] = (P.dd_252 <= -0.10) & (P.failed_bd_60 == 1) & (P.downvol_chg_20 < -0.2)
    c["B_combo_dvchg_quiet_tr"] = base & (P.downvol_chg_20 < -0.2) & (P.tr_ratio_10_60 < 0.9)
    return V


def main(groups=None):
    P = load()
    V = variants(P)
    rows = []
    for hyp, d in V.items():
        if groups and hyp not in groups:
            continue
        for name, m in d.items():
            r = run(m.to_numpy(), name, hyp)
            rows.append(r)
            print(hyp, short(r), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
