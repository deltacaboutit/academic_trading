"""Agent G (Alpha Detective): rebuild every finalist mask UNCHANGED from the owning agent's frozen code.

Nothing is refit. Each family is built in its own process (memory) and saved, for ALL dates
(Train, Validation and Test), as boolean arrays aligned to bt.load_panel() rows:

    python -m research.buy_timing.scripts.G_masks D   # A B C E F also
    -> cache/G_masks_<family>.npz

Only signals (features known at the close of t) are built here; no outcome is read.
"""
from __future__ import annotations

import gc
import sys

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt

OUT = bt.CACHE


def _save(fam: str, M: dict):
    M = {k: np.asarray(v, bool) for k, v in M.items()}
    np.savez_compressed(OUT / f"G_masks_{fam}.npz", **M)
    for k, v in M.items():
        print(f"{fam} {k:40s} rows={int(v.sum()):>9,}")


def light_by_date() -> pd.Series:
    """D's traffic light per date (D_final.light on cache/D_dates.parquet)."""
    from research.buy_timing.scripts import D_common as DC
    from research.buy_timing.scripts.D_final import light
    return light(DC.dates())


def build_D():
    from research.buy_timing.scripts import D_common as DC
    L = light_by_date()
    P = bt.load_panel(["tix"])
    lab = L.reindex(pd.DatetimeIndex(P["date"])).fillna("n/a").to_numpy()
    V = DC.vehicles()
    green, red = lab == "GREEN", lab == "RED"
    yellow = lab == "YELLOW"
    M = {"D_GREEN_any_stock": green, "D_RED_any_stock": red,
         "D_V1_all": V["V1_decline15_60dhigh"], "D_V2_all": V["V2_rsi2lt10_dd60lt10"],
         "D_V1_GREEN": V["V1_decline15_60dhigh"] & green, "D_V2_GREEN": V["V2_rsi2lt10_dd60lt10"] & green,
         "D_V1_YELLOW": V["V1_decline15_60dhigh"] & yellow, "D_V2_YELLOW": V["V2_rsi2lt10_dd60lt10"] & yellow,
         "D_V1_RED": V["V1_decline15_60dhigh"] & red, "D_V2_RED": V["V2_rsi2lt10_dd60lt10"] & red}
    _save("D", M)
    L.to_frame("light").to_parquet(OUT / "G_light.parquet")


def build_A():
    from research.buy_timing.scripts.A_common import load
    from research.buy_timing.scripts.A_finalists import masks, PC, AC
    P = load(AC, PC)
    M = masks(P)
    _save("A", {"A_F1": M["A_F1_quiet_oversold_washout"], "A_F2": M["A_F2_stabilised_oversold_washout"],
                "A_F3": M["A_F3_quiet_oversold_vixpanic"], "A_CMP_dip_washout_all": M["CMP_dip_washout_all"],
                "A_CMP_dip_rsi2lt5": M["CMP_dip_rsi2<5"]})


def build_B():
    from research.buy_timing.scripts.B_robust import finalist_masks
    P = bt.load_panel(["dd_252", "dist_sma50_atr", "dd_20", "downvol_chg_20"])
    tr = pd.read_parquet(bt.CACHE / "B_custom.parquet", columns=["tr_ratio_10_60"])["tr_ratio_10_60"].to_numpy()
    F, R = finalist_masks(P, tr)
    z = np.load(bt.CACHE / "B_h17_masks.npz")
    M = {"B_F1": F["B_F1_quiet_decline"], "B_F2": F["B_F2_quiet_decline_tight"], "B_F3": F["B_F3_quiet_decline_broad"],
         "B_REF_nearlow_setup": R["REF_nearlow_setup"], "B_REF_loudselling": R["REF_nearlow_loudselling"]}
    for k in z.files:
        M["B_H17_" + k] = z[k]
    _save("B", M)


def build_C():
    from research.buy_timing.scripts.C_freeze import build_masks
    M = build_masks()
    P = bt.load_panel(["spy_dd_252"])
    _save("C", {"C_F1": M["F1_correction_momentum_leaders"], "C_F2": M["F2_fell_alone_calm_market"],
                "C_F3": M["F3_RSB_model_top20"], "C_REF_spydd10_any": (P["spy_dd_252"] <= -0.10).to_numpy()})


def build_E():
    """F1 from the frozen predictions file (walk-forward 2009-16, frozen final model from 2017 on).
    Checked against E_apply.f1_mask() (frozen pkl) for every row dated 2017+."""
    from research.buy_timing.scripts.E_apply import f1_mask, f2_mask
    n = len(bt.load_panel(["tix"]))
    Pr = pd.read_parquet(bt.CACHE / "E_pred_lgb_nosize.parquet", columns=["row", "date", "dix", "pred"])
    Pr = Pr[np.isfinite(Pr["pred"])]
    q = Pr.groupby("dix")["pred"].rank(pct=True)
    cnt = Pr.groupby("dix")["pred"].transform("size")
    f1 = np.zeros(n, bool)
    f1[Pr["row"].to_numpy()[((q > 0.95) & (cnt >= 20)).to_numpy()]] = True
    del Pr; gc.collect()
    f1_pkl = f1_mask()
    dates = bt.load_panel(["tix"])["date"].to_numpy()
    late = dates >= np.datetime64("2017-01-01")
    agree = (f1[late] == f1_pkl[late]).mean()
    print(f"E F1: predictions-file mask vs frozen-pkl mask agreement on 2017+ rows: {agree:.6f} "
          f"(file {int(f1[late].sum())}, pkl {int(f1_pkl[late].sum())})")
    f2 = f2_mask()
    P = bt.load_panel(["dd_60", "dd_252"])
    cand = ((P["dd_60"] <= -0.10) | (P["dd_252"] <= -0.15)).to_numpy()
    _save("E", {"E_F1": f1, "E_F1_pkl": f1_pkl, "E_F2": f2, "E_REF_candidates": cand})


def build_F():
    from research.buy_timing.scripts import F_lib as F
    sys.argv = sys.argv[:1]
    from research.buy_timing.scripts.F_final import finalists
    fin = finalists()
    a = F._D["a"]
    _save("F", {"F_WINNER_BROAD": fin["F_WINNER_BROAD_SHOCK"], "F_PANIC_W5": fin["F_PANIC_SHOCK_W5"],
                "F_GAP_WAIT": fin["F_GAP_WAIT"],
                "F_CTRL_rs70_drop3": (a["rs252_pct"] >= 0.7) & (a["r1"] <= -0.03),
                "F_CTRL_rs70_everyday": a["rs252_pct"] >= 0.7})


if __name__ == "__main__":
    fam = sys.argv[1]
    {"D": build_D, "A": build_A, "B": build_B, "C": build_C, "E": build_E, "F": build_F}[fam]()
