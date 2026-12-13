"""Agent G step 1: re-score every finalist (and its control) on Train + Validation with all yardsticks,
horizons 20/60/120, survivorship stress (drop dd_252 <= -0.5; large/liquid only; listed by 2002) and a
regime split (SPY above/below its 200-day average). Test is NOT touched here.

    python -m research.buy_timing.scripts.G_step1
-> results/G/step1_trainval.csv, results/G/step1_etf_green.csv
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts import G_common as G

RES = bt.RESULTS / "G"
RES.mkdir(parents=True, exist_ok=True)

FINALISTS = {   # name -> (family, role)
    "D_V1_GREEN": "timing", "D_V2_GREEN": "timing", "D_GREEN_any_stock": "timing",
    "D_V1_RED": "caution", "D_V2_RED": "caution",
    "A_F1": "timing", "A_F2": "timing", "A_F3": "timing",
    "B_F1": "selection", "B_F2": "selection", "B_F3": "selection",
    "C_F1": "selection", "C_F2": "selection", "C_F3": "selection",
    "E_F1": "selection", "E_F2": "selection",
    "F_WINNER_BROAD": "selection", "F_PANIC_W5": "timing", "F_GAP_WAIT": "wait",
}
CONTROLS = ["D_V1_all", "D_V2_all", "D_V1_YELLOW", "D_V2_YELLOW", "A_CMP_dip_washout_all", "A_CMP_dip_rsi2lt5",
            "B_REF_nearlow_setup", "B_REF_loudselling", "C_REF_spydd10_any", "E_REF_candidates",
            "F_CTRL_rs70_drop3", "F_CTRL_rs70_everyday"] + [f"B_H17_{k}" for k in
            ("NAIVE", "E_QUIET", "E_CLUES2", "E_OVERSOLD", "E_RS", "C_STRUCT", "C_FAILBD", "D_SMA50", "D_BRK50")]


def load_masks() -> dict:
    M = {}
    for fam in "DABCEF":
        z = np.load(bt.CACHE / f"G_masks_{fam}.npz")
        for k in z.files:
            M[k] = z[k]
    return M


def stress_groups() -> dict:
    P = bt.load_panel(["dd_252", "spy_above_200"])
    first = P.groupby("ticker", observed=True)["date"].transform("min")
    g = {"dd50": np.where(P["dd_252"].to_numpy() <= -0.5, "dd<=-50", "dd>-50"),
         "liquid": np.where(G.liquid_mask(), "liquid_top50", "less_liquid"),
         "listed2002": np.where(first.to_numpy() <= np.datetime64("2002-12-31"), "listed_by_2002", "later"),
         "spy200": np.where(P["spy_above_200"].isna().to_numpy(), "n/a",
                            np.where(P["spy_above_200"].to_numpy() > 0.5, "SPY>200d", "SPY<200d"))}
    del P, first
    gc.collect()
    return g


def main():
    M = load_masks()
    grp = stress_groups()
    parts = []
    for nm in list(FINALISTS) + CONTROLS:
        t = G.score(M[nm], nm, groups=grp)
        t.insert(1, "role", FINALISTS.get(nm, "control"))
        parts.append(t)
        r = t[(t.group == "all") & (t.horizon == 60)]
        print(G.fmt(r, ["name", "split", "n", "n_months", "n_episodes", "top3m", "alpha_dd", "t_alpha_dd",
                        "alpha_sd", "t_alpha_sd", "timing", "ex_spy", "spy_fair", "t_spy_fair"]), flush=True)
    T = pd.concat(parts, ignore_index=True)
    T.to_csv(RES / "step1_trainval.csv", index=False, float_format="%.5f")
    # D1: GREEN on survivorship-free ETFs (date level)
    L = pd.read_parquet(bt.CACHE / "G_light.parquet")["light"]
    E = pd.concat([G.etf_timing(L == "GREEN", "D1_GREEN_ETF", assets=tuple(G.ETF_LIST) + ("SECT",)),
                   G.etf_timing(L == "RED", "D3_RED_ETF", assets=("SPY", "QQQ", "IWM", "SECT"))])
    E.to_csv(RES / "step1_etf_green.csv", index=False, float_format="%.5f")
    print(E[E.asset.isin(["SPY", "QQQ", "IWM", "SECT"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
