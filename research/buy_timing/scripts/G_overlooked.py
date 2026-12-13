"""Agent G step 5: four pre-stated "overlooked" checks (G_preregistration.md), Train/Validation ONLY.

 1. Light + selection: does a selection rank add anything inside GREEN days beyond the light alone?
 2. Bottom types by regime: capitulation (A_F1/A_F2), accumulation (B_F1), relative strength
    (C_F1, E_F2, F_WINNER_BROAD) by SPY 200-day state and by light.
 3. DCA vs lump sum around GREEN episodes (SPY, survivorship-free).
 4. Graded light: SPY 60-day forward return by breadth_ad_10 bucket.

    python -m research.buy_timing.scripts.G_overlooked  -> results/G/over_*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts import G_common as G
from research.buy_timing.scripts.G_step1 import load_masks

RES = bt.RESULTS / "G"
ROOT = bt.BT_DIR.parent.parent


def check1_2(M, lab):
    green = lab == "GREEN"
    yellow = lab == "YELLOW"
    sets = {
        "GREEN_any_dipped(E candidates)": M["E_REF_candidates"] & green,
        "GREEN_V1": M["D_V1_GREEN"], "GREEN_V2": M["D_V2_GREEN"],
        "GREEN_and_E_F1": M["E_F1"] & green, "YELLOW_and_E_F1": M["E_F1"] & yellow,
        "GREEN_and_B_F1": M["B_F1"] & green, "YELLOW_and_B_F1": M["B_F1"] & yellow,
        "GREEN_and_A_F2": M["A_F2"] & green, "NOTGREEN_A_F2": M["A_F2"] & ~green,
        "GREEN_and_E_F2": M["E_F2"] & green, "GREEN_and_F_WINNER": M["F_WINNER_BROAD"] & green,
    }
    t1 = pd.concat([G.score(m, k, horizons=(60, 120)) for k, m in sets.items()], ignore_index=True)
    t1.to_csv(RES / "over_1_light_plus_selection.csv", index=False, float_format="%.5f")
    P = bt.load_panel(["spy_above_200"])
    reg = np.where(P["spy_above_200"].to_numpy() > 0.5, "SPY>200d", "SPY<200d")
    grp = {"spy200": reg, "light": lab}
    types = {"A_capitulation_F1": M["A_F1"], "A_capitulation_F2": M["A_F2"], "B_accumulation_F1": M["B_F1"],
             "C_relstrength_F1": M["C_F1"], "E_winner_pullback_F2": M["E_F2"], "F_winner_shock": M["F_WINNER_BROAD"],
             "E_model_F1": M["E_F1"]}
    t2 = pd.concat([G.score(m, k, horizons=(60,), groups=grp) for k, m in types.items()], ignore_index=True)
    t2.to_csv(RES / "over_2_types_by_regime.csv", index=False, float_format="%.5f")
    return t1, t2


def check3(L):
    """SPY: lump sum at the open after the first GREEN day of an episode vs equal tranches at the next
    5/10/20 opens vs waiting 10 days. Value measured at the close 60 and 120 trading days after the
    first GREEN day (same end date for all schemes)."""
    s = pd.read_parquet(ROOT / "price_data" / "SPY.parquet")[["Open", "Close"]]
    s.index = pd.to_datetime(s.index)
    s = s[s.index.isin(L.index)]
    g = (L.reindex(s.index) == "GREEN").to_numpy()
    pos = np.flatnonzero(g)
    starts = [p for i, p in enumerate(pos) if i == 0 or p - pos[i - 1] > 20]
    O, C = s["Open"].to_numpy(float), s["Close"].to_numpy(float)
    rows = []
    for p in starts:
        for h in (60, 120):
            end = p + h
            if end >= len(C):
                continue
            r = {}
            r["lump"] = C[end] / O[p + 1] - 1
            for k in (5, 10, 20):
                r[f"dca{k}"] = np.mean([C[end] / O[p + 1 + j] - 1 for j in range(k)])
            r["wait10"] = C[end] / O[p + 11] - 1
            for k, v in r.items():
                rows.append({"start": s.index[p], "horizon": h, "scheme": k, "ret": v - bt.COST_RT})
    R = pd.DataFrame(rows)
    R["split"] = G._split_of_dates(pd.DatetimeIndex(R["start"]))
    R = R[R["split"].isin(["Train", "Validation"])]
    piv = R.pivot_table(index=["split", "horizon", "start"], columns="scheme", values="ret")
    for k in ("dca5", "dca10", "dca20", "wait10"):
        piv[f"{k}_minus_lump"] = piv[k] - piv["lump"]
    piv.to_csv(RES / "over_3_dca_vs_lump_by_episode.csv", float_format="%.5f")
    summ = piv.groupby(level=["split", "horizon"]).agg(["mean", lambda x: (x > 0).mean(), "count"])
    summ.to_csv(RES / "over_3_dca_vs_lump_summary.csv", float_format="%.5f")
    return piv


def check4():
    D = pd.read_parquet(bt.CACHE / "D_dates.parquet", columns=["breadth_ad_10", "fwd_SPY_60", "fwd_SPY_120"])
    D["split"] = G._split_of_dates(D.index)
    D = D[D["split"].isin(["Train", "Validation"])]
    D["bucket"] = pd.cut(D["breadth_ad_10"], [-9, -0.3, -0.2, -0.1, 0, 0.1, 9],
                         labels=["<-.30", "-.30..-.20", "-.20..-.10", "-.10..0", "0..+.10", ">+.10"])
    rows = []
    for (sp, b), g in D.groupby(["split", "bucket"], observed=True):
        allm = D[D.split == sp]
        pos = np.flatnonzero(allm["bucket"].to_numpy() == b)
        rows.append({"split": sp, "bucket": b, "days": len(g), "episodes": 1 + int((np.diff(pos) > 20).sum()),
                     "spy60_minus_all": g["fwd_SPY_60"].mean() - allm["fwd_SPY_60"].mean(),
                     "spy120_minus_all": g["fwd_SPY_120"].mean() - allm["fwd_SPY_120"].mean(),
                     "hit60": (g["fwd_SPY_60"] > 0).mean()})
    T = pd.DataFrame(rows)
    T.to_csv(RES / "over_4_graded_light.csv", index=False, float_format="%.5f")
    return T


def main():
    pd.set_option("display.width", 250)
    M = load_masks()
    L = pd.read_parquet(bt.CACHE / "G_light.parquet")["light"]
    lab = L.reindex(pd.DatetimeIndex(bt.load_panel(["tix"])["date"])).fillna("n/a").to_numpy()
    t1, t2 = check1_2(M, lab)
    c = ["name", "group", "level", "split", "horizon", "n", "n_months", "n_episodes", "alpha_dd", "t_alpha_dd",
         "alpha_sd", "t_alpha_sd", "timing", "ex_spy", "spy_fair"]
    print(G.fmt(t1[t1.horizon == 60], c))
    print(G.fmt(t2[t2.group != "all"], c))
    piv = check3(L)
    print(piv.groupby(level=["split", "horizon"])[[k for k in piv.columns if "minus" in k]].agg(["mean", "count"]).round(4))
    print(piv.groupby(level=["split", "horizon"])[[k for k in piv.columns if "minus" in k]].apply(lambda x: (x > 0).mean()).round(2))
    print(check4().round(4).to_string(index=False))
    # registry (agent G): the four checks
    def pk(t, nm, sp, col="alpha_dd"):
        x = t[(t.name == nm) & (t.split == sp) & (t.horizon == 60) & (t.group == "all")]
        return float(x[col].iloc[0]) if len(x) else np.nan
    for nm in ("GREEN_and_E_F1", "GREEN_and_B_F1", "GREEN_and_A_F2"):
        bt.log_experiment(f"G_check1_{nm}", "G", "overlooked: light + selection", 1, nm,
                          pk(t1, nm, "Train"), pk(t1, nm, "Validation"),
                          float(t1[(t1.name == nm) & (t1.split == "Validation") & (t1.horizon == 60) & (t1.group == "all")]["t_alpha_dd"].iloc[0]),
                          "check", f"alpha_sd60 Tr={pk(t1, nm, 'Train', 'alpha_sd'):.4f} Va={pk(t1, nm, 'Validation', 'alpha_sd'):.4f}; vs GREEN_V2 alpha_dd Tr={pk(t1, 'GREEN_V2', 'Train'):.4f} Va={pk(t1, 'GREEN_V2', 'Validation'):.4f}")
    bt.log_experiment("G_check2_types_by_regime", "G", "overlooked: bottom types by regime", 7, "descriptive",
                      np.nan, np.nan, np.nan, "descriptive", "results/G/over_2_types_by_regime.csv")
    bt.log_experiment("G_check3_dca_vs_lump_GREEN", "G", "overlooked: DCA vs lump sum on GREEN (SPY)", 4, "lump",
                      np.nan, np.nan, np.nan, "descriptive", "dca5/10/20, wait10 vs lump; results/G/over_3_*.csv")
    bt.log_experiment("G_check4_graded_light", "G", "overlooked: graded breadth_ad_10 buckets (SPY)", 6, "descriptive",
                      np.nan, np.nan, np.nan, "descriptive", "results/G/over_4_graded_light.csv")


if __name__ == "__main__":
    main()
