"""Agent G step 3: the ONE sealed-Test run for the preregistered finalist set (G_preregistration.md).

Run exactly once:   python -m research.buy_timing.scripts.G_test
Every Test access goes through bt's logging (bt.evaluate(reveal_test=REVEAL) and G_common's calls to
bt._log_test). Definitions and pass rules are frozen in G_preregistration.md; do not edit after running.

Outputs: results/G/test_bt_tables.csv  (official bt.evaluate tables, Train/Validation/Test)
         results/G/test_yardsticks.csv (all G yardsticks, stress groups, Train/Validation/Test)
         results/G/test_etf.csv        (D1/D3 date-level ETF timing)
         results/G/test_verdicts.csv   (preregistered rules applied mechanically)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from research.buy_timing.lib import bt
from research.buy_timing.scripts import G_common as G
from research.buy_timing.scripts.G_step1 import load_masks, stress_groups

RES = bt.RESULTS / "G"
NOTE = "Agent G preregistered single Test run (G_preregistration.md)"
import os
DRY = os.environ.get("G_DRYRUN") == "1"      # dry run: same code, verdicts on VALIDATION, Test untouched
SPL = ("Train", "Validation") if DRY else ("Train", "Validation", "Test")
TARGET = "Validation" if DRY else "Test"
REVEAL = not DRY
SUFFIX = "_dryrun_validation" if DRY else ""
T_PASS = 2.0

# ------------------------------------------------------------------ preregistered set ----
# kind: timing (primary alpha_dd >0), selection (primary alpha_sd >0), wait/caution (primary alpha_dd <0)
TESTS = {
    "D2_V1_GREEN": dict(mask="D_V1_GREEN", kind="timing", ref_dd="D_V1_YELLOW"),
    "D2_V2_GREEN": dict(mask="D_V2_GREEN", kind="timing", ref_dd="D_V2_YELLOW"),
    "D3_RED": dict(mask="D_V1_RED", kind="caution", also="D_V2_RED"),
    "A_F1": dict(mask="A_F1", kind="timing", ref_dd="A_CMP_dip_washout_all"),
    "A_F2": dict(mask="A_F2", kind="timing", need_sd=True),
    "A_F3": dict(mask="A_F3", kind="timing"),
    "B_F1": dict(mask="B_F1", kind="selection", ref_sd="B_REF_loudselling"),
    "C_F1": dict(mask="C_F1", kind="selection", ref_dd="C_REF_spydd10_any"),
    "C_F2": dict(mask="C_F2", kind="selection"),
    "C_F3": dict(mask="C_F3", kind="timing", ref_dd="C_REF_spydd10_any"),
    "E_F1": dict(mask="E_F1", kind="selection"),
    "E_F2": dict(mask="E_F2", kind="selection"),
    "F_WINNER_BROAD": dict(mask="F_WINNER_BROAD", kind="selection", ref_dd="F_CTRL_rs70_drop3",
                           ref_sd="F_CTRL_rs70_drop3"),
    "F_PANIC_W5": dict(mask="F_PANIC_W5", kind="timing"),
    "F_GAP_WAIT": dict(mask="F_GAP_WAIT", kind="wait"),
}
FAMILY_EXTRA = ["B_F2", "B_F3"]                       # B family members: reported, same rules, not separate tests
REPORT_ONLY = ["D_V1_all", "D_V2_all", "D_V1_YELLOW", "D_V2_YELLOW", "D_V2_RED", "D_GREEN_any_stock",
               "A_CMP_dip_washout_all", "B_REF_nearlow_setup", "B_REF_loudselling", "C_REF_spydd10_any",
               "E_REF_candidates", "F_CTRL_rs70_drop3", "F_CTRL_rs70_everyday"]
H17 = ["NAIVE", "E_QUIET", "E_CLUES2", "E_OVERSOLD", "E_RS", "C_STRUCT", "C_FAILBD", "D_SMA50", "D_BRK50"]


def get(Y, name, col, h=60, level="all", split=None):
    split = split or TARGET
    x = Y[(Y.name == name) & (Y.level == level) & (Y.split == split) & (Y.horizon == h)]
    return float(x[col].iloc[0]) if len(x) else np.nan


def enough(Y, name):
    nm, ne = get(Y, name, "n_months"), get(Y, name, "n_episodes")
    return not (np.isnan(nm) or nm < 6 or (ne < 4 and nm < 24))


def verdict(Y, E, key, spec):
    nm, kind = spec["mask"], spec["kind"]
    prim = "alpha_sd" if kind == "selection" else "alpha_dd"
    sgn = -1 if kind in ("wait", "caution") else 1
    v, t = get(Y, nm, prim), get(Y, nm, "t_" + prim)
    v120 = get(Y, nm, prim, h=120)
    right = (sgn * v > 0) and (sgn * t > 0)
    prim_pass = right and (sgn * t >= T_PASS)
    sec = {"same_sign_120d": sgn * v120 > 0}
    if kind == "timing":
        sec["spy_fair_60>0"] = get(Y, nm, "spy_fair") > 0
        sec["alpha_dd_ex_dd50>0"] = get(Y, nm, "alpha_dd", level="dd>-50") > 0
        if spec.get("need_sd"):
            sec["alpha_sd>0"] = get(Y, nm, "alpha_sd") > 0
    elif kind == "selection":
        sec["alpha_dd>0"] = get(Y, nm, "alpha_dd") > 0
        sec["alpha_sd_listed2002>0"] = get(Y, nm, "alpha_sd", level="listed_by_2002") > 0
        sec["alpha_sd_liquid>0"] = get(Y, nm, "alpha_sd", level="liquid_top50") > 0
    elif kind == "wait":
        sec["alpha_sd<0"] = get(Y, nm, "alpha_sd") < 0
        sec["alpha_dd_ex_dd50<0"] = get(Y, nm, "alpha_dd", level="dd>-50") < 0
    elif kind == "caution":
        sec["V2_RED_alpha_dd<0"] = get(Y, spec["also"], "alpha_dd") < 0
        e = E[(E.name == "D3_RED_ETF") & (E.split == TARGET) & (E.asset == "SPY") & (E.horizon == 60)]
        sec["SPY_RED_diff60<0"] = bool(len(e)) and float(e["diff_vs_all_days"].iloc[0]) < 0
    if "ref_dd" in spec:
        sec[f"alpha_dd>{spec['ref_dd']}"] = get(Y, nm, "alpha_dd") > get(Y, spec["ref_dd"], "alpha_dd")
    if "ref_sd" in spec:
        sec[f"alpha_sd>{spec['ref_sd']}"] = get(Y, nm, "alpha_sd") > get(Y, spec["ref_sd"], "alpha_sd")
    ok_ev = enough(Y, nm)
    if np.isnan(v) or np.isnan(t):
        vd = "Untestable (no signals)"
    elif not right:
        vd = "Rejected"
    elif prim_pass and all(sec.values()) and ok_ev:
        vd = "Survives"
    else:
        vd = "Weak"
    p = 1 - norm.cdf(sgn * t) if not np.isnan(t) else np.nan
    return {"test": key, "mask": nm, "kind": kind, "primary": f"{prim}_60", "value": v, "t": t, "p_one_sided": p,
            "primary_pass_t2": prim_pass, "enough_evidence": ok_ev,
            "n": get(Y, nm, "n"), "n_months": get(Y, nm, "n_months"), "n_episodes": get(Y, nm, "n_episodes"),
            "secondary": "; ".join(f"{k}={'Y' if b else 'N'}" for k, b in sec.items()),
            "secondary_all": all(sec.values()), "verdict": vd}


def d1_verdict(E):
    e = E[(E.name == "D1_GREEN_ETF") & (E.split == TARGET) & (E.horizon == 60)].set_index("asset")
    v, t = e.loc["SPY", "diff_vs_all_days"], e.loc["SPY", "t_nw"]
    sec = {f"{a}_diff60>0": e.loc[a, "diff_vs_all_days"] > 0 for a in ("QQQ", "IWM", "SECT")}
    e120 = E[(E.name == "D1_GREEN_ETF") & (E.split == TARGET) & (E.horizon == 120) & (E.asset == "SPY")]
    sec["same_sign_120d"] = float(e120["diff_vs_all_days"].iloc[0]) > 0
    ep = int(e.loc["SPY", "episodes"])
    right = v > 0 and t > 0
    vd = "Rejected" if not right else ("Survives" if (t >= T_PASS and all(sec.values()) and ep >= 4) else "Weak")
    return {"test": "D1_GREEN_ETF", "mask": "GREEN days", "kind": "timing (ETF)", "primary": "SPY_60_vs_all_days",
            "value": v, "t": t, "p_one_sided": 1 - norm.cdf(t), "primary_pass_t2": right and t >= T_PASS,
            "enough_evidence": ep >= 4, "n": int(e.loc["SPY", "days"]), "n_months": np.nan, "n_episodes": ep,
            "secondary": "; ".join(f"{k}={'Y' if b else 'N'}" for k, b in sec.items()),
            "secondary_all": all(sec.values()), "verdict": vd}


def h17_verdict(Y):
    q = {k: get(Y, "B_H17_" + k, "alpha_dd_m") for k in H17}      # monthly mean, as in B's H17 table
    conf = [q["C_STRUCT"], q["D_SMA50"], q["D_BRK50"]]
    early = np.nanmean([q["E_QUIET"], q["E_CLUES2"]])
    m = float(np.mean(conf))
    sec = {"each_confirmed<early_mean": all(c < early for c in conf)}
    vd = "Rejected" if m >= 0 and not sec["each_confirmed<early_mean"] else (
        "Survives" if (m < 0 and all(sec.values())) else "Weak")
    return {"test": "B_CONFIRMATION_PENALTY", "mask": "B_H17 models", "kind": "claim",
            "primary": "mean of monthly-mean alpha_dd_60 of C_STRUCT,D_SMA50,D_BRK50 < 0", "value": m, "t": np.nan,
            "p_one_sided": np.nan, "primary_pass_t2": m < 0, "enough_evidence": True,
            "n": np.nan, "n_months": np.nan, "n_episodes": np.nan,
            "secondary": f"early_mean={early:.4f}; " + "; ".join(f"{k}={'Y' if b else 'N'}" for k, b in sec.items()),
            "secondary_all": all(sec.values()), "verdict": vd}


def holm(df):
    d = df[df["p_one_sided"].notna()].sort_values("p_one_sided")
    K = len(d)
    ok, out = True, {}
    for i, (ix, r) in enumerate(d.iterrows()):
        thr = 0.05 / (K - i)
        ok = ok and r["p_one_sided"] <= thr
        out[ix] = ok
    return pd.Series(out).reindex(df.index).fillna(False), K


def main():
    M = load_masks()
    grp = stress_groups()
    names = [s["mask"] for s in TESTS.values()] + FAMILY_EXTRA + REPORT_ONLY + ["B_H17_" + k for k in H17]
    names = list(dict.fromkeys(names))
    bts, ys = [], []
    for nm in names:
        bts.append(bt.evaluate(M[nm], "G_" + nm, horizons=(20, 60, 120), reveal_test=REVEAL, note=NOTE))
        ys.append(G.score(M[nm], "G_" + nm, splits=SPL, reveal_test=REVEAL, note=NOTE, groups=grp))
        print("done", nm, flush=True)
    B = pd.concat(bts, ignore_index=True)
    Y = pd.concat(ys, ignore_index=True)
    Y["name"] = Y["name"].str.slice(2)
    B.to_csv(RES / f"test_bt_tables{SUFFIX}.csv", index=False, float_format="%.5f")
    Y.to_csv(RES / f"test_yardsticks{SUFFIX}.csv", index=False, float_format="%.5f")
    L = pd.read_parquet(bt.CACHE / "G_light.parquet")["light"]
    E = pd.concat([G.etf_timing(L == "GREEN", "D1_GREEN_ETF", splits=SPL, reveal_test=REVEAL, note=NOTE,
                                assets=tuple(G.ETF_LIST) + ("SECT",)),
                   G.etf_timing(L == "RED", "D3_RED_ETF", splits=SPL, reveal_test=REVEAL, note=NOTE)])
    E.to_csv(RES / f"test_etf{SUFFIX}.csv", index=False, float_format="%.5f")
    V = [d1_verdict(E)] + [verdict(Y, E, k, s) for k, s in TESTS.items()] + [h17_verdict(Y)]
    V += [dict(verdict(Y, E, nm, dict(mask=nm, kind="selection", ref_sd="B_REF_loudselling")),
               test=nm + " (B family member)") for nm in FAMILY_EXTRA]
    V = pd.DataFrame(V)
    prim = ~V["test"].str.contains("family member") & V["p_one_sided"].notna()
    h, K = holm(V[prim])
    V["holm_pass"] = h.reindex(V.index).fillna(False)
    V["holm_K"] = K
    V.to_csv(RES / f"test_verdicts{SUFFIX}.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    print(V.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
