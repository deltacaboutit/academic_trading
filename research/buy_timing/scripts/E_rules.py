"""Agent E: plain-English rules distilled from the lgb_nosize model (surrogate trees on Train rows),
checked directly with bt.evaluate. Every rule here is a logged variant.

    python -m research.buy_timing.scripts.E_rules
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.E_eval import EXTRA
from research.buy_timing.scripts.E_util import extra, show, summarise

COLS = ["dd_60", "dd_252", "breadth_nhnl", "vix_chg_5", "rally_252low", "dd_rel_252", "ret_120"]


def rules(P):
    cand = (P["dd_60"] <= -0.10) | (P["dd_252"] <= -0.15)
    wash = P["breadth_nhnl"] <= -0.04
    r = {
        "R1_washout_vix_calm": cand & wash & (P["vix_chg_5"] <= 0.175),
        "R1b_washout_any": cand & wash,
        "R1c_washout_vix_rising": cand & wash & (P["vix_chg_5"] > 0.175),
        "R3_washout_laggard": cand & wash & (P["dd_rel_252"] <= -0.18),
        "R3b_washout_resilient": cand & wash & (P["dd_rel_252"] > -0.012),
        "R4_crash_ret120<=-50": cand & (P["ret_120"] <= -0.50),
    }
    for x in (0.8, 1.0, 1.2, 1.5):
        r[f"R2_winner_pullback_rally{x}"] = cand & (P["rally_252low"] > x)
    return r


def main():
    P = bt.load_panel(COLS)
    rows = []
    for k, m in rules(P).items():
        m = m.to_numpy()
        name = f"E_{k}"
        r = summarise(bt.evaluate(m, name, horizons=(20, 60, 120)), name)
        r.update(extra(m))
        nostress = m & ~(P["dd_252"] <= -0.5).to_numpy()
        r2 = summarise(bt.evaluate(nostress, name + "_ex50", horizons=(60,)), name)
        r2.update(extra(nostress))
        r["stress_tr60_add"], r["stress_va60_add"] = r2["tr60_add"], r2["va60_add"]
        r["stress_tr60_sd"], r["stress_va60_sd"] = r2.get("tr60_sd"), r2.get("va60_sd")
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / "E_rules.csv", index=False, float_format="%.5f")
    show(R, EXTRA + ["stress_tr60_add", "stress_va60_add", "stress_tr60_sd", "stress_va60_sd"])


if __name__ == "__main__":
    main()
