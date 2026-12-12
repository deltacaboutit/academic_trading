"""Agent C: H10 (relative-strength turn vs sector while below the 200-day MA) and H16 (pulled down
with the sector vs falling alone). Train + Validation only."""
import sys
import numpy as np
import pandas as pd
from research.buy_timing.scripts.C_common import load, run

P = load(["sector", "tix", "ret_20", "ret_60", "rel_sec_20", "dd_60", "dd_252", "dist_sma200_atr",
          "spy_dd_252", "sec_ret_20"])
tix = P["tix"].to_numpy()


def lag(col, k):
    a = P[col].shift(k).to_numpy().copy()
    a[tix < k] = np.nan
    return a


below = P["dist_sma200_atr"] < 0
r, r10 = P["rk_sec20"], P["rk_sec20_l10"]
turn = (r10 < 0.5) & (r >= 0.5)
H10 = {
    "C_H10_turn50_below200": turn & below,
    "C_H10_turn30_70_below200": (r10 < 0.3) & (r >= 0.7) & below,
    "C_H10_turn20_80_below200": (r10 < 0.2) & (r >= 0.8) & below,
    "C_H10_turn50_below200_dd20": turn & below & (P["dd_252"] <= -0.20),
    "C_H10_turn50_below200_secweak": turn & below & (P["sec_dd_252"] <= -0.10),
    "C_H10_turn50_below200_spyweak": turn & below & (P["spy_dd_252"] <= -0.10),
    "C_H10_turn50_above200_control": turn & ~below & P["dist_sma200_atr"].notna(),
    "C_H10_turnSPY50_below200": (P["rk_spy20_l10"] < 0.5) & (P["rk_spy20"] >= 0.5) & below,
    "C_H10_relsec_cross0_below200": (P["rel_sec_20"] > 0) & (lag("rel_sec_20", 10) < 0) & below,
    "C_H10_turn50_below200_absdown": turn & below & (P["ret_20"] < 0),
    "C_H10_turnQ1_50_deepbelow": (r10 < 0.2) & (r >= 0.5) & (P["dist_sma200_atr"] < -2),
}
d60, d60p = P["dd_60"], lag("dd_60", 1)
s60, sh = P["sec_ret_60"], P["sec_share_60"]
H16 = {}
for x in (10, 15, 20):
    ev = (d60 <= -x / 100) & (d60p > -x / 100)
    H16[f"C_H16_dd{x}_withsec_sec60le-10"] = ev & (s60 <= -0.10)
    H16[f"C_H16_dd{x}_alone_sec60ge-2"] = ev & (s60 >= -0.02)
ev15 = (d60 <= -0.15) & (d60p > -0.15)
for t in (0.3, 0.5, 0.7):
    H16[f"C_H16_dd15_share_ge{t}"] = ev15 & (sh >= t)
for t in (0.0, 0.15):
    H16[f"C_H16_dd15_share_le{t}"] = ev15 & (sh <= t)
r20, r20p = P["ret_20"], lag("ret_20", 1)
ev20 = (r20 <= -0.10) & (r20p > -0.10)
H16["C_H16_ret20_withsec_sec20le-6"] = ev20 & (P["sec_ret_20"] <= -0.06)
H16["C_H16_ret20_alone_sec20ge0"] = ev20 & (P["sec_ret_20"] >= 0)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("both", "h10"):
        for k, m in H10.items():
            run(m.to_numpy(), k, "H10")
    if which in ("both", "h16"):
        for k, m in H16.items():
            run(m.to_numpy(), k, "H16")
