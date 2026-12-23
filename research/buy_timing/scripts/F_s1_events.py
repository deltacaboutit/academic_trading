"""Stage 1: shock frequencies and drift vs reversal after shocks (entry next open after the shock day
or after waiting k days, no conditioning). Train + Validation only."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import F_lib as F

pd.set_option("display.width", 250)
P, X = F.data()
a = F._D["a"]
r1, z1, vz, gap, zgap = a["r1"], a["z1"], a["volz"], a["gap"], a["zgap"]
idio = (a["sec_r1"] > -0.01) & (a["spy_r1"] > -0.01) & (a["idio1"] <= -0.04)
mkt = (a["sec_r1"] <= -0.02)
defs = {
    "S1_drop5_vol2": (r1 <= -0.05) & (vz >= 2),
    "S2_z3_vol2": (z1 <= -3) & (vz >= 2) & (r1 <= -0.03),
    "S3_gap3_vol2": (gap <= -0.03) & (zgap <= -2.5) & (vz >= 2) & (r1 <= -0.03),
}
for k in list(defs):
    defs[k + "_idio"] = defs[k] & idio
    defs[k + "_mkt"] = defs[k] & mkt
rows = []
for name, m in defs.items():
    print(f"\n== {name}: raw rows {m.sum()}  share of rows {m.mean()*100:.3f}%")
    for w in (0, 1, 5, 10):
        sig = F.shb(m, w) if w else m
        nm = f"F_{name}_wait{w}"
        tab = bt.evaluate(sig, nm, horizons=(5, 10, 20, 60, 120))
        if w in (0, 5):
            print(F.show(tab, hs=(5, 10, 20, 60, 120)))
        rows.append(F.brief(tab, nm))
df = F.log_variants(rows, bt.RESULTS / "F_variants.csv")
print(df.round(4).to_string())
