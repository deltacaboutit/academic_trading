"""Stage 2 (H15 + 'temporary vs permanent' proxies): split shocks by what happens in the first k days
after the shock, and score the entry at the close of day k (entry next open). Train + Validation."""
import sys
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import F_lib as F

pd.set_option("display.width", 250)
P, X = F.data()
a = F._D["a"]
r1, z1, vz, gap, zgap = a["r1"], a["z1"], a["volz"], a["gap"], a["zgap"]
idio = (a["sec_r1"] > -0.01) & (a["spy_r1"] > -0.01) & (a["idio1"] <= -0.04)
mkt = (a["sec_r1"] <= -0.02)
base = {
    "S1": (r1 <= -0.05) & (vz >= 2),
    "S1idio": (r1 <= -0.05) & (vz >= 2) & idio,
    "S3idio": (gap <= -0.03) & (zgap <= -2.5) & (vz >= 2) & (r1 <= -0.03) & idio,
    "S1mkt": (r1 <= -0.05) & (vz >= 2) & mkt,
}
rows = []
def run(m, nm):
    tab = bt.evaluate(m, nm, horizons=(20, 60, 120))
    b = F.brief(tab, nm)
    rows.append(b)
    print(f"{nm:45s} trN {b.get('tr_n',0):5d} add20 {b.get('tr_add20',np.nan)*100:6.2f} add60 {b.get('tr_add60',np.nan)*100:6.2f} "
          f"(t{b.get('tr_tdd60',np.nan):5.2f}) add120 {b.get('tr_add120',np.nan)*100:6.2f} | vaN {b.get('va_n',0):5d} "
          f"add20 {b.get('va_add20',np.nan)*100:6.2f} add60 {b.get('va_add60',np.nan)*100:6.2f} (t{b.get('va_tdd60',np.nan):5.2f}) "
          f"add120 {b.get('va_add120',np.nan)*100:6.2f}", flush=True)

for sname, sm in base.items():
    for k in (3, 5, 10):
        Q = F.post(sm, k)
        s = Q["s"]
        print(f"\n--- {sname} k={k}")
        run(s, f"F2_{sname}_k{k}_all")
        run(s & Q["held_low"], f"F2_{sname}_k{k}_heldlow")
        run(s & ~Q["held_low"], f"F2_{sname}_k{k}_brokelow")
        run(s & Q["held_close"], f"F2_{sname}_k{k}_heldclose")
        run(s & (Q["recov"] >= 0.5), f"F2_{sname}_k{k}_recov50")
        run(s & (Q["recov"] < 0), f"F2_{sname}_k{k}_recovneg")
        run(s & (Q["volfade"] < 0.4), f"F2_{sname}_k{k}_volfade40")
        run(s & (Q["volfade"] >= 0.6), f"F2_{sname}_k{k}_volhigh60")
        run(s & (Q["rs_post"] > 0), f"F2_{sname}_k{k}_rspos")
        run(s & (Q["rs_post"] <= 0), f"F2_{sname}_k{k}_rsneg")
        if "rv_norm" in Q:
            run(s & (Q["rv_norm"] < 1.5), f"F2_{sname}_k{k}_rvnorm")
            run(s & (Q["rv_norm"] >= 2.5), f"F2_{sname}_k{k}_rvhigh")
        run(s & Q["held_low"] & (Q["volfade"] < 0.5), f"F2_{sname}_k{k}_held_fade")
F.log_variants(rows, bt.RESULTS / "F_variants.csv")
