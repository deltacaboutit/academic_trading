"""Stage 6: controls. Is the 'winner shock' just momentum? Is it the one-day shock or any pullback?
Does the gap-down WAIT rule improve a plain dip-buying baseline?"""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import F_lib as F

P, X = F.data()
a = F._D["a"]
r1, vz, gap, zgap = a["r1"], a["volz"], a["gap"], a["zgap"]
idio = (a["sec_r1"] > -0.01) & (a["spy_r1"] > -0.01) & (a["idio1"] <= -0.04)
broad = (a["sec_r1"] <= -0.01) | (a["spy_r1"] <= -0.01)
rs = a["rs252_pct"]
dd60 = P["dd_60"].to_numpy(float)
rows = []
def run(m, nm):
    tab = bt.evaluate(m, nm, horizons=(20, 60, 120))
    b = F.brief(tab, nm); rows.append(b)
    print(f"{nm:34s} trN {b.get('tr_n',0):6d} add20 {b.get('tr_add20',np.nan)*100:6.2f} add60 {b.get('tr_add60',np.nan)*100:6.2f} "
          f"(t{b.get('tr_tdd60',np.nan):5.2f}) add120 {b.get('tr_add120',np.nan)*100:6.2f} (t{b.get('tr_tdd120',np.nan):5.2f}) | vaN {b.get('va_n',0):5d} "
          f"add20 {b.get('va_add20',np.nan)*100:6.2f} add60 {b.get('va_add60',np.nan)*100:6.2f} (t{b.get('va_tdd60',np.nan):5.2f}) "
          f"add120 {b.get('va_add120',np.nan)*100:6.2f} (t{b.get('va_tdd120',np.nan):5.2f})", flush=True)

print("momentum controls")
run(rs >= 0.7, "F6_ctrl_rs70_everyday")
run((rs >= 0.7) & (r1 < 0), "F6_ctrl_rs70_downday")
run((rs >= 0.7) & (r1 <= -0.03), "F6_ctrl_rs70_drop3")
run((rs >= 0.7) & (dd60 <= -0.10) & (F.sh(dd60, 1) > -0.10), "F6_ctrl_rs70_dd60x10")
run((rs >= 0.7) & (dd60 <= -0.15) & (F.sh(dd60, 1) > -0.15), "F6_ctrl_rs70_dd60x15")
print("winner broad-selloff shock")
for d in (-0.04, -0.05, -0.06, -0.08):
    run((r1 <= d) & broad & (rs >= 0.7), f"F6_win_broad_drop{int(-d*100)}")
run((r1 <= -0.05) & broad & (rs >= 0.7) & (vz < 3), "F6_win_broad_drop5_volzlt3")
run((r1 <= -0.05) & broad & (rs >= 0.8), "F6_win_broad_drop5_rs80")
run((r1 <= -0.05) & broad & (rs >= 0.6), "F6_win_broad_drop5_rs60")
run((r1 <= -0.05) & broad & (rs < 0.3), "F6_loser_broad_drop5")
run((r1 <= -0.05) & broad, "F6_all_broad_drop5")
run((r1 <= -0.05) & idio & (rs >= 0.7), "F6_win_idio_drop5")
print("WAIT rule as a veto on a plain dip-buy (first close >=10% below 60d high)")
G = (gap <= -0.03) & (zgap <= -2.5) & (vz >= 2) & (r1 <= -0.03) & idio
recentG = np.zeros(len(G), bool)
for j in range(0, 61):
    recentG |= F.shb(G, j)
dip = (dd60 <= -0.10) & (F.sh(dd60, 1) > -0.10)
run(dip, "F6_dip10")
run(dip & ~recentG, "F6_dip10_veto_gap60")
run(dip & recentG, "F6_dip10_after_gap60")
F.log_variants(rows, bt.RESULTS / "F_variants.csv")
