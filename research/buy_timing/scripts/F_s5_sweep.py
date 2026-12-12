"""Stage 5: one-dimensional sweeps around the three candidate ideas. Train + Validation only."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import F_lib as F

P, X = F.data()
a = F._D["a"]
r1, vz, gap, zgap = a["r1"], a["volz"], a["gap"], a["zgap"]
idio = (a["sec_r1"] > -0.01) & (a["spy_r1"] > -0.01) & (a["idio1"] <= -0.04)
share = F.date_share(np.nan_to_num((r1 <= -0.04).astype(float)) > 0)
rs = a["rs252_pct"]
rows = []
def run(m, nm):
    tab = bt.evaluate(m, nm, horizons=(20, 60, 120))
    b = F.brief(tab, nm); rows.append(b)
    S = bt.signal_rows(m)
    lab = bt._split_labels(S["date"], "uniform", 60)
    nmon = S[lab == "Train"]["date"].dt.to_period("M").nunique()
    print(f"{nm:34s} trN {b.get('tr_n',0):5d} mon {nmon:3d} add20 {b.get('tr_add20',np.nan)*100:6.2f} add60 {b.get('tr_add60',np.nan)*100:6.2f} "
          f"(t{b.get('tr_tdd60',np.nan):5.2f}) add120 {b.get('tr_add120',np.nan)*100:6.2f} (t{b.get('tr_tdd120',np.nan):5.2f}) | vaN {b.get('va_n',0):5d} "
          f"add20 {b.get('va_add20',np.nan)*100:6.2f} add60 {b.get('va_add60',np.nan)*100:6.2f} (t{b.get('va_tdd60',np.nan):5.2f}) "
          f"add120 {b.get('va_add120',np.nan)*100:6.2f} (t{b.get('va_tdd120',np.nan):5.2f})", flush=True)

print("A. panic-cluster shock (S1 on a day when >=thr of stocks fell >=4%)")
S1 = (r1 <= -0.05) & (vz >= 2)
for thr in (0.03, 0.05, 0.10, 0.15, 0.20, 0.30):
    for w in (0, 5):
        m = S1 & (share >= thr)
        run(F.shb(m, w) if w else m, f"F5A_panic{int(thr*100)}_w{w}")
for w in (1, 3, 10, 20):
    run(F.shb(S1 & (share >= 0.10), w), f"F5A_panic10_w{w}")
for vzt in (0, 1, 3):
    run(F.shb((r1 <= -0.05) & (vz >= vzt) & (share >= 0.10), 5), f"F5A_panic10_w5_volz{vzt}")
# control: any stock (no own shock) on panic days, 5 days later -> is it the date or the stock?
pd_day = share >= 0.10
run(F.shb(pd_day & ~S1, 5), "F5A_ctrl_noshock_panic10_w5")
run(F.shb(pd_day & (r1 > -0.02), 5), "F5A_ctrl_resilient_panic10_w5")

print("\nB. shock in a prior 12-month winner (S1 & cross-sectional 12m return rank >= q)")
for q in (0.5, 0.6, 0.7, 0.8, 0.9):
    for w in (0, 5):
        m = S1 & (rs >= q)
        run(F.shb(m, w) if w else m, f"F5B_rs{int(q*100)}_w{w}")
for r in (-0.04, -0.07, -0.10):
    run((r1 <= r) & (vz >= 2) & (rs >= 0.7), f"F5B_rs70_drop{int(-r*100)}")
for vzt in (0, 1, 3):
    run((r1 <= -0.05) & (vz >= vzt) & (rs >= 0.7), f"F5B_rs70_volz{vzt}")
run(S1 & (rs >= 0.7) & idio, "F5B_rs70_idio")
run(S1 & (rs >= 0.7) & ~idio, "F5B_rs70_notidio")
run(S1 & (rs >= 0.7) & (share < 0.05), "F5B_rs70_nopanic")

print("\nC. WAIT rule: stock-specific volume gap-down")
for gthr in (-0.02, -0.03, -0.05, -0.08):
    run((gap <= gthr) & (zgap <= -2.5) & (vz >= 2) & (r1 <= -0.03) & idio, f"F5C_gap{int(-gthr*100)}")
for vzt in (1, 3):
    run((gap <= -0.03) & (zgap <= -2.5) & (vz >= vzt) & (r1 <= -0.03) & idio, f"F5C_gap3_volz{vzt}")
run((gap <= -0.03) & (zgap <= -2.5) & (vz >= 2) & (r1 <= -0.03) & idio & (P["dist_sma200_atr"].to_numpy(float) <= 0), "F5C_gap3_below200")
for w in (20, 40):
    run(F.shb((gap <= -0.03) & (zgap <= -2.5) & (vz >= 2) & (r1 <= -0.03) & idio, w), f"F5C_gap3_w{w}")
F.log_variants(rows, bt.RESULTS / "F_variants.csv")
