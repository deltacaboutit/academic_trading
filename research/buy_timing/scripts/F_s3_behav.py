"""Stage 3: behavioural hypotheses — panic clusters, consecutive shocks, extreme 5-day losses in
low-volatility stocks, prior 12-month relative strength, shock-day close location. Train + Validation."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import F_lib as F

pd.set_option("display.width", 250)
P, X = F.data()
a = F._D["a"]
r1, z1, vz, gap, zgap = a["r1"], a["z1"], a["volz"], a["gap"], a["zgap"]
idio = (a["sec_r1"] > -0.01) & (a["spy_r1"] > -0.01) & (a["idio1"] <= -0.04)
S1 = (r1 <= -0.05) & (vz >= 2)
S3 = (gap <= -0.03) & (zgap <= -2.5) & (vz >= 2) & (r1 <= -0.03)
rows = []
def run(m, nm):
    tab = bt.evaluate(m, nm, horizons=(20, 60, 120))
    b = F.brief(tab, nm); rows.append(b)
    print(f"{nm:42s} trN {b.get('tr_n',0):5d} add20 {b.get('tr_add20',np.nan)*100:6.2f} add60 {b.get('tr_add60',np.nan)*100:6.2f} "
          f"(t{b.get('tr_tdd60',np.nan):5.2f}) add120 {b.get('tr_add120',np.nan)*100:6.2f} a60 {b.get('tr_a60',np.nan)*100:6.2f} | vaN {b.get('va_n',0):5d} "
          f"add20 {b.get('va_add20',np.nan)*100:6.2f} add60 {b.get('va_add60',np.nan)*100:6.2f} (t{b.get('va_tdd60',np.nan):5.2f}) "
          f"add120 {b.get('va_add120',np.nan)*100:6.2f} a60 {b.get('va_a60',np.nan)*100:6.2f}", flush=True)
    return tab

# (a) panic clusters: share of stocks with a >=4% one-day drop on the same day
drop4 = r1 <= -0.04
share = F.date_share(np.nan_to_num(drop4.astype(float)) > 0)
print("share-of-stocks-down-4% quantiles (rows):", np.nanquantile(share, [.5, .9, .95, .99]).round(3))
print("\n(a) panic clusters")
for thr in (0.05, 0.10, 0.20):
    run(S1 & (share >= thr), f"F3_S1_panic{int(thr*100)}")
    run(S1 & (share < 0.02), f"F3_S1_calm2_thr{int(thr*100)}") if thr == 0.05 else None
    run((share >= thr) & (r1 < 0), f"F3_anydown_panic{int(thr*100)}")
    # the 5 days AFTER a panic day (buy into the aftermath), stock fell on the panic day
    pk = F.shb((share >= thr) & S1, 5)
    run(pk, f"F3_S1_panic{int(thr*100)}_wait5")

# (b) consecutive shocks: >=2 S1 shocks within the last 10 rows (incl. today), today a shock
cnt = sum(F.shb(S1, j).astype(int) for j in range(10))
print("\n(b) consecutive shocks")
run(S1 & (cnt >= 2), "F3_S1_repeat2in10")
run(S1 & (cnt >= 3), "F3_S1_repeat3in10")
run(S1 & (cnt == 1), "F3_S1_first")
cntI = sum(F.shb(S1 & idio, j).astype(int) for j in range(10))
run(S1 & idio & (cntI >= 2), "F3_S1idio_repeat2in10")

# (c) extreme 5-day loss in an otherwise low-volatility stock
z5, rvp = a["z5"], a["rv_pct"]
print("\n(c) extreme 5-day losses, low-vol stocks")
for zt in (-2.5, -3.0, -4.0):
    m5 = (z5 <= zt)
    first = m5 & ~F.shb(m5, 1)
    run(first & (rvp <= 0.33), f"F3_z5le{abs(zt)}_lowvol")
    run(first & (rvp >= 0.67), f"F3_z5le{abs(zt)}_highvol")
run((z5 <= -3) & ~F.shb(z5 <= -3, 1) & (rvp <= 0.33) & (a["sec_r1"] > -1), "F3_z5le3_lowvol_dup")  # sanity

# (d) prior 12-month relative strength / trend at the shock
rs, d200 = a["rs252_pct"], P["dist_sma200_atr"].to_numpy(float)
print("\n(d) prior 12m relative strength")
for nm, S in (("S1", S1), ("S1idio", S1 & idio), ("S3idio", S3 & idio)):
    run(S & (rs >= 0.7), f"F3_{nm}_rsTop30")
    run(S & (rs <= 0.3), f"F3_{nm}_rsBot30")
    run(S & (d200 > 0), f"F3_{nm}_above200")
    run(S & (d200 <= 0), f"F3_{nm}_below200")

# (e) shock-day close location: gap down then buyers step in (close in top half / above open)
clv = (a["C"] - a["L"]) / (a["H"] - a["L"])
print("\n(e) shock-day close location")
run(S3 & idio & (a["C"] > a["O"]), "F3_S3idio_closeAboveOpen")
run(S3 & idio & (a["C"] <= a["O"]), "F3_S3idio_closeBelowOpen")
run(S1 & (clv >= 0.5), "F3_S1_clvTopHalf")
run(S1 & (clv < 0.2), "F3_S1_clvBottom")
F.log_variants(rows, bt.RESULTS / "F_variants.csv")
