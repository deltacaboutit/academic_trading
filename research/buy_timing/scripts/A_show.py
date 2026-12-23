"""Compact print of results/A_variants.csv: alpha_dd % (NW t) Train | Validation at 20/60/120."""
import sys
import pandas as pd
from research.buy_timing.lib import bt
T = pd.read_csv(bt.RESULTS / "A_variants.csv")
col = sys.argv[1] if len(sys.argv) > 1 else "alpha_dd"
grp = sys.argv[2:] or T.group.unique()
for g in grp:
    for name, d in T[T.group == g].groupby("name", sort=False):
        s = f"{name:42s}"
        n = d[d.horizon == 60].set_index("split")["n"]
        s += f" nT={int(n.get('Train', 0)):5d} nV={int(n.get('Validation', 0)):5d} |"
        for h in (20, 60, 120):
            for sp in ("Train", "Validation"):
                r = d[(d.horizon == h) & (d.split == sp)]
                if len(r):
                    r = r.iloc[0]
                    tc = "t_" + col if "t_" + col in r else "t_alpha"
                    s += f" {sp[0]}{h}:{100*r[col]:+6.2f}({r[tc]:+4.1f})" if tc in r else f" {sp[0]}{h}:{100*r[col]:+6.2f}"
            s += " |"
        print(s)
