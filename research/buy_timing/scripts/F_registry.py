"""Log every Agent F variant (results/F_variants.csv) plus the finalists in registry.csv.
Columns train_alpha_60 / val_alpha_60 hold ALPHA_DD at 60 days; t_val = t_alpha_dd (Validation, 60 d)."""
import re
import numpy as np, pandas as pd
from research.buy_timing.lib import bt

V = pd.read_csv(bt.RESULTS / "F_variants.csv")
def hyp(n):
    if n.startswith("F2_"): return "H15"
    if n.startswith("F3_S1_panic") or n.startswith("F3_anydown") or n.startswith("F3_S1_calm") or n.startswith("F5A"): return "F-panic"
    if "repeat" in n or "first" in n or "z5le" in n: return "F-recency"
    if n.startswith("F3_S1_rs") or "rsTop" in n or "rsBot" in n or "above200" in n or "below200" in n or n.startswith("F5B") or n.startswith("F6_ctrl") or n.startswith("F6_win") or n.startswith("F6_loser") or n.startswith("F6_all"): return "F-priorRS"
    if n.startswith("F5C") or n.startswith("F6_dip") or n.startswith("F_S"): return "H16"
    return "F-other"
V["hyp"] = V["name"].map(hyp)
counts = V["hyp"].value_counts().to_dict()
for _, r in V.iterrows():
    bt.log_experiment(r["name"], "F", r["hyp"], 1, r["name"], r.get("tr_add60", np.nan), r.get("va_add60", np.nan),
                      r.get("va_tdd60", np.nan), "variant",
                      f"alpha_dd60 in alpha cols; tTr={r.get('tr_tdd60', np.nan):.2f}; nTr={int(r.get('tr_n', 0))}; nVa={int(r.get('va_n', 0))}; "
                      f"add120 Tr={r.get('tr_add120', np.nan):.4f} Va={r.get('va_add120', np.nan):.4f}")
F = pd.read_csv(bt.RESULTS / "F_finalists.csv")
def g(nm, sp, c, h=60):
    x = F[(F.name == nm) & (F.split == sp) & (F.horizon == h)][c]; return float(x.iloc[0])
hmap = {"F_WINNER_BROAD_SHOCK": "F-priorRS", "F_PANIC_SHOCK_W5": "F-panic", "F_GAP_WAIT": "H16/H15"}
for nm, hy in hmap.items():
    bt.log_experiment(nm, "F", hy, counts.get(hy.split("/")[0], 0), nm, g(nm, "Train", "alpha_dd"), g(nm, "Validation", "alpha_dd"),
                      g(nm, "Validation", "t_alpha_dd"), "finalist" if nm != "F_GAP_WAIT" else "finalist (WAIT rule: expect alpha_dd<0)",
                      f"alpha_dd60; tTr={g(nm,'Train','t_alpha_dd'):.2f}; add120 Tr={g(nm,'Train','alpha_dd',120):.4f} Va={g(nm,'Validation','alpha_dd',120):.4f}; see F_shocks.md")
print(counts, len(V))
