"""Agent A: write one registry row per variant tried (results/A_variants.csv + A_finalists.csv)."""
import pandas as pd
from research.buy_timing.lib import bt

HYP = {"H1": "H1", "H2": "H2", "H3": "H3", "H4": "H4", "MR": "A_MR(mean-reversion x exhaustion)",
       "CL": "H17/A_CL(climax vs stabilisation)", "MW": "H11-context(market washout)", "FQ": "A_FQ(sweep F1/F3)",
       "FS": "A_FS(sweep F2)", "MODEL": "A_MODEL(capitulation model)"}
FINAL = {"FQ_i-99": "finalist A_F1", "FS_base_k3_b.25_r5": "finalist A_F2"}
T = pd.read_csv(bt.RESULTS / "A_variants.csv")
F = pd.read_csv(bt.RESULTS / "A_finalists.csv")
F3 = F[F["name"] == "A_F3_quiet_oversold_vixpanic"].assign(group="FQ")
T = pd.concat([T, F3], ignore_index=True)
for name, d in T.groupby("name", sort=False):
    g = d["group"].iloc[0]
    def v(split, col, h=60):
        x = d[(d.split == split) & (d.horizon == h)][col]
        return float(x.iloc[0]) if len(x) else float("nan")
    status = FINAL.get(name, "finalist A_F3" if name.startswith("A_F3") else "variant")
    notes = (f"alpha_dd60 Tr={v('Train','alpha_dd'):.4f} (t {v('Train','t_alpha_dd'):.2f}) "
             f"Va={v('Validation','alpha_dd'):.4f} (t {v('Validation','t_alpha_dd'):.2f}); "
             f"alpha_dd120 Tr={v('Train','alpha_dd',120):.4f} Va={v('Validation','alpha_dd',120):.4f}; "
             f"nTr={int(v('Train','n'))} nVa={int(v('Validation','n'))}")
    bt.log_experiment("A_" + name if not name.startswith("A_") else name, "A", HYP[g], 1, name,
                      v("Train", "alpha"), v("Validation", "alpha"), v("Validation", "t_alpha"), status, notes)
print(len(T.name.unique()), "rows logged")
