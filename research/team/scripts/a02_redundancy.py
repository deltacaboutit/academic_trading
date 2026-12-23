"""Agent 2 - redundancy of rule votes. Reads research/team/a02_data/vote_series.pkl (written by
a02_rule_audit.py): one daily live-vote series (+1/0/-1) per rule per stock. Reports the pooled
Pearson correlation of the live votes (all 40 stocks stacked) and the share of days on which
two rules hold the same non-zero vote. Writes a02_data/vote_corr.csv and redundant_pairs.csv."""
import pickle
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).resolve().parents[1] / "a02_data"
V = pickle.load(open(D / "vote_series.pkl", "rb"))
allv = pd.concat(V.values(), ignore_index=True).fillna(0)
skip = [c for c in allv.columns if c.startswith("[GEX]") or "Tsunami" in c or "Squeeze Play I " in c or "Squeeze Play I (" in c or "stock IV" in c]
allv = allv.drop(columns=skip)
act = (allv != 0).mean()
keep = act[act > 0.002].index
X = allv[keep].astype(float)
C = X.corr()
C.round(3).to_csv(D / "vote_corr.csv")
rows = []
cols = list(keep)
for i, a in enumerate(cols):
    for b in cols[i + 1:]:
        both = (X[a] != 0) & (X[b] != 0)
        agree = ((X[a] == X[b]) & both).sum() / max(1, both.sum())
        rows.append({"a": a, "b": b, "corr": C.loc[a, b], "days_both_live": both.mean(), "agree_when_both": agree})
P = pd.DataFrame(rows).sort_values("corr", ascending=False)
P.to_csv(D / "redundant_pairs.csv", index=False)
pd.set_option("display.width", 250)
print("share of days live:\n", act.sort_values(ascending=False).round(3).to_string())
print(P.head(25).round(3).to_string())
print(P.tail(8).round(3).to_string())
