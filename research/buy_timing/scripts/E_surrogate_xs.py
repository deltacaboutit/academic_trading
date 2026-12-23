"""Agent E: depth-3 surrogate of the lgb_nosize model's WITHIN-DATE (cross-sectional) predictions on
Train rows: which stock features (given the market state) the model ranks dips by."""
import pickle, numpy as np, pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text
from research.buy_timing.lib import bt
from research.buy_timing.scripts import E_common as C
M = pickle.load(open(bt.BT_DIR / "models" / "E_lgb_nosize.pkl", "rb"))
feats = M["features"]
D = C.load(["date", "dix"] + feats)
D = D[(D["date"] <= C.TRAIN_END) & (D["dix"] % 10 == 0)].reset_index(drop=True)
p = M["model"].predict(D[feats].to_numpy(np.float32))
pxs = p - pd.Series(p).groupby(D["dix"]).transform("mean").to_numpy()
stock = [f for f in feats if f not in C.MARKET and f != "sector_a50"]
contrib = M["model"].predict(D[feats].to_numpy(np.float32), pred_contrib=True)[:, :-1]
cx = pd.DataFrame(contrib, columns=feats).groupby(D["dix"]).transform(lambda s: s - s.mean()).abs().mean()
print("within-date |SHAP| top stock features:\n", cx[stock].sort_values(ascending=False).head(15).round(4))
top = cx[stock].sort_values(ascending=False).head(10).index.tolist()
X = D[top].fillna(D[top].median())
for tag, mask in (("all", np.ones(len(D), bool)), ("washed_out(nhnl<=-0.04)", (D["breadth_nhnl"] <= -0.04).to_numpy())):
    sur = DecisionTreeRegressor(max_depth=3, min_samples_leaf=1500).fit(X[mask], pxs[mask])
    print(tag, "R2", round(sur.score(X[mask], pxs[mask]), 3)); print(export_text(sur, feature_names=top, decimals=3))
