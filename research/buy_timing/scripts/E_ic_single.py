"""Agent E: single-feature daily rank IC vs alpha_dd_60 and vs a beta-adjusted alpha, among bottom
candidates, Train years 2002-2016 (every 5th trading day). Diagnostic only (no selection on Validation)."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import E_common as C
from research.buy_timing.scripts.E_data import features

def main():
    f = features()
    D = C.load(["row", "date", "dix", "y60"] + f)
    D = D[(D["date"] <= C.TRAIN_END) & (D["dix"] % 5 == 0) & D["y60"].notna()].reset_index(drop=True)
    out = bt._outcomes()
    spy = out["fwd_spy_60"].to_numpy()[D["row"].to_numpy()]
    b = np.clip(np.nan_to_num(D["beta_60"].to_numpy(), nan=1.0), -1, 4)
    D["yb"] = D["y60"] - b * spy   # cross-sectionally, dbase/year constants don't matter for rank IC
    rk = D.groupby("dix")[f + ["y60", "yb"]].rank(pct=True)
    rows = []
    for c in f:
        x = rk[c]
        r1 = (x.sub(x.groupby(D["dix"]).transform("mean")) * rk["y60"].sub(0.5)).groupby(D["dix"]).mean()
        ic = pd.concat([x, rk["y60"], rk["yb"]], axis=1).assign(d=D["dix"]).groupby("d").corr()
        ic1 = ic.xs(c, level=1)["y60"]; ic2 = ic.xs(c, level=1)["yb"]
        rows.append({"feature": c, "ic_alpha_dd": ic1.mean(), "ic_beta_adj": ic2.mean(),
                     "yrs_pos": (ic1.groupby(D.drop_duplicates("dix").set_index("dix")["date"].dt.year).mean() > 0).mean()})
    R = pd.DataFrame(rows).sort_values("ic_alpha_dd", key=abs, ascending=False)
    R.to_csv(bt.RESULTS / "E_ic_single.csv", index=False, float_format="%.4f")
    print(R.head(30).round(4).to_string())

if __name__ == "__main__":
    main()
