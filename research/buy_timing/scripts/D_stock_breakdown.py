"""Agent D step 1: how alpha / alpha_dd of generic bottom candidates vary by regime state (Train, Val)."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import D_common as C


def main():
    D = C.dates()
    G = C.regime_groups(D)
    out = bt._outcomes()
    sec = bt.load_panel(["sector_a50"])["sector_a50"].to_numpy()
    V = C.vehicles()
    V["CH_champion_buy"] = C.champion_mask()
    parts = []
    for name, m in V.items():
        idx = C.kept_index(m)
        d = out["date"].to_numpy()[idx]
        groups = {"all": np.full(len(idx), "all", dtype=object)}
        for k, s in G.items():
            groups[k] = s.reindex(pd.DatetimeIndex(d)).fillna("n/a").to_numpy()
        groups["sector_a50"] = C.cut(sec[idx], [-1, .2, .4, .6, .8, 2], ["a<20%", "b20-40", "c40-60", "d60-80", "e>80"])
        t = C.score(idx, groups)
        t.insert(0, "vehicle", name)
        parts.append(t)
        print(name, len(idx), flush=True)
    R = pd.concat(parts, ignore_index=True)
    R.to_csv(C.OUT / "stock_breakdown.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
