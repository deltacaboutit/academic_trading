"""Agent D: portfolio simulation of generic bottom vehicles with and without the traffic light."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import D_common as C
from research.buy_timing.scripts.D_final import light


def main():
    D = C.dates()
    L = light(D)
    out = bt._outcomes()
    lab = L.reindex(pd.DatetimeIndex(out["date"].to_numpy())).fillna("n/a").to_numpy()
    V = C.vehicles()
    res = []
    for vn in ("V1_decline15_60dhigh", "V2_rsi2lt10_dd60lt10", "V3_confirmed_reversal"):
        m = V[vn]
        for fname, f in (("all", np.ones(len(m), bool)), ("not_RED", lab != "RED"), ("GREEN_only", lab == "GREEN")):
            r = bt.portfolio_sim(m & f, hold=60, max_positions=20, name=f"{vn}|{fname}")
            res.append(r)
            print(r[["name", "split", "cagr", "spy_cagr", "excess_cagr", "sharpe", "max_dd", "spy_max_dd", "avg_positions"]].round(3).to_string(header=False), flush=True)
    pd.concat(res).to_csv(C.OUT / "portfolio_sim.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
