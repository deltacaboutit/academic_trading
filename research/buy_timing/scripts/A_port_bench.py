"""Agent A: portfolio benchmarks for the finalists (same portfolio_sim settings, hold 60, 20 slots).
  * RANDOM_all       : every stock-day is a candidate, random order (fully invested in random S&P stocks:
                       measures the universe's survivorship drift vs SPY)
  * DATE_MATCHED_Fk  : on each date where finalist Fk fires, the same number of RANDOM stocks from that
                       date (isolates the market-timing part from the stock-selection part)
Output: results/A_port_bench.csv
"""
import numpy as np
import pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts.A_common import load
from research.buy_timing.scripts.A_finalists import masks

P = load(["A_vrel_max5", "A_lo_age20"], ["tix", "dd_60", "dd_252", "rsi_2", "breadth_a50", "vix_pct_252"])
M = masks(P)
rng = np.random.default_rng(1)
parts = []
t = bt.portfolio_sim(np.ones(len(P), bool), hold=60, max_positions=20, name="RANDOM_all_h60_m20"); parts.append(t); print(t.round(4).to_string())
codes = P["date"].to_numpy()
for k in ("A_F1_quiet_oversold_washout", "A_F2_stabilised_oversold_washout", "A_F3_quiet_oversold_vixpanic"):
    m = M[k]
    cnt = pd.Series(m).groupby(P["date"]).sum()
    cnt = cnt[cnt > 0]
    sel = np.zeros(len(P), bool)
    for s in range(5):
        sel[:] = False
        g = P.loc[P["date"].isin(cnt.index), ["date"]].copy()
        g["r"] = rng.random(len(g))
        g["rk"] = g.groupby("date")["r"].rank()
        keep = g["rk"].to_numpy() <= cnt.reindex(g["date"]).to_numpy()
        sel[g.index[keep]] = True
        t = bt.portfolio_sim(sel, hold=60, max_positions=20, name=f"DATE_MATCHED_{k}_seed{s}"); parts.append(t)
        print(t.round(4).to_string(), flush=True)
pd.concat(parts).to_csv(bt.RESULTS / "A_port_bench.csv", index=False, float_format="%.5f")
