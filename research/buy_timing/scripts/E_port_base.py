"""Agent E: portfolio_sim context for the finalists: same simulator on (a) every bottom candidate, random
pick order, and (b) every stock-day, random pick order (survivor universe -> both beat SPY)."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
P = bt.load_panel(["dd_60", "dd_252"])
last = (P["date"] <= "2021-06-30").to_numpy()
cand = ((P["dd_60"] <= -0.10) | (P["dd_252"] <= -0.15)).to_numpy() & last
rows = [bt.portfolio_sim(cand, hold=60, max_positions=20, name="all_candidates_random"),
        bt.portfolio_sim(last, hold=60, max_positions=20, name="any_stock_random")]
R = pd.concat(rows); R.to_csv(bt.RESULTS / "E_portfolio_context.csv", index=False, float_format="%.4f")
print(R.round(3).to_string())
