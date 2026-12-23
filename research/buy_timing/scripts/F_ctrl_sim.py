"""Portfolio simulations of the momentum controls for F1 (same settings: hold 60, 20 slots)."""
import pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import F_lib as F
P, X = F.data(); a = F._D["a"]
res = []
for nm, m in {"ctrl_rs70_drop3": (a["rs252_pct"] >= 0.7) & (a["r1"] <= -0.03),
              "ctrl_rs70_drop5_any": (a["rs252_pct"] >= 0.7) & (a["r1"] <= -0.05)}.items():
    res.append(bt.portfolio_sim(m, hold=60, max_positions=20, name=nm))
R = pd.concat(res); print(R.round(4).to_string(index=False))
R.to_csv(bt.RESULTS / "F_ctrl_portfolio.csv", index=False, float_format="%.5f")
