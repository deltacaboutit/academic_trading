"""Agent C: reference portfolios for the finalists' portfolio simulation (same settings: hold 60, 20 slots,
idle cash in SPY, random order among same-day signals)."""
import pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts.C_common import RES, load

P = load(["sector", "tix", "spy_dd_252"])
sig = bt.baseline_signals()
out = [bt.portfolio_sim(sig["buy_every_day"].to_numpy(), hold=60, max_positions=20, name="REF_random_every_day"),
       bt.portfolio_sim(sig["decline_15pct_from_60d_high"].to_numpy(), hold=60, max_positions=20, name="REF_decline15"),
       bt.portfolio_sim((P["spy_dd_252"] <= -0.10).to_numpy(), hold=60, max_positions=20, name="REF_any_stock_in_spy_correction")]
D = pd.concat(out)
D.to_csv(RES / "portfolio_references.csv", index=False, float_format="%.5f")
print(D.round(4).to_string())
