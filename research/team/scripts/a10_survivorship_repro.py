"""Agent 10: independent check of Agent 1's survivorship table (EW of today's names vs SPY by period),
and of how much the number depends on design choices (daily vs monthly rebalance, the |log r|<0.7 filter).
Also: EW of stocks with full history only (no late listings) and the 'late-listing premium'.
Run: python research/team/scripts/a10_survivorship_repro.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import a10_momentum_repro as M
C = M.C; spy = M.spy.Close
r = C.pct_change(fill_method=None)
ew_daily = r.mean(axis=1).fillna(0)
lr = np.log1p(r); ew_filt = (np.exp(lr.where(lr.abs() < 0.7)).mean(axis=1) - 1).fillna(0)
ew_month = M.backtest(M.ew)                  # monthly rebalanced, next-open, costs
full = [t for t in M.names if M.first[t] <= pd.Timestamp("2001-12-31")]
ew_full = r[full].mean(axis=1).fillna(0)
late = [t for t in M.names if M.first[t] > pd.Timestamp("2001-12-31")]
s = spy.pct_change().fillna(0)
def cg(x, a, b):
    x = x.loc[a:b]; return (1 + x).prod() ** (252 / len(x)) - 1
rows = []
for a, b in (("2002-01-01", "2026-12-31"), ("2002-01-01", "2016-12-31"), ("2017-01-01", "2021-06-30"), ("2021-07-01", "2026-12-31")):
    rows.append({"period": f"{a[:7]}..{b[:7]}", "SPY": cg(s, a, b), "EW daily (no filter)": cg(ew_daily, a, b),
                 "EW daily, |logr|<0.7 (Agent 1)": cg(ew_filt, a, b), "EW monthly next-open+cost (Agent 8 style)": cg(ew_month, a, b),
                 f"EW of {len(full)} full-history names": cg(ew_full, a, b)})
T = pd.DataFrame(rows).set_index("period")
T["gap EW daily - SPY"] = T["EW daily (no filter)"] - T["SPY"]
txt = (T * 100).round(1).to_string()
# late-listing premium: average annualised return of each late-listed stock in its first 3 years in our data vs EW same days
prem = []
for t in late:
    st = M.first[t]; x = r[t].loc[st:].iloc[1:757]; e = ew_daily.loc[x.index]
    if len(x) > 250: prem.append(((1 + x).prod() ** (252 / len(x)) - 1) - ((1 + e).prod() ** (252 / len(e)) - 1))
prem = pd.Series(prem)
txt += (f"\n\nLate-listed names ({len(prem)}): first-3-years return minus EW over the same days: median {prem.median():+.1%}/yr, "
        f"mean {prem.mean():+.1%}/yr, share positive {(prem>0).mean():.0%}")
print(txt)
