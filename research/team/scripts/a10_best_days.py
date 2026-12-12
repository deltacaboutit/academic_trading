"""Agent 10: check Agent 7's claim that SPY's 20 best and ~19 of 20 worst days began below the 200-day average.
Close-to-close returns, regime at the previous close. Run: python research/team/scripts/a10_best_days.py"""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
c = pd.read_parquet(ROOT / "price_data/SPY.parquet")["Close"]; c.index = pd.to_datetime(c.index)
r = c.pct_change(); below = (c < c.rolling(200).mean()).shift(1)
d = pd.DataFrame({"r": r, "below": below}).dropna()
best, worst = d.nlargest(20, "r"), d.nsmallest(20, "r")
txt = (f"20 best days below 200d: {int(best.below.sum())}/20; 20 worst: {int(worst.below.sum())}/20; "
       f"share of all days below: {d.below.mean():.0%}")
print(txt)
