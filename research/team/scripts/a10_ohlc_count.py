"""Agent 10: independent count of bars that fail cleaning.py's zero-tolerance OHLC check,
and how many of them are only float-rounding violations (relative size < 1e-6).
Reads price_data/*.parquet directly (does not call atrade.cleaning).
Run: python research/team/scripts/a10_ohlc_count.py"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
tot = tiny = 0; tick = set(); tick_ge750 = set(); tot750 = 0; years = {}
for p in sorted((ROOT / "price_data").glob("*.parquet")):
    d = pd.read_parquet(p)
    if not {"Open", "High", "Low", "Close"} <= set(d.columns): continue
    o, h, l, c = (d[k].astype(float) for k in ("Open", "High", "Low", "Close"))
    bad = (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0) | (h < l) | (c > h) | (c < l) | (o > h) | (o < l)
    bad = bad.fillna(False)
    if not bad.any(): continue
    mag = pd.concat([(c - h) / h, (l - c) / l, (o - h) / h, (l - o) / l, (l - h) / h], axis=1).max(axis=1)
    n = int(bad.sum()); tot += n; tiny += int((bad & (mag < 1e-6) & (o > 0) & (l > 0)).sum()); tick.add(p.stem)
    if len(d) >= 750: tot750 += n; tick_ge750.add(p.stem)
    for y, k in pd.Series(bad.values, index=pd.to_datetime(d.index)).groupby(lambda x: x.year).sum().items():
        years[y] = years.get(y, 0) + int(k)
txt = (f"bars failing zero-tolerance OHLC check: {tot} on {len(tick)} files (files with >=750 bars: {tot750} on {len(tick_ge750)});"
       f" of which relative violation < 1e-6: {tiny} ({tiny/tot:.1%})\nby year: {years}")
print(txt)
