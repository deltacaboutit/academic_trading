"""Agent 10: independent check of Agent 3's truncated / broken options-summary days.
For each day: median across tickers of (total OI / that ticker's median total OI) and of (IVX30 / median),
and count of rows with no spot. Run: python research/team/scripts/a10_options_days.py"""
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[3]
d = pd.concat([pd.read_parquet(f) for f in sorted((ROOT / "options_data/summary").glob("2026-*.parquet"))])
d["date"] = pd.to_datetime(d["date"]); d["oi"] = d.call_oi + d.put_oi
d["oi_rel"] = d.oi / d.groupby("ticker").oi.transform("median")
d["iv_rel"] = d.ivx_30d / d.groupby("ticker").ivx_30d.transform("median")
g = d.groupby("date").agg(n=("ticker", "nunique"), oi_rel=("oi_rel", "median"), iv_rel=("iv_rel", "median"),
                          no_spot=("spot", lambda s: s.isna().mean()))
flag = g[(g.oi_rel < 0.5) | (g.iv_rel > 1.5) | (g.iv_rel < 0.5) | (g.no_spot > 0.5)]
txt = f"days: {len(g)}, {g.index.min().date()} -> {g.index.max().date()}, tickers {d.ticker.nunique()}\nflagged days:\n{flag.round(3).to_string()}"
print(txt)
