"""Agent 10: recompute the champion rating for a few stocks with atrade.analysis.analyze
(DEFAULTS, offline) and compare with Agent 6's saved research/team/baseline/ratings/*.parquet.
Run: ATRADE_OFFLINE=1 python research/team/scripts/a10_rating_recheck.py"""
import os, sys
os.environ["ATRADE_OFFLINE"] = "1"
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import pandas as pd, numpy as np

def one(t):
    from atrade.research import prices
    from atrade.analysis import analyze
    from atrade.config import DEFAULTS
    df = prices(t)
    r = analyze(t, dict(DEFAULTS), prices=df[["Open", "High", "Low", "Close", "Volume"]])["rating"]
    s = pd.read_parquet(ROOT / f"research/team/baseline/ratings/{t}.parquet")
    idx = r.index.intersection(s.index)
    out = {"ticker": t, "n_mine": len(r), "n_saved": len(s), "n_common": len(idx),
           "rating_mismatch_days": int((r.loc[idx, "rating"].astype(int) != s.loc[idx, "rating"].astype(int)).sum()),
           "max_abs_score_diff": float((r.loc[idx, "score"] - s.loc[idx, "score"]).abs().max()),
           "pct_days_buy": float((r["rating"] == 1).mean()), "pct_days_sell": float((r["rating"] == -1).mean())}
    return out

if __name__ == "__main__":
    ticks = ["AAPL", "XOM", "JPM", "ABNB", "NVDA", "KO", "MMM", "TSLA"]
    with Pool(4) as p:
        res = p.map(one, ticks)
    out = pd.DataFrame(res); print(out.to_string(index=False))
