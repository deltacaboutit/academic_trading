"""Agent 10: own end-to-end look-ahead check on stocks/cut dates not used by Agents 2 and 6.
Rating computed on prices cut at date D must equal the full-history rating on every day <= D,
except possibly the last bar (the cleaner can only repair a bar using the NEXT day's price).
Run: ATRADE_OFFLINE=1 python research/team/scripts/a10_truncation.py"""
import os, sys
os.environ["ATRADE_OFFLINE"] = "1"
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import pandas as pd

def one(a):
    t, cut = a
    from atrade.research import prices
    from atrade.analysis import analyze
    from atrade.config import DEFAULTS
    df = prices(t)[["Open", "High", "Low", "Close", "Volume"]]
    part = analyze(t, dict(DEFAULTS), prices=df.loc[:cut])["rating"]
    full = pd.read_parquet(ROOT / f"research/team/baseline/ratings/{t}.parquet")
    idx = part.index.intersection(full.index)
    diff = (part.loc[idx, "rating"].astype(int) != full.loc[idx, "rating"].astype(int))
    sdiff = (part.loc[idx, ["T", "R", "S"]] - full.loc[idx, ["T", "R", "S"]]).abs().max(axis=1) > 1e-12
    return {"ticker": t, "cut": cut, "days": len(idx), "rating_days_differ": int(diff.sum()), "TRS_days_differ": int(sdiff.sum()),
            "first_TRS_diff": str(sdiff[sdiff].index.min().date()) if sdiff.any() else ""}

if __name__ == "__main__":
    jobs = [(t, c) for t in ("KO", "NVDA", "MMM", "CAT") for c in ("2008-10-10", "2020-03-20")]
    with Pool(4) as p:
        out = pd.DataFrame(p.map(one, jobs))
    print(out.to_string(index=False))
