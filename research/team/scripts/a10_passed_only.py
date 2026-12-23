"""Agent 10: does only_passed_rules=True ALONE (book weights, use_tuned_weights=False) leave Hold
on the stocks where a voting rule passes? Tests Agent 2's 'permanently HOLD' generalisation.
Run: ATRADE_OFFLINE=1 python research/team/scripts/a10_passed_only.py"""
import os, sys
os.environ["ATRADE_OFFLINE"] = "1"
from pathlib import Path
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import pandas as pd

def one(args):
    t, tuned = args
    from atrade.research import prices
    from atrade.analysis import analyze
    from atrade.config import DEFAULTS
    s = dict(DEFAULTS); s["only_passed_rules"] = True; s["use_tuned_weights"] = tuned
    df = prices(t)
    r = analyze(t, s, prices=df[["Open", "High", "Low", "Close", "Volume"]])["rating"]
    return {"ticker": t, "tuned_weights": tuned, "days_buy": int((r.rating == 1).sum()), "days_sell": int((r.rating == -1).sum()),
            "max_score": float(r.score.max())}

if __name__ == "__main__":
    ticks = ["CME", "ES", "IWM", "LITE", "MRNA", "NSC", "RCL", "V"]
    with Pool(4) as p:
        res = p.map(one, [(t, False) for t in ticks] + [("CME", True), ("V", True)])
    out = pd.DataFrame(res); print(out.to_string(index=False))
