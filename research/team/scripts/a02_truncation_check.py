"""Agent 2 - end-to-end no-look-ahead check of the champion rating on real data.

The repo's test (tests/test_core.py::test_no_look_ahead) compares signal (rule, day, direction)
with and without later data, on demo prices. It does not compare the rating itself, where
vote lifetimes (live_until, set from pattern trade exits in analysis.py) and volume weights
enter. Here: run analyze() on the full history and on the history cut at day `cut`, and compare
T, R, S, score, raw and rating on days <= cut. Prices are cleaned once on the full history
first, so this isolates the engine from the (documented) cleaning hindsight."""
import os, sys
os.environ.setdefault("ATRADE_OFFLINE", "1")
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from atrade.analysis import analyze
from atrade.config import DEFAULTS
from atrade.research import prices
for tk in (sys.argv[1:] or ["MSFT", "ED"]):
    df = prices(tk)[["Open", "High", "Low", "Close", "Volume"]]
    full = analyze(tk, dict(DEFAULTS), prices=df)["rating"]
    for cut in (3000, 4500, 5800):
        part = analyze(tk, dict(DEFAULTS), prices=df.iloc[:cut + 1])["rating"]
        a = full.iloc[:cut + 1]; b = part
        assert (a.index == b.index).all()
        diffs = {c: int((~np.isclose(a[c].to_numpy(float), b[c].to_numpy(float))).sum()) for c in ["T", "R", "S", "score", "raw", "rating"]}
        first = {c: str(a.index[np.flatnonzero(~np.isclose(a[c].to_numpy(float), b[c].to_numpy(float)))[0]].date())
                 for c in diffs if diffs[c]}
        print(tk, cut, a.index[-1].date(), diffs, first, flush=True)
