"""End-to-end look-ahead check of the champion rating (research only).

For each ticker and cut date, run atrade.analysis.analyze on prices truncated at the cut
and compare the rating series (T, R, S, score, rating) up to the cut with the series from
the full-history run (research/team/baseline/ratings/<ticker>.parquet). Any difference
before the cut means the rating on some day used later data.

    ATRADE_OFFLINE=1 python research/team/scripts/lookahead_check.py AAPL MSFT XOM JPM
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("ATRADE_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from atrade.analysis import analyze  # noqa: E402
from atrade.config import DEFAULTS  # noqa: E402
from atrade.research import prices  # noqa: E402

CUTS = ["2012-06-29", "2019-03-29", "2023-09-29"]
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def check(t: str) -> list[dict]:
    full = pd.read_parquet(ROOT / f"research/team/baseline/ratings/{t}.parquet")
    df = prices(t)
    rows = []
    for cut in CUTS:
        part = df.loc[:cut]
        if len(part) < 400:
            continue
        r = analyze(t, dict(DEFAULTS), prices=part[OHLCV])["rating"]
        f = full.loc[r.index]
        cols = ["T", "R", "S", "score", "rating"]
        diff = ~np.isclose(r[cols].to_numpy(float), f[cols].to_numpy(float), atol=1e-9)
        bad = diff.any(axis=1)
        first = r.index[bad][0].date() if bad.any() else None
        rows.append({"ticker": t, "cut": cut, "days": len(r), "days_differing": int(bad.sum()),
                     "rating_days_differing": int(diff[:, 4].sum()), "first_diff": first,
                     "diff_in_last_30d": int(bad[-30:].sum())})
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    out = []
    for t in sys.argv[1:] or ["AAPL"]:
        out += check(t)
    p = ROOT / "research/team/baseline/lookahead_check.csv"
    pd.DataFrame(out).to_csv(p, index=False)
