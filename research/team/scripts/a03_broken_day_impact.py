"""Agent 3 - how much do the broken collection days change Framework 6's stock-level
Tsunami signal (stock put/call 21/50 oscillator; it needs no prices, so it can be run on
the options dates alone)? Uses the production functions read-only.

    python research/team/scripts/a03_broken_day_impact.py
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from atrade.config import DEFAULTS  # noqa: E402
from atrade.sentiment import oscillator, tsunami  # noqa: E402

BROKEN = pd.to_datetime(["2026-11-23", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-07"])
TRUNCATED = BROKEN.drop(pd.Timestamp("2026-12-02"))     # 12-02 has normal OI/volume, only IVs broken

s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "options_data/summary/*.parquet")))])
s["date"] = pd.to_datetime(s["date"])
pc = s.pivot_table(index="date", columns="ticker", values="pc_volume").sort_index()
iv = s.pivot_table(index="date", columns="ticker", values="avg_iv").sort_index()
S = dict(DEFAULTS)
late = pc.index >= "2026-11-23"


def sigs(arr):
    o = oscillator(arr, 21, 50)
    return {(g.idx, g.direction) for g in tsunami(o, len(arr), int(S["tsunami_hold"]), S, "t")}


diff_t = 0; late_raw = late_clean = 0; osc_gap = []
for t in pc.columns:
    a = pc[t].to_numpy(float)
    b = a.copy(); b[pc.index.isin(TRUNCATED)] = np.nan
    ra, rb = sigs(a), sigs(b)
    la = {x for x in ra if late[x[0]]}; lb = {x for x in rb if late[x[0]]}
    late_raw += len(la); late_clean += len(lb)
    diff_t += la != lb
    oa, ob = oscillator(a, 21, 50), oscillator(b, 21, 50)
    if np.isfinite(oa[-1]) and np.isfinite(ob[-1]):
        osc_gap.append(abs(oa[-1] - ob[-1]))
ratio_pc = (pc.loc[TRUNCATED] / pc.loc[pc.index < "2026-11-23"].median()).stack()
ratio_iv = (iv.loc[BROKEN] / iv.loc[iv.index < "2026-11-23"].median()).stack()
out = {"tickers": int(pc.shape[1]),
       "tickers_whose_late_tsunami_signals_change": int(diff_t),
       "late_tsunami_signals_raw": late_raw, "late_tsunami_signals_cleaned": late_clean,
       "median_abs_gap_in_final_21_50_oscillator_pct_points": float(np.median(osc_gap)),
       "p90_abs_gap_final_oscillator": float(np.percentile(osc_gap, 90)),
       "pc_volume_on_truncated_days_vs_own_median_median": float(ratio_pc.median()),
       "avg_iv_on_broken_days_vs_own_median_median": float(ratio_iv.median())}
(Path(__file__).resolve().parent / "out_a03" / "broken_day_impact.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
