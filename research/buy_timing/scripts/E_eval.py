"""Agent E: score model predictions as BUY NOW signals with the shared harness.

Signals (all restricted to bottom candidates and to dates <= 2021-06-30):
  top10d_<cfg> : daily top decile of predicted alpha among that day's candidates (>= 20 candidates)
  top5d_<cfg>  : daily top 5%
  thrQ_<cfg>   : prediction above the Q-th percentile of the model's own in-sample training predictions
                 (a FIXED number per model; walk-forward model's number for 2009-2016 rows)

    python -m research.buy_timing.scripts.E_eval lgb_base
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.E_util import summarise, show, extra

LAST = np.datetime64("2021-06-30")
EXTRA = ["tr60_sd", "tr60_sd_t", "va60_sd", "va60_sd_t", "tr60_add_mon", "tr_top3m_share", "tr60_badj_mon", "tr60_badj_t", "va60_add_mon", "va_top3m_share",
         "va60_badj_mon", "va60_badj_t"]


def signals(name: str, n_rows: int) -> dict:
    Pr = pd.read_parquet(bt.CACHE / f"E_pred_{name}.parquet")
    Pr = Pr[Pr["date"].to_numpy() <= LAST]
    Pr = Pr[np.isfinite(Pr["pred"])]
    cnt = Pr.groupby("dix")["pred"].transform("size")
    q = Pr.groupby("dix")["pred"].rank(pct=True)
    out = {}

    def mk(sel):
        m = np.zeros(n_rows, bool)
        m[Pr["row"].to_numpy()[sel.to_numpy()]] = True
        return m
    out[f"top10d_{name}"] = mk((q > 0.9) & (cnt >= 20))
    out[f"top5d_{name}"] = mk((q > 0.95) & (cnt >= 20))
    for t in ("90", "95", "97.5", "99"):
        out[f"thr{t}_{name}"] = mk(Pr["pred"] > Pr[f"thr{t}"])
    score = np.full(n_rows, np.nan)
    score[Pr["row"].to_numpy()] = Pr["pred"].to_numpy()
    return out, score


def main(name: str):
    n = len(bt._outcomes())
    sig, score = signals(name, n)
    rows = []
    for k, m in sig.items():
        tab = bt.evaluate(m, f"E_{k}", horizons=(20, 60, 120))
        s = summarise(tab, f"E_{k}")
        s.update(extra(m))
        rows.append(s)
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / f"E_eval_{name}.csv", index=False, float_format="%.5f")
    show(R, EXTRA)


if __name__ == "__main__":
    main(sys.argv[1])
