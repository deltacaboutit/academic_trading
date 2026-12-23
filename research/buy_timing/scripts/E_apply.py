"""Agent E: rebuild the finalist signals UNCHANGED for any period (for the Alpha Detective's Test run).

    from research.buy_timing.scripts.E_apply import f1_mask, f2_mask
    m1 = f1_mask()          # boolean array aligned to bt.load_panel() rows, all dates
    bt.evaluate(m1, "E_F1", reveal_test=True, note="...")   # Detective only

F1: frozen model models/E_lgb_nosize.pkl (fit once on Train, never refit). Every day, among bottom
    candidates (dd_60 <= -0.10 or dd_252 <= -0.15) score all candidates; BUY NOW the top 5% by
    predicted alpha (pct rank > 0.95 within the day), only on days with >= 20 candidates.
F2: candidate AND rally_252low > 1.0 (close more than double its lowest close of the last 252 days).
Requires cache/E_cand.parquet (python -m research.buy_timing.scripts.E_data).
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.E_data import OUT


def f1_mask() -> np.ndarray:
    M = pickle.load(open(bt.BT_DIR / "models" / "E_lgb_nosize.pkl", "rb"))
    D = pd.read_parquet(OUT, columns=["row", "dix"] + M["features"])
    p = np.empty(len(D))
    for s in range(0, len(D), 200_000):
        p[s:s + 200_000] = M["model"].predict(D[M["features"]].iloc[s:s + 200_000].to_numpy(np.float32))
    q = pd.Series(p).groupby(D["dix"].to_numpy()).rank(pct=True).to_numpy()
    cnt = pd.Series(p).groupby(D["dix"].to_numpy()).transform("size").to_numpy()
    n = len(bt.load_panel(["tix"]))
    m = np.zeros(n, bool)
    m[D["row"].to_numpy()[(q > 0.95) & (cnt >= 20)]] = True
    return m


def f2_mask() -> np.ndarray:
    P = bt.load_panel(["dd_60", "dd_252", "rally_252low"])
    return (((P["dd_60"] <= -0.10) | (P["dd_252"] <= -0.15)) & (P["rally_252low"] > 1.0)).to_numpy()
