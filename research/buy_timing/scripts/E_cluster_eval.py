"""Agent E, H14: score each bottom type (final Train-fitted centroids) with bt.evaluate.

    python -m research.buy_timing.scripts.E_cluster_eval
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.E_cluster import episodes, zapply
from research.buy_timing.scripts.E_eval import EXTRA
from research.buy_timing.scripts.E_util import extra, show, summarise


def assign(E, m):
    X = E[m["cols"]].to_numpy(float)
    Z = zapply(X, np.array(m["mu"]), np.array(m["sd"]))
    C = np.array(m["centers"])
    return ((Z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)


def main(keys=("full_k3", "full_k4", "full_k5")):
    E, n = episodes()
    models = json.load(open(bt.BT_DIR / "models" / "E_clusters_all.json"))
    rows = []
    for key in keys:
        lab = assign(E, models[key])
        for c in range(len(models[key]["centers"])):
            m = np.zeros(n, bool)
            m[E["row"].to_numpy()[lab == c]] = True
            name = f"E_H14_{key}_c{c}"
            r = summarise(bt.evaluate(m, name, horizons=(20, 60, 120)), name)
            r.update(extra(m))
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / "E_cluster_eval.csv", index=False, float_format="%.5f")
    show(R, EXTRA)


if __name__ == "__main__":
    main()
