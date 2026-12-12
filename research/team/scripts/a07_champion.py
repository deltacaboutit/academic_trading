"""Agent 7 - champion (Framework 7 rating) performance by market regime. RESEARCH ONLY.

Uses Agent 6's rating files research/team/baseline/ratings/*.parquet (variant "default",
DEFAULTS settings) as they exist when run, a random sample of up to 40 of them (seed 7),
and the causal labels in research/team/regime_labels.csv (run a07_regimes.py first).

Positions: strict = long only while rating == +1 (baseline.py:235-242 convention);
sticky = enter on +1, hold through 0, exit on -1. Decided at close t, traded at open t+1,
0.10% per unit traded, cash earns the T-bill (research/raw_return_timing/engine.py).
Day returns are attributed to the market regime known at the previous close.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "raw_return_timing"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402
from a07_regimes import split_mask, SPLITS  # noqa: E402

OUT = Path(__file__).resolve().parent / "a07_out"
TEAM = ROOT / "research" / "team"


def main():
    L = pd.read_csv(TEAM / "regime_labels.csv", index_col=0, parse_dates=True)
    files = sorted(glob.glob(str(TEAM / "baseline" / "ratings" / "*.parquet")))
    rng = np.random.default_rng(7)
    files = sorted(rng.choice(files, min(40, len(files)), replace=False))
    idx = L.index
    rf_all = pd.Series(E.load_rf(idx), index=idx)
    rets = {"own B&H": [], "champion strict": [], "champion sticky": []}
    expo = {"champion strict": [], "champion sticky": []}
    for f in files:
        d = pd.read_parquet(f)
        d.index = pd.to_datetime(d.index).normalize()
        d = d.reindex(idx).dropna(subset=["open", "close"])
        if len(d) < 300:
            continue
        sdf = pd.DataFrame({"O": d["open"], "C": d["close"], "rf": rf_all.reindex(d.index)})
        r = d["rating"].fillna(0).astype(float)
        strict = (r == 1).astype(float).to_numpy()
        sticky = (r.replace(0, np.nan).ffill().fillna(-1) == 1).astype(float).to_numpy()
        for nm, w in (("own B&H", np.ones(len(sdf))), ("champion strict", strict), ("champion sticky", sticky)):
            res = E.run(sdf, w)
            rets[nm].append(pd.Series(res["ret"], index=sdf.index))
            if nm in expo:
                expo[nm].append(pd.Series(w, index=sdf.index).shift(1))
    ew = {k: pd.concat(v, axis=1).reindex(idx).mean(axis=1).fillna(0) for k, v in rets.items()}
    ex = {k: pd.concat(v, axis=1).reindex(idx).mean(axis=1) for k, v in expo.items()}
    rf = rf_all.to_numpy()
    rows = []
    for per in ["Full"] + list(SPLITS):
        m = np.ones(len(idx), bool) if per == "Full" else split_mask(idx, per)
        for k, x in ew.items():
            st = E.stats(x.to_numpy()[m], rf[m]); st.update(period=per, strategy=k)
            if k in ex:
                st["avg_exposure"] = float(ex[k][m].mean())
            rows.append(st)
    for lab in ["trend_vol", "vol_label", "p3_stress", "dd_label"]:
        g = L[lab].shift(1).map(lambda v: "nan" if pd.isna(v) else str(v))
        for per in ["Full", "Test"]:
            m0 = np.ones(len(idx), bool) if per == "Full" else split_mask(idx, "Test")
            for val in sorted(g[g != "nan"].unique()):
                m = m0 & (g == val).to_numpy()
                if m.sum() < 20:
                    continue
                for k, x in ew.items():
                    xv = x.to_numpy()[m]
                    rows.append(dict(period=f"{per}|{lab}={val}", strategy=k, days=int(m.sum()),
                                     CAGR=xv.mean() * 252, vol=xv.std(ddof=1) * np.sqrt(252),
                                     avg_exposure=float(ex[k][m].mean()) if k in ex else 1.0))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "champion_by_regime.csv", index=False)
    pd.Series([Path(f).stem for f in files]).to_csv(OUT / "champion_sample_tickers.csv", index=False)
    print(len(files), "tickers;", out.round(3).to_string())


if __name__ == "__main__":
    main()
