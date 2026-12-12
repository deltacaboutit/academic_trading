"""Agent 5 - research only. Re-runs the forward top/bottom/continuation evaluation
on a 60-stock sample (same random draw as a05_ic_experiment.py) with the SAME
calendar cut as the shipped models (2019-04-16) and the same purges, and adds
what the production scorecard does not report:

  1. a month-clustered bootstrap confidence interval for AUC(model) - AUC(baseline)
     (test days of many stocks on the same date are not independent);
  2. calibration by decile of predicted probability;
  3. the AUC of a single market-wide clue (market_trend) - how much of the
     "skill" is just the market regime rather than anything about the stock;
  4. money: forward 20-day return (next open -> open 20 days later) on candidate
     days flagged by the model (top 10% score) vs the other candidate days,
     with month-clustered standard errors.
Nothing is saved to results/; the shipped models are not touched.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("ATRADE_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from atrade import forward_backtest as FB     # noqa: E402
from atrade import forward_labels as FL       # noqa: E402
from atrade import forward_model as M         # noqa: E402
from atrade import sectors as S               # noqa: E402
from atrade import data as D                  # noqa: E402
from atrade.config import DEFAULTS            # noqa: E402
from atrade.edge_stats import clustered_diff  # noqa: E402
from a05_ic_experiment import sample_tickers  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
CUT = pd.Timestamp("2019-04-16")
H = 20


def main():
    s = dict(DEFAULTS)
    sector_closes = S.load_sector_closes()
    spy = S._close("SPY")
    tick = sample_tickers()
    rows = {"top": [], "bot": [], "cont": []}
    _, purge_tb, purge_c = FB._purges({})
    for i, t in enumerate(tick):
        sm = FB.build_samples(t, s, sector_closes, spy, {}, sector_cut=CUT)
        print(f"{i + 1}/{len(tick)} {t} {'ok' if sm else 'skip'}", flush=True)
        if sm is None:
            continue
        idx = pd.DatetimeIndex(sm["index"])
        raw = D.repo_prices(t)
        o = raw["Open"].reindex(idx).to_numpy(float)
        n = len(idx)
        fwd = np.full(n, np.nan)
        ii = np.arange(n - H - 1)
        fwd[ii] = o[ii + H + 1] / o[ii + 1] - 1
        k = int(np.searchsorted(idx.values, np.datetime64(CUT)))
        F = sm["feats"]
        C = sm["cont_feats"]
        for nm, y, cand, base in (("top", sm["is_top"], sm["cand_top"], sm["base_top"]),
                                  ("bot", sm["is_bottom"], sm["cand_bottom"], sm["base_bottom"])):
            known = np.isfinite(y) & cand
            known[sm["last_tb"] + 1:] = False
            split = np.where(np.arange(n) >= k, "test", np.where(np.arange(n) < k - purge_tb, "train", "purged"))
            d = pd.DataFrame(F.to_numpy(float), columns=F.columns)
            d["y"], d["base"], d["fwd"], d["date"], d["split"], d["ticker"] = y, base, fwd, idx, split, t
            rows[nm].append(d[known])
        cont = sm["cont"]
        res = np.isfinite(cont) & (cont != FL.STALL)
        res[sm["last_c"] + 1:] = False
        split = np.where(np.arange(n) >= k, "test", np.where(np.arange(n) < k - purge_c, "train", "purged"))
        d = pd.DataFrame(C.to_numpy(float), columns=C.columns)
        d["y"] = (cont == FL.REVERSE).astype(float)
        d["base"] = FB._cont_baseline(C.to_numpy(float), list(C.columns))
        d["fwd"], d["date"], d["split"], d["ticker"] = fwd, idx, split, t
        d["market_trend_raw"] = sm["feats"]["market_trend"].to_numpy(float) if "market_trend" in sm["feats"] else np.nan
        rows["cont"].append(d[res])

    rng = np.random.default_rng(0)
    report = {"n_stocks": len(rows["top"]), "cut": str(CUT.date())}
    for nm, parts in rows.items():
        df = pd.concat(parts, ignore_index=True)
        cols = [c for c in df.columns if c not in ("y", "base", "fwd", "date", "split", "ticker", "market_trend_raw")]
        tr, te = df[df["split"] == "train"], df[df["split"] == "test"].copy()
        mdl = M.train_binary(tr[cols].to_numpy(float), tr["y"].to_numpy(float), cols, l2=2.0)
        te["p"] = M.apply_model(mdl, te[cols])
        auc_m = FB._auc(te["p"].to_numpy(), te["y"].to_numpy())
        okb = np.isfinite(te["base"])
        auc_b = FB._auc(te.loc[okb, "base"].to_numpy(), te.loc[okb, "y"].to_numpy())
        mt_col = "market_trend"
        auc_mt = np.nan
        if mt_col in te:
            okm = np.isfinite(te[mt_col])
            sign = -1 if nm in ("cont",) else 1
            a1 = FB._auc(te.loc[okm, mt_col].to_numpy(), te.loc[okm, "y"].to_numpy())
            auc_mt = max(a1, 1 - a1)        # direction-free: best of either sign (optimistic for this clue)
        # month-clustered bootstrap of the AUC difference
        te["month"] = te["date"].dt.to_period("M")
        months = te["month"].unique()
        groups = {m: g.index.to_numpy() for m, g in te.groupby("month")}
        diffs, aucs = [], []
        for _ in range(300):
            pick = rng.choice(months, len(months), replace=True)
            ix = np.concatenate([groups[m] for m in pick])
            sub = te.loc[ix]
            am = FB._auc(sub["p"].to_numpy(), sub["y"].to_numpy())
            sb = sub[np.isfinite(sub["base"])]
            ab = FB._auc(sb["base"].to_numpy(), sb["y"].to_numpy())
            aucs.append(am); diffs.append(am - ab)
        # calibration by decile
        te["dec"] = pd.qcut(te["p"].rank(method="first"), 10, labels=False)
        cal = te.groupby("dec").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")).round(4)
        # money: flagged top-10% vs the rest, forward 20d return
        thr = te["p"].quantile(0.9)
        te["flag"] = (te["p"] >= thr).astype(float)
        mm = np.isfinite(te["fwd"])
        diff, se, G = clustered_diff(te.loc[mm, "fwd"], te.loc[mm, "flag"], te.loc[mm, "month"].astype(str))
        report[nm] = {
            "train_n": int(len(tr)), "train_pos": int(tr["y"].sum()), "test_n": int(len(te)),
            "test_base_rate": float(te["y"].mean()), "mean_pred": float(te["p"].mean()),
            "auc_model": auc_m, "auc_baseline": auc_b, "auc_market_trend_alone_best_sign": auc_mt,
            "auc_model_ci95": [float(np.nanpercentile(aucs, 2.5)), float(np.nanpercentile(aucs, 97.5))],
            "auc_diff": auc_m - auc_b,
            "auc_diff_ci95": [float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))],
            "calibration_deciles": cal.reset_index().to_dict(orient="records"),
            "fwd20_flagged_mean_pct": 100 * float(te.loc[mm & (te["flag"] == 1), "fwd"].mean()),
            "fwd20_other_mean_pct": 100 * float(te.loc[mm & (te["flag"] == 0), "fwd"].mean()),
            "fwd20_diff_pct": 100 * diff, "fwd20_diff_se_pct": 100 * se, "months": G,
            "top_weights": FB._top_weights(mdl, 6),
        }
        print(nm, json.dumps({k: v for k, v in report[nm].items() if k != "calibration_deciles"}, default=str), flush=True)
    (OUT / "a05_auc_check.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
