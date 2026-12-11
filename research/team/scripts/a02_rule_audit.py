"""Agent 2 (Senior Technical Analyst) - per-rule audit on a sample of stocks.

Research only. Reads production code, never changes it. For each sampled stock it runs
atrade.analysis.analyze with the shipped DEFAULTS and records:
  * how often every rule fires (whole history and by block),
  * which rules pass the Validation-block HAC+Holm test (the same test as
    analysis.select_passed_rules - re-implemented here only so the p-values are kept),
  * how those rules then do on the Final test (r["passes"]),
  * each rule's daily "live vote" series (the vote the rating engine would see), for a
    redundancy (correlation) study,
  * how often votes are zeroed by the volume weight or ignored by the trend-context check,
  * rating diagnostics (how often each part of the buy/sell condition binds) and the rating
    re-run with only the Validation-passed rules (allowed set).

Blocks are the engine's own per-stock 60/20/20 row split (validation.blocks); the sample is
restricted to stocks whose data start in 2001, so the split dates are nearly identical
(Training ~2001-10..2016-11, Validation ~2016-11..2021-09, Final ~2021-09..2026-10).
Costs: engine defaults, 0.2% round trip. Holding period for the pass test: judge_period = 10.

Run:  ATRADE_OFFLINE=1 python research/team/scripts/a02_rule_audit.py [N_STOCKS] [WORKERS]
Output: research/team/a02_data/*.csv / .pkl
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("ATRADE_OFFLINE", "1")
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import pickle
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "research" / "team" / "a02_data"

from atrade.config import DEFAULTS  # noqa: E402


def sample_tickers(n: int, seed: int = 2) -> list[str]:
    info = pd.read_csv(ROOT / "price_data" / "info.csv")
    eq = info[info["quote_type"] == "EQUITY"]["ticker"].tolist()
    full = []
    for t in sorted(eq):
        p = ROOT / "price_data" / f"{t}.parquet"
        if not p.exists():
            continue
        idx = pd.read_parquet(p, columns=["Close"]).index
        if pd.Timestamp(idx[0]) <= pd.Timestamp("2001-12-31"):
            full.append(t)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(full, size=min(n, len(full)), replace=False).tolist())


def validation_table(by_rule, df, s, min_signals=5):
    """Copy of analysis.select_passed_rules that also returns the p-values."""
    from atrade.validation import _hac_welch, blocks, holm_adjust, market_returns, rule_trades
    a_v, b_v = blocks(len(df), s)["Validation"]
    pre = df.iloc[:b_v]
    open_ = pre["Open"].to_numpy(float); close = pre["Close"].to_numpy(float)
    h = int(s["judge_period"]); alpha = float(s["alpha"])
    cost_rt = 2 * (float(s["cost_one_way"]) + float(s["spread_one_way"]))
    mk = market_returns(open_, close, h)[a_v:b_v]; tm = np.arange(a_v, b_v)
    ok = ~np.isnan(mk); mk = mk[ok]; tm = tm[ok]
    rows = []
    for rule, sigs in by_rule.items():
        ti, gi, gross, net = rule_trades([x for x in sigs if x.idx < b_v], open_, close, h, cost_rt)
        m = (ti >= a_v) & (ti < b_v)
        nt = net[m]
        row = {"rule": rule, "n_val": int(m.sum()), "mean_net_val": float(nt.mean()) if len(nt) else np.nan,
               "mean_mkt_val": float(mk.mean()) if len(mk) else np.nan, "p_val": np.nan}
        if len(nt) >= min_signals and len(mk):
            _, p = _hac_welch(nt, mk, ti[m], tm, h)
            row["p_val"] = p if np.isfinite(p) else 1.0
        rows.append(row)
    t = pd.DataFrame(rows)
    elig = t["p_val"].notna().to_numpy()
    t["p_holm_val"] = np.nan
    if elig.any():
        t.loc[elig, "p_holm_val"] = holm_adjust(t.loc[elig, "p_val"].to_numpy(float))
    t["pass_val"] = (t["p_holm_val"] < alpha) & (t["mean_net_val"] > t["mean_mkt_val"])
    return t


def live_series(sigs, n):
    """Daily live vote of one rule as the rating engine sees it (latest signal while live)."""
    v = np.zeros(n, np.int8)
    sigs = sorted(sigs, key=lambda x: x.idx)
    for j, sg in enumerate(sigs):
        end = n - 1 if sg.live_until is None else min(n - 1, sg.live_until)
        if j + 1 < len(sigs):
            end = min(end, sigs[j + 1].idx - 1)       # replaced by the rule's next signal
        if end >= sg.idx:
            v[sg.idx:end + 1] = sg.direction
    return v


def one(ticker: str):
    from atrade.analysis import analyze, select_passed_rules
    from atrade.rating import run_rating
    from atrade.research import prices
    from atrade.validation import blocks, rating_performance
    from atrade.volume import volume_weight
    s = dict(DEFAULTS)
    df0 = prices(ticker)
    if df0 is None:
        return None
    r = analyze(ticker, s, prices=df0[["Open", "High", "Low", "Close", "Volume"]])
    df = r["df"]; n = len(df)
    blk = blocks(n, s)
    by_rule = defaultdict(list)
    for sg in r["signals"] + r["alexander"] + r["gex_signals"] + r["lmw_signals"]:
        by_rule[sg.rule].append(sg)
    voting = {sg.rule for sg in r["signals"] if sg.kind != "benchmark"}

    # 1. signal counts
    cnt = []
    for rule, sigs in by_rule.items():
        idx = np.array([x.idx for x in sigs]); d = np.array([x.direction for x in sigs])
        row = {"ticker": ticker, "rule": rule, "votes": rule in voting, "n_all": len(sigs),
               "n_buy": int((d > 0).sum()), "n_sell": int((d < 0).sum())}
        for b, (a, z) in blk.items():
            if b != "Whole history":
                row[f"n_{b}"] = int(((idx >= a) & (idx < z)).sum())
        cnt.append(row)
    cnt = pd.DataFrame(cnt)

    # 2. validation pass table + final-test table
    vt = validation_table(by_rule, df, s)
    vt["ticker"] = ticker
    allowed = select_passed_rules(by_rule, df, s)
    assert allowed == set(vt.loc[vt["pass_val"], "rule"]), (ticker, allowed)
    ps = r["passes"][["rule", "n", "mean_net", "mean_market", "p", "p_holm", "step 2 + 7"]].copy()
    ps.columns = ["rule", "n_fin", "mean_net_fin", "mean_mkt_fin", "p_fin", "p_holm_fin", "verdict_fin"]
    vt = vt.merge(ps, on="rule", how="left")
    # buy-only view on the Final test (long-only reading): mean of buy trades vs market
    res = r["results"]
    sub = res[(res["block"] == "Final test") & (res["h"] == int(s["judge_period"]))][["rule", "mean_buy", "p_buy", "n_buy"]]
    vt = vt.merge(sub.rename(columns={"n_buy": "n_buy_fin"}), on="rule", how="left")
    subv = res[(res["block"] == "Validation") & (res["h"] == int(s["judge_period"]))][["rule", "mean_buy", "p_buy"]]
    vt = vt.merge(subv.rename(columns={"mean_buy": "mean_buy_val", "p_buy": "p_buy_val"}), on="rule", how="left")

    # 3. live vote matrix (voting rules + key shadow rules)
    rules_for_corr = sorted(by_rule)
    V = pd.DataFrame({rl: live_series(by_rule[rl], n) for rl in rules_for_corr}, index=df.index)
    V["__trend_state"] = r["state"].astype(np.int8)

    # 4. volume / context neutralisation of each voting signal
    rv = r["rv"]; st = r["state"]
    neut = []
    for sg in r["signals"]:
        if sg.kind == "benchmark":
            continue
        vm = volume_weight(rv[sg.idx], s) if (sg.vol_adjust and sg.group != "sentiment") else 1.0
        against = sg.group == "reversal" and sg.kind != "pattern" and st[sg.idx] != 0 and sg.direction == -st[sg.idx]
        neut.append({"ticker": ticker, "rule": sg.rule, "group": sg.group, "dir": sg.direction, "vm": vm,
                     "against_trend": bool(against)})
    neut = pd.DataFrame(neut)

    # 5. rating diagnostics
    rt = r["rating"]
    G = rt[["T", "R", "S"]].to_numpy()
    sc = rt["score"].to_numpy()
    pos = (G > 0).sum(1); neg = (G < 0).sum(1)
    veto = float(s["veto_level"])
    diag = {"ticker": ticker, "n_days": n,
            "share_T_nonzero": float((G[:, 0] != 0).mean()), "share_R_nonzero": float((G[:, 1] != 0).mean()),
            "share_S_nonzero": float((G[:, 2] != 0).mean()),
            "share_score_ge_buy": float((sc >= s["buy_cutoff"]).mean()),
            "share_score_le_sell": float((sc <= s["sell_cutoff"]).mean()),
            "share_buy_cut_and_2of3": float(((sc >= s["buy_cutoff"]) & (pos >= 2)).mean()),
            "share_raw_buy": float((rt["raw"] == 1).mean()), "share_raw_sell": float((rt["raw"] == -1).mean()),
            "share_buy_blocked_by_veto": float(((sc >= s["buy_cutoff"]) & (pos >= 2) & (G.min(1) < -veto)).mean()),
            "share_buy_blocked_by_2of3": float(((sc >= s["buy_cutoff"]) & (pos < 2)).mean()),
            "share_official_buy": float((rt["rating"] == 1).mean()), "share_official_sell": float((rt["rating"] == -1).mean()),
            "raw_changes": int((np.diff(rt["raw"].to_numpy()) != 0).sum()),
            "official_changes": int((np.diff(rt["rating"].to_numpy()) != 0).sum()),
            "corr_T_R": float(np.corrcoef(G[:, 0], G[:, 1])[0, 1]),
            "corr_T_S": float(np.corrcoef(G[:, 0], G[:, 2])[0, 1]) if G[:, 2].std() > 0 else np.nan,
            "n_allowed_val": len(allowed), "allowed": "; ".join(sorted(allowed))}
    # rating with only validation-passed rules
    a_ft, b_ft = blk["Final test"]
    o = df["Open"].to_numpy(float); c = df["Close"].to_numpy(float)
    cost1 = float(s["cost_one_way"]) + float(s["spread_one_way"])
    rp, _ = run_rating(n, r["signals"], r["state"], rv, s, allowed)
    perfA = rating_performance(rt["rating"].to_numpy(), c, a_ft, b_ft, cost1, open_=o)
    perfP = rating_performance(rp["rating"].to_numpy(), c, a_ft, b_ft, cost1, open_=o)
    perfL = rating_performance(np.maximum(rt["rating"].to_numpy(), 0), c, a_ft, b_ft, cost1, open_=o)
    diag.update({"fin_A_total": perfA["total_return"], "fin_bh": perfA["buy_and_hold"],
                 "fin_A_days_in": perfA["days_in_market"], "fin_A_maxdd": perfA["max_drawdown"],
                 "fin_Along_total": perfL["total_return"], "fin_Along_days_in": perfL["days_in_market"],
                 "fin_passed_total": perfP["total_return"], "fin_passed_days_in": perfP["days_in_market"],
                 "fin_days": b_ft - a_ft,
                 "passed_share_buy": float((rp["rating"] == 1).mean()),
                 "fin_start": str(df.index[a_ft].date()), "val_start": str(df.index[blk['Validation'][0]].date())})
    return {"ticker": ticker, "counts": cnt, "val": vt, "V": V, "neut": neut, "diag": diag}


def main():
    nst = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    OUT.mkdir(parents=True, exist_ok=True)
    tick = sample_tickers(nst)
    print("sample:", tick, flush=True)
    with Pool(workers) as pool:
        outs = [x for x in pool.imap_unordered(one, tick) if x is not None]
    pd.concat([o["counts"] for o in outs]).to_csv(OUT / "signal_counts.csv", index=False)
    pd.concat([o["val"] for o in outs]).to_csv(OUT / "val_final_by_rule.csv", index=False)
    pd.concat([o["neut"] for o in outs]).to_csv(OUT / "vote_neutralisation.csv.gz", index=False)
    pd.DataFrame([o["diag"] for o in outs]).to_csv(OUT / "rating_diag.csv", index=False)
    with open(OUT / "vote_series.pkl", "wb") as f:
        pickle.dump({o["ticker"]: o["V"] for o in outs}, f)
    print("done", len(outs), flush=True)


if __name__ == "__main__":
    main()
