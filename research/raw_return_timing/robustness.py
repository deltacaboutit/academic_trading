"""Robustness checks for the timing study (research only).

    python research/raw_return_timing/robustness.py

1. Re-entry lag: how much of each major rebound the 200-day filter misses.
2. Missed best / worst days: exposure on SPY's best and worst N days (OOS).
3. Calendar-year excess return (regime dependence).
4. Walk-forward re-tuning: every January from 2008, pick each family's best variant on
   ALL data before that year, hold it for the year; stitch the out-of-sample years.
5. Other instruments (QQQ, IWM, 9 sector ETFs) with the rules chosen on SPY's Training block.
6. Leverage: compare levered rules with CONSTANT leverage at the same average exposure,
   plus Reality Check / SPA against that fairer benchmark.
7. Strict cash at 0% and gross-of-cost versions of the chosen rules.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import run_study as R  # noqa: E402

from atrade.config import DEFAULTS  # noqa: E402
from atrade.validation import blocks, reality_check  # noqa: E402

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
LOWS = ["2003-03-11", "2009-03-09", "2011-10-03", "2016-02-11", "2018-12-24", "2020-03-23", "2022-10-12", "2025-04-08"]


def setup():
    s = dict(DEFAULTS)
    spy = R.frame("SPY")
    i0 = R.window(spy)
    blk = blocks(len(spy) - i0, s)
    names = {k: (i0 + a, i0 + b) for k, (a, b) in blk.items()}
    lr = np.log(spy["C"] / spy["C"].shift(1)).to_numpy()
    tvol = float(np.nanstd(lr[names["Training"][0]:names["Training"][1]]) * np.sqrt(252))
    corr20 = E.corr20_proxy(spy)
    flags = {g: E.capitulation_flags(spy, corr20, g) for g in (-0.10, -0.18)}
    tiers = R.rule_universe(spy, flags, tvol)
    return spy, i0, names, tvol, flags, tiers


def reentry_lag(spy, tiers):
    C = spy["C"]; idx = spy.index
    rows = []
    rules = {"SMA200": tiers["A_cash"]["SMA200"][1], "Faber 10m": tiers["A_cash"]["Faber 10m"][1],
             "SMA200 + capit. re-entry": tiers["A_cash"]["SMA200 + capit.re-entry dd-10 until-trend"][1]}
    for d in LOWS:
        i = idx.get_indexer([pd.Timestamp(d)], method="nearest")[0]
        row = {"major low": idx[i].date()}
        for nm, w in rules.items():
            j = i
            while j < len(w) and w[j] < 1:
                j += 1
            k = min(j + 1, len(w) - 1)              # entry is the next open; use the next close as a proxy
            row[f"{nm}: days to re-enter"] = int(j - i) if w[i] < 1 else 0
            row[f"{nm}: SPY gain missed"] = float(C.iloc[k] / C.iloc[i] - 1) if w[i] < 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def best_worst(spy, names, rules: dict, Ns=(10, 20, 50)):
    a, b = names["Validation"][0], names["Final test"][1]
    r = spy["C"].pct_change().to_numpy()[a:b]
    order = np.argsort(r)
    rows = []
    for nm, (w_eq, w_alt) in rules.items():
        held = np.r_[w_eq[0], w_eq[:-1]][a:b]       # weight held (intraday) on each day: decided the close before
        row = {"rule": nm}
        for N in Ns:
            row[f"exposure on best {N}"] = float(held[order[-N:]].mean())
            row[f"exposure on worst {N}"] = float(held[order[:N]].mean())
        rows.append(row)
    yrs = (b - a) / 252
    bh = {f"B&H CAGR minus best {N} days": float(np.prod(1 + np.delete(r, order[-N:])) ** (1 / yrs) - 1) for N in Ns}
    bh["B&H CAGR"] = float(np.prod(1 + r) ** (1 / yrs) - 1)
    return pd.DataFrame(rows), bh


def by_year(spy, rules: dict, i0):
    bh = E.run(spy, np.ones(len(spy)))["ret"]
    yr = spy.index.year.to_numpy()
    out = {}
    for nm, (w, a) in rules.items():
        r = E.run(spy, w, a)["ret"]
        s = pd.Series(np.log1p(r) - np.log1p(bh), index=spy.index)[i0:]
        out[nm] = s.groupby(yr[i0:]).sum().apply(np.expm1)
    return pd.DataFrame(out)


def walk_forward(spy, tiers, i0, first_year=2008):
    """Expanding-window re-selection each January; returns stitched OOS stats per tier."""
    yr = spy.index.year.to_numpy()
    rf = spy["rf"].to_numpy(float)
    bh = E.run(spy, np.ones(len(spy)))["ret"]
    out = []
    for tier, rules in tiers.items():
        rets = {k: E.run(spy, w, a)["ret"] for k, (fam, w, a) in rules.items() if "benchmark" not in k}
        fams = {k: rules[k][0] for k in rets}
        ex = {k: np.log1p(v) - np.log1p(bh) for k, v in rets.items()}
        stitched = {}                       # family -> list of daily returns
        best_overall = []
        for y in range(first_year, yr.max() + 1):
            past = (yr < y) & (np.arange(len(yr)) >= i0)
            cur = yr == y
            score = {k: e[past].mean() for k, e in ex.items()}
            for f in set(fams.values()):
                cand = [k for k in score if fams[k] == f]
                kbest = max(cand, key=lambda k: score[k])
                stitched.setdefault(f, []).append(rets[kbest][cur])
            kb = max(score, key=lambda k: score[k])          # best rule of the whole tier so far
            best_overall.append(rets[kb][cur])
        sl = yr >= first_year
        st_bh = E.stats(bh[sl], rf[sl])
        for f, parts in list(stitched.items()) + [("BEST OF TIER (re-picked yearly)", best_overall)]:
            r = np.concatenate(parts)
            st = E.stats(r, rf[sl])
            out.append({"tier": tier, "family": f, "CAGR": st["CAGR"], "B&H CAGR": st_bh["CAGR"],
                        "excess_CAGR": st["CAGR"] - st_bh["CAGR"], "max_dd": st["max_dd"], "B&H max_dd": st_bh["max_dd"],
                        "sharpe": st["sharpe"], "B&H sharpe": st_bh["sharpe"]})
    return pd.DataFrame(out)


def other_instruments(spy, names, flags, chosen_rules):
    """Rules fixed from SPY's Training block, applied to other ETFs. The capitulation flag is
    market-wide (SPY/VIX/panel); the trend filters use the instrument's own price."""
    rows = []
    a, b = names["Validation"][0], names["Final test"][1]
    ta, tb = names["Training"]
    for tk in ["QQQ", "IWM"] + R.SECTORS:
        df = R.frame(tk)
        assert (df.index == spy.index).all(), tk
        C = df["C"].to_numpy(float); idx = df.index; rf = df["rf"].to_numpy(float)
        base = E.sig_sma(C, 200)
        lr = np.log(df["C"] / df["C"].shift(1)).to_numpy()
        tvol = float(np.nanstd(lr[ta:tb]) * np.sqrt(252))
        rules = {
            "SMA200": (base, None),
            "SMA200 ->IEF": (base, 1 - base),
            "Faber 8m": (E.sig_faber(C, idx, 8), None),
            "SMA200 + capit. re-entry (dd-10, until trend)": (E.with_reentry(base, flags[-0.10], None), None),
            "VolTarget lb20 cap1 (own Training vol x1.2)": (E.sig_voltarget(df, 20, 1.2 * tvol, 1.0), None),
            "VolTarget lb20 cap2 (own Training vol x1.2)": (E.sig_voltarget(df, 20, 1.2 * tvol, 2.0), None),
        }
        bh = E.run(df, np.ones(len(df)))["ret"]
        for nm, (w, alt) in rules.items():
            r = E.run(df, w, alt)
            for blk, (x, y) in (("Training", (ta, tb)), ("OOS", (a, b))):
                st = E.stats(r["ret"][x:y], rf[x:y], w[x:y]); sb = E.stats(bh[x:y], rf[x:y])
                rows.append({"instrument": tk, "rule": nm, "block": blk, "CAGR": st["CAGR"], "B&H CAGR": sb["CAGR"],
                             "excess_CAGR": st["CAGR"] - sb["CAGR"], "max_dd": st["max_dd"], "B&H max_dd": sb["max_dd"],
                             "avg_exposure": st["avg_exposure"]})
    return pd.DataFrame(rows)


def leverage_fair(spy, names, tiers):
    """Levered rules vs constant leverage with the SAME average exposure (over the same block)."""
    rf = spy["rf"].to_numpy(float)
    rows = []; ex_fair = {}
    a, b = names["Validation"][0], names["Final test"][1]
    for nm, (fam, w, alt) in tiers["C_leverage"].items():
        if "benchmark" in nm:
            continue
        r = E.run(spy, w, alt)["ret"]
        for blk, (x, y) in (("Training", names["Training"]), ("OOS", (a, b))):
            L = float(w[x:y].mean())
            c = E.run(spy, np.full(len(spy), L))["ret"]
            st, sc = E.stats(r[x:y], rf[x:y]), E.stats(c[x:y], rf[x:y])
            rows.append({"rule": nm, "block": blk, "avg_exposure": L, "CAGR": st["CAGR"],
                         f"const {''}L CAGR": sc["CAGR"], "excess_vs_constL": st["CAGR"] - sc["CAGR"],
                         "max_dd": st["max_dd"], "constL max_dd": sc["max_dd"],
                         "sharpe": st["sharpe"], "constL sharpe": sc["sharpe"]})
            if blk == "OOS":
                ex_fair[nm] = np.log1p(r[x:y]) - np.log1p(c[x:y])
    rc = {q: reality_check(pd.DataFrame(ex_fair), B=1000, q=q, seed=7) for q in (0.1, 0.02)}
    return pd.DataFrame(rows), rc


def strict_and_gross(spy, names, rules):
    rows = []
    a, b = names["Validation"][0], names["Final test"][1]
    rf = spy["rf"].to_numpy(float)
    bh = E.run(spy, np.ones(len(spy)))["ret"]
    sb = E.stats(bh[a:b], rf[a:b])
    for nm, (w, alt) in rules.items():
        for label, kw in (("net, cash earns T-bill", {}), ("net, cash earns 0%", {"rf_on": False}),
                          ("gross (no costs), T-bill", {"cost1": 0.0})):
            r = E.run(spy, w, alt, **kw)["ret"]
            st = E.stats(r[a:b], rf[a:b])
            rows.append({"rule": nm, "version": label, "OOS CAGR": st["CAGR"], "excess_CAGR": st["CAGR"] - sb["CAGR"]})
    return pd.DataFrame(rows)


def main():
    spy, i0, names, tvol, flags, tiers = setup()
    A, B, Cl = tiers["A_cash"], tiers["B_rotation"], tiers["C_leverage"]
    key = {
        "SMA200 (benchmark)": (A["SMA200"][1], None),
        "Faber 8m (chosen, cash)": (A["Faber 8m"][1], None),
        "Faber10 + capit. re-entry (chosen, cash)": (A["Faber10 + capit.re-entry dd-10 until-trend"][1], None),
        "SMA200 + capit. re-entry dd-10 (best OOS, NOT chosen)": (A["SMA200 + capit.re-entry dd-10 until-trend"][1], None),
        "VolTarget lb20 x1.2 cap1 (chosen, cash)": (A["VolTarget lb20 x1.2 cap1"][1], None),
        "Faber 8m ->IEF (chosen, rotation)": (B["Faber 8m ->IEF"][1], B["Faber 8m ->IEF"][2]),
        "VolTarget lb20 x1.2 cap2 (chosen, leverage)": (Cl["VolTarget lb20 x1.2 cap2.0"][1], None),
        "Constant 1.5x (reference)": (Cl["Constant 1.5x (benchmark)"][1], None),
    }
    out = {}
    print("\n=== 1. Re-entry lag after major lows (SPY) ===")
    out["reentry"] = reentry_lag(spy, tiers)
    t = out["reentry"].copy()
    for c in t.columns:
        if "missed" in c:
            t[c] = (100 * t[c]).round(1)
    print(t.to_string(index=False))

    print("\n=== 2. Exposure on SPY's best / worst days, OOS (Validation + Final test) ===")
    bw, bh = best_worst(spy, names, key)
    out["best_worst"] = bw
    print(bw.round(2).to_string(index=False)); print({k: round(100 * v, 2) for k, v in bh.items()})

    print("\n=== 3. Excess return over B&H by calendar year (%, compounded) ===")
    out["by_year"] = by_year(spy, {k: (v[0], v[1]) for k, v in key.items()}, i0)
    print((100 * out["by_year"]).round(1).to_string())

    print("\n=== 4. Walk-forward re-selection each January (OOS 2008-2026) ===")
    out["walk_forward"] = walk_forward(spy, tiers, i0)
    t = out["walk_forward"].copy()
    for c in ("CAGR", "B&H CAGR", "excess_CAGR", "max_dd", "B&H max_dd"):
        t[c] = (100 * t[c]).round(2)
    print(t.round(2).to_string(index=False))

    print("\n=== 5. Other instruments (rules fixed on SPY Training) ===")
    oi = other_instruments(spy, names, flags, key)
    out["instruments"] = oi
    o = oi[oi.block == "OOS"]
    agg = o.groupby("rule").agg(beat_BH=("excess_CAGR", lambda x: f"{(x > 0).sum()}/{len(x)}"),
                                median_excess=("excess_CAGR", "median"), mean_excess=("excess_CAGR", "mean"),
                                median_dd=("max_dd", "median"), median_BH_dd=("B&H max_dd", "median"))
    agg_tr = oi[oi.block == "Training"].groupby("rule")["excess_CAGR"].agg(
        train_beat=lambda x: f"{(x > 0).sum()}/{len(x)}", train_median="median")
    print(pd.concat([agg_tr, agg], axis=1).to_string())

    print("\n=== 6. Leverage: vs CONSTANT leverage with the same average exposure ===")
    lf, rc = leverage_fair(spy, names, tiers)
    out["leverage_fair"] = lf
    t = lf.copy()
    for c in t.columns:
        if c not in ("rule", "block", "avg_exposure", "sharpe", "constL sharpe"):
            t[c] = (100 * t[c]).round(2)
    print(t.round(2).to_string(index=False))
    for q, x in rc.items():
        print(f"RC/SPA vs equal-exposure constant leverage (q={q}): best={x['best_rule']} RC p={x['rc_p']:.3f} SPA p={x['spa_p']:.3f}")

    print("\n=== 7. Strict cash (0%) and gross-of-cost versions, OOS ===")
    out["strict_gross"] = strict_and_gross(spy, names, key)
    t = out["strict_gross"].copy(); t[["OOS CAGR", "excess_CAGR"]] = (100 * t[["OOS CAGR", "excess_CAGR"]]).round(2)
    print(t.pivot(index="rule", columns="version", values="excess_CAGR").to_string())

    for k, v in out.items():
        v.to_csv(HERE / f"results_{k}.csv", index=k == "by_year")
    pd.DataFrame([{**{"rc_" + k: v for k, v in x.items()}, "q": q} for q, x in rc.items()]).to_csv(
        HERE / "results_leverage_fair_rc.csv", index=False)


if __name__ == "__main__":
    main()
