"""Agent 4 - champion turnover, gross edge vs buy-and-hold, break-even cost, the effect of
the cleaning float-rounding issue, and close-fill vs next-open-fill for pattern exits.

Sample: SPY + 20 randomly chosen stocks (seed 4) with history from 2001-10. Uses the
production engine read-only (atrade.analysis.analyze with DEFAULTS, i.e. the champion as
shipped, including results/tuned_weights.json if present). For the "fixed cleaning"
variant the production `clean` is wrapped at runtime (nothing on disk changes): bars whose
OHLC inconsistency is below 1e-9 relative (float rounding) are snapped instead of wiped.

Execution: rating at close t -> position at open t+1 (atrade.validation._next_open_strategy,
gross, zero cost). Three position maps from the same rating:
  LS  engine convention   pos = rating (+1 long, -1 SHORT, 0 cash)   (validation.rating_performance)
  LO  long-only           pos = 1 if rating == +1 else 0
  LOH long-only, hold     go long on +1, stay long until a -1 appears
Periods: whole common history, and the calendar Test period 2021-07-01 -> end.
Break-even one-way cost c* = (gross strategy log return - buy-and-hold log return) / turnover,
turnover = sum |change in position| (a full in-and-out = 2). If the gross excess is negative
there is no positive break-even (the rule loses before any cost).

    ATRADE_OFFLINE=1 python research/team/scripts/a04_breakeven.py    (~5 min on 2 cores)
"""
from __future__ import annotations

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ATRADE_OFFLINE", "1")
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
TEST_START = pd.Timestamp("2021-07-01")


def sample():
    m = pd.read_csv(ROOT / "price_data" / "manifest.csv")
    etf = {"SPY", "QQQ", "IWM", "^VIX"} | {x for x in m.ticker if str(x).startswith("XL")}
    full = sorted(t for t, f, d in zip(m.ticker, m["first"], m.days) if f == "2001-10-15" and d > 6000 and t not in etf)
    rng = np.random.default_rng(4)
    return ["SPY"] + sorted(rng.choice(full, 20, replace=False).tolist())


def fixed_clean_factory(orig):
    def fixed(raw, s, calendar=None):
        raw = raw.copy()
        mx = raw[["Open", "Close"]].max(axis=1); mn = raw[["Open", "Close"]].min(axis=1)
        tol = 1e-9 * raw["Close"].abs()
        h_fix = (raw["High"] < mx) & (mx - raw["High"] <= tol)
        l_fix = (raw["Low"] > mn) & (raw["Low"] - mn <= tol)
        raw.loc[h_fix, "High"] = mx[h_fix]; raw.loc[l_fix, "Low"] = mn[l_fix]
        return orig(raw, s, calendar=calendar)
    return fixed


def positions(rating):
    ls = rating.astype(float)
    lo = (rating == 1).astype(float)
    loh = np.zeros(len(rating)); cur = 0.0
    for i, x in enumerate(rating):
        if x == 1: cur = 1.0
        elif x == -1: cur = 0.0
        loh[i] = cur
    return {"LS": ls, "LO": lo, "LOH": loh}


def run_one(t):
    warnings.filterwarnings("ignore")
    import atrade.analysis as A
    from atrade.config import DEFAULTS
    from atrade.data import repo_prices
    from atrade.validation import _next_open_strategy
    raw = repo_prices(t)
    out = {"ticker": t, "rows": []}
    orig = A.clean
    for variant in ("shipped", "fixed_clean"):
        A.clean = orig if variant == "shipped" else fixed_clean_factory(orig)
        try:
            r = A.analyze(t, dict(DEFAULTS), prices=raw)
        finally:
            A.clean = orig
        df = r["df"]; o = df.Open.to_numpy(float); c = df.Close.to_numpy(float)
        rating = r["rating"]["rating"].to_numpy()
        traded = np.zeros(len(rating)); traded[1:] = rating[:-1]   # decided at close t, held from open t+1
        idx = df.index
        for name, p in positions(rating).items():
            pos = np.zeros(len(p)); pos[1:] = p[:-1]
            gross, _, bh = _next_open_strategy(pos, o, c, 0.0)
            dpos = np.abs(np.diff(np.concatenate([[0.0], pos])))
            for per, m in (("whole", np.ones(len(c), bool)), ("test", idx >= TEST_START)):
                yrs = m.sum() / 252
                g = gross[m].sum(); b = bh[m].sum(); to = dpos[m].sum()
                out["rows"].append({"ticker": t, "clean": variant, "map": name, "period": per, "years": yrs,
                                    "gross_ann": g / yrs, "bh_ann": b / yrs, "excess_ann": (g - b) / yrs,
                                    "turnover_ann": to / yrs, "exposure": np.abs(pos[m]).mean(),
                                    "breakeven_oneway": (g - b) / to if to > 0 else np.nan,
                                    "net_excess_at_10bp": (g - b - 0.001 * to) / yrs,
                                    "gross_vs_cash_breakeven": g / to if to > 0 else np.nan})
        if variant == "shipped":
            # pattern trades: close-of-decision-day exit (engine) vs next-open exit (implementable)
            pt = []
            for sg in r["patterns"]:
                tr = sg.extra.get("trade")
                if tr and tr.get("status") == "closed" and tr["exit_idx"] + 1 < len(c):
                    e, u, d = tr["entry_idx"], tr["exit_idx"], sg.direction
                    alt = d * np.log(o[u + 1] / tr["entry_price"])
                    pt.append({"ticker": t, "outcome": tr["outcome"], "dir": d, "ret_close_fill": tr["ret"], "ret_next_open": alt})
            out["patterns"] = pt
            out["n_clean_flags"] = int(sum(1 for x in r["clean_log"] if x["check"].startswith("High/low")))
    return out


def main():
    tick = sample()
    print("sample:", tick)
    rows, pats, flags = [], [], {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for res in ex.map(run_one, tick):
            rows += res["rows"]; pats += res.get("patterns", []); flags[res["ticker"]] = res.get("n_clean_flags")
            print("done", res["ticker"], flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / "a04_breakeven_by_stock.csv", index=False)
    P = pd.DataFrame(pats); P.to_csv(OUT / "a04_pattern_exit_fill.csv", index=False)
    pd.set_option("display.width", 220)
    stocks = R[R.ticker != "SPY"]
    for per in ("whole", "test"):
        sub = stocks[(stocks.clean == "shipped") & (stocks.period == per)]
        g = sub.groupby("map").agg(turnover_ann=("turnover_ann", "median"), exposure=("exposure", "median"),
                                   gross_excess_ann_mean=("excess_ann", "mean"), net_excess_10bp_mean=("net_excess_at_10bp", "mean"),
                                   share_pos_gross_excess=("excess_ann", lambda x: (x > 0).mean()))
        tot = sub.assign(ex=sub.excess_ann * sub.years, to=sub.turnover_ann * sub.years).groupby("map")[["ex", "to"]].sum()
        g["pooled_breakeven_oneway_bp"] = tot.ex / tot.to * 1e4
        print(f"\n== 20 stocks, period={per}, shipped cleaning ==\n", g.round(4).to_string())
    print("\nSPY:\n", R[(R.ticker == "SPY") & (R.clean == "shipped")][["map", "period", "turnover_ann", "exposure", "excess_ann", "breakeven_oneway"]].round(4).to_string())
    a = R[R.clean == "shipped"].set_index(["ticker", "map", "period"]); b = R[R.clean == "fixed_clean"].set_index(["ticker", "map", "period"])
    d = (a.excess_ann - b.excess_ann)
    print("\nCleaning float issue: flagged bars per stock", flags)
    print("excess_ann shipped - fixed (mean, max abs) by map/period:\n", d.groupby(["map", "period"]).agg(["mean", lambda x: x.abs().max()]).round(5).to_string())
    if len(P):
        P["diff"] = P.ret_next_open - P.ret_close_fill
        print("\nPattern exits: next-open minus close fill (log), by outcome:\n",
              P.groupby("outcome")["diff"].agg(["count", "mean", "median", "std"]).round(5).to_string())


if __name__ == "__main__":
    main()
