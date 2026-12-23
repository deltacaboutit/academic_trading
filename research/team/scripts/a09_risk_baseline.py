"""Agent 9 (Chief Risk Officer) - risk baseline. RESEARCH ONLY, not imported by atrade/ or app.py.

Computes tail and drawdown risk for:
  A. SPY buy-and-hold vs the SMA200 filter (close > 200-day SMA -> hold SPY, else T-bills),
     whole period and by the briefing's calendar blocks + crisis windows.
  B. A 20-stock equal-weight portfolio (fixed random sample of stocks with full history,
     seed 9), monthly rebalanced, buy-and-hold vs per-stock SMA200 filter.
  C. Single-stock risk: distribution of max drawdown / CVaR across every stock with full
     history (the app rates ONE stock at a time, so this is the risk a user actually takes).
  D. Gap risk of the Framework 8 stop: random next-open entries, 4% stop checked on the
     CLOSE (as atrade/trades.py:38 does), 10-day limit -> how far beyond -4% do stop exits land?

Conventions: decision at close t, trade at open t+1 (research/raw_return_timing/engine.py),
0.10% per unit traded (0.2% round trip), cash earns the 3-month T-bill (FRED DTB3).
Prices are dividend-adjusted (total return). Survivorship bias: stocks are today's S&P 500.

Run:  ATRADE_OFFLINE=1 python research/team/scripts/a09_risk_baseline.py
Output: research/team/scripts/out/a09_*.csv and printed tables.
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "raw_return_timing"))
sys.path.insert(0, str(ROOT))
import engine as E  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
START = "2001-10-29"
BLOCKS = {
    "Whole 2001-10..2026-11": (None, None),
    "After SMA warm-up 2002-08..2026-11": ("2002-08-19", None),
    "Train 2001-10..2016-12": (None, "2016-12-31"),
    "Valid 2017-01..2021-06": ("2017-01-01", "2021-06-30"),
    "Test 2021-07..end": ("2021-07-01", None),
    "GFC 2007-10..2009-06": ("2007-10-01", "2009-06-30"),
    "COVID 2020-02..2020-06": ("2020-02-01", "2020-06-30"),
    "2022 bear 2022-01..2022-12": ("2022-01-01", "2022-12-31"),
}


# ------------------------------------------------------------- metrics ----

def dd_stats(ret: np.ndarray, idx: pd.DatetimeIndex) -> dict:
    """Max drawdown, its dates, recovery time and the longest time under water."""
    eq = np.cumprod(1 + ret)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1
    t = int(np.argmin(dd))
    # peak date of the max drawdown
    p = int(np.flatnonzero(eq[: t + 1] >= peak[t] - 1e-12)[-1]) if (eq[: t + 1] >= peak[t] - 1e-12).any() else 0
    rec = np.flatnonzero(eq[t:] >= peak[t] - 1e-12)
    rec_i = t + int(rec[0]) if len(rec) else None
    # longest under-water spell (days from a peak until the old peak is regained)
    under = dd < -1e-12
    longest, cur, best_end = 0, 0, 0
    for i, u in enumerate(under):
        cur = cur + 1 if u else 0
        if cur > longest:
            longest, best_end = cur, i
    return {"max_dd": float(dd[t]), "dd_peak": idx[p].date(), "dd_trough": idx[t].date(),
            "dd_recovered": idx[rec_i].date() if rec_i is not None else "not yet",
            "peak_to_trough_days": t - p,
            "trough_to_recovery_days": (rec_i - t) if rec_i is not None else np.nan,
            "max_dd_duration_yrs": ((rec_i if rec_i is not None else len(eq) - 1) - p) / 252,
            "longest_underwater_yrs": longest / 252,
            "pct_days_underwater": float(under.mean()),
            "ulcer_index": float(np.sqrt(np.mean((100 * dd) ** 2)))}


def tail_stats(ret: np.ndarray, idx: pd.DatetimeIndex) -> dict:
    s = pd.Series(ret, idx)
    m = (1 + s).resample("ME").prod() - 1
    y = (1 + s).resample("YE").prod() - 1
    q = np.quantile(ret, 0.05)
    qm = np.quantile(m, 0.05)
    return {"VaR5_daily": float(q), "CVaR5_daily": float(ret[ret <= q].mean()),
            "VaR5_monthly": float(qm), "CVaR5_monthly": float(m[m <= qm].mean()),
            "worst_day": float(ret.min()), "worst_day_date": s.idxmin().date(),
            "worst_month": float(m.min()), "worst_month_date": m.idxmin().strftime("%Y-%m"),
            "worst_year": float(y.min()), "worst_year_date": y.idxmin().year,
            "skew_daily": float(pd.Series(ret).skew()), "kurt_daily": float(pd.Series(ret).kurt())}


def beta(ret: np.ndarray, mkt: np.ndarray) -> float:
    c = np.cov(ret, mkt)
    return float(c[0, 1] / c[1, 1])


def all_stats(ret, rf, idx, mkt, w=None, trade=None) -> dict:
    o = E.stats(ret, rf, w, trade)
    o["calmar"] = o["CAGR"] / abs(o["max_dd"]) if o["max_dd"] < 0 else np.nan
    o.update(dd_stats(ret, idx))
    o.update(tail_stats(ret, idx))
    o["beta_vs_SPY"] = beta(ret, mkt)
    return o


def slice_mask(idx, a, b):
    m = np.ones(len(idx), bool)
    if a:
        m &= idx >= pd.Timestamp(a)
    if b:
        m &= idx <= pd.Timestamp(b)
    return m


# ------------------------------------------------------------- A: SPY -----

def part_a():
    df = E.market_frame("SPY", "IEF")
    df = df[df.index >= START]
    C = df["C"].to_numpy(float)
    rows = []
    bh = E.run(df, np.ones(len(df)))
    sm = E.run(df, E.sig_sma(C, 200))
    mkt = bh["ret"]
    for blk, (a, b) in BLOCKS.items():
        m = slice_mask(df.index, a, b)
        for name, r in (("SPY buy-and-hold", bh), ("SMA200 filter (T-bills when out)", sm)):
            st = all_stats(r["ret"][m], df["rf"].to_numpy()[m], df.index[m], mkt[m], r["w_eq"][m], r["trade"][m])
            rows.append({"block": blk, "strategy": name, **st})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a09_spy_risk.csv", index=False)
    return t


# -------------------------------------------------- B, C: stock panels ----

def load_closes():
    files = sorted(glob.glob(str(ROOT / "price_data" / "*.parquet")))
    O, Cc = {}, {}
    etf = {"SPY", "QQQ", "IWM", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY", "DIA"}
    for f in files:
        tk = os.path.basename(f)[:-8]
        if tk.startswith("_") or tk in etf:
            continue
        d = pd.read_parquet(f, columns=["Open", "Close"])
        d.index = pd.DatetimeIndex(d.index).normalize()
        d = d[~d.index.duplicated(keep="last")]
        O[tk], Cc[tk] = d["Open"], d["Close"]
    return pd.DataFrame(O), pd.DataFrame(Cc)


def portfolio(Op, Cp, W, rf, cost1=E.COST1):
    """Daily simple returns of a portfolio whose target weights W (decided at close t) are
    executed at the open of t+1. Between rebalances weights drift with prices; we
    approximate by applying target weights to each leg (weights decided at close i-2 earn
    the overnight leg of day i, those decided at close i-1 the intraday leg), cost on
    the change of target weights. Cash = 1 - sum(weights) earns T-bills."""
    on = (Op / Cp.shift(1) - 1).fillna(0).to_numpy()
    intra = (Cp / Op - 1).fillna(0).to_numpy()
    W = np.nan_to_num(W)
    w_on = np.vstack([W[:1], W[:1], W[:-2]])[: len(W)]
    w_id = np.vstack([W[:1], W[:-1]])
    r_on = (w_on * on).sum(1)
    trade = np.abs(w_id - w_on).sum(1)
    r_id = (w_id * intra).sum(1) + (1 - w_id.sum(1)) * rf - cost1 * trade
    r = (1 + r_on) * (1 + r_id) - 1
    r[0] = 0
    return r, w_id.sum(1), trade


def part_bc(Opan, Cpan, spy_ret, rf, idx):
    full = [c for c in Cpan.columns if Cpan[c].loc[:"2001-12-31"].notna().sum() > 20
            and Cpan[c].loc["2026-10-01":].notna().any()]
    rng = np.random.default_rng(9)
    pick = sorted(rng.choice(full, 20, replace=False).tolist())
    Op = Opan[pick].reindex(idx).ffill(); Cp = Cpan[pick].reindex(idx).ffill()
    Cn = Cp.to_numpy()
    me = E.month_end_mask(idx)
    n, k = Cn.shape
    W_bh = np.full((n, k), 1.0 / k)                         # equal weight, rebalanced every day (target)
    # monthly rebalance approximation: hold target weights (constant 1/k) - turnover from drift ignored
    sig = np.column_stack([E.sig_sma(Cn[:, j], 200) for j in range(k)])
    W_sma = sig / k                                         # each stock either 1/k or 0 (cash)
    rows = []
    rb, eb, tb = portfolio(Op, Cp, W_bh, rf)
    rs, es, ts = portfolio(Op, Cp, W_sma, rf)
    for blk, (a, b) in BLOCKS.items():
        m = slice_mask(idx, a, b)
        for name, r, e, tr in (("20-stock EW buy-and-hold", rb, eb, tb), ("20-stock EW, per-stock SMA200", rs, es, ts)):
            st = all_stats(r[m], rf[m], idx[m], spy_ret[m], e[m], tr[m])
            rows.append({"block": blk, "strategy": name, **st})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a09_ew20_risk.csv", index=False)
    # single-stock distribution (C) over all stocks with full history, buy-and-hold, whole period
    srows = []
    for c in full:
        x = Cpan[c].reindex(idx).ffill().to_numpy()
        r = np.r_[0, x[1:] / x[:-1] - 1]
        r = np.nan_to_num(r)
        d = dd_stats(r, idx); tl = tail_stats(r, idx)
        srows.append({"ticker": c, "CAGR": np.prod(1 + r) ** (252 / len(r)) - 1, "max_dd": d["max_dd"],
                      "max_dd_duration_yrs": d["max_dd_duration_yrs"], "CVaR5_daily": tl["CVaR5_daily"],
                      "worst_day": tl["worst_day"], "worst_month": tl["worst_month"],
                      "beta_vs_SPY": beta(r, spy_ret)})
    s = pd.DataFrame(srows)
    s.to_csv(OUT / "a09_single_stock_risk.csv", index=False)
    return t, s, pick, len(full)


# -------------------------------------------------- D: stop gap risk ------

def part_d(Opan, Cpan, n_stocks=120, step=5, stop=0.04, hold=10):
    """Random-day long entries at the next open; exit on the first CLOSE <= entry*(1-stop)
    (as atrade/trades.py:38) or after `hold` days. Report how stop exits compare with -4%."""
    rng = np.random.default_rng(19)
    cols = [c for c in Cpan.columns if Cpan[c].notna().sum() > 2000]
    cols = sorted(rng.choice(cols, min(n_stocks, len(cols)), replace=False).tolist())
    losses, gap_only = [], []
    n_tr = 0
    for c in cols:
        d = pd.DataFrame({"O": Opan[c], "C": Cpan[c]}).dropna()
        O = d["O"].to_numpy(); C = d["C"].to_numpy()
        for e in range(1, len(C) - hold, step):
            ent = O[e]; n_tr += 1
            for u in range(e, e + hold):
                if C[u] <= ent * (1 - stop):
                    losses.append(C[u] / ent - 1)
                    # the stop could only have been filled near -4% intraday if the open was above the stop
                    gap_only.append(O[u] <= ent * (1 - stop) if u > e else False)
                    break
    L = np.array(losses)
    return {"stocks": len(cols), "trades": n_tr, "stop_exits": len(L), "share_stopped": len(L) / n_tr,
            "mean_stop_exit": float(L.mean()), "median_stop_exit": float(np.median(L)),
            "p5_stop_exit": float(np.quantile(L, 0.05)), "p1_stop_exit": float(np.quantile(L, 0.01)),
            "worst_stop_exit": float(L.min()), "share_worse_than_-6pct": float((L < -0.06).mean()),
            "share_worse_than_-10pct": float((L < -0.10).mean()),
            "share_gapped_through_at_open": float(np.mean(gap_only))}


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    a = part_a()
    keep = ["block", "strategy", "CAGR", "vol", "sharpe", "max_dd", "dd_peak", "dd_trough", "dd_recovered",
            "max_dd_duration_yrs", "longest_underwater_yrs", "trough_to_recovery_days", "CVaR5_daily", "CVaR5_monthly",
            "worst_month", "worst_month_date", "worst_year", "beta_vs_SPY", "pct_days_invested", "turnover_per_yr", "calmar", "ulcer_index"]
    print("\n=== A. SPY buy-and-hold vs SMA200 ===")
    print(a[keep].round(4).to_string(index=False))
    df = E.market_frame("SPY", "IEF"); df = df[df.index >= START]
    idx = df.index; rf = df["rf"].to_numpy()
    spy = E.run(df, np.ones(len(df)))["ret"]
    Opan, Cpan = load_closes()
    b, s, pick, nfull = part_bc(Opan, Cpan, spy, rf, idx)
    print(f"\n=== B. 20-stock EW (seed 9) from {nfull} full-history stocks: {pick} ===")
    print(b[keep].round(4).to_string(index=False))
    print(f"\n=== C. Single stocks, buy-and-hold 2001-10..2026-11 (n={len(s)}) ===")
    print(s.drop(columns="ticker").describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_string())
    print("\n=== D. Stop gap risk (4% stop checked on the close, random entries) ===")
    d = part_d(Opan, Cpan)
    pd.Series(d).to_csv(OUT / "a09_stop_gap.csv")
    for k, v in d.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
