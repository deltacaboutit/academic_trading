"""Agent 8 (Portfolio Manager) - simple cross-sectional portfolio experiments.

Research only. Reads price_data/*.parquet (adjusted OHLC), never writes outside
research/team/. Run:   ATRADE_OFFLINE=1 python research/team/scripts/a08_portfolios.py

Design (house rules):
  * Signal on the LAST trading day of each month, using closes up to that day only.
  * Trade at the NEXT trading day's open. On that day the old (drifted) weights earn
    the overnight gap Close[t] -> Open[t+1]; the new weights earn Open -> Close.
  * Between rebalances weights drift with prices (true buy-and-hold inside the month).
  * Cost 0.10% per unit of weight traded (sum |w_new - w_old_drifted| x 0.001),
    so a full switch out of one name into another costs 0.2% round trip.
  * Always fully invested (no cash); Sharpe uses the 3-month T-bill (FRED DTB3).
  * Universe: the 513 EQUITY tickers in price_data/info.csv (today's S&P 500 ->
    SURVIVORSHIP BIAS). A stock is eligible once it has 253 days of history.
  * Optional champion portfolio: if research/team/baseline/ratings/*.parquet exist
    (column 'rating', indexed by date), hold all stocks with rating==+1, equal
    weight, rebalanced DAILY at the next open (rating known at close t).
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "team" / "scripts" / "a08_out"
OUT.mkdir(parents=True, exist_ok=True)
COST = 0.001
SPLITS = {"Train": ("2002-10-15", "2016-12-31"), "Validation": ("2017-01-01", "2021-06-30"),
          "Test": ("2021-07-01", "2026-12-31"), "Full": ("2002-10-15", "2026-12-31")}
PURGE = 20


def load():
    info = pd.read_csv(ROOT / "price_data" / "info.csv")
    tick = sorted(info.loc[info.quote_type == "EQUITY", "ticker"])
    O, C = {}, {}
    for t in tick + ["SPY"]:
        f = ROOT / "price_data" / f"{t}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f, columns=["Open", "Close"])
        d = d.where(d > 0)                                   # one zero Open in WBD -> treat as missing
        O[t], C[t] = d["Open"], d["Close"]
    O, C = pd.DataFrame(O), pd.DataFrame(C)
    spy_idx = C["SPY"].dropna().index
    O, C = O.reindex(spy_idx), C.reindex(spy_idx)
    vix = pd.read_parquet(ROOT / "price_data" / "_VIX.parquet")["Close"].reindex(spy_idx).ffill()
    tb = pd.read_csv(ROOT / "research/raw_return_timing/data/DTB3.csv", parse_dates=["observation_date"])
    tb = tb.set_index("observation_date")["DTB3"].astype(float).reindex(spy_idx).ffill() / 100 / 252
    sectors = info.set_index("ticker")["sector"]
    return O, C, vix, tb.fillna(0.0), sectors


def signals(C: pd.DataFrame):
    stocks = [c for c in C.columns if c != "SPY"]
    Cs = C[stocks]
    lr = np.log(Cs).diff()
    hist = Cs.notna().cumsum()
    elig = (hist >= 253) & Cs.notna()
    mom = Cs.shift(21) / Cs.shift(252) - 1                     # 12-1 month momentum
    vol60 = lr.rolling(60, min_periods=55).std()
    hi52 = Cs / Cs.rolling(252, min_periods=240).max()           # 1.0 = at 52-week high
    return stocks, elig, {"Momentum 12-1": mom, "Low vol 60d": -vol60, "52w-high proximity": hi52}


def month_ends(idx):
    s = pd.Series(idx, index=idx)
    return set(s.groupby([idx.year, idx.month]).max())


def simulate(O, C, target_on: dict, stocks, name, daily=False, tb=None):
    """target_on: {signal_date: pd.Series of weights over stocks}. Execution at next open."""
    Oa, Ca = O[stocks].to_numpy(), C[stocks].to_numpy()
    n, m = Ca.shape
    idx = C.index
    w = np.zeros(m)                     # weights at the previous close (drifted)
    ret = np.zeros(n); turn = np.zeros(n); nh = np.zeros(n)
    pending = None
    pos_of = {d: i for i, d in enumerate(idx)}
    for i in range(1, n):
        c0, o1, c1 = Ca[i - 1], Oa[i], Ca[i]
        r_on = np.where(np.isfinite(o1 / c0), o1 / c0 - 1, 0.0)
        r_id = np.where(np.isfinite(c1 / o1), c1 / o1 - 1, 0.0)
        # if the open is missing but close exists, treat whole day as intraday 0 and overnight=close/close
        miss_o = ~np.isfinite(o1) & np.isfinite(c1) & np.isfinite(c0)
        r_on[miss_o] = (c1[miss_o] / c0[miss_o] - 1); r_id[miss_o] = 0.0
        g_on = 1 + (w * r_on).sum()
        w = w * (1 + r_on) / g_on if g_on > 0 else w      # cash weight = 1 - sum(w) drifts implicitly
        cost = 0.0
        if pending is not None:
            tgt = pending
            tr = np.abs(tgt - w).sum()
            cost = COST * tr; turn[i] = tr; w = tgt; pending = None
        g_id = 1 + (w * r_id).sum()
        if tb is not None:                       # un-invested weight earns the T-bill (cash)
            cash = max(0.0, 1.0 - w.sum())
            g_id += cash * tb.iloc[i]
        ret[i] = g_on * (1 - cost) * g_id - 1
        w = w * (1 + r_id) / g_id if g_id > 0 else w
        nh[i] = (w > 0).sum()
        d = idx[i]
        if d in target_on:
            pending = target_on[d]
    return pd.DataFrame({"ret": ret, "turnover": turn, "names": nh}, index=idx)


def build_targets(elig, sig: pd.DataFrame | None, stocks, frac, dates):
    out = {}
    E = elig.to_numpy(); S = None if sig is None else sig.to_numpy()
    pos = {d: i for i, d in enumerate(elig.index)}
    for d in dates:
        i = pos[d]
        ok = E[i].copy()
        if S is not None:
            ok &= np.isfinite(S[i])
        if ok.sum() < 20:
            continue
        w = np.zeros(len(stocks))
        if S is None:
            w[ok] = 1.0 / ok.sum()
        else:
            vals = S[i][ok]; k = max(1, int(round(frac * ok.sum())))
            top = np.where(ok)[0][np.argsort(-vals)[:k]]
            w[top] = 1.0 / k
        out[d] = w
    return out


def stats(r: pd.Series, tb: pd.Series, turn: pd.Series | None = None):
    r = r.dropna()
    if len(r) < 20:
        return {}
    yrs = len(r) / 252
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    ex = r - tb.reindex(r.index).fillna(0)
    sharpe = ex.mean() / ex.std() * np.sqrt(252)
    dn = ex[ex < 0]
    sortino = ex.mean() / np.sqrt((dn ** 2).sum() / len(ex)) * np.sqrt(252)
    dd = (eq / eq.cummax() - 1).min()
    out = {"CAGR": cagr, "Vol": r.std() * np.sqrt(252), "Sharpe": sharpe, "Sortino": sortino, "MaxDD": dd,
           "Calmar": cagr / abs(dd) if dd < 0 else np.nan,
           "WinDays": (r > 0).mean(), "ProfitFactor": r[r > 0].sum() / -r[r < 0].sum()}
    if turn is not None:
        out["Turnover/yr (one-way)"] = turn.reindex(r.index).sum() / 2 / yrs
        out["Cost drag/yr"] = turn.reindex(r.index).sum() * COST / yrs
    return out


def hac_t(x: np.ndarray, L: int = 10):
    x = x[np.isfinite(x)]; n = len(x); mu = x.mean(); e = x - mu
    v = (e @ e) / n
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(v / n)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, j in enumerate(o):
        run = max(run, min(1, (m - k) * p[j])); adj[j] = run
    return adj


def window(r, a, b, purge_start=True):
    s = r.loc[a:b]
    return s.iloc[PURGE:] if purge_start and a != SPLITS["Train"][0] else s


def main():
    from scipy.stats import norm
    O, C, vix, tb, sectors = load()
    stocks, elig, sigs = signals(C)
    me = sorted(d for d in month_ends(C.index) if d >= pd.Timestamp("2002-09-01"))
    me_q = [d for d in me if d.month in (3, 6, 9, 12)]
    runs = {}
    runs["EW universe (monthly)"] = simulate(O, C, build_targets(elig, None, stocks, 1, me), stocks, "ew")
    for nm, sg in sigs.items():
        for frac, lab in ((0.1, "top decile"), (0.2, "top quintile")):
            runs[f"{nm} {lab}"] = simulate(O, C, build_targets(elig, sg, stocks, frac, me), stocks, nm)
    runs["Momentum 12-1 top decile, quarterly"] = simulate(
        O, C, build_targets(elig, sigs["Momentum 12-1"], stocks, 0.1, me_q), stocks, "momq")
    # sector concentration of the momentum top decile (diagnostic)
    sec_share = []
    for d in me[::3]:
        i = C.index.get_loc(d); s = sigs["Momentum 12-1"].iloc[i]; ok = elig.iloc[i] & s.notna()
        top = s[ok].sort_values(ascending=False).index[: max(1, int(round(0.1 * ok.sum())))]
        vc = sectors.reindex(top).value_counts(normalize=True)
        if len(vc) == 0:
            continue
        sec_share.append({"date": d, "top_sector": vc.index[0], "share": vc.iloc[0]})
    sec_share = pd.DataFrame(sec_share)
    # champion (if Agent 6 has produced ratings)
    rf = sorted(glob.glob(str(ROOT / "research/team/baseline/ratings/*.parquet")))
    champ_note = "not available (no research/team/baseline/ratings/*.parquet when this ran)"
    if rf:
        R = {}
        for f in rf:
            t = Path(f).stem
            if t in stocks:
                x = pd.read_parquet(f)
                col = "rating" if "rating" in x.columns else x.columns[-1]
                R[t] = x[col]
        R = pd.DataFrame(R).reindex(C.index).reindex(columns=stocks)
        long = (R == 1) & elig
        tg = {}
        prev = None
        for d in C.index:
            row = long.loc[d].to_numpy()
            if row.sum() == 0:
                w = np.zeros(len(stocks))
            else:
                w = row / row.sum()
            if prev is None or not np.array_equal(w > 0, prev > 0):
                tg[d] = w
            prev = w
        cov = R.notna().any().sum()
        runs[f"Champion: EW long when rating=+1 ({cov} stocks)"] = simulate(O, C, tg, stocks, "champ")
        champ_note = f"included, {cov} stocks with ratings"
        # 'slot' version: each rated stock owns a fixed 1/N slot; long when rating=+1, else that slot is cash (T-bill)
        N = int(cov); tg2 = {}; prevm = None
        for d in C.index:
            msk = long.loc[d].to_numpy()
            if prevm is None or not np.array_equal(msk, prevm):
                tg2[d] = msk / N
            prevm = msk
        runs[f"Champion: fixed 1/N slot, cash when not +1 ({cov} stocks)"] = simulate(O, C, tg2, stocks, "slot", tb=tb)
        # benchmark restricted to the same stocks for fairness
        sub = [s for s in stocks if R[s].notna().any()]
        e2 = elig.copy(); e2.loc[:, [s for s in stocks if s not in sub]] = False
        runs[f"EW of the champion's {cov} stocks (monthly)"] = simulate(O, C, build_targets(e2, None, stocks, 1, me), stocks, "ew2")

    spy = (C["SPY"] / C["SPY"].shift(1) - 1).fillna(0)
    rows, prows = [], []
    ew = runs["EW universe (monthly)"]["ret"]
    for per, (a, b) in SPLITS.items():
        for nm, df in [("SPY buy-and-hold", None)] + list(runs.items()):
            r = spy if df is None else df["ret"]
            r = window(r, a, b) if per != "Full" else r.loc[a:b]
            st = stats(r, tb, None if df is None else df["turnover"])
            st.update({"Portfolio": nm, "Period": per})
            if df is not None:
                st["Avg names"] = df["names"].reindex(r.index).mean()
            for bn, br in (("SPY", spy), ("EW", ew)):
                x = (r - br.reindex(r.index)).to_numpy()
                t = hac_t(x)
                st[f"Excess vs {bn} %/yr"] = x.mean() * 252
                st[f"t vs {bn}"] = t
                st[f"p vs {bn}"] = 2 * (1 - norm.cdf(abs(t)))
            rows.append(st)
    T = pd.DataFrame(rows)
    for per in SPLITS:
        for bn in ("SPY", "EW"):
            msk = (T.Period == per) & ~T.Portfolio.isin(["SPY buy-and-hold"] + (["EW universe (monthly)"] if bn == "EW" else []))
            T.loc[msk, f"Holm p vs {bn}"] = holm(T.loc[msk, f"p vs {bn}"].to_numpy())
    T.to_csv(OUT / "portfolio_stats.csv", index=False)

    # regimes (full sample, daily returns bucketed by state known at prior close)
    spy_c = C["SPY"]; bull = (spy_c > spy_c.rolling(200).mean()).shift(1)
    hv = (vix > 20).shift(1)
    reg = []
    allr = {"SPY buy-and-hold": spy, **{k: v["ret"] for k, v in runs.items()}}
    for nm, r in allr.items():
        r = r.loc["2002-10-15":]
        d = {"Portfolio": nm}
        for lab, mask in (("Bull (SPY>200d)", bull == True), ("Bear (SPY<200d)", bull == False),
                          ("VIX>20", hv == True), ("VIX<=20", hv == False)):
            x = r[mask.reindex(r.index).fillna(False)]
            d[lab + " ann. mean"] = x.mean() * 252
        for lab, (a, b) in (("2008", ("2008-01-01", "2008-12-31")), ("2020 Feb-Mar", ("2020-02-19", "2020-03-23")),
                            ("2020", ("2020-01-01", "2020-12-31")), ("2022", ("2022-01-01", "2022-12-31"))):
            d[lab] = (1 + r.loc[a:b]).prod() - 1
        reg.append(d)
    pd.DataFrame(reg).to_csv(OUT / "portfolio_regimes.csv", index=False)
    sec_share.to_csv(OUT / "momentum_sector_concentration.csv", index=False)
    pd.DataFrame({k: v["ret"] for k, v in runs.items()} | {"SPY": spy}).to_parquet(OUT / "daily_returns.parquet")
    json.dump({"champion": champ_note, "universe": len(stocks), "first_signal": str(me[0].date()),
               "last_day": str(C.index[-1].date()), "variants_tried": len(runs),
               "mom_top_sector_share_mean": float(sec_share.share.mean()),
               "mom_top_sector_share_max": float(sec_share.share.max())},
              open(OUT / "run_info.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    show = ["Portfolio", "Period", "CAGR", "Sharpe", "MaxDD", "Calmar", "Turnover/yr (one-way)", "Cost drag/yr",
            "Excess vs SPY %/yr", "Holm p vs SPY", "Excess vs EW %/yr", "Holm p vs EW", "Avg names"]
    print(T[show].round(3).to_string())
    print(pd.DataFrame(reg).round(3).to_string())
    print(champ_note, sec_share.share.describe())


if __name__ == "__main__":
    main()
