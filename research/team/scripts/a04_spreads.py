"""Agent 4 - effective bid-ask spread estimates from daily OHLC, overnight gaps, and liquidity.

Estimators (both give the FULL quoted-equivalent spread as a fraction of price; one-way cost
is half of it):
  * Corwin & Schultz (2012, J. Finance) high-low estimator, two-day version with the
    overnight-gap adjustment, negative two-day estimates set to 0, averaged per month.
  * Abdi & Ranaldo (2017, RFS) close-high-low estimator, per month, sqrt(max(S2, 0)).
Both are noisy and known to be biased upward for very liquid large caps in the decimal era
(they pick up intraday volatility); treat them as an upper-ish bound, not a measurement.

Data: price_data/*.parquet (Yahoo daily, adjusted O/H/L/C; split-adjusted Close_raw and Volume).
Dollar volume = Close_raw * Volume (both split-adjusted, so their product is actual dollars).
Size bucket = tercile of the stock's median daily dollar volume within each calendar year
(today's S&P 500 members only - survivorship bias).

Outputs out/a04_spread_by_year_bucket.csv, out/a04_gaps_by_year.csv, out/a04_liquidity_by_year.csv

    python research/team/scripts/a04_spreads.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
ETFS = {"SPY", "QQQ", "IWM", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY", "_VIX"}
K = 3 - 2 * np.sqrt(2)


def corwin_schultz(h, l, c):
    h = h.copy(); l = l.copy()
    # overnight adjustment (CS 2012 sec. II.B): shift day t+1 range by the gap if prev close lies outside it
    pc = c.shift(1)
    up = (pc - h).clip(lower=0); dn = (pc - l).clip(upper=0)
    h_adj = h + up + dn; l_adj = l + up + dn
    hl = np.log(h_adj / l_adj) ** 2
    beta = hl + hl.shift(-1)
    gamma = np.log(np.maximum(h_adj, h_adj.shift(-1)) / np.minimum(l_adj, l_adj.shift(-1))) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / K - np.sqrt(gamma / K)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return s.clip(lower=0)


def abdi_ranaldo_month(h, l, c):
    eta = (np.log(h) + np.log(l)) / 2
    lc = np.log(c)
    prod = (lc - eta) * (lc - eta.shift(-1))
    m = prod.groupby([prod.index.year, prod.index.month]).mean()
    s = np.sqrt((4 * m).clip(lower=0))
    s.index = pd.to_datetime([f"{y}-{mo:02d}-01" for y, mo in s.index])
    return s


def main():
    rows, gaps, liq = [], [], []
    for p in sorted((ROOT / "price_data").glob("*.parquet")):
        t = p.stem
        d = pd.read_parquet(p)
        if len(d) < 750 or t == "_VIX":
            continue
        d = d[(d.Volume > 0) & (d.Open > 0) & (d.Low > 0)]
        d = d[(d.High >= d[["Open", "Close"]].max(axis=1) - 1e-9 * d.Close) & (d.Low <= d[["Open", "Close"]].min(axis=1) + 1e-9 * d.Close)]
        h, l, c, o = d.High, d.Low, d.Close, d.Open
        cs = corwin_schultz(h, l, c)
        csm = cs.groupby([cs.index.year, cs.index.month]).mean()
        csm.index = pd.to_datetime([f"{y}-{mo:02d}-01" for y, mo in csm.index])
        ar = abdi_ranaldo_month(h, l, c)
        dv = d.Close_raw * d.Volume
        dvm = dv.groupby(dv.index.year).median()
        m = pd.DataFrame({"cs": csm, "ar": ar}).dropna(how="all")
        y = m.groupby(m.index.year).mean()
        for yr, r in y.iterrows():
            rows.append({"ticker": t, "year": yr, "cs": r.cs, "ar": r.ar, "med_dollar_vol": dvm.get(yr, np.nan),
                         "etf": t in ETFS})
        # overnight gaps (log) on adjusted prices
        g = np.log(o / c.shift(1)).dropna()
        gy = g.groupby(g.index.year)
        for yr, gg in gy:
            gaps.append({"ticker": t, "year": yr, "abs_gap_mean": gg.abs().mean(), "p_gap_gt2": (gg.abs() > 0.02).mean(),
                         "p_gap_down_gt4": (gg < np.log(0.96)).mean(), "p_gap_gt5": (gg.abs() > 0.05).mean(),
                         "etf": t in ETFS})
        # liquidity
        r = np.log(c).diff()
        vol20 = r.rolling(20).std()
        liq_y = pd.DataFrame({"dv": dv, "vol": vol20}).groupby(dv.index.year).median()
        for yr, rr in liq_y.iterrows():
            liq.append({"ticker": t, "year": yr, "med_dollar_vol": rr.dv, "med_daily_vol": rr.vol, "etf": t in ETFS})
    sp = pd.DataFrame(rows)
    stk = sp[~sp.etf].copy()
    stk["bucket"] = stk.groupby("year")["med_dollar_vol"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"]))
    tab = stk.groupby(["year", "bucket"], observed=True)[["cs", "ar"]].median().unstack()
    tab.columns = [f"{a}_{b}" for a, b in tab.columns]
    tab["cs_all"] = stk.groupby("year")["cs"].median(); tab["ar_all"] = stk.groupby("year")["ar"].median()
    tab["n_stocks"] = stk.groupby("year")["ticker"].nunique()
    spy = sp[sp.ticker == "SPY"].set_index("year")[["cs", "ar"]].add_prefix("SPY_")
    tab = tab.join(spy)
    tab.to_csv(OUT / "a04_spread_by_year_bucket.csv")
    sp.to_csv(OUT / "a04_spread_by_ticker_year.csv", index=False)
    pd.set_option("display.width", 200)
    print("Median estimated FULL spread (fraction of price), stocks by dollar-volume tercile:")
    print(tab.round(4).to_string())
    G = pd.DataFrame(gaps)
    gt = G[~G.etf].groupby("year")[["abs_gap_mean", "p_gap_gt2", "p_gap_down_gt4", "p_gap_gt5"]].mean()
    gt = gt.join(G[G.ticker == "SPY"].set_index("year")[["abs_gap_mean", "p_gap_gt2"]].add_prefix("SPY_"))
    gt.to_csv(OUT / "a04_gaps_by_year.csv"); print("\nOvernight gaps (stocks, mean over stocks):"); print(gt.round(4).to_string())
    L = pd.DataFrame(liq)
    lt = L[~L.etf].groupby("year")[["med_dollar_vol", "med_daily_vol"]].quantile([0.1, 0.5]).unstack()
    lt.columns = [f"{a}_q{b}" for a, b in lt.columns]
    lt.to_csv(OUT / "a04_liquidity_by_year.csv"); print("\nLiquidity (stock cross-section quantiles of each stock's median):")
    print(lt.to_string(float_format=lambda x: f"{x:,.4g}"))


if __name__ == "__main__":
    main()
