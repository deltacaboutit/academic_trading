"""Agent 1: how much does an equal-weight portfolio of TODAY's S&P 500 names beat SPY?
Research only. Daily rebalanced equal weight of every stock with a price that day
(close-to-close, dividend-adjusted, no costs), vs SPY total return. The gap is a mix
of the small/equal-weight effect and survivorship bias (names that died or left the
index are missing; names added later are present before they were added).
Run: python research/team/scripts/01_survivor_ew_vs_spy.py"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
PD = Path(__file__).resolve().parents[3] / "price_data"
etfs = {"SPY", "QQQ", "IWM", "DIA", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"}
C = {}
for p in PD.glob("*.parquet"):
    if p.stem.startswith("_") or p.stem in etfs:
        continue
    s = pd.read_parquet(p, columns=["Close"])["Close"]
    if len(s):
        C[p.stem] = s
P = pd.DataFrame(C).sort_index(); P.index = pd.to_datetime(P.index)
r = np.log(P / P.shift(1))
r = r.where(r.abs() < 0.7)                       # drop obviously broken prints
ew = np.log(np.exp(r).mean(axis=1, skipna=True)).fillna(0)
spy = pd.read_parquet(PD / "SPY.parquet")["Close"]; spy.index = pd.to_datetime(spy.index)
spy = np.log(spy / spy.shift(1)).reindex(ew.index).fillna(0)
out = []
for a, b in (("2002-01-01", "2026-12-31"), ("2002-01-01", "2016-12-31"), ("2017-01-01", "2021-06-30"), ("2021-07-01", "2026-12-31")):
    m = (ew.index >= a) & (ew.index <= b); yrs = m.sum() / 252
    ce, cs = np.exp(ew[m].sum() / yrs) - 1, np.exp(spy[m].sum() / yrs) - 1
    n = P[m].notna().sum(axis=1)
    out.append(f"{a[:7]}..{b[:7]}: EW survivors CAGR {ce:.1%}, SPY {cs:.1%}, gap {ce-cs:+.1%}/yr, names {int(n.min())}-{int(n.max())}")
print("\n".join(out))
Path(__file__).with_name("01_survivor_ew_vs_spy_output.txt").write_text("\n".join(out) + "\n")
