"""Agent 10 (validator): independent re-computation of Agent 9's SPY vs SMA200 risk numbers.
Own minimal code; does not import research/raw_return_timing/engine.py.
Signal at close t (close > 200-day SMA of closes), trade at open t+1, 0.10% per unit traded,
cash earns FRED DTB3 (rate known at t-1). Run: python research/team/scripts/a10_spy_sma200.py"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
d = pd.read_parquet(ROOT / "price_data/SPY.parquet"); d.index = pd.to_datetime(d.index).normalize()
d = d.loc["2001-10-29":]
O, C = d["Open"], d["Close"]
tb = pd.read_csv(ROOT / "research/raw_return_timing/data/DTB3.csv", index_col=0, parse_dates=True).iloc[:, 0]
tb = pd.to_numeric(tb, errors="coerce").ffill().reindex(d.index.union(tb.index)).ffill().reindex(d.index).shift(1).bfill()
rf = (1 + tb / 100) ** (1 / 252) - 1
sma = C.rolling(200).mean()
sig = ((C > sma) | sma.isna()).astype(float)          # long during warm-up, like Agent 9
held_id = sig.shift(1).fillna(1.0)                     # position during day t intraday (decided at t-1 close)
held_on = sig.shift(2).fillna(1.0)                     # position over the overnight gap into day t
on = (O / C.shift(1) - 1).fillna(0); intra = C / O - 1
trade = (held_id - held_on).abs()
r_sma = (1 + held_on * on) * (1 + held_id * intra + (1 - held_id) * rf - 0.001 * trade) - 1
r_bh = C.pct_change().fillna(0)

def st(r, name):
    r = r.loc["2002-08-19":]
    eq = (1 + r).cumprod(); yrs = len(r) / 252
    dd = eq / eq.cummax() - 1
    m = (1 + r).resample("ME").prod() - 1
    t = dd.idxmin(); p = eq.loc[:t].idxmax()
    ex = r - rf.reindex(r.index)
    print(f"{name:10s} CAGR {eq.iloc[-1]**(1/yrs)-1:6.1%}  vol {r.std()*np.sqrt(252):5.1%}  Sharpe {ex.mean()/ex.std()*np.sqrt(252):.2f}"
          f"  maxDD {dd.min():6.1%} ({p.date()} -> {t.date()})  worst month {m.min():6.1%} {m.idxmin():%Y-%m}  $1->{eq.iloc[-1]:.2f}")
    return dd
st(r_bh, "SPY B&H"); dd = st(r_sma, "SMA200")
x = r_sma.loc["2010-04-01":"2010-10-01"]
print("SMA200 2010-04..09 cumulative", (1 + x).prod() - 1, " SPY", (1 + r_bh.loc["2010-04-01":"2010-10-01"]).prod() - 1)
print("trades in 2010:", int(trade.loc["2010"].sum()))
