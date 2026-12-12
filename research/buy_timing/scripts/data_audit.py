"""Numbers quoted in DATA_AUDIT.md.  python -m research.buy_timing.scripts.data_audit"""
import numpy as np
import pandas as pd

from research.buy_timing.lib import bt, panel

uni = panel.stock_universe()
rows = []
for t in uni["ticker"]:
    d = panel.load_stock(t)
    if d is None:
        continue
    c = d["Close"]
    peak = c.cummax()
    dd = c / peak - 1
    mdd = dd.min()
    # each episode where the drawdown first reaches -50%: did the stock later regain that peak?
    rec50 = np.nan
    if mdd <= -0.5:
        i = int(np.argmax(dd.to_numpy() <= -0.5))
        pk = peak.iloc[i]
        rec50 = bool((c.iloc[i:] >= pk).any())
    rows.append({"ticker": t, "start": d.index[0], "end": d.index[-1], "mdd": mdd, "rec50": rec50,
                 "dd5008": (dd["2008-01-01":"2009-12-31"].min() <= -0.5) if len(dd["2008":"2009"]) else False})
R = pd.DataFrame(rows)
out = []
p = out.append
p(f"stocks with usable history: {len(R)}")
for y in (2002, 2005, 2008, 2010, 2015, 2020, 2025):
    p(f"  stocks with data on {y}-01-02..: {(R['start'] <= pd.Timestamp(f'{y}-01-10')).sum()}")
p(f"stocks starting after 2005-01-01: {(R['start'] > pd.Timestamp('2005-01-01')).sum()}")
for th in (0.5, 0.7, 0.8, 0.9):
    p(f"max drawdown (close, from running peak) <= -{int(th*100)}%: {(R['mdd'] <= -th).sum()} stocks")
m = R["mdd"] <= -0.5
p(f"of the {m.sum()} stocks that fell >=50%: regained the pre-fall peak later: {int(R.loc[m,'rec50'].sum())} "
  f"({R.loc[m,'rec50'].mean():.0%}); none went to zero/delisted (by construction)")
p(f"stocks that fell >=50% during 2008-09: {int(R['dd5008'].sum())}")
P = bt.load_panel(["dd_252", "fwd_ret_120", "fwd_base_120"])
deep = P["dd_252"] <= -0.5
p(f"panel rows with dd_252 <= -50%: {deep.mean():.2%} ({deep.sum():,} rows); "
  f"mean fwd_ret_120 there {P.loc[deep,'fwd_ret_120'].mean():.3f} vs all rows {P['fwd_ret_120'].mean():.3f}")
deep3 = P["dd_252"] <= -0.3
p(f"panel rows with dd_252 <= -30%: {deep3.mean():.2%}; mean fwd_ret_120 {P.loc[deep3,'fwd_ret_120'].mean():.3f}")
# cross-check our VIX against FRED VIXCLS
v = panel.load_etf("^VIX")["Close"]
f = panel.load_fred("VIXCLS")
j = pd.concat([v, f], axis=1, join="inner").dropna()
p(f"VIX file vs FRED VIXCLS: {len(j)} common days, max abs diff {np.abs(j.iloc[:,0]-j.iloc[:,1]).max():.2f}, "
  f"days with |diff|>0.05: {(np.abs(j.iloc[:,0]-j.iloc[:,1])>0.05).sum()}")
print("\n".join(out))
(bt.RESULTS / "data_audit_numbers.txt").write_text("\n".join(out) + "\n")
