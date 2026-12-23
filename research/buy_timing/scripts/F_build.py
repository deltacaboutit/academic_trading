"""Agent F: raw daily OHLCV + same-day SPY / sector ETF closes, aligned row-for-row to the panel.

Writes research/buy_timing/cache/F_ohlcv.parquet (git-ignored cache). Columns: O H L C V spyC secC.
Everything here is a same-day price, so anything built from row t and earlier rows is causal.
Run: python -m research.buy_timing.scripts.F_build
"""
import numpy as np
import pandas as pd
from research.buy_timing.lib import bt, panel as pn


def main():
    P = bt.load_panel(["tix", "sector"])
    uni = pn.stock_universe().set_index("ticker")
    spy = pn.load_etf("SPY")["Close"]
    secs = {e: pn.sector_series(e)["Close"] for e in set(pn.SECTOR_ETF.values())}
    out = np.full((len(P), 7), np.nan, dtype=np.float32)
    codes = P["ticker"].cat.codes.to_numpy()
    cats = P["ticker"].cat.categories
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    ends = np.r_[starts[1:], len(P)]
    for s, e in zip(starts, ends):
        t = cats[codes[s]]
        d = pn.load_stock(t)
        dates = P["date"].iloc[s:e].to_numpy()
        assert len(d) == e - s and (d.index.values == dates).all(), t
        etf = uni.loc[t, "sector_etf"] if t in uni.index else "XLK"
        if not isinstance(etf, str):
            etf = "XLK"
        out[s:e, :5] = d[["Open", "High", "Low", "Close", "Volume"]].to_numpy()
        out[s:e, 5] = spy.reindex(d.index).to_numpy()
        out[s:e, 6] = secs[etf].reindex(d.index).to_numpy()
    df = pd.DataFrame(out, columns=["O", "H", "L", "C", "V", "spyC", "secC"])
    df.to_parquet(bt.CACHE / "F_ohlcv.parquet")
    print(df.describe().T)


if __name__ == "__main__":
    main()
