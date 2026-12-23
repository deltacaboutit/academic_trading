"""Agent D (market regime): build a DATE-level table of causal regime features plus ETF forward
returns (outcomes, prefixed fwd_). Research only. Writes research/buy_timing/cache/D_dates.parquet.

Every feature on date t uses data through the close of t (market features are taken from the panel,
which is truncation-tested; the extra ones below are trailing windows of those). fwd_* columns are
outcomes: close of t+h / open of t+1 - 1 on the ETF's own trading days."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BT = ROOT / "research" / "buy_timing"
MKT = ["spy_dd_252", "spy_above_200", "spy_ret_20", "spy_rvol_20", "vix", "vix_pct_252", "vix_chg_5",
       "vix_rel_50", "vix3m", "vix_term", "baa10y", "baa10y_chg_20", "t10y2y", "breadth_a50",
       "breadth_a200", "breadth_nhnl", "breadth_ad_10"]
ETFS = ["SPY", "QQQ", "IWM", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
H = (20, 60, 120)


def main():
    P = pd.read_parquet(BT / "cache" / "panel.parquet", columns=["date"] + MKT)
    D = P.groupby("date").first().sort_index()
    del P
    spy = pd.read_parquet(ROOT / "price_data" / "SPY.parquet")[["Open", "Close"]]
    spy.index = pd.to_datetime(spy.index).tz_localize(None) if getattr(spy.index, "tz", None) else pd.to_datetime(spy.index)
    D = D[D.index.isin(spy.index)]
    c = spy["Close"]
    # days since the 252-day closing high (trailing, includes t)
    arg = c.rolling(252, min_periods=252).apply(lambda x: 251 - int(np.flatnonzero(x == x.max())[-1]), raw=True)
    D["spy_days_since_252h"] = arg.reindex(D.index)
    D["spy_dd_from_peak"] = (c / c.cummax() - 1).reindex(D.index)          # since 2001-10 (data start)
    sma200 = c.rolling(200).mean()
    below = (c < sma200).astype(float)
    # trading days since SPY last closed ABOVE its 200d SMA (0 if above today)
    grp = (below == 0).cumsum()
    D["spy_days_below_200"] = below.groupby(grp).cumsum().reindex(D.index)
    D.loc[sma200.reindex(D.index).isna(), "spy_days_below_200"] = np.nan
    # extra causal transforms of panel market features
    D["baa_off_hi63"] = D["baa10y"] - D["baa10y"].rolling(63, min_periods=40).max()
    D["baa_pct_756"] = D["baa10y"].rolling(756, min_periods=252).rank(pct=True)
    D["vix_term_max10"] = D["vix_term"].rolling(10, min_periods=5).max()
    D["a50_min20"] = D["breadth_a50"].rolling(20, min_periods=10).min()
    D["a50_chg_10"] = D["breadth_a50"] - D["breadth_a50"].shift(10)
    D["vix_off_hi20"] = D["vix"] / D["vix"].rolling(20, min_periods=10).max() - 1
    # ETF forward returns (outcomes)
    for t in ETFS:
        e = pd.read_parquet(ROOT / "price_data" / f"{t}.parquet")[["Open", "Close"]]
        e.index = pd.to_datetime(e.index)
        e = e[(e["Close"] > 0) & (e["Open"] > 0)]
        for h in H:
            f = e["Close"].shift(-h) / e["Open"].shift(-1) - 1
            D[f"fwd_{t}_{h}"] = f.reindex(D.index).astype("float32")
    D.to_parquet(BT / "cache" / "D_dates.parquet")
    print(D.shape, D.index.min(), D.index.max())
    print(D[["spy_days_since_252h", "spy_days_below_200", "baa_off_hi63", "vix_term"]].describe().T)


if __name__ == "__main__":
    main()
