"""Agent C (relative strength / cross-section): extra point-in-time features.

Writes cache/C_features.parquet, row-aligned with bt.load_panel() (canonical order).
Every feature at row (t, ticker) uses closes up to and including t only.

Features
* spy_peak_ret   : stock close_t / stock close on the date of SPY's highest close of the last
                   252 SPY trading days (as of t) - 1   (the stock's return over the market's decline)
* rel_spy_peak   : spy_peak_ret - spy_dd_252  (relative performance during the market drawdown)
* cap_spy_peak   : spy_peak_ret / spy_dd_252 if spy_dd_252 <= -0.05 else NaN (downside capture
                   over the drawdown; < 1 = fell less than SPY)
* sec_dd_252     : sector ETF close / its 252-day max close - 1 (proxy-linked ETF, see panel.py)
* sec_peak_ret   : stock return since the sector ETF's 252-day peak date
* rel_sec_peak   : sec_peak_ret - sec_dd_252
* sec_ret_60     : sector ETF 60-day return (= ret_60 - rel_sec_60)
* rk_rel_spy_peak: cross-sectional pct-rank of rel_spy_peak among all stocks on date t
* rk_rel_sec_peak: pct-rank of rel_sec_peak within the stock's sector (info.csv) on date t
* rk_sec20       : pct-rank of rel_sec_20 within sector on date t;  rk_sec20_l10 = same 10 rows earlier
* rk_spy20       : pct-rank of rel_spy_20 among all stocks on date t; rk_spy20_l10 lagged 10 rows
* rk_dvol        : pct-rank of log_dvol_20 among all stocks on date t (size/liquidity proxy)
* rk_dd252       : pct-rank of dd_252 among all stocks on date t (low = biggest losers)
* sec_share_60   : sec_ret_60 / ret_60 when ret_60 < 0 (share of the stock's 60-day fall explained by
                   its sector ETF), clipped to [-1, 2]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.lib import panel as _panel

ROOT = _panel.ROOT
OUT = bt.CACHE / "C_features.parquet"
ETF = {"Technology": "XLK", "Healthcare": "XLV", "Financial Services": "XLF", "Consumer Cyclical": "XLY",
       "Consumer Defensive": "XLP", "Communication Services": "XLC", "Industrials": "XLI", "Energy": "XLE",
       "Utilities": "XLU", "Real Estate": "XLRE", "Basic Materials": "XLB"}


def etf_close(sym: str) -> pd.Series:
    s = pd.read_parquet(ROOT / "price_data" / f"{sym}.parquet", columns=["Close"])["Close"]
    s.index = pd.to_datetime(s.index)
    return s.astype(float)


def linked(sym: str) -> pd.Series:
    """Sector ETF close, chain-linked to a proxy before launch (XLC<-XLK, XLRE<-XLF)."""
    s = etf_close(sym)
    proxy = {"XLC": "XLK", "XLRE": "XLF"}.get(sym)
    if proxy is None:
        return s
    p = etf_close(proxy)
    first = s.first_valid_index()
    pre = p[p.index < first] * (s.loc[first] / p.loc[first])
    return pd.concat([pre, s[s.index >= first]])


def peak_ret(stock_close: pd.DataFrame, bench: pd.Series):
    """For each date: bench dd vs its 252-day max, and each stock's return since the bench peak date."""
    b = bench.reindex(stock_close.index).ffill()
    v = b.to_numpy()
    n = len(v)
    pidx = np.zeros(n, int)
    for i in range(n):
        lo = max(0, i - 251)
        w = v[lo:i + 1]
        if np.all(np.isnan(w)):
            pidx[i] = i
            continue
        # latest max if tied
        pidx[i] = lo + (len(w) - 1 - np.nanargmax(w[::-1]))
    dd = v / v[pidx] - 1
    C = stock_close.to_numpy(float)
    pr = C / C[pidx, :] - 1
    return pd.Series(dd, index=stock_close.index), pd.DataFrame(pr, index=stock_close.index,
                                                                 columns=stock_close.columns)


def main():
    P = bt.load_panel(["sector", "tix", "ret_60", "rel_sec_60", "rel_spy_20", "rel_sec_20",
                       "log_dvol_20", "dd_252", "spy_dd_252"])
    C = pd.read_parquet(bt.CACHE / "prices_close.parquet").ffill()
    C.index = pd.to_datetime(C.index)
    stocks = [c for c in C.columns if c != "SPY"]
    S = C[stocks]
    spy_dd, spy_pr = peak_ret(S, C["SPY"])

    tick = P["ticker"].astype(str).to_numpy()
    dates = P["date"].to_numpy()
    di = C.index.get_indexer(pd.DatetimeIndex(dates))
    cmap = {t: i for i, t in enumerate(stocks)}
    ci = np.array([cmap.get(t, -1) for t in tick])
    ok = (di >= 0) & (ci >= 0)
    print("rows mapped to price cache:", ok.mean())

    def take(M: pd.DataFrame) -> np.ndarray:
        a = np.full(len(P), np.nan, np.float32)
        a[ok] = M.to_numpy(float)[di[ok], ci[ok]]
        return a

    F = pd.DataFrame(index=P.index)
    F["spy_peak_ret"] = take(spy_pr)
    spy_dd_rows = np.full(len(P), np.nan, np.float32)
    spy_dd_rows[di >= 0] = spy_dd.to_numpy()[di[di >= 0]]
    F["rel_spy_peak"] = F["spy_peak_ret"] - spy_dd_rows
    F["cap_spy_peak"] = np.where(spy_dd_rows <= -0.05, F["spy_peak_ret"] / spy_dd_rows, np.nan).astype(np.float32)

    sec = P["sector"].astype(str).to_numpy()
    F["sec_dd_252"] = np.nan
    F["sec_peak_ret"] = np.nan
    for s_name, sym in ETF.items():
        dd, pr = peak_ret(S, linked(sym))
        m = (sec == s_name)
        a = take(pr)
        F.loc[m, "sec_peak_ret"] = a[m]
        d = np.full(len(P), np.nan)
        d[di >= 0] = dd.to_numpy()[di[di >= 0]]
        F.loc[m, "sec_dd_252"] = d[m]
    F["rel_sec_peak"] = F["sec_peak_ret"] - F["sec_dd_252"]
    F["sec_ret_60"] = P["ret_60"] - P["rel_sec_60"]
    r60 = P["ret_60"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(r60 < -0.02, F["sec_ret_60"].to_numpy(float) / r60, np.nan)
    F["sec_share_60"] = np.clip(share, -1, 2)

    g_date = P["date"]
    F["rk_rel_spy_peak"] = F["rel_spy_peak"].groupby(g_date).rank(pct=True)
    F["rk_rel_sec_peak"] = F["rel_sec_peak"].groupby([g_date, P["sector"]], observed=True).rank(pct=True)
    F["rk_sec20"] = P["rel_sec_20"].groupby([g_date, P["sector"]], observed=True).rank(pct=True)
    F["rk_spy20"] = P["rel_spy_20"].groupby(g_date).rank(pct=True)
    F["rk_dvol"] = P["log_dvol_20"].groupby(g_date).rank(pct=True)
    F["rk_dd252"] = P["dd_252"].groupby(g_date).rank(pct=True)
    tix = P["tix"].to_numpy()
    for c in ("rk_sec20", "rk_spy20"):
        lag = F[c].shift(10).to_numpy().copy()
        lag[tix < 10] = np.nan
        F[c + "_l10"] = lag
    F = F.astype(np.float32)
    F.to_parquet(OUT)
    print(F.describe().T.round(3).to_string())
    # sanity: our spy dd equals the panel's
    print("max |spy_dd diff|:", np.nanmax(np.abs(spy_dd_rows - P["spy_dd_252"].to_numpy())))


if __name__ == "__main__":
    main()
