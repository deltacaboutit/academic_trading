"""Long-only look at the champion's BUY signals (research only; the champion is not changed).

Question from the owner: ignore shorting. A Sell only closes an open Buy. For each Buy, how
did the stock do 7, 30, 60 and 90 calendar days later, compared with buying the SAME stock on a
random day of the SAME calendar year and holding it for the same time?

Definitions
- Ratings: research/team/baseline/ratings/<ticker>.parquet (shipped champion, all rules vote,
  book weights), produced by research/team/scripts/gen_ratings.py.
- A Buy event = a day t whose rating is +1 when the previous day's was not +1 (a new Buy).
- Entry = the OPEN of day t+1 (no look-ahead). Exit for horizon N = the CLOSE of the last
  trading day on or before entry date + N calendar days.
- Cost: 0.2% round trip is taken off both the signal trade and the random-day trade, so it
  cancels in the excess; it is shown in the raw returns.
- Random-day baseline: the AVERAGE return over every possible entry day of that stock in that
  calendar year (the exact expected value of "a random day in the year"), same horizon.
- Excess = signal return - baseline. Events overlap in time, so significance uses the monthly
  average excess (one number per calendar month) with a Newey-West t-statistic.
- "Buy until Sell" trade: enter the next open after a new Buy, hold through Hold (0) days, exit
  at the next open after the first Sell (-1). Baseline = same holding length from a random entry
  day in that stock-year.

Run:  python research/team/scripts/buy_signal_horizons.py
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RATINGS = os.path.join(ROOT, "baseline", "ratings")
OUT = os.path.join(ROOT, "baseline", "buy_horizons")
HORIZONS = (7, 30, 60, 90)
COST_RT = 0.002
SPLITS = {"Full": ("2001-01-01", "2026-12-31"), "Train": ("2001-01-01", "2016-12-31"),
          "Validation": ("2017-01-01", "2021-06-30"), "Test": ("2021-07-01", "2026-12-31")}
SKIP = {"SPY", "QQQ", "IWM", "DIA"}


def nw_t(x: np.ndarray, lags: int = 3) -> float:
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 6:
        return np.nan
    e = x - x.mean(); v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(v / n) if v > 0 else np.nan


def exit_index(dates: np.ndarray, entry: np.ndarray, days: int) -> np.ndarray:
    """For each entry row, the last row whose date <= entry date + days (or -1 if beyond data)."""
    target = dates[entry] + np.timedelta64(days, "D")
    j = np.searchsorted(dates, target, side="right") - 1
    j[target > dates[-1]] = -1
    return j


def one_stock(path: str):
    t = os.path.basename(path)[:-8]
    if t in SKIP or t.startswith("_") or (t.startswith("XL") and len(t) <= 4):
        return None, None
    d = pd.read_parquet(path)
    if "date" in d.columns:
        d = d.set_index(pd.to_datetime(d["date"]))
    d = d.sort_index()
    o, c, r = d["open"].to_numpy(float), d["close"].to_numpy(float), d["rating"].to_numpy(int)
    dates = d.index.values.astype("datetime64[D]")
    years = d.index.year.to_numpy()
    n = len(d)
    if n < 300:
        return None, None
    entry_all = np.arange(1, n)                 # possible entry rows (entry at open of row)
    rows = []
    # baseline: average horizon return from every entry day of each calendar year
    base = {}
    for N in HORIZONS:
        j = exit_index(dates, entry_all, N)
        ok = j > entry_all
        ret = np.full(len(entry_all), np.nan)
        ret[ok] = c[j[ok]] / o[entry_all[ok]] - 1 - COST_RT
        s = pd.Series(ret).groupby(years[entry_all]).mean()
        base[N] = s
    new_buy = np.where((r[1:] == 1) & (r[:-1] != 1))[0] + 1
    new_buy = new_buy[new_buy + 1 < n]
    for t0 in new_buy:
        e = t0 + 1
        row = {"ticker": t, "signal_date": d.index[t0], "entry_date": d.index[e], "year": years[e]}
        for N in HORIZONS:
            j = exit_index(dates, np.array([e]), N)[0]
            if j <= e:
                row[f"ret_{N}"] = row[f"base_{N}"] = np.nan
                continue
            row[f"ret_{N}"] = c[j] / o[e] - 1 - COST_RT
            row[f"base_{N}"] = base[N].get(years[e], np.nan)
        rows.append(row)
    # buy-until-sell trades
    trades = []
    i = 1
    lo = np.log(o)
    while i < n - 1:
        if r[i] == 1 and r[i - 1] != 1:
            e = i + 1
            k = e
            while k < n and r[k - 1] != -1:   # exit at the open after the first Sell day
                k += 1
            if k >= n:
                break                          # still open at the end of the data: not counted
            hold = k - e
            if hold <= 0:
                i += 1; continue
            ret = o[k] / o[e] - 1 - COST_RT
            yr = years[e]
            starts = np.where((years == yr) & (np.arange(n) + hold < n) & (np.arange(n) >= 1))[0]
            b = np.mean(np.exp(lo[starts + hold] - lo[starts]) - 1 - COST_RT) if len(starts) else np.nan
            trades.append({"ticker": t, "entry_date": d.index[e], "exit_date": d.index[k],
                           "hold_days": hold, "ret": ret, "base": b})
            i = k
        else:
            i += 1
    return pd.DataFrame(rows), pd.DataFrame(trades)


def summarise(ev: pd.DataFrame, tr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = []
    for sp, (a, b) in SPLITS.items():
        m = (ev["entry_date"] >= a) & (ev["entry_date"] <= b)
        for N in HORIZONS:
            x = ev.loc[m, ["entry_date", f"ret_{N}", f"base_{N}"]].dropna()
            ex = x[f"ret_{N}"] - x[f"base_{N}"]
            monthly = ex.groupby(x["entry_date"].dt.to_period("M")).mean()
            out.append({"split": sp, "horizon_days": N, "buy_signals": len(x),
                        "avg_return_after_buy": x[f"ret_{N}"].mean(),
                        "avg_return_random_day": x[f"base_{N}"].mean(),
                        "avg_excess": ex.mean(), "median_excess": ex.median(),
                        "share_beating_random": (ex > 0).mean(),
                        "t_stat_monthly_NW": nw_t(monthly.to_numpy()),
                        "months": len(monthly)})
    s1 = pd.DataFrame(out)
    out = []
    for sp, (a, b) in SPLITS.items():
        x = tr[(tr["entry_date"] >= a) & (tr["entry_date"] <= b)].dropna()
        ex = x["ret"] - x["base"]
        monthly = ex.groupby(x["entry_date"].dt.to_period("M")).mean()
        out.append({"split": sp, "trades": len(x), "median_hold_days": x["hold_days"].median(),
                    "avg_trade_return": x["ret"].mean(), "avg_random_same_length": x["base"].mean(),
                    "avg_excess": ex.mean(), "median_excess": ex.median(),
                    "share_beating_random": (ex > 0).mean(), "win_rate": (x["ret"] > 0).mean(),
                    "t_stat_monthly_NW": nw_t(monthly.to_numpy())})
    return s1, pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    evs, trs = [], []
    files = sorted(glob.glob(os.path.join(RATINGS, "*.parquet")))
    for p in files:
        e, t = one_stock(p)
        if e is not None and len(e):
            evs.append(e)
        if t is not None and len(t):
            trs.append(t)
    ev, tr = pd.concat(evs, ignore_index=True), pd.concat(trs, ignore_index=True)
    ev.to_csv(os.path.join(OUT, "buy_events.csv"), index=False)
    tr.to_csv(os.path.join(OUT, "buy_until_sell_trades.csv"), index=False)
    s1, s2 = summarise(ev, tr)
    s1.to_csv(os.path.join(OUT, "horizon_summary.csv"), index=False)
    s2.to_csv(os.path.join(OUT, "buy_until_sell_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(f"stocks: {ev['ticker'].nunique()}  buy signals: {len(ev)}  completed buy-until-sell trades: {len(tr)}")
    print(s1.round(4).to_string(index=False))
    print(s2.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
