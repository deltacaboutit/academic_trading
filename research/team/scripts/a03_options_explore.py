"""Agent 3 (Options Strategist) - DESCRIPTIVE / exploratory study of the 6-month
options summary. THIS IS NOT A BACK-TEST: no trades, no costs, no claim of edge.

Question: over 2026-06-02 -> 2026-12-10, do the per-stock options readings at the
close of day t line up (cross-sectionally) with the stock's return from close t+1
to close t+1+h (h = 5, 10, 20 trading days)? One trading day is skipped so the
reading could have been acted on at the next session.

Method (Fama-MacBeth style): for every date, Spearman rank correlation ("IC")
between a reading and the forward return across all stocks with both. The time
series of daily ICs is averaged; its standard error uses Newey-West with h lags
(the forward windows overlap), and, as a cross-check, the plain SE of the mean
of NON-overlapping dates (every h-th date). Averaging per-date ICs first removes
the common market move (cross-sectional dependence within a day is handled by
treating each date as ONE observation).

Data cleaning (documented in the report): collection days whose chains are
truncated or whose IVs are broken are dropped (detected from the data, see
broken_days()); prices = price_data traded close where present, else the
summary's `spot` (they agree on 99.4% of overlapping stock-days).

    python research/team/scripts/a03_options_explore.py
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "out_a03"
OUT.mkdir(exist_ok=True)
HORIZONS = (5, 10, 20)
MIN_STOCKS = 100
INDEX_ETFS = {"SPY", "QQQ", "IWM", "DIA"}


def nyse_days(a, b):
    import pandas_market_calendars as mcal
    return pd.DatetimeIndex(mcal.get_calendar("NYSE").schedule(start_date=a, end_date=b).index).normalize()


def load_summary():
    s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "options_data/summary/*.parquet")))],
                  ignore_index=True)
    s["date"] = pd.to_datetime(s["date"])
    return s


def broken_days(s):
    """Dates where the whole cross-section looks wrong: median total OI < 30% of each
    stock's own median (truncated chains), or median IVX outside 0.5x-2x of its own."""
    s = s.copy()
    toi = s.call_oi + s.put_oi
    s["oi_rel"] = toi / toi.groupby(s.ticker).transform("median")
    s["ivx_rel"] = s.ivx_30d / s.ivx_30d.groupby(s.ticker).transform("median")
    d = s.groupby("date").agg(oi=("oi_rel", "median"), ivx=("ivx_rel", "median"))
    bad_oi = d.index[d.oi < 0.3]
    bad_iv = d.index[(d.ivx < 0.5) | (d.ivx > 2.0)]
    return pd.DatetimeIndex(sorted(set(bad_oi) | set(bad_iv))), pd.DatetimeIndex(sorted(bad_iv.difference(bad_oi)))


def traded_close_panel(tickers, cal):
    cols = {}
    for t in tickers:
        p = ROOT / "price_data" / (t.replace("^", "_").replace("/", "-") + ".parquet")
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["Close_raw", "Splits"])
        d.index = pd.DatetimeIndex(d.index).normalize()
        d = d[~d.index.duplicated(keep="last")].sort_index()
        sp = d["Splits"].astype(float).where(d["Splits"].astype(float) > 0, 1.0)
        later = sp[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
        cols[t] = (d["Close_raw"] * later).reindex(cal)
    return pd.DataFrame(cols)


def nw_se(x, lags):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return np.nan, n
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(max(v, 0) / n)), n


def daily_ic(feat: pd.DataFrame, ret: pd.DataFrame, sector: pd.Series | None = None, controls=None):
    """controls: list of panels; if given, the reading's rank is first regressed (per date,
    cross-sectionally) on the controls' ranks and only the residual is correlated."""
    out = {}
    for d in feat.index:
        if d not in ret.index:
            continue
        x, y = feat.loc[d], ret.loc[d]
        m = x.notna() & y.notna()
        if controls:
            for c in controls:
                m &= c.loc[d].notna()
        if m.sum() < MIN_STOCKS:
            continue
        xx, yy = x[m].rank(), y[m].rank()
        if controls:
            Z = np.column_stack([np.ones(int(m.sum()))] + [c.loc[d][m].rank().to_numpy() for c in controls])
            beta = np.linalg.lstsq(Z, xx.to_numpy(), rcond=None)[0]
            xx = pd.Series(xx.to_numpy() - Z @ beta, index=xx.index)
        if sector is not None:                    # sector-neutral: demean ranks within sector
            sec = sector.reindex(xx.index).fillna("NA")
            xx = xx - xx.groupby(sec).transform("mean")
            yy = yy - yy.groupby(sec).transform("mean")
        if xx.std() == 0 or yy.std() == 0:
            continue
        out[d] = float(np.corrcoef(xx, yy)[0, 1])
    return pd.Series(out)


def main():
    s = load_summary()
    bad, bad_iv_only = broken_days(s)
    s = s[~s.ticker.isin(INDEX_ETFS)]
    cal = nyse_days(s.date.min(), s.date.max())
    info = pd.read_csv(ROOT / "price_data/info.csv").set_index("ticker")
    sector = info["sector"]

    # ---------------- prices: traded close where available, else summary spot
    spot = s.pivot_table(index="date", columns="ticker", values="spot").reindex(cal)
    tc = traded_close_panel(spot.columns, cal)
    px = tc.reindex(columns=spot.columns).combine_first(spot)
    # return series: price_data adjusted Close (splits + dividends) where present, then the
    # summary spot chained on from the last overlapping day (no splits seen after 2026-10-20)
    adj = {}
    for tk in spot.columns:
        p = ROOT / "price_data" / (tk.replace("^", "_").replace("/", "-") + ".parquet")
        if p.exists():
            c = pd.read_parquet(p, columns=["Close"])["Close"]
            c.index = pd.DatetimeIndex(c.index).normalize()
            adj[tk] = c[~c.index.duplicated(keep="last")].reindex(cal)
    adj = pd.DataFrame(adj).reindex(columns=spot.columns)
    ratio = (adj / px).ffill()                       # last known adjusted/traded factor
    radj = adj.combine_first(px * ratio).combine_first(spot)
    lr = np.log(px).diff()                          # NaN across any missing day (traded basis, for RV)
    lr = lr.mask(lr.abs() > 0.4)                    # split / bad print guard
    n_split_guard = int((np.log(px).diff().abs() > 0.4).sum().sum())

    # ---------------- readings (NaN on broken days)
    def panel(col, rows=None):
        p = (s if rows is None else rows).pivot_table(index="date", columns="ticker", values=col).reindex(cal)
        p.loc[p.index.isin(bad)] = np.nan
        return p
    vol_ok = s[(s.call_volume >= 100) & (s.put_volume >= 100)]
    pcv = np.log(panel("pc_volume", vol_ok))
    pco = np.log(panel("pc_oi", s[(s.call_oi >= 1000) & (s.put_oi >= 1000)]))
    ivx = panel("ivx_30d", s[(s.ivx_30d > 5) & (s.ivx_30d < 200)]) / 100
    rv20 = np.log(radj).diff().mask(lambda x: x.abs() > 0.4).rolling(20, min_periods=15).std() * np.sqrt(252)
    vrp = ivx - rv20                                # implied minus realised vol (variance risk premium proxy)
    divx5 = np.log(ivx) - np.log(ivx.shift(5))
    gex = panel("gex_total")
    gex_sign = np.sign(gex)
    cap = info["market_cap"].reindex(gex.columns)
    gex_cap = gex / cap * 1e4                       # dollar gamma per 1% move, in bp of market cap (cap as of 2026-10-23)
    flip = panel("gex_flip")
    dist_flip = (px - flip) / px
    cw, pw = panel("call_wall_price"), panel("put_wall_price")
    to_cw = (cw - px) / px; to_pw = (px - pw) / px
    feats = {"log_pc_volume": pcv, "log_pc_oi": pco, "ivx_30d": ivx, "vrp_ivx_minus_rv20": vrp,
             "d_log_ivx_5d": divx5, "gex_sign": gex_sign, "gex_to_mcap": gex_cap,
             "dist_to_flip": dist_flip, "to_call_wall": to_cw, "to_put_wall": to_pw}

    # ---------------- forward returns, close t+1 -> close t+1+h; past 20-day return for context
    lp = np.log(radj)
    fwd = {h: (lp.shift(-(1 + h)) - lp.shift(-1)) for h in HORIZONS}
    past20 = lp - lp.shift(20)

    feats["CONTROL_past20d_return"] = past20
    feats["CONTROL_rv20"] = rv20
    ctrl = [past20, rv20]
    rows, ic_store = [], {}
    for name, f in feats.items():
        for h in HORIZONS:
            for neut in ("none", "sector", "controls"):
                if neut == "controls" and name.startswith("CONTROL"):
                    continue
                ic = daily_ic(f, fwd[h], sector if neut == "sector" else None,
                              ctrl if neut == "controls" else None)
                if len(ic) < 5:
                    continue
                se, n = nw_se(ic.values, h)
                nonov = ic.iloc[::h]
                se_no = float(nonov.std(ddof=1) / np.sqrt(len(nonov))) if len(nonov) > 2 else np.nan
                rows.append({"feature": name, "h": h, "adjust": neut, "dates": n,
                             "first": str(ic.index.min().date()), "last": str(ic.index.max().date()),
                             "mean_ic": ic.mean(), "nw_se": se, "t_nw": ic.mean() / se if se else np.nan,
                             "nonoverlap_n": len(nonov), "nonoverlap_mean": nonov.mean(), "nonoverlap_se": se_no,
                             "ic_sd_nonoverlap": float(nonov.std(ddof=1)) if len(nonov) > 2 else np.nan,
                             "share_pos": float((ic > 0).mean())})
                if neut == "none":
                    ic_store[(name, h)] = ic
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "ic_table.csv", index=False)

    # context: correlation of each reading with the PAST 20-day return (what it mechanically reflects)
    ctx = []
    for name, f in list(feats.items()):
        ic = daily_ic(f, past20)
        ctx.append({"feature": name, "mean_ic_with_past20d_return": ic.mean(), "dates": len(ic)})
    pd.DataFrame(ctx).to_csv(OUT / "ic_with_past_returns.csv", index=False)

    # ---------------- market-level time series: equal-weight put/call (volume) vs SPY forward return
    ms = s[~s.date.isin(bad)].groupby("date")[["put_volume", "call_volume", "put_oi", "call_oi"]].sum()
    mkt = pd.DataFrame({"pc_volume": ms.put_volume / ms.call_volume, "pc_oi": ms.put_oi / ms.call_oi}).reindex(cal)
    spy_s = load_summary().query("ticker == 'SPY'").set_index("date")["spot"].reindex(cal)
    spy_tc = traded_close_panel(["SPY"], cal)["SPY"]
    spy = spy_tc.combine_first(spy_s)
    ts = []
    for h in HORIZONS:
        fr = np.log(spy.shift(-(1 + h))) - np.log(spy.shift(-1))
        for col in ("pc_volume", "pc_oi"):
            z = pd.concat([mkt[col], fr], axis=1).dropna()
            if len(z) < 10:
                continue
            r = float(np.corrcoef(z.iloc[:, 0], z.iloc[:, 1])[0, 1])
            ts.append({"series": col, "h": h, "n_days": len(z), "n_independent_approx": len(z) // h, "corr": r})
    pd.DataFrame(ts).to_csv(OUT / "market_ts.csv", index=False)

    # ---------------- power: months of data for |t| >= 2 (or 3, multiple testing) at assumed true IC
    pw_rows = []
    sd_by_h = res[res.adjust == "none"].groupby("h")["ic_sd_nonoverlap"].median()
    for h, sd in sd_by_h.items():
        for ic_true in (0.01, 0.02, 0.03, 0.05):
            for tbar in (2.0, 3.0):
                n = (tbar * sd / ic_true) ** 2          # independent (non-overlapping) periods needed
                pw_rows.append({"h": h, "ic_sd_per_period": sd, "true_ic": ic_true, "t_bar": tbar,
                                "periods_needed": n, "months_needed": n * h / 21})
    pd.DataFrame(pw_rows).to_csv(OUT / "power.csv", index=False)

    meta = {"broken_days_dropped": [str(d.date()) for d in bad],
            "of_which_iv_only": [str(d.date()) for d in bad_iv_only],
            "split_guard_returns_masked": n_split_guard,
            "spy_period_return_log": float(np.log(spy.dropna().iloc[-1] / spy.dropna().iloc[0])),
            "spy_first_last": [str(spy.dropna().index[0].date()), str(spy.dropna().index[-1].date())],
            "eq_weight_stock_mean_return_log": float(lp.ffill().iloc[-1].sub(lp.bfill().iloc[0]).mean()),
            "ic_sd_nonoverlap_median_by_h": sd_by_h.to_dict()}
    (OUT / "explore_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    pd.set_option("display.width", 220)
    print(json.dumps(meta, indent=1, default=str))
    print(res[res.adjust == "none"].round(4).to_string(index=False))
    print(res[res.adjust != "none"][["feature", "h", "adjust", "dates", "mean_ic", "t_nw", "nonoverlap_mean", "nonoverlap_se"]].round(4).to_string(index=False))
    print(pd.DataFrame(ctx).round(4).to_string(index=False))
    print(pd.DataFrame(ts).round(4).to_string(index=False))
    print(pd.DataFrame(pw_rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
