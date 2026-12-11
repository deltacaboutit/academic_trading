"""Agent 3 (Options Strategist) - data-quality audit of options_data/summary/.

Research only. Reads options_data/summary/*.parquet and price_data/*.parquet,
writes CSV/JSON tables to research/team/scripts/out_a03/. Changes nothing else.

    python research/team/scripts/a03_options_audit.py
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "out_a03"
OUT.mkdir(exist_ok=True)


def load_summary() -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "options_data/summary/*.parquet")))],
                   ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def nyse_days(a, b):
    import pandas_market_calendars as mcal
    return pd.DatetimeIndex(mcal.get_calendar("NYSE").schedule(start_date=a, end_date=b).index).normalize()


def traded_close(ticker: str) -> pd.Series | None:
    """Same logic as atrade.data.traded_closes (copied, so production is untouched)."""
    p = ROOT / "price_data" / (ticker.upper().replace("^", "_").replace("/", "-") + ".parquet")
    if not p.exists():
        return None
    d = pd.read_parquet(p, columns=["Close", "Close_raw", "Splits"])
    d.index = pd.DatetimeIndex(d.index).normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    sp = d["Splits"].astype(float).where(d["Splits"].astype(float) > 0, 1.0)
    later = sp[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return d["Close_raw"].astype(float) * later


def main():
    s = load_summary()
    rep: dict = {}
    rep["rows"] = len(s); rep["tickers"] = int(s.ticker.nunique())
    rep["first"], rep["last"] = str(s.date.min().date()), str(s.date.max().date())
    cal = nyse_days(s.date.min(), s.date.max())
    have = pd.DatetimeIndex(sorted(s.date.unique()))
    missing = cal.difference(have)
    extra = have.difference(cal)
    rep["nyse_days"] = len(cal); rep["days_present"] = len(have)
    rep["missing_days"] = [str(d.date()) for d in missing]
    rep["non_trading_days_present"] = [str(d.date()) for d in extra]

    cov = s.groupby("date").agg(n=("ticker", "size"), src=("source", "first"),
                                gex_ok=("gex_total", lambda x: x.notna().mean()),
                                pcv_ok=("pc_volume", lambda x: x.notna().mean()),
                                ivx_ok=("ivx_30d", lambda x: x.notna().mean()))
    cov.to_csv(OUT / "coverage_by_date.csv")
    rep["tickers_per_day"] = cov["n"].describe().round(1).to_dict()
    rep["days_gex_missing_all"] = [str(d.date()) for d in cov.index[cov.gex_ok == 0]]
    rep["days_gex_partial"] = {str(d.date()): round(float(v), 3) for d, v in cov.gex_ok.items() if 0 < v < 0.95}
    per_t = s.groupby("ticker").size()
    rep["days_per_ticker"] = per_t.describe().round(1).to_dict()
    rep["tickers_under_100_days"] = per_t[per_t < 100].to_dict()
    rep["by_source"] = s.groupby("source").agg(first=("date", "min"), last=("date", "max"),
                                               days=("date", "nunique"), rows=("date", "size")).astype(str).to_dict("index")
    rep["gex_source_counts"] = s["gex_source"].fillna("NaN").value_counts().to_dict()

    # null shares per column
    rep["null_share"] = s.isna().mean().round(4).to_dict()

    # stale rows: identical OI and volume to the previous stored day for the same ticker
    g = s.groupby("ticker")
    same = ((s["call_oi"] == g["call_oi"].shift()) & (s["put_oi"] == g["put_oi"].shift()) &
            (s["call_volume"] == g["call_volume"].shift()) & (s["put_volume"] == g["put_volume"].shift()))
    rep["stale_rows_identical_to_prev"] = int(same.sum())
    rep["stale_by_date"] = s[same].groupby("date").size().rename(lambda d: str(d.date())).to_dict()
    same_oi = (s["call_oi"] == g["call_oi"].shift()) & (s["put_oi"] == g["put_oi"].shift())
    rep["rows_same_oi_as_prev"] = int(same_oi.sum())
    rep["same_oi_by_date_top"] = s[same_oi].groupby("date").size().sort_values(ascending=False).head(10).rename(
        lambda d: str(d.date())).to_dict()

    # outliers / sanity
    q = {}
    q["pc_volume_gt10"] = int((s.pc_volume > 10).sum()); q["pc_volume_lt0.02"] = int((s.pc_volume < 0.02).sum())
    q["pc_oi_gt5"] = int((s.pc_oi > 5).sum())
    q["call_volume_lt100"] = float((s.call_volume < 100).mean())
    q["avg_iv_gt1.5"] = int((s.avg_iv > 1.5).sum()); q["avg_iv_lt0.05"] = int((s.avg_iv < 0.05).sum())
    q["ivx_gt150"] = int((s.ivx_30d > 150).sum()); q["ivx_lt5"] = int((s.ivx_30d < 5).sum())
    q["avg_iv_over_ivx_median"] = float((100 * s.avg_iv / s.ivx_30d).median())
    q["avg_iv_over_ivx_by_source"] = (100 * s.avg_iv / s.ivx_30d).groupby(s.source).median().round(3).to_dict()
    rel_flip = (s.gex_flip / s.spot - 1).abs()
    q["flip_more_than_30pct_from_spot"] = float((rel_flip > 0.30).mean())
    q["flip_more_than_30pct_by_source"] = (rel_flip > 0.30).groupby(s.source).mean().round(4).to_dict()
    q["call_wall_below_spot_share"] = float((s.call_wall_price < s.spot).mean())
    q["put_wall_above_spot_share"] = float((s.put_wall_price > s.spot).mean())
    q["gex_total_positive_share_by_source"] = (s.gex_total > 0).groupby(s.source).mean().round(3).to_dict()
    q["n_contracts_median_by_source"] = s.groupby("source").n_contracts.median().to_dict()
    # daily ivx jumps
    divx = g["ivx_30d"].pct_change(fill_method=None)
    q["ivx_daily_change_abs_gt50pct"] = int((divx.abs() > 0.5).sum())
    rep["sanity"] = q

    # discontinuity around the source switch: last 10 watchtower days vs first 10 yahoo days
    wt_days = sorted(s.loc[s.source == "watchtower", "date"].unique())[-10:]
    yh_days = sorted(s.loc[s.source == "yahoo", "date"].unique())[:10]
    cols = ["n_contracts", "pc_oi", "pc_volume", "avg_iv", "ivx_30d"]
    a = s[s.date.isin(wt_days)].groupby("ticker")[cols].median()
    b = s[s.date.isin(yh_days)].groupby("ticker")[cols].median()
    rep["switch_median_ratio_yahoo_over_watchtower"] = (b / a).median().round(3).to_dict()
    ga = s[s.date.isin(wt_days)].groupby("ticker")["gex_total"].median().abs()
    gb = s[s.date.isin(yh_days)].groupby("ticker")["gex_total"].median().abs()
    rep["switch_median_abs_gex_ratio"] = float((gb / ga).replace([np.inf, -np.inf], np.nan).median())
    # market-level daily means, for a plot-free view of breaks
    daily = s.groupby("date").agg(pc_oi=("pc_oi", "median"), pc_volume=("pc_volume", "median"),
                                  avg_iv=("avg_iv", "median"), ivx=("ivx_30d", "median"),
                                  gex_pos=("gex_total", lambda x: (x > 0).mean()),
                                  n_contracts=("n_contracts", "median"))
    daily.to_csv(OUT / "daily_cross_section_medians.csv")

    # spot vs price_data traded close (same day, and +/-1 day to catch a date shift)
    rows = []
    for t, gg in s.groupby("ticker"):
        tc = traded_close(t)
        if tc is None:
            continue
        x = gg.set_index("date")["spot"]
        for lag in (-1, 0, 1):
            ref = tc.shift(lag).reindex(x.index)
            r = (x / ref - 1).dropna()
            if len(r):
                rows.append({"ticker": t, "lag": lag, "n": len(r), "med_abs": float(r.abs().median()),
                             "share_gt_0.5pct": float((r.abs() > 0.005).mean()),
                             "share_gt_2pct": float((r.abs() > 0.02).mean())})
    sv = pd.DataFrame(rows)
    sv.to_csv(OUT / "spot_vs_price_data.csv", index=False)
    rep["spot_vs_close"] = {int(l): {"tickers": int(len(d)), "stock_days": int(d.n.sum()),
                                     "median_abs_diff": float(d.med_abs.median()),
                                     "share_days_gt_0.5pct": float(np.average(d["share_gt_0.5pct"], weights=d.n)),
                                     "share_days_gt_2pct": float(np.average(d["share_gt_2pct"], weights=d.n))}
                            for l, d in sv.groupby("lag")}
    worst = sv[sv.lag == 0].sort_values("share_gt_2pct", ascending=False).head(10)
    rep["spot_worst_tickers_lag0"] = worst[["ticker", "n", "share_gt_2pct", "med_abs"]].to_dict("records")
    # by source
    pieces = []
    for t, gg in s.groupby("ticker"):
        tc = traded_close(t)
        if tc is None:
            continue
        x = gg.set_index("date")
        r = (x["spot"] / tc.reindex(x.index) - 1)
        pieces.append(pd.DataFrame({"src": x["source"], "r": r}))
    pp = pd.concat(pieces).dropna()
    rep["spot_vs_close_by_source"] = pp.groupby("src")["r"].agg(
        n="size", med_abs=lambda v: float(v.abs().median()), gt2=lambda v: float((v.abs() > 0.02).mean())).to_dict("index")
    # price_data end
    ends = {}
    for f in glob.glob(str(ROOT / "price_data/*.parquet")):
        ends[Path(f).stem] = str(pd.read_parquet(f, columns=["Close"]).index.max().date())
    rep["price_data_end_counts"] = pd.Series(ends).value_counts().to_dict()
    rep["options_days_after_price_data_end_2026-10-20"] = int((have > "2026-10-20").sum())

    (OUT / "audit.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str)[:12000])


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
