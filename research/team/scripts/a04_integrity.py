"""Agent 4 (microstructure) - price-data integrity scan of price_data/*.parquet.

Research only; reads the raw parquet files (before atrade.cleaning) and writes
research/team/scripts/out/a04_integrity_*.csv. Single process, a few seconds per 100 files.

    python research/team/scripts/a04_integrity.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

ROOT = Path(__file__).resolve().parents[3]
PD = ROOT / "price_data"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

SPLIT_RATIOS = np.array([1.5, 2, 3, 4, 5, 7, 8, 10, 15, 20, 1 / 1.5, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 8, 1 / 10, 1 / 20])

cal = mcal.get_calendar("NYSE").schedule("2001-01-01", "2026-12-31").index.normalize().tz_localize(None)


def scan(t: str, d: pd.DataFrame) -> tuple[dict, list[dict]]:
    ev = []
    d = d.sort_index()
    idx = pd.DatetimeIndex(d.index).normalize()
    o, h, l, c, v, cr, dv, sp = (d[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume", "Close_raw", "Dividends", "Splits"))
    span = cal[(cal >= idx[0]) & (cal <= idx[-1])]
    missing = span.difference(idx)
    extra = idx.difference(cal)
    nan_px = c.isna() | o.isna()
    zero_open = (o <= 0)
    zero_vol = (v <= 0) & ~nan_px
    flat = (o == h) & (h == l) & (l == c)
    stale = (c == c.shift(1)) & zero_vol
    eps = 1e-6 * c
    incons = ((h < np.maximum(o, c) - eps) | (l > np.minimum(o, c) + eps) | (h < l)) & ~nan_px
    r = np.log(c / c.shift(1))
    big = r.abs() > np.log(1.4)
    rev = big & ((r + r.shift(-1)).abs() < 0.05)              # big move undone next day
    # missed split: a raw-close jump close to a split ratio with no split recorded that day
    jr = (cr.shift(1) / cr)
    near = jr.apply(lambda x: np.min(np.abs(np.log(x) - np.log(SPLIT_RATIOS))) if np.isfinite(x) and x > 0 else 9)
    missed_split = (r.abs() > np.log(1.4)) & (near < 0.04) & (sp == 0)
    # dividend consistency: adjustment factor f = Close / Close_raw should step down by D / Close_raw[t-1] on ex-days
    f = c / cr
    step = 1 - f.shift(1) / f
    implied = cr.shift(1) * step                                  # implied dividend in $ per (split-adj) share
    divd = dv > 0
    div_bad = divd & ((implied - dv).abs() > 0.02 * dv + 0.005)
    factor_jump_nodiv = (~divd) & (step.abs() > 0.002) & f.notna() & f.shift(1).notna()
    big_div = divd & (dv / cr.shift(1) > 0.10)
    gaps_over_5 = int((np.diff(idx.values).astype("timedelta64[D]").astype(int) > 5).sum())
    for name, m in (("missing_nyse_day", None), ("zero_volume", zero_vol), ("stale_zero_vol", stale),
                    ("ohlc_inconsistent", incons), ("move_gt40", big), ("move_gt40_reversed", rev),
                    ("possible_missed_split", missed_split), ("div_factor_mismatch", div_bad),
                    ("factor_jump_no_div", factor_jump_nodiv), ("dividend_gt10pct", big_div), ("zero_open", zero_open),
                    ("nan_price", nan_px)):
        dates = missing if m is None else idx[m.fillna(False).to_numpy()]
        for x in list(dates)[:400]:
            ev.append({"ticker": t, "check": name, "date": pd.Timestamp(x).date()})
    # longest run of zero-volume days
    zv = zero_vol.to_numpy().astype(int)
    run = best = 0
    for z in zv:
        run = run + 1 if z else 0; best = max(best, run)
    row = {"ticker": t, "first": idx[0].date(), "last": idx[-1].date(), "rows": len(d),
           "missing_nyse_days": len(missing), "extra_non_nyse": len(extra), "gaps_over_5d": gaps_over_5,
           "nan_price": int(nan_px.sum()), "zero_open": int(zero_open.sum()), "zero_vol": int(zero_vol.sum()),
           "longest_zero_vol_run": best, "flat_bars": int(flat.sum()), "stale_zero_vol": int(stale.sum()),
           "ohlc_incons": int(incons.sum()), "moves_gt40": int(big.sum()), "moves_gt40_reversed": int(rev.sum()),
           "missed_split": int(missed_split.sum()), "splits": int((sp > 0).sum()), "dividends": int(divd.sum()),
           "div_mismatch": int(div_bad.sum()), "factor_jump_no_div": int(factor_jump_nodiv.sum()),
           "div_gt10pct": int(big_div.sum()), "min_adj_close": float(c.min()),
           "days_adj_close_lt1": int((c < 1).sum()),
           "adj_factor_first": float(f.dropna().iloc[0]) if f.notna().any() else np.nan}
    return row, ev


def main():
    rows, evs = [], []
    for p in sorted(PD.glob("*.parquet")):
        t = p.stem
        d = pd.read_parquet(p)
        row, ev = scan(t, d)
        rows.append(row); evs += ev
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "a04_integrity_summary.csv", index=False)
    pd.DataFrame(evs).to_csv(OUT / "a04_integrity_events.csv", index=False)
    stocks = s[s.ticker != "_VIX"]
    print("files", len(s))
    for k in ("missing_nyse_days", "extra_non_nyse", "nan_price", "zero_open", "zero_vol", "stale_zero_vol",
              "ohlc_incons", "moves_gt40", "moves_gt40_reversed", "missed_split", "div_mismatch",
              "factor_jump_no_div", "div_gt10pct", "days_adj_close_lt1"):
        nz = stocks[stocks[k] > 0]
        print(f"{k:22s} tickers={len(nz):4d} total={int(stocks[k].sum()):7d}  top: "
              + ", ".join(f"{a}({b})" for a, b in nz.sort_values(k, ascending=False)[["ticker", k]].head(8).values))
    print(stocks[stocks.rows < 750][["ticker", "first", "last", "rows"]].to_string())
    print("last-date counts:", stocks["last"].value_counts().head(6).to_dict())


if __name__ == "__main__":
    main()
