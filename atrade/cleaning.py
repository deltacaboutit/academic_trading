"""Framework 1 - data cleaning (book ch. 2: logical and statistical editing)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

_warned_no_calendar = False


def trading_days(start, end) -> pd.DatetimeIndex:
    """NYSE trading days if pandas_market_calendars is installed, else weekdays.

    The weekday fallback counts market holidays as trading days, so the cleaner
    will trim and interpolate slightly different rows than it would with the real
    NYSE calendar. That is a real change to the cleaned data, not just a test
    artefact, so warn once instead of degrading silently. pandas_market_calendars
    is a pinned dependency (requirements.txt); install it for accurate sessions.
    """
    global _warned_no_calendar
    try:
        import pandas_market_calendars as mcal
        cal = mcal.get_calendar("NYSE")
        sched = cal.schedule(start_date=start, end_date=end)
        return pd.DatetimeIndex(sched.index).normalize().tz_localize(None)
    except Exception:
        if not _warned_no_calendar:
            warnings.warn(
                "pandas_market_calendars is unavailable; falling back to a plain "
                "weekday calendar that treats market holidays as trading days. "
                "Cleaned data (which rows are trimmed or interpolated) may differ "
                "from a run with the real NYSE calendar. Install pandas_market_calendars "
                "(see requirements.txt) for accurate sessions.",
                RuntimeWarning, stacklevel=2)
            _warned_no_calendar = True
        return pd.bdate_range(start, end)


def clean(raw: pd.DataFrame, s: dict, calendar: pd.DatetimeIndex | None = None):
    """Return (clean_df, log, quality).

    clean_df has Open, High, Low, Close, Volume and two extra columns:
      ret      - daily simple return of the cleaned close
      ret_win  - the same return, winsorized at the rolling 3-sigma limits
                 (used by the statistical tests; prices are NOT changed)

    Intraday bars (for example hourly ones, which have times of day) keep their times.
    For them a bar is removed if its DAY was not a trading day, and missing bars are not
    filled in, because the market's opening hours vary (half days); the 5%-missing rule
    is then not checked.

    Hindsight in the cleaning (accepted, documented): two steps use the NEXT day's price.
    The bad-quote test needs the next close to see that a big move was reversed, and the
    gap filling interpolates between the last price before a gap and the first one after
    it. So a historical bad print or missing day is repaired with information that did not
    exist on that day, and on the latest day a bad print cannot be detected at all. The
    back-tests therefore run on slightly cleaner data than a live rating sees. Both steps
    touch very few rows; the change log marks each such row as using the next day's price.
    """
    from .data import is_intraday
    intraday = is_intraday(raw.index)
    log: list[dict] = []
    df = raw[["Open", "High", "Low", "Close", "Volume"]].astype(float).copy()
    df.index = pd.DatetimeIndex(df.index) if intraday else pd.DatetimeIndex(df.index).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()

    def note(date, check, action, detail=""):
        log.append({"date": pd.Timestamp(date).date(), "check": check, "action": action, "detail": detail})

    # --- 1. Logical checks -------------------------------------------------
    cal = calendar if calendar is not None else trading_days(df.index[0], df.index[-1])
    closed = df.index[~df.index.normalize().isin(cal)] if intraday else df.index.difference(cal)
    for d in closed:
        note(d, "Market closed that day", "Row removed")
    df = df.drop(closed)

    neg_v = df["Volume"] < 0
    for d in df.index[neg_v]:
        note(d, "Negative volume", "Volume set to missing")
    df.loc[neg_v, "Volume"] = np.nan

    o, h, l, c = (df[k] for k in ("Open", "High", "Low", "Close"))
    bad = (
        (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)
        | (h < l)
        | (c > h) | (c < l)
        | (o > h) | (o < l)
    )
    for d in df.index[bad.fillna(False)]:
        r = df.loc[d]
        note(d, "High/low/open/close inconsistent", "Prices set to missing",
             f"O={r.Open:.2f} H={r.High:.2f} L={r.Low:.2f} C={r.Close:.2f}")
    df.loc[bad.fillna(False), ["Open", "High", "Low", "Close"]] = np.nan

    # bad quote: a big one-day move that is fully reversed the next day
    # (HINDSIGHT: needs the next day's close; the last day can never be flagged)
    mv = float(s["bad_quote_move"])
    cc = df["Close"]
    prev, nxt = cc.shift(1), cc.shift(-1)
    jump = (cc / prev - 1).abs() > mv
    back = (nxt / prev - 1).abs() < mv / 5
    bq = (jump & back).fillna(False)
    for d in df.index[bq]:
        note(d, "Bad quote (big move reversed next day)", "Prices set to missing",
             f"close {cc[d]:.2f} between {prev[d]:.2f} and {nxt[d]:.2f} "
             "(hindsight: used the next day's price, not known on the day)")
    df.loc[bq, ["Open", "High", "Low", "Close"]] = np.nan

    big = ((cc / prev - 1).abs() > 0.40) & ~bq
    for d in df.index[big.fillna(False)]:
        note(d, "One-day move above 40%", "Kept - please check (possible missing split adjustment)",
             f"{(cc[d] / prev[d] - 1):+.1%}")

    # --- 3. Missing values -------------------------------------------------
    full = df.index if intraday else cal[(cal >= df.index[0]) & (cal <= df.index[-1])]
    missing_days = full.difference(df.index)
    df = df.reindex(full)
    miss = df["Close"].isna()
    yearly = miss.groupby(df.index.year).mean()
    worst_year = int(yearly.idxmax()) if len(yearly) else None
    worst_share = float(yearly.max()) if len(yearly) else 0.0
    for d in missing_days:
        note(d, "Missing trading day", "Filled by straight-line interpolation",
             "hindsight: used the next known day's price, not known on the day")
    n_interp = int(miss.sum())
    # HINDSIGHT: linear interpolation uses the first price AFTER the gap (limit_area="inside"
    # means a gap at the very end is never filled, so the live day itself is not invented).
    df[["Open", "High", "Low", "Close", "Volume"]] = (
        df[["Open", "High", "Low", "Close", "Volume"]].interpolate(method="linear", limit_area="inside"))
    df = df.dropna(subset=["Close"])
    for k in ("Open", "High", "Low"):
        df[k] = df[k].fillna(df["Close"])
    df["Volume"] = df["Volume"].fillna(0)
    # interpolation can break H >= max(O, C) slightly; repair
    df["High"] = df[["High", "Open", "Close"]].max(axis=1)
    df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)

    # --- 2. Statistical check on returns (rolling, trailing window) ---------
    N = int(s["clean_window"]); k = float(s["clean_sigma"])
    r = df["Close"].pct_change()
    mu = r.rolling(N, min_periods=N).mean()
    sd = r.rolling(N, min_periods=N).std(ddof=1)
    lo, hi = mu - k * sd, mu + k * sd
    flag = ((r < lo) | (r > hi)).fillna(False)
    df["ret"] = r
    df["ret_win"] = r.clip(lower=lo, upper=hi).where(flag, r)
    n_flag = int(flag.sum())
    for d in df.index[flag]:
        note(d, f"Return beyond {k:.0f} standard deviations", "Kept in prices; winsorized copy used in tests",
             f"{r[d]:+.2%}")

    quality = {
        "passed": worst_share <= float(s["max_missing_share"]),
        "worst_year": worst_year, "worst_year_missing": worst_share,
        "n_days": len(df), "n_interpolated": n_interp, "n_extreme": n_flag,
        "n_logical": int(bad.sum() + bq.sum() + neg_v.sum() + len(closed)),
        "first": df.index[0].date() if len(df) else None, "last": df.index[-1].date() if len(df) else None,
    }
    return df, log, quality
