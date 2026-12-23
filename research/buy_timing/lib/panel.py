"""Point-in-time feature + outcome panel for the "Alpha through superior buy timing" program.

Research only. Reads price_data/ and research/buy_timing/data/; writes research/buy_timing/cache/.
Nothing in atrade/ or app.py imports this.

Rules (see FEATURES.md):
* Every FEATURE on day t uses data through the CLOSE of day t only.
* Every OUTCOME assumes the decision is taken at the close of t and the entry is the OPEN of t+1.
* One row per (date, ticker) for stocks only (ETFs and the VIX are inputs, not rows).

Build:  python -m research.buy_timing.lib.panel            (all stocks, ~3-5 min on 4 cores)
"""
from __future__ import annotations

import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv

HERE = Path(__file__).resolve().parent
BT = HERE.parent                      # research/buy_timing
ROOT = BT.parents[1]                  # repo root
PRICE = ROOT / "price_data"
EXT = BT / "data"                     # downloaded FRED series
CACHE = BT / "cache"
PANEL_PATH = CACHE / "panel.parquet"

ETFS = ["SPY", "QQQ", "IWM", "DIA", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP",
        "XLRE", "XLU", "XLV", "XLY"]
SECTOR_ETF = {
    "Technology": "XLK", "Healthcare": "XLV", "Financial Services": "XLF",
    "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP",
    "Communication Services": "XLC", "Industrials": "XLI", "Energy": "XLE",
    "Utilities": "XLU", "Real Estate": "XLRE", "Basic Materials": "XLB",
}
# Before the young ETF existed we use a proxy, chain-linked at the young ETF's first day.
SECTOR_PROXY = {"XLC": "XLK", "XLRE": "XLF"}
SECTOR_FIX = {"FISV": "Technology"}   # info.csv has no sector for FISV (Fiserv = Technology on Yahoo)

HORIZONS = (5, 10, 20, 60, 120)
TTP_CAP = 120
MIN_ROWS = 300                        # tickers with fewer clean rows are excluded (truncated files)
BAD_ROW_LIMIT = 50                    # >= this many zero-volume/flat rows -> start after the last one
SWING_K = 5                           # swing low = lowest Low of +-5 bars, confirmed 5 bars later
FB_WINDOW = 5                         # failed breakdown: reclaim within 5 days of the undercut


# ------------------------------------------------------------------ data ----

def _read(ticker: str) -> pd.DataFrame:
    d = pd.read_parquet(PRICE / f"{ticker.replace('^', '_')}.parquet")
    d.index = pd.DatetimeIndex(d.index).normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d


def clean(d: pd.DataFrame) -> pd.DataFrame:
    """Drop zero-volume / flat (H==L) / non-positive rows. If a file has many such rows
    (fake early history: SW, AMCR, SPAC shell OKLO) start the history after the last one."""
    px = d[["Open", "High", "Low", "Close"]]
    bad = (d["Volume"].fillna(0) <= 0) | (d["High"] <= d["Low"]) | (px <= 0).any(axis=1) | px.isna().any(axis=1)
    if bad.sum() >= BAD_ROW_LIMIT:
        d = d[d.index > d.index[bad.to_numpy()].max()]
        bad = bad.loc[d.index]
    return d[~bad].astype(float)


def load_stock(ticker: str, cut=None) -> pd.DataFrame | None:
    """Clean rows; the trimming / MIN_ROWS data-quality rules are decided on the FULL file and
    the cut is applied afterwards, so a truncated rebuild sees exactly the same history."""
    d = clean(_read(ticker))
    if len(d) < MIN_ROWS:
        return None
    if cut is not None:
        d = d[d.index <= pd.Timestamp(cut)]
    return d if len(d) else None


def load_etf(ticker: str, cut=None) -> pd.DataFrame:
    d = _read(ticker)[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    d = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    if cut is not None:
        d = d[d.index <= pd.Timestamp(cut)]
    return d


def sector_series(etf: str, cut=None) -> pd.DataFrame:
    """OHLC of the sector ETF; for XLC/XLRE the proxy (XLK/XLF) is used before the young ETF's
    first day, scaled so that the series is continuous (only ratios are ever used)."""
    d = load_etf(etf, cut)
    if etf not in SECTOR_PROXY:
        return d
    p = load_etf(SECTOR_PROXY[etf], cut)
    if len(d) == 0:
        return p
    d0 = d.index[0]
    k = d["Close"].iloc[0] / p["Close"].loc[d0]
    early = p[p.index < d0].copy()
    early[["Open", "High", "Low", "Close"]] *= k
    return pd.concat([early, d])


def stock_universe() -> pd.DataFrame:
    info = pd.read_csv(PRICE / "info.csv")
    info = info[info["quote_type"] == "EQUITY"].copy()
    for t, s in SECTOR_FIX.items():
        info.loc[(info["ticker"] == t) & info["sector"].isna(), "sector"] = s
    info = info[~info["ticker"].isin(ETFS)]
    info["sector_etf"] = info["sector"].map(SECTOR_ETF)
    have = {p.stem for p in PRICE.glob("*.parquet")}
    info = info[info["ticker"].isin(have)]
    return info[["ticker", "sector", "sector_etf"]].reset_index(drop=True)


def load_fred(name: str) -> pd.Series:
    s = pd.read_csv(EXT / f"{name}.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


# --------------------------------------------------------------- helpers ----

def wilder(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(c: pd.Series, n: int) -> pd.Series:
    dlt = c.diff()
    up, dn = wilder(dlt.clip(lower=0), n), wilder((-dlt).clip(lower=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _win(a: np.ndarray, n: int):
    """(len(a)-n+1, n) trailing windows; row j ends at index j+n-1."""
    return swv(a, n)


def age_of_extreme(a: np.ndarray, n: int, kind: str) -> np.ndarray:
    """Bars since the max (kind='max') / min of the last n values incl. today (latest if tied)."""
    out = np.full(len(a), np.nan)
    if len(a) < n:
        return out
    w = _win(a, n)[:, ::-1]
    idx = np.argmax(w, axis=1) if kind == "max" else np.argmin(w, axis=1)
    out[n - 1:] = idx
    return out


def roll_pct_rank(a: np.ndarray, n: int) -> np.ndarray:
    """Share of the last n values (incl. today) that are <= today. NaN if any NaN in window."""
    out = np.full(len(a), np.nan)
    if len(a) < n:
        return out
    w = _win(a, n)
    r = (w <= w[:, -1:]).mean(axis=1)
    r[np.isnan(w).any(axis=1)] = np.nan
    out[n - 1:] = r
    return out


def roll_slope(a: np.ndarray, n: int) -> np.ndarray:
    """OLS slope of the last n values vs time (per bar)."""
    out = np.full(len(a), np.nan)
    if len(a) < n:
        return out
    x = np.arange(n) - (n - 1) / 2
    out[n - 1:] = _win(a, n) @ (x / (x ** 2).sum())
    return out


def masked_slope(y: np.ndarray, m: np.ndarray, n: int, min_pts: int = 4) -> np.ndarray:
    """OLS slope of y vs time over the last n bars using only bars where m is True."""
    out = np.full(len(y), np.nan)
    if len(y) < n:
        return out
    Y, M = _win(np.nan_to_num(y), n), _win(m.astype(float), n)
    x = np.arange(n, dtype=float)
    N = M.sum(1)
    sx, sy = M @ x, (M * Y).sum(1)
    sxx, sxy = M @ (x * x), (M * Y) @ x
    den = N * sxx - sx ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (N * sxy - sx * sy) / den
    s[(N < min_pts) | (den <= 0)] = np.nan
    out[n - 1:] = s
    return out


# --------------------------------------------------------------- features ----

def stock_features(d: pd.DataFrame, spy: pd.DataFrame, sec: pd.DataFrame) -> pd.DataFrame:
    """All per-stock features on the stock's own (clean) trading days. Causal by construction."""
    O, H, L, C, V = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    idx = d.index
    f = pd.DataFrame(index=idx)
    lr = np.log(C).diff()
    up, down = C > C.shift(1), C < C.shift(1)

    # --- returns / drawdowns / trend ---
    for n in (1, 5, 20, 60, 120, 252):
        f[f"ret_{n}"] = C / C.shift(n) - 1
    for n in (20, 60, 252):
        f[f"dd_{n}"] = C / C.rolling(n).max() - 1
    f["rally_252low"] = C / C.rolling(252).min() - 1
    f["days_since_252h"] = age_of_extreme(C.to_numpy(), 252, "max")
    tr = pd.concat([H - L, (H - C.shift(1)).abs(), (L - C.shift(1)).abs()], axis=1).max(axis=1)
    atr = wilder(tr, 14)
    f["atr_pct"] = atr / C
    sma = {n: C.rolling(n).mean() for n in (20, 50, 200)}
    for n, s in sma.items():
        f[f"dist_sma{n}_atr"] = (C - s) / atr
    f["rsi_2"], f["rsi_14"] = rsi(C, 2), rsi(C, 14)
    f["bb_z20"] = (C - sma[20]) / C.rolling(20).std()
    for n in (10, 20, 60):
        f[f"rvol_{n}"] = lr.rolling(n).std() * np.sqrt(252)
    f["vol_ratio_10_60"] = f["rvol_10"] / f["rvol_60"]
    f["brk_hi10"] = (C > H.shift(1).rolling(10).max()).astype(float)
    f.loc[H.shift(1).rolling(10).max().isna(), "brk_hi10"] = np.nan

    # --- volume ---
    lv = np.log(V)
    f["vol_z50"] = (lv - lv.rolling(50).mean()) / lv.rolling(50).std()
    vm50 = V.rolling(50).mean()
    eps = 0.01 * vm50
    for n in (10, 20):
        uv = V.where(up, 0.0).rolling(n).sum()
        dv = V.where(down, 0.0).rolling(n).sum()
        f[f"updown_vol_{n}"] = np.log((uv + eps) / (dv + eps))
    vd = V.where(down)
    mdl = vd.rolling(20, min_periods=4).mean()
    f["downvol_chg_20"] = np.log(mdl / mdl.shift(20))
    f["downvol_slope_20"] = masked_slope(V.to_numpy(), down.to_numpy(), 20) / vm50.to_numpy()
    rng = H - L
    clv = ((C - L) - (H - C)) / rng
    f["clv"] = clv
    mfv = clv * V
    f["cmf_20"] = mfv.rolling(20).sum() / V.rolling(20).sum()
    ad = mfv.cumsum()
    ad_chg = (ad - ad.shift(20)) / (20 * vm50)
    f["ad_chg_20"] = ad_chg
    f["ad_div_20"] = roll_pct_rank(ad_chg.to_numpy(), 252) - roll_pct_rank(f["ret_20"].to_numpy(), 252)
    obv = (np.sign(C.diff()).fillna(0) * V).cumsum()
    f["obv_slope_20"] = roll_slope(obv.to_numpy(), 20) / vm50.to_numpy()
    f["log_dvol_20"] = np.log((d["Close_raw"] * V).rolling(20).mean())
    f["price_raw"] = d["Close_raw"]

    # anchored VWAPs (typical price), anchor bar included
    tp = (H + L + C) / 3
    cpv, cv = (tp * V).cumsum().to_numpy(), V.cumsum().to_numpy()
    cpv0, cv0 = cpv - (tp * V).to_numpy(), cv - V.to_numpy()
    pos = np.arange(len(d))
    for name, arr, n, kind in (("avwap_low60_atr", L.to_numpy(), 60, "min"),
                               ("avwap_high252_atr", H.to_numpy(), 252, "max")):
        age = age_of_extreme(arr, n, kind)
        ok = ~np.isnan(age)
        a = (pos - np.nan_to_num(age)).astype(int)
        vw = np.full(len(d), np.nan)
        vw[ok] = (cpv[ok] - cpv0[a[ok]]) / (cv[ok] - cv0[a[ok]])
        f[name] = (C.to_numpy() - vw) / atr.to_numpy()
        if kind == "min":
            f["days_since_60low"] = age

    # --- structure ---
    k = SWING_K
    is_sl = L == L.rolling(2 * k + 1, center=True).min()
    conf = L.where(is_sl).shift(k)            # known only k bars after the low
    ev = conf.dropna()
    last_sl = conf.ffill()
    prev_sl = ev.shift(1).reindex(idx).ffill()
    hl = (last_sl > prev_sl).astype(float)
    hl[last_sl.isna() | prev_sl.isna()] = np.nan
    f["higher_low"] = hl
    f["dist_swing_low_atr"] = (C - last_sl) / atr
    c_np, l_np = C.to_numpy(), L.to_numpy()
    for n in (20, 60):
        ref = L.shift(1).rolling(n).min().to_numpy()      # prior n-day low, today excluded
        flag = np.zeros(len(d))
        flag[np.isnan(ref)] = np.nan
        lvl, dday, reclaimed = np.nan, -10 ** 9, True
        for t in range(len(d)):
            if not np.isnan(ref[t]) and l_np[t] < ref[t]:      # new undercut today
                lvl, dday, reclaimed = ref[t], t, False
            if not reclaimed and t - dday <= FB_WINDOW and c_np[t] > lvl:
                flag[t] = 1.0
                reclaimed = True
            elif not reclaimed and t - dday > FB_WINDOW:
                reclaimed = True
        f[f"failed_bd_{n}"] = flag
    f["gap"] = O / C.shift(1) - 1
    rr = rng / C
    f["range_z20"] = (rr - rr.shift(1).rolling(20).mean()) / rr.shift(1).rolling(20).std()
    lw = pd.concat([O, C], axis=1).min(axis=1) - L
    f["reversal_candle"] = ((lw / rng >= 0.5) & ((C - L) / rng >= 2 / 3)
                            & (C.shift(1) < C.shift(6))).astype(float)
    f.loc[C.shift(6).isna(), "reversal_candle"] = np.nan
    grp = (~down).cumsum()
    f["consec_down"] = down.astype(int).groupby(grp).cumsum().astype(float)

    # --- relative (SPY / sector ETF reindexed to the stock's days) ---
    sC = spy["Close"].reindex(idx)
    xC = sec["Close"].reindex(idx)
    rs, rx = sC.pct_change(fill_method=None), C.pct_change(fill_method=None)
    for n in (20, 60):
        f[f"rel_spy_{n}"] = f[f"ret_{n}"] - (sC / sC.shift(n) - 1)
        f[f"rel_sec_{n}"] = f[f"ret_{n}"] - (xC / xC.shift(n) - 1)
    f["rs_chg_10"] = f["rel_spy_20"] - f["rel_spy_20"].shift(10)
    f["beta_60"] = rx.rolling(60).cov(rs) / rs.rolling(60).var()
    dn = rs < 0
    f["downcap_60"] = rx.where(dn, 0).rolling(60).sum() / rs.where(dn, 0).rolling(60).sum()
    f["dd_rel_252"] = f["dd_252"] - (sC / sC.rolling(252).max() - 1)
    f["sec_ret_20"] = xC / xC.shift(20) - 1
    return f


def stock_outcomes(d: pd.DataFrame, spy: pd.DataFrame, sec: pd.DataFrame) -> pd.DataFrame:
    """Forward outcomes; decision at close t, entry at OPEN of t+1 (the stock's next row)."""
    O, H, L, C = (d[k] for k in ("Open", "High", "Low", "Close"))
    idx = d.index
    g = pd.DataFrame(index=idx)
    e = O.shift(-1)
    sO, sC = spy["Open"].reindex(idx), spy["Close"].reindex(idx)
    xO, xC = sec["Open"].reindex(idx), sec["Close"].reindex(idx)
    for h in HORIZONS:
        g[f"fwd_ret_{h}"] = C.shift(-h) / e - 1
        g[f"fwd_spy_{h}"] = sC.shift(-h) / sO.shift(-1) - 1
        g[f"fwd_sector_{h}"] = xC.shift(-h) / xO.shift(-1) - 1
        g[f"fwd_mae_{h}"] = L.rolling(h).min().shift(-h) / e - 1
        g[f"fwd_mfe_{h}"] = H.rolling(h).max().shift(-h) / e - 1
        g.loc[C.shift(-h).isna(), [f"fwd_mae_{h}", f"fwd_mfe_{h}"]] = np.nan
    # trading days (entry day = 1) until the first close above the entry price
    c = np.concatenate([C.to_numpy()[1:], np.full(TTP_CAP, np.nan)])
    W = _win(c, TTP_CAP)[: len(d)]
    above = W > e.to_numpy()[:, None]
    any_ = above.any(axis=1)
    ttp = np.where(any_, np.argmax(above, axis=1) + 1, np.nan)
    g["fwd_ttp"] = ttp
    return g


def breadth_inputs(d: pd.DataFrame) -> pd.DataFrame:
    """Light per-stock indicators used for universe breadth (NaN where not yet defined)."""
    C = d["Close"]
    out = pd.DataFrame(index=d.index)
    for n in (50, 200):
        s = C.rolling(n).mean()
        out[f"a{n}"] = (C > s).astype(float).where(s.notna())
    hi, lo = C.rolling(252).max(), C.rolling(252).min()
    out["nh"] = (C >= hi).astype(float).where(hi.notna())
    out["nl"] = (C <= lo).astype(float).where(lo.notna())
    r = C.diff()
    out["adv"] = np.sign(r).where(r.notna())
    return out


# ------------------------------------------------------------ market level ----

def market_features(cal: pd.DatetimeIndex, spy: pd.DataFrame, cut=None) -> pd.DataFrame:
    m = pd.DataFrame(index=cal)
    C = spy["Close"].reindex(cal)
    m["spy_dd_252"] = C / C.rolling(252).max() - 1
    s200 = C.rolling(200).mean()
    m["spy_above_200"] = (C > s200).astype(float).where(s200.notna())
    m["spy_ret_20"] = C / C.shift(20) - 1
    m["spy_rvol_20"] = np.log(C).diff().rolling(20).std() * np.sqrt(252)
    vix = load_etf("^VIX", cut)["Close"].reindex(cal).ffill(limit=3)
    m["vix"] = vix
    m["vix_pct_252"] = roll_pct_rank(vix.to_numpy(), 252)
    m["vix_chg_5"] = vix / vix.shift(5) - 1
    m["vix_rel_50"] = vix / vix.rolling(50).mean()
    # FRED series (downloaded, see data/SOURCES.md)
    def fred(name, lag):
        s = load_fred(name)
        if cut is not None:
            s = s[s.index <= pd.Timestamp(cut)]
        s = s.reindex(s.index.union(cal)).ffill(limit=5).reindex(cal)
        return s.shift(lag)
    vix3m = fred("VXVCLS", 0)               # CBOE close, same time as the VIX close
    m["vix3m"] = vix3m
    m["vix_term"] = vix / vix3m             # >1 = inverted (stress)
    m["baa10y"] = fred("BAA10Y", 1)         # published next morning -> lag 1 day
    m["baa10y_chg_20"] = m["baa10y"] - m["baa10y"].shift(20)
    m["t10y2y"] = fred("T10Y2Y", 1)
    return m


def breadth_features(B: dict, sectors: pd.Series, cal: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """B: ticker -> breadth_inputs frame. Returns (market breadth by date, sector a50 by date x sector)."""
    def wide(col):
        return pd.DataFrame({t: b[col] for t, b in B.items()}).reindex(cal)
    a50, a200, nh, nl, adv = (wide(c) for c in ("a50", "a200", "nh", "nl", "adv"))
    m = pd.DataFrame(index=cal)
    m["breadth_a50"] = a50.mean(axis=1)
    m["breadth_a200"] = a200.mean(axis=1)
    m["breadth_nhnl"] = (nh.sum(axis=1) - nl.sum(axis=1)) / nh.notna().sum(axis=1).replace(0, np.nan)
    n_valid = adv.notna().sum(axis=1)
    m["breadth_ad_10"] = adv.sum(axis=1).rolling(10).sum() / n_valid.rolling(10).sum()
    m.loc[n_valid < 50, :] = np.nan        # too few stocks to call it breadth
    sec = {}
    for s in sectors.dropna().unique():
        cols = [t for t in a50.columns if sectors.get(t) == s]
        x = a50[cols]
        v = x.mean(axis=1)
        v[x.notna().sum(axis=1) < 5] = np.nan
        sec[s] = v
    return m, pd.DataFrame(sec)


# ------------------------------------------------------------------ build ----

_G: dict = {}


def _init(cut):
    _G["cut"] = cut
    _G["spy"] = load_etf("SPY", cut)
    _G["sec"] = {e: sector_series(e, cut) for e in set(SECTOR_ETF.values())}


def _work(args):
    ticker, etf, light = args
    d = load_stock(ticker, _G["cut"])
    if d is None:
        return ticker, None, None
    b = breadth_inputs(d)
    if light:
        return ticker, None, b
    f = stock_features(d, _G["spy"], _G["sec"][etf])
    g = stock_outcomes(d, _G["spy"], _G["sec"][etf])
    x = pd.concat([f, g], axis=1).astype(np.float32)
    x.index.name = "date"
    x = x.reset_index()
    x.insert(1, "ticker", ticker)
    x.insert(2, "tix", np.arange(len(x), dtype=np.int32))
    return ticker, x, b


def build(tickers=None, cut=None, processes=4, save=True, verbose=True) -> pd.DataFrame:
    """Build the panel. tickers: subset that gets full features (breadth always uses the whole
    universe). cut: truncate ALL input data at this date (used by the look-ahead self-check)."""
    t0 = time.time()
    uni = stock_universe()
    sectors = uni.set_index("ticker")["sector"]
    full = set(uni["ticker"] if tickers is None else tickers)
    jobs = [(r.ticker, r.sector_etf, r.ticker not in full) for r in uni.itertuples()]
    with Pool(processes, initializer=_init, initargs=(cut,)) as pool:
        res = pool.map(_work, jobs, chunksize=4)
    B = {t: b for t, _, b in res if b is not None}
    frames = [x for _, x, _ in res if x is not None]
    skipped = [t for t, _, b in res if b is None]
    if verbose:
        print(f"stocks with features: {len(frames)}; skipped (too short/truncated): {skipped}", flush=True)
    spy = load_etf("SPY", cut)
    cal = spy.index
    mk = market_features(cal, spy, cut)
    br, secb = breadth_features(B, sectors, cal)
    mk = pd.concat([mk, br], axis=1).astype(np.float32)
    P = pd.concat(frames, ignore_index=True)
    P = P.merge(mk, left_on="date", right_index=True, how="left")
    sec_long = secb.stack().rename("sector_a50").reset_index()
    sec_long.columns = ["date", "sector", "sector_a50"]
    P["sector"] = P["ticker"].map(sectors)
    P = P.merge(sec_long, on=["date", "sector"], how="left")
    P["sector_a50"] = P["sector_a50"].astype(np.float32)
    # benchmark (not a feature): average ret_h of a random entry in the same stock & calendar year
    P = P.copy()
    yr = P["date"].dt.year
    gb = P.groupby([P["ticker"], yr])
    base = pd.DataFrame({f"fwd_base_{h}": gb[f"fwd_ret_{h}"].transform("mean").astype(np.float32)
                         for h in HORIZONS})
    P = pd.concat([P, base], axis=1)
    P["ticker"] = P["ticker"].astype("category")
    P["sector"] = P["sector"].astype("category")
    P = P.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    if verbose:
        print(f"panel: {len(P):,} rows x {P.shape[1]} cols, {P['ticker'].nunique()} stocks, "
              f"{P['date'].min().date()} -> {P['date'].max().date()}  ({time.time() - t0:.0f}s)", flush=True)
    if save:
        CACHE.mkdir(parents=True, exist_ok=True)
        P.to_parquet(PANEL_PATH, index=False, row_group_size=500_000)
        _save_prices(uni, cal)
    return P


def _save_prices(uni, cal):
    """Wide adjusted Open/Close on the SPY calendar (for portfolio_sim)."""
    o, c = {}, {}
    for t in list(uni["ticker"]) + ["SPY"]:
        d = load_stock(t) if t != "SPY" else load_etf("SPY")
        if d is None:
            continue
        o[t], c[t] = d["Open"], d["Close"]
    pd.DataFrame(o).reindex(cal).astype(np.float32).to_parquet(CACHE / "prices_open.parquet")
    pd.DataFrame(c).reindex(cal).astype(np.float32).to_parquet(CACHE / "prices_close.parquet")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    build(tickers=stock_universe()["ticker"].head(n).tolist() if n else None, save=n is None)
