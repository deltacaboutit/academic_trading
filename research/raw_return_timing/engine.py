"""Research backtester for long-only timing rules (NOT production; not imported by atrade/ or app.py).

Question: can a long-only timing rule beat buy-and-hold on RAW return, out of sample,
net of costs?

Conventions (from CLAUDE.md, kept exactly):
* No look-ahead. A decision is made from data up to the CLOSE of day t and executed at
  the OPEN of day t+1. The overnight gap (close t -> open t+1) is therefore earned by the
  OLD position, and only the intraday part of day t+1 by the NEW one.
* Costs always included. Every unit of exposure changed costs cost_one_way + spread_one_way
  (so an in-and-out round trip costs 2*(cost_one_way + spread_one_way), as in config.py).
* Time split + buy-and-hold benchmark via atrade/validation.py's blocks(); data-snooping
  via atrade/validation.py's reality_check() (White's RC + Hansen's SPA).

Positions are expressed as weights decided at each close:
  w_eq  - weight in the equity instrument (0..L; L > 1 means leverage)
  w_alt - weight in the "out" asset (Treasury ETF IEF) when rotation is allowed
  the rest (1 - w_eq - w_alt) is cash: it earns the 3-month T-bill rate when positive, and
  costs T-bill + BORROW_SPREAD when negative (borrowing for leverage).
Fractional weights are treated as rebalanced daily at no extra cost (a small approximation;
only the vol-targeting family uses fractional weights, and it trades on a 10% band).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from atrade.config import DEFAULTS  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PRICE = ROOT / "price_data"

COST1 = float(DEFAULTS["cost_one_way"]) + float(DEFAULTS["spread_one_way"])   # 0.10% per unit traded
BORROW_SPREAD = 0.01          # leverage costs T-bill + 1%/yr (roughly a retail broker margin rate)


# ----------------------------------------------------------------- data ----

def load_px(ticker: str) -> pd.DataFrame:
    p = PRICE / f"{ticker.replace('^', '_')}.parquet"
    if p.exists():
        d = pd.read_parquet(p)[["Open", "High", "Low", "Close"]]
    else:
        d = pd.read_csv(DATA / f"{ticker}.csv", index_col=0, parse_dates=True)[["Open", "High", "Low", "Close"]]
    d.index = pd.DatetimeIndex(d.index).normalize()
    return d[~d.index.duplicated(keep="last")].sort_index().astype(float)


def load_rf(index: pd.DatetimeIndex) -> np.ndarray:
    """Daily T-bill return per trading day (3-month bill, FRED DTB3, forward-filled).
    The rate known at the close of day t-1 accrues over day t (no look-ahead)."""
    r = pd.read_csv(DATA / "DTB3.csv", index_col=0, parse_dates=True).iloc[:, 0]
    r = pd.to_numeric(r, errors="coerce").ffill()
    r = r.reindex(r.index.union(index)).ffill().reindex(index).shift(1).bfill()
    return ((1 + r.to_numpy(float) / 100) ** (1 / 252) - 1)


def market_frame(equity: str = "SPY", alt: str = "IEF") -> pd.DataFrame:
    """Aligned OHLC of the equity, the alternative asset, VIX and the T-bill rate."""
    eq = load_px(equity)
    df = pd.DataFrame({"O": eq["Open"], "H": eq["High"], "L": eq["Low"], "C": eq["Close"]})
    a = load_px(alt).reindex(df.index)
    df["aO"], df["aC"] = a["Open"], a["Close"]
    vix = load_px("^VIX")["Close"].reindex(df.index).ffill(limit=3)
    df["vix"] = vix
    df["rf"] = load_rf(df.index)
    return df


# ------------------------------------------------------------ backtester ----

def run(df: pd.DataFrame, w_eq: np.ndarray, w_alt: np.ndarray | None = None,
        cost1: float = COST1, rf_on: bool = True) -> dict:
    """Daily simple returns of a strategy whose weights are DECIDED at each close.

    Day i return = overnight leg (weights decided at close i-2, i.e. those already held)
                   x intraday leg (weights decided at close i-1, executed at open i)
    Costs are charged at the open of day i on |w(i-1) - w(i-2)|.
    """
    n = len(df)
    O = df["O"].to_numpy(float); C = df["C"].to_numpy(float)
    on_e = np.full(n, 0.0); id_e = np.full(n, 0.0)
    on_e[1:] = O[1:] / C[:-1] - 1
    id_e[:] = C / O - 1
    w_eq = np.nan_to_num(np.asarray(w_eq, float))
    w_alt = np.zeros(n) if w_alt is None else np.nan_to_num(np.asarray(w_alt, float))
    if w_alt.any():
        aO = df["aO"].to_numpy(float); aC = df["aC"].to_numpy(float)
        on_a = np.zeros(n); on_a[1:] = aO[1:] / aC[:-1] - 1
        id_a = aC / aO - 1
        on_a = np.nan_to_num(on_a); id_a = np.nan_to_num(id_a)
    else:
        on_a = id_a = np.zeros(n)
    rf = df["rf"].to_numpy(float) if rf_on else np.zeros(n)
    rb = df["rf"].to_numpy(float) + BORROW_SPREAD / 252   # borrowing always costs T-bill + spread

    def lag(x, k):                                     # start already holding the first weight
        y = np.full(n, x[0]); y[k:] = x[:-k]; return y
    e_on, e_id = lag(w_eq, 2), lag(w_eq, 1)          # held overnight / held intraday on day i
    a_on, a_id = lag(w_alt, 2), lag(w_alt, 1)
    cash_id = 1 - e_id - a_id
    cash_ret = np.where(cash_id >= 0, cash_id * rf, cash_id * rb)       # all cash interest on the intraday leg
    r_on = e_on * on_e + a_on * on_a
    trade = np.abs(e_id - e_on) + np.abs(a_id - a_on)
    r_id = e_id * id_e + a_id * id_a + cash_ret - cost1 * trade
    r = (1 + r_on) * (1 + r_id) - 1
    r[0] = 0.0
    return {"ret": r, "w_eq": w_eq, "w_alt": w_alt, "trade": trade, "cost": cost1 * trade}


def stats(ret: np.ndarray, rf: np.ndarray, w_eq: np.ndarray | None = None, trade: np.ndarray | None = None,
          cost: np.ndarray | None = None) -> dict:
    ret = np.asarray(ret, float); rf = np.asarray(rf, float)
    n = len(ret)
    yrs = n / 252
    eq = np.cumprod(1 + ret)
    tot = eq[-1] - 1
    cagr = eq[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
    dd = float((eq / np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:] - 1).min())
    ex = ret - rf
    sharpe = ex.mean() / ex.std(ddof=1) * np.sqrt(252) if ex.std() > 0 else np.nan
    down = np.minimum(ex, 0)
    sortino = ex.mean() / np.sqrt((down ** 2).mean()) * np.sqrt(252) if (down ** 2).mean() > 0 else np.nan
    out = {"total_return": tot, "CAGR": cagr, "max_dd": dd, "sharpe": sharpe, "sortino": sortino,
           "vol": ret.std(ddof=1) * np.sqrt(252)}
    if w_eq is not None:
        w = np.asarray(w_eq, float)
        out["pct_days_invested"] = float((w > 0).mean())
        out["avg_exposure"] = float(w.mean())
    if trade is not None:
        out["turnover_per_yr"] = float(np.sum(trade) / yrs)
    if cost is not None:
        out["cost_drag_per_yr"] = float(np.sum(cost) / yrs)
    return out


# ------------------------------------------------------------ signals ------
# Every function returns the weight DECIDED at each close, from data up to that close.

def sma(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=w).mean().to_numpy()


def month_end_mask(index: pd.DatetimeIndex) -> np.ndarray:
    """True on the last trading day of each month in the data. The final day of the data
    is NOT treated as a month end unless the month really ended (no look-ahead on the
    calendar: the next trading day is in a later month)."""
    m = index.to_period("M")
    nxt = np.r_[m[1:].to_numpy(), [m[-1]]]
    out = m.to_numpy() != nxt
    return out


def hold_monthly(dec: np.ndarray, me: np.ndarray, init: float = 1.0) -> np.ndarray:
    """Carry a decision made on month-end closes forward until the next month end."""
    out = np.full(len(dec), np.nan)
    cur = init
    for i in range(len(dec)):
        if me[i] and np.isfinite(dec[i]):
            cur = dec[i]
        out[i] = cur
    return out


def sig_sma(C, n, band=0.0):
    """In when close > SMA(n)*(1+band); out when close < SMA(n)*(1-band); else keep."""
    m = sma(C, n)
    w = np.ones(len(C)); cur = 1.0
    for i in range(len(C)):
        if np.isfinite(m[i]):
            if C[i] > m[i] * (1 + band):
                cur = 1.0
            elif C[i] < m[i] * (1 - band):
                cur = 0.0
        w[i] = cur
    return w


def sig_cross(C, a, b):
    ma, mb = sma(C, a), sma(C, b)
    return np.where(np.isfinite(mb), (ma > mb).astype(float), 1.0)


def sig_faber(C, index, months):
    """Faber (2007): at each month end, in if close > average of the last `months` month-end closes."""
    me = month_end_mask(index)
    mc = pd.Series(C[me])
    avg = mc.rolling(months, min_periods=months).mean().to_numpy()
    dec = np.full(len(C), np.nan)
    dec[np.where(me)[0]] = np.where(np.isfinite(avg), (mc.to_numpy() > avg).astype(float), 1.0)
    return hold_monthly(dec, me)


def sig_tsmom(C, index, rf, months):
    """Time-series momentum: at month end, in if the trailing `months`-month total return
    beats the T-bill over the same months (Moskowitz-Ooi-Pedersen / Antonacci absolute momentum)."""
    me = month_end_mask(index)
    pos = np.where(me)[0]
    lrf = np.cumsum(np.log1p(rf))
    dec = np.full(len(C), np.nan)
    for j, i in enumerate(pos):
        if j - months < 0:
            dec[i] = 1.0; continue
        k = pos[j - months]
        dec[i] = float(np.log(C[i] / C[k]) > lrf[i] - lrf[k])
    return hold_monthly(dec, me)


def sig_halloween(index):
    """Halloween / Sell-in-May: in Nov-Apr, out May-Oct. Decided at the April / October month-end close."""
    mo = index.month.to_numpy()
    # weight decided at close i applies from the next open; decide using the NEXT trading day's month,
    # which is known in advance from the calendar (no price look-ahead).
    nxt = np.r_[mo[1:], [mo[-1]]]
    return np.isin(nxt, [11, 12, 1, 2, 3, 4]).astype(float)


def capitulation_flags(df: pd.DataFrame, corr20: np.ndarray, dd_gate: float) -> np.ndarray:
    """Market capitulation flag from atrade/regime.py's rule (VIX spike, correlation proxy,
    drawdown), computed for every day from data up to that close."""
    from atrade import regime as RG
    px = df["C"]
    vspike = (df["vix"] / df["vix"].rolling(50).mean()).to_numpy()
    dd = (px / px.cummax() - 1).to_numpy()         # same as regime.py (all-time running peak)
    return (vspike > RG.VSPIKE_GT) & (corr20 > RG.CORR20_GT) & (dd < dd_gate)


def corr20_proxy(df: pd.DataFrame) -> np.ndarray:
    """regime.py's 20-day correlation proxy: Var(index ret) / mean Var(stock ret)."""
    from atrade import regime as RG
    panel = RG._panel_closes(df["C"])
    r = np.log(df["C"] / df["C"].shift(1))
    sr = np.log(panel / panel.shift(1))
    v = r.rolling(RG.CORR_WIN).var() / sr.rolling(RG.CORR_WIN).var().mean(axis=1)
    return v.clip(0, 1).to_numpy()


def with_reentry(base: np.ndarray, flag: np.ndarray, hold: int | None) -> np.ndarray:
    """Base trend filter, but a capitulation flag forces the position IN.
    hold=None: stay in until the base filter itself turns on (and then follow it);
    hold=k: stay in for at least k days after the last flag, then return to the base filter."""
    n = len(base); w = base.copy(); last = -10 ** 9; forced = False
    for i in range(n):
        if flag[i]:
            last = i; forced = True
        if forced:
            if hold is None:
                if base[i] >= 1:
                    forced = False
                w[i] = 1.0
            else:
                if i - last < hold:
                    w[i] = 1.0
                else:
                    forced = False
    return w


def realized_vol(df: pd.DataFrame, lb: int) -> np.ndarray:
    r = np.log(df["C"] / df["C"].shift(1))
    return (r.rolling(lb, min_periods=lb).std() * np.sqrt(252)).to_numpy()


def sig_voltarget(df, lb, target, cap, band=0.10, gate=None):
    """Volatility targeting: weight = min(cap, target / realized vol), rebalanced only when the
    target moves by more than `band` (limits turnover). gate (0/1 array) multiplies the weight."""
    rv = realized_vol(df, lb)
    raw = np.where(np.isfinite(rv) & (rv > 0), np.minimum(cap, target / rv), 1.0)
    if gate is not None:
        raw = raw * gate
    w = np.empty(len(raw)); cur = raw[0]
    for i in range(len(raw)):
        if abs(raw[i] - cur) > band or (raw[i] == 0) != (cur == 0):
            cur = raw[i]
        w[i] = cur
    return w
