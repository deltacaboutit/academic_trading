"""Shared CHAMPION BASELINE harness (research only - not imported by atrade/ or app.py).

Two jobs:
  1. Official baseline numbers for the Framework 7 rating ("the champion") against
     buy-and-hold, SPY, a 200-day SMA trend rule and 12-1 momentum.
  2. A re-usable evaluator so any challenger is scored with the SAME execution, costs,
     calendar splits, benchmarks and statistics.

    # step 1 (slow, ~25 min, resumable): daily ratings for every stock
    ATRADE_OFFLINE=1 python research/team/scripts/gen_ratings.py --workers 4
    # step 2: all baseline tables + self-check
    python research/team/scripts/baseline.py            # writes research/team/baseline/*.csv
    python research/team/scripts/baseline.py --selfcheck

Challenger API (from Python, repo root on sys.path):

    from research.team.scripts.baseline import Harness
    h = Harness()                                # loads prices, SPY, VIX, T-bill
    px = h.prices("AAPL")                        # DataFrame open/close (the cleaned prices the champion saw)
    pos = {"AAPL": my_series, ...}               # pd.Series by date, value in [0, 1] (or -1 = short, no borrow fee) DECIDED AT THAT CLOSE
    out = h.evaluate(pos, name="my_rule")        # dict of DataFrames (see Harness.evaluate)
    out["portfolio"]; out["per_stock"]; out["regimes"]; out["significance"]; out["wins"]

Conventions (BRIEFING section 5 / CLAUDE.md):
  * A position value on date t is decided from data up to the close of t and executed at
    the OPEN of t+1. On day d the position held overnight (decided at close d-2) earns the
    gap close[d-1] -> open[d]; the position decided at close d-1 earns open[d] -> close[d].
  * Cost: COST1 = cost_one_way + spread_one_way = 0.10% per unit of position traded,
    charged at the open (round trip 0.20%).
  * Cash earns 0 by default (cash="zero"); cash="tbill" credits the 3-month T-bill
    (FRED DTB3, research/raw_return_timing/data) on the uninvested fraction.
  * Sharpe/Sortino use returns in EXCESS of the T-bill in both cash modes.
  * Before the first decision the strategy is flat; buy-and-hold is "always 1", so it pays
    one entry cost on its first day only.
  * Splits are CALENDAR dates common to all stocks with a 20-trading-day purge: the 20
    trading days before each boundary are dropped from the EARLIER block (no tuning may
    use them; Test starts exactly on 2021-07-01).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("ATRADE_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atrade.config import DEFAULTS  # noqa: E402
from atrade.validation import holm_adjust  # noqa: E402

HERE = ROOT / "research/team/baseline"
RATINGS = HERE / "ratings"
COST1 = float(DEFAULTS["cost_one_way"]) + float(DEFAULTS["spread_one_way"])   # 0.10 % per unit
ETFS = {"SPY", "QQQ", "IWM", "XLB", "XLC", "XLE", "XLF", "XLG", "XLI", "XLK", "XLP", "XLRE", "XLU",
        "XLV", "XLY", "^VIX", "_VIX"}
BOUNDS = {"train_start": "2001-10-15", "valid_start": "2017-01-01", "test_start": "2021-07-01"}
PURGE = 20
SPLITS = ("Train", "Validation", "Test", "Test_post2021_10", "Full")
# Test_post2021_10: Test from 2021-11-01, after the engine's own per-stock Validation block ends for every
# full-history stock (validation.blocks rows 60-80 % end 2021-10-13..29) - see oos_map().
REGIMES = ("SPY>200d", "SPY<200d", "VIX<20", "VIX>=20", "2008", "2020", "2022")
MIN_DAYS = 252          # per-stock metrics need at least one year in the split


# ------------------------------------------------------------------ data ----

def _load_parquet_px(ticker: str) -> pd.DataFrame | None:
    p = RATINGS / f"{ticker}.parquet"
    if p.exists():
        d = pd.read_parquet(p, columns=["open", "close"])
    else:                                   # same cleaned prices the engine uses
        from atrade.research import prices
        df = prices(ticker)
        if df is None:
            return None
        d = pd.DataFrame({"open": df["Open"], "close": df["Close"]})
    d.index = pd.DatetimeIndex(d.index).normalize()
    return d.astype(float)


def load_rf(index: pd.DatetimeIndex) -> pd.Series:
    """Daily T-bill return; the rate known at close d-1 accrues over day d."""
    r = pd.read_csv(ROOT / "research/raw_return_timing/data/DTB3.csv", index_col=0, parse_dates=True).iloc[:, 0]
    r = pd.to_numeric(r, errors="coerce").ffill()
    r = r.reindex(r.index.union(index)).ffill().reindex(index).shift(1).bfill()
    return pd.Series((1 + r.to_numpy(float) / 100) ** (1 / 252) - 1, index=index)


def sma(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=w).mean().to_numpy()


# ------------------------------------------------------------ execution ----

def simulate(open_: np.ndarray, close: np.ndarray, pos: np.ndarray, rf: np.ndarray | None = None,
             cost1: float = COST1) -> dict:
    """Daily simple returns of following `pos` (decided at each close, traded next open).

    held_id[d] = pos[d-1] (bought/sold at open d), held_on[d] = pos[d-2] (held over the gap).
    r[d] = (1 + held_on*gap)(1 + held_id*intraday + cash*rf - cost*|held_id-held_on|) - 1.
    Day 0 has no return (nothing is held). NaN positions count as 0 (flat)."""
    n = len(close)
    p = np.nan_to_num(np.asarray(pos, float))
    held_id = np.zeros(n); held_id[1:] = p[:-1]
    held_on = np.zeros(n); held_on[2:] = p[:-2]
    gap = np.zeros(n); gap[1:] = open_[1:] / close[:-1] - 1
    intra = close / open_ - 1
    trade = np.abs(held_id - held_on)
    cash = 0.0 if rf is None else np.clip(1 - np.abs(held_id), 0, None) * rf
    r = (1 + held_on * gap) * (1 + held_id * intra + cash - cost1 * trade) - 1
    r[0] = 0.0
    return {"ret": r, "held": held_id, "trade": trade}


# -------------------------------------------------------------- metrics ----

def _trades(ret: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Compound return of each contiguous run of the same non-zero position within the slice."""
    on = held != 0
    if not on.any():
        return np.array([])
    start = on & ~(np.r_[False, on[:-1]] & (held == np.r_[np.nan, held[:-1]]))
    run_id = np.cumsum(start)[on]
    lr = np.log1p(ret[on])
    return np.expm1(np.bincount(run_id, weights=lr)[1:])


def metrics(ret: np.ndarray, rf: np.ndarray, held: np.ndarray | None = None,
            trade: np.ndarray | None = None) -> dict:
    ret = np.asarray(ret, float); n = len(ret)
    if n < 2:
        return {}
    yrs = n / 252
    eq = np.cumprod(1 + ret)
    cagr = eq[-1] ** (1 / yrs) - 1
    dd = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min())
    ex = ret - rf
    sd = ex.std(ddof=1)
    sharpe = ex.mean() / sd * np.sqrt(252) if sd > 0 else np.nan
    dn = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    sortino = ex.mean() / dn * np.sqrt(252) if dn > 0 else np.nan
    out = {"days": n, "CAGR": cagr, "vol": ret.std(ddof=1) * np.sqrt(252), "sharpe": sharpe, "sortino": sortino,
           "max_dd": dd, "calmar": cagr / abs(dd) if dd < 0 else np.nan, "total_return": eq[-1] - 1}
    if held is not None:
        tr = _trades(ret, held)
        out.update({"exposure": float((held != 0).mean()), "avg_position": float(held.mean()), "n_trades": len(tr),
                    "win_rate": float((tr > 0).mean()) if len(tr) else np.nan,
                    "profit_factor": float(tr[tr > 0].sum() / -tr[tr < 0].sum()) if (tr < 0).any() else np.nan})
    if trade is not None:
        out["turnover_per_yr"] = float(trade.sum() / yrs)
    return out


def nw_tstat(x: np.ndarray, lags: int | None = None) -> tuple[float, float, float]:
    """Newey-West (Bartlett) t-statistic of mean(x) = 0. Returns (mean, t, two-sided p)."""
    from scipy import stats
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 30:
        return np.nan, np.nan, np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    se = np.sqrt(v / n)
    t = x.mean() / se if se > 0 else np.nan
    return x.mean(), t, 2 * stats.t.sf(abs(t), n - 1) if np.isfinite(t) else np.nan


# -------------------------------------------------------------- harness ----

class Harness:
    def __init__(self, tickers: list[str] | None = None, bounds: dict = BOUNDS, purge: int = PURGE):
        if tickers is None:
            tickers = sorted(p.stem for p in RATINGS.glob("*.parquet"))
        self.tickers = list(tickers)
        self._px: dict[str, pd.DataFrame] = {}
        spy = self.prices("SPY")
        self.cal = spy.index                                  # master trading calendar
        self.rf = load_rf(self.cal)
        vix = pd.read_parquet(ROOT / "price_data/_VIX.parquet")["Close"]
        vix.index = pd.DatetimeIndex(vix.index).normalize()
        spy_c = spy["close"].to_numpy()
        # regime label for day d uses the state at close d-1 (known before day d starts)
        m200 = sma(spy_c, 200)
        st = pd.Series(np.where(np.isfinite(m200), (spy_c > m200).astype(float), np.nan), index=self.cal).shift(1)
        vprev = vix.reindex(self.cal).ffill(limit=5).shift(1)
        yr = self.cal.year
        self.regime_mask = {"SPY>200d": st.eq(1).to_numpy(), "SPY<200d": st.eq(0).to_numpy(),
                            "VIX<20": (vprev < 20).to_numpy(), "VIX>=20": (vprev >= 20).to_numpy(),
                            "2008": yr == 2008, "2020": yr == 2020, "2022": yr == 2022}
        self.split_dates = self._splits(bounds, purge)

    def _splits(self, b: dict, purge: int) -> dict:
        c = self.cal
        iv = c.searchsorted(pd.Timestamp(b["valid_start"])); it = c.searchsorted(pd.Timestamp(b["test_start"]))
        return {"Train": (c[0], c[iv - purge - 1]), "Validation": (c[iv], c[it - purge - 1]),
                "Test": (c[it], c[-1]), "Test_post2021_10": (c[c.searchsorted(pd.Timestamp("2021-11-01"))], c[-1]),
                "Full": (c[0], c[-1])}

    def prices(self, ticker: str) -> pd.DataFrame:
        if ticker not in self._px:
            d = _load_parquet_px(ticker)
            if d is None:
                raise KeyError(ticker)
            self._px[ticker] = d
        return self._px[ticker]

    # ---- benchmark positions (decided at each close, from data up to that close) ----
    @staticmethod
    def pos_buy_hold(px: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=px.index)

    @staticmethod
    def pos_sma(px: pd.DataFrame, w: int = 200) -> pd.Series:
        """Long when close > w-day SMA; long during the warm-up (same as buy-and-hold)."""
        c = px["close"].to_numpy(); m = sma(c, w)
        return pd.Series(np.where(np.isfinite(m), (c > m).astype(float), 1.0), index=px.index)

    @staticmethod
    def pos_mom_12_1(px: pd.DataFrame) -> pd.Series:
        """12-1 momentum, decided on month-end closes and held for the month: long when
        close[t-21]/close[t-252] - 1 > 0. Long during the warm-up (first 252 days)."""
        c = px["close"]
        sig = (c.shift(21) / c.shift(252) - 1)
        m = px.index.to_period("M"); me = np.r_[m[1:] != m[:-1], False]   # last day of data is not a month end
        dec = pd.Series(np.where(sig.notna(), (sig > 0).astype(float), 1.0), index=px.index).where(me)
        return dec.ffill().fillna(1.0)

    @staticmethod
    def pos_champion(rating: pd.Series, mode: str = "strict") -> pd.Series:
        """strict: long only while rating == +1 (Hold and Sell are flat) - matches how the
        engine back-tests the rating (validation.py:556 pos = rating, so 0 = no position;
        rating.py:107-109 a move to Hold closes the position), minus the short side.
        sticky: enter on +1, keep through Hold, exit on -1 (sensitivity check only).
        longshort: the rating as coded in validation.rating_performance (validation.py:556,
        pos = rating): +1 long, 0 flat, -1 SHORT with no borrow fee (comparison only)."""
        r = rating.astype(float)
        if mode == "longshort":
            return r.clip(-1, 1)
        if mode == "strict":
            return (r == 1).astype(float)
        st = r.replace(0, np.nan).ffill().fillna(-1)
        return (st == 1).astype(float)

    # ---- core ----
    def run_one(self, ticker: str, pos: pd.Series, cash: str = "zero") -> pd.DataFrame:
        px = self.prices(ticker)
        p = pos.reindex(px.index).astype(float).fillna(0.0).clip(-1, None).to_numpy()
        rf = self.rf.reindex(px.index).ffill().bfill().to_numpy()
        sim = simulate(px["open"].to_numpy(), px["close"].to_numpy(), p, rf if cash == "tbill" else None)
        return pd.DataFrame({"ret": sim["ret"], "held": sim["held"], "trade": sim["trade"], "rf": rf}, index=px.index)

    def _slice_metrics(self, df: pd.DataFrame, split: str) -> dict:
        a, b = self.split_dates[split]
        x = df.loc[a:b]
        if split != "Full" and len(x) and x.index[0] > a:      # late listing: skip the first (no-position) day
            x = x.iloc[1:]
        elif split == "Full":
            x = x.iloc[1:]
        if len(x) < MIN_DAYS:
            return {}
        return metrics(x["ret"].to_numpy(), x["rf"].to_numpy(), x["held"].to_numpy(), x["trade"].to_numpy())

    def evaluate(self, positions: dict[str, pd.Series], name: str = "challenger", cash: str = "zero",
                 benchmarks: bool = True, extra: dict[str, dict[str, pd.Series]] | None = None) -> dict:
        """Score a strategy given {ticker: position series decided at each close}.

        Returns dict of DataFrames:
          per_stock    one row per (ticker, strategy, split) with all metrics
          portfolio    equal-weight daily-rebalanced portfolios by split (strategy, EW buy-and-hold,
                       SPY buy-and-hold, EW SMA200, EW 12-1 momentum)
          regimes      the portfolios by market regime
          significance per-stock Test-split HAC t-test of daily (strategy - own buy-and-hold), Holm-adjusted
          wins         counts of stocks where the strategy beats own buy-and-hold on CAGR / Sharpe, per split
          daily        DataFrame of daily portfolio returns (columns = strategies)
        `extra` = more named strategies {name: {ticker: series}} scored alongside."""
        strategies: dict[str, dict[str, pd.Series]] = {name: positions}
        if extra:
            strategies.update(extra)
        tick = list(positions)
        if benchmarks:
            strategies["buy_hold"] = {t: self.pos_buy_hold(self.prices(t)) for t in tick}
            strategies["sma200"] = {t: self.pos_sma(self.prices(t)) for t in tick}
            strategies["mom_12_1"] = {t: self.pos_mom_12_1(self.prices(t)) for t in tick}
        rows, daily = [], {}
        for sname, pmap in strategies.items():
            rets = {}
            for t in tick:
                if t not in pmap:
                    continue
                df = self.run_one(t, pmap[t], cash)
                rets[t] = df["ret"].iloc[1:]                       # day 0 has no return
                for sp in SPLITS:
                    m = self._slice_metrics(df, sp)
                    if m:
                        rows.append({"ticker": t, "strategy": sname, "split": sp, **m})
            R = pd.DataFrame(rets).reindex(self.cal)
            stocks = [c for c in R.columns if c not in ETFS]
            daily[sname] = R[stocks].mean(axis=1, skipna=True)  # equal weight over stocks trading that day
            daily[sname + "__n"] = R[stocks].notna().sum(axis=1)
        spy_df = self.run_one("SPY", self.pos_buy_hold(self.prices("SPY")), cash)
        daily["SPY_buy_hold"] = spy_df["ret"].reindex(self.cal)
        D = pd.DataFrame(daily, index=self.cal).iloc[1:]
        per_stock = pd.DataFrame(rows)
        port_cols = [c for c in D.columns if not c.endswith("__n")]
        portfolio = self._portfolio_table(D, port_cols)
        regimes = self._regime_table(D, port_cols)
        out = {"per_stock": per_stock, "portfolio": portfolio, "regimes": regimes, "daily": D}
        if benchmarks:
            out["significance"] = self._significance(strategies[name], tick, cash)
            out["wins"] = self._wins(per_stock, name)
        return out

    def _portfolio_table(self, D: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        rows = []
        rf = self.rf.reindex(D.index).to_numpy()
        for sp in SPLITS:
            a, b = self.split_dates[sp]
            m = (D.index >= a) & (D.index <= b)
            for c in cols:
                x = D[c].to_numpy()[m]; ok = np.isfinite(x)
                rows.append({"split": sp, "strategy": c, "start": D.index[m][0].date(), "end": D.index[m][-1].date(),
                             **metrics(x[ok], rf[m][ok])})
        return pd.DataFrame(rows)

    def _regime_table(self, D: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        rows = []
        rf = self.rf.reindex(D.index).to_numpy()
        for rg in REGIMES:
            mask = pd.Series(self.regime_mask[rg], index=self.cal).reindex(D.index).fillna(False).to_numpy(bool)
            for c in cols:
                x = D[c].to_numpy()[mask]; ok = np.isfinite(x); x = x[ok]
                if len(x) < 20:
                    continue
                ex = x - rf[mask][ok]
                row = {"regime": rg, "strategy": c, "days": len(x),
                       "ann_return": float(np.expm1(np.log1p(x).mean() * 252)),
                       "ann_vol": float(x.std(ddof=1) * np.sqrt(252)),
                       "sharpe": float(ex.mean() / ex.std(ddof=1) * np.sqrt(252)) if ex.std() > 0 else np.nan,
                       "hit_rate_days": float((x > 0).mean())}
                if rg.isdigit():                              # a calendar year is contiguous: drawdown + total
                    eq = np.cumprod(1 + x)
                    row["total_return"] = float(eq[-1] - 1)
                    row["max_dd"] = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min())
                rows.append(row)
        return pd.DataFrame(rows)

    def _significance(self, pmap: dict[str, pd.Series], tick: list[str], cash: str, split: str = "Test") -> pd.DataFrame:
        a, b = self.split_dates[split]
        rows = []
        for t in tick:
            if t not in pmap:
                continue
            s = self.run_one(t, pmap[t], cash)["ret"].loc[a:b]
            h = self.run_one(t, self.pos_buy_hold(self.prices(t)), cash)["ret"].loc[a:b]
            if len(s) < MIN_DAYS:
                continue
            d = (s - h).to_numpy()[1:] if s.index[0] > a else (s - h).to_numpy()
            mu, tt, p = nw_tstat(d)
            rows.append({"ticker": t, "days": len(d), "mean_daily_diff": mu, "ann_diff": mu * 252, "t_hac": tt, "p_two_sided": p})
        df = pd.DataFrame(rows)
        if len(df):
            df["p_holm"] = holm_adjust(df["p_two_sided"].to_numpy())
            df["sig_better"] = (df["p_holm"] < 0.05) & (df["t_hac"] > 0)
            df["sig_worse"] = (df["p_holm"] < 0.05) & (df["t_hac"] < 0)
        return df

    @staticmethod
    def _wins(per_stock: pd.DataFrame, name: str) -> pd.DataFrame:
        rows = []
        stock = per_stock[~per_stock["ticker"].isin(ETFS)]
        for sp in SPLITS:
            a = stock[(stock.split == sp) & (stock.strategy == name)].set_index("ticker")
            b = stock[(stock.split == sp) & (stock.strategy == "buy_hold")].set_index("ticker")
            j = a.join(b, lsuffix="_s", rsuffix="_bh", how="inner")
            if not len(j):
                continue
            rows.append({"split": sp, "stocks": len(j),
                         "beats_bh_CAGR": int((j.CAGR_s > j.CAGR_bh).sum()),
                         "beats_bh_sharpe": int((j.sharpe_s > j.sharpe_bh).sum()),
                         "smaller_maxdd": int((j.max_dd_s > j.max_dd_bh).sum()),
                         "median_CAGR_diff": float((j.CAGR_s - j.CAGR_bh).median()),
                         "median_sharpe_diff": float((j.sharpe_s - j.sharpe_bh).median())})
        return pd.DataFrame(rows)


# ------------------------------------------------------------ champion ----

def champion_positions(h: Harness, mode: str = "strict", folder: Path = RATINGS) -> dict[str, pd.Series]:
    out = {}
    for t in h.tickers:
        p = folder / f"{t}.parquet"
        if p.exists():
            r = pd.read_parquet(p, columns=["rating"])["rating"]
            r.index = pd.DatetimeIndex(r.index).normalize()
            out[t] = h.pos_champion(r, mode)
    return out


def selfcheck(h: Harness | None = None, tickers=("AAPL", "SPY")) -> None:
    """1) always-long == buy-and-hold close-to-close compounding (after the entry day);
       2) always-flat == 0 (cash=zero) and == T-bill (cash=tbill);
       3) a position known only at the close cannot earn that day's return (no look-ahead):
          shifting a perfect-foresight signal by one day must destroy its edge."""
    h = h or Harness(tickers=list(tickers))
    for t in tickers:
        px = h.prices(t)
        df = h.run_one(t, h.pos_buy_hold(px))
        c = px["close"].to_numpy()
        expect = c[2:] / c[1:-1] - 1
        assert np.allclose(df["ret"].to_numpy()[2:], expect, atol=1e-12), "always-long != buy-and-hold"
        flat = h.run_one(t, pd.Series(0.0, index=px.index))
        assert np.allclose(flat["ret"], 0.0)
        flat_tb = h.run_one(t, pd.Series(0.0, index=px.index), cash="tbill")
        assert np.allclose(flat_tb["ret"].to_numpy()[1:], flat_tb["rf"].to_numpy()[1:])
        # perfect foresight of TOMORROW's close-to-close known at today's close -> large edge,
        # but a signal of TODAY's return (only known at today's close) must not help.
        nxt = pd.Series((np.r_[c[1:] / c[:-1], np.nan] > 1).astype(float), index=px.index)   # cheats
        today = pd.Series((np.r_[np.nan, c[1:] / c[:-1]] > 1).astype(float), index=px.index)  # legal
        cheat = h.run_one(t, nxt)["ret"].mean(); legal = h.run_one(t, today)["ret"].mean()
        assert cheat > legal, "look-ahead sanity failed"
        ev = h.evaluate({t: h.pos_buy_hold(px)}, name="always_long")
        ps = ev["per_stock"]
        a = ps[(ps.strategy == "always_long") & (ps.split == "Test")]["CAGR"].iloc[0]
        b = ps[(ps.strategy == "buy_hold") & (ps.split == "Test")]["CAGR"].iloc[0]
        assert a == b, "always_long != buy_hold in evaluate()"
    print("selfcheck OK:", ", ".join(tickers))



def oos_map(h: Harness, folder: Path = RATINGS) -> pd.DataFrame:
    """What part of each stock's history the optional fitted pieces have seen.

    validation.blocks (validation.py:39-42) splits EACH stock by its own row count:
    Training = first 60 %, Validation = next 20 %, Final test = last 20 %.
      * select_passed_rules (analysis.py:59-91, used only when only_passed_rules=True)
        picks rules on the Validation block -> it has seen rows [60 %, 80 %).
      * results/tuned_weights.json (used only when use_tuned_weights=True) says it was
        "chosen_on: training block (first 60%) of all stocks" (the older per-stock fraction
        split) -> it has seen rows [0, 60 %) of every stock, as of the 2026-10-31 data.
    """
    ts = pd.Timestamp(BOUNDS["test_start"])
    rows = []
    for t in h.tickers:
        idx = pd.read_parquet(folder / f"{t}.parquet", columns=["rating"]).index
        n = len(idx); a = int(n * 0.6); b = int(n * 0.8)
        test_days = (idx >= ts).sum()
        rows.append({"ticker": t, "first": idx[0].date(), "last": idx[-1].date(), "rows": n,
                     "valid_start": idx[a].date(), "final_test_start": idx[b].date(),
                     "train60_end": idx[a - 1].date(),
                     "test_days": int(test_days),
                     "test_days_seen_by_rule_selection": int(((idx >= ts) & (np.arange(n) < b)).sum()),
                     "test_days_seen_by_tuned_weights": int(((idx >= ts) & (np.arange(n) < a)).sum())})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()
    h = Harness()
    selfcheck(h)
    if a.selfcheck:
        return
    out = Path(a.out)
    om = oos_map(h); om.to_csv(out / "oos_map.csv", index=False)
    strict = champion_positions(h, "strict")
    extra = {"champion_sticky": champion_positions(h, "sticky"),
             "champion_longshort": champion_positions(h, "longshort")}
    passed_dir = HERE / "ratings_passed"
    if passed_dir.exists() and len(list(passed_dir.glob("*.parquet"))) >= 0.95 * len(strict):
        extra["champion_passed_tuned"] = champion_positions(h, "strict", passed_dir)
    for cash in ("zero", "tbill"):
        ev = h.evaluate(strict, name="champion", cash=cash, extra=extra)
        sfx = "" if cash == "zero" else "_tbill"
        ev["portfolio"].to_csv(out / f"portfolio{sfx}.csv", index=False)
        ev["regimes"].to_csv(out / f"regimes{sfx}.csv", index=False)
        ev["per_stock"].to_csv(out / f"per_stock{sfx}.csv", index=False)
        ev["significance"].to_csv(out / f"significance{sfx}.csv", index=False)
        ev["wins"].to_csv(out / f"wins{sfx}.csv", index=False)
        # wins + significance for the extra champion variants and benchmarks too
        rows = []
        for nm in ["champion"] + list(extra) + ["sma200", "mom_12_1"]:
            w = Harness._wins(ev["per_stock"], nm); w.insert(0, "strategy", nm); rows.append(w)
        pd.concat(rows).to_csv(out / f"wins_all{sfx}.csv", index=False)
        sig_rows = []
        pm = {**{"champion": strict}, **extra}
        for nm in list(extra) + ["sma200", "mom_12_1"]:
            src = pm.get(nm) or ({t: h.pos_sma(h.prices(t)) for t in strict} if nm == "sma200"
                                 else {t: h.pos_mom_12_1(h.prices(t)) for t in strict})
            sg = h._significance(src, list(src), cash)
            sig_rows.append({"strategy": nm, "stocks": len(sg), "sig_better": int(sg.sig_better.sum()),
                             "sig_worse": int(sg.sig_worse.sum()), "median_ann_diff": float(sg.ann_diff.median())})
        sg = ev["significance"]
        sig_rows.insert(0, {"strategy": "champion", "stocks": len(sg), "sig_better": int(sg.sig_better.sum()),
                            "sig_worse": int(sg.sig_worse.sum()), "median_ann_diff": float(sg.ann_diff.median())})
        pd.DataFrame(sig_rows).to_csv(out / f"significance_summary{sfx}.csv", index=False)
        ev["daily"].to_parquet(out / f"daily_portfolio{sfx}.parquet")
        print(f"--- cash={cash}")
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(ev["portfolio"][ev["portfolio"].split == "Test"][["strategy", "CAGR", "sharpe", "max_dd", "calmar", "exposure" if "exposure" in ev["portfolio"] else "vol"]].round(4))
            print(ev["wins"])
    pd.DataFrame([{**{"split": k}, "start": v[0].date(), "end": v[1].date()} for k, v in h.split_dates.items()]).to_csv(out / "splits.csv", index=False)


if __name__ == "__main__":
    main()
