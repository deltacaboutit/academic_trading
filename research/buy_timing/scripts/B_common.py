"""Agent B (Institutional accumulation / buying pressure) -- shared helpers.

Run everything as modules from the repo root, e.g.
    python -m research.buy_timing.scripts.B_custom      (builds cache/B_custom.parquet once)

* Custom features are computed per stock from the same cleaned bars as the panel
  (panel.load_stock) and aligned to the panel's canonical row order. Every custom FEATURE uses data
  through the close of t only. Columns prefixed `lab_` are look-ahead LABELS used only for the
  descriptive event study / opportunity-capture measure, never inside a signal.
* summarize() condenses bt.evaluate() into one row per variant (Train + Validation only).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt, panel

AGENT = "B"
CUSTOM_PATH = bt.CACHE / "B_custom.parquet"
RES = bt.RESULTS / "B"
RES.mkdir(parents=True, exist_ok=True)
VARIANT_LOG = RES / "B_variants.csv"


# ----------------------------------------------------------------- custom features ----

def _custom_one(d: pd.DataFrame, sec: pd.DataFrame) -> pd.DataFrame:
    O, H, L, C, V = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    idx = d.index
    f = pd.DataFrame(index=idx)
    up, down = C > C.shift(1), C < C.shift(1)
    vm50 = V.rolling(50).mean()
    k = panel.SWING_K
    # confirmed swing highs (+-5 bars, known 5 bars later) -- mirror of the panel's swing lows
    is_sh = H == H.rolling(2 * k + 1, center=True).max()
    conf_h = H.where(is_sh).shift(k)
    last_sh = conf_h.ffill()
    f["dist_swing_high_atr"] = np.nan  # filled below once ATR known
    tr = pd.concat([H - L, (H - C.shift(1)).abs(), (L - C.shift(1)).abs()], axis=1).max(axis=1)
    atr = panel.wilder(tr, 14)
    f["dist_swing_high_atr"] = (C - last_sh) / atr
    # lower-low structure: latest confirmed swing low vs previous one (for divergence at lower lows)
    is_sl = L == L.rolling(2 * k + 1, center=True).min()
    conf_l = L.where(is_sl).shift(k)
    # value of the money-flow line (cum clv*V / vm50) at each confirmed swing low
    rng = H - L
    clv = ((C - L) - (H - C)) / rng
    ad = (clv * V).cumsum()
    obv = (np.sign(C.diff()).fillna(0) * V).cumsum()
    # A/D and OBV measured AT the swing-low bar (shifted k like the low itself) -> known at confirmation
    ad_at = ad.where(is_sl).shift(k)
    obv_at = obv.where(is_sl).shift(k)
    ev = conf_l.dropna()
    sl_last = conf_l.ffill()
    sl_prev = ev.shift(1).reindex(idx).ffill()
    ad_ev = ad_at.dropna()
    ad_last = ad_at.ffill()
    ad_prev = ad_ev.shift(1).reindex(idx).ffill()
    obv_ev = obv_at.dropna()
    obv_last = obv_at.ffill()
    obv_prev = obv_ev.shift(1).reindex(idx).ffill()
    lower_low = (sl_last < sl_prev)
    # divergence: price lower low but A/D (OBV) higher at the second low; scaled by 20*vm50
    f["ll_ad_div"] = np.where(lower_low & sl_prev.notna(), (ad_last - ad_prev) / (20 * vm50), np.nan)
    f["ll_obv_div"] = np.where(lower_low & sl_prev.notna(), (obv_last - obv_prev) / (20 * vm50), np.nan)
    # bars since the latest swing low was confirmed
    pos = pd.Series(np.arange(len(d)), index=idx, dtype=float)
    f["bars_since_sl_conf"] = pos - pos.where(conf_l.notna()).ffill()
    # up-day volume change (mirror of downvol_chg_20)
    vu = V.where(up)
    mul = vu.rolling(20, min_periods=4).mean()
    f["upvol_chg_20"] = np.log(mul / mul.shift(20))
    # down-day volume level relative to 50d mean volume (last 10 / 20 days)
    f["downvol_rel_10"] = V.where(down).rolling(10, min_periods=3).mean() / vm50
    f["upvol_rel_10"] = V.where(up).rolling(10, min_periods=3).mean() / vm50
    # selling climax: down close, volume >= 2.5x 50d mean (prior), true range >= 2 ATR (prior)
    vm50p = vm50.shift(1)
    atrp = atr.shift(1)
    clim = down & (V >= 2.5 * vm50p) & (tr >= 2.0 * atrp) & (C < C.rolling(20).mean())
    f["climax"] = clim.astype(float)
    cpos = pos.where(clim).ffill()
    f["bars_since_climax"] = pos - cpos
    clow = L.where(clim).ffill()
    f["above_climax_low"] = (L.rolling(1).min() >= 0)  # placeholder overwritten
    # lowest low since the climax (inclusive) vs the climax low: did price hold?
    grp = clim.cumsum()
    low_since = L.groupby(grp).cummin()
    f["held_climax_low"] = ((low_since >= clow * 0.999) & clow.notna()).astype(float)
    f.loc[clow.isna(), "held_climax_low"] = np.nan
    f = f.drop(columns=["above_climax_low"])
    # volatility at climax vs now
    lr = np.log(C).diff()
    rv10 = lr.rolling(10).std()
    rv_at_clim = rv10.where(clim).ffill()
    peak_rv_since = rv10.groupby(grp).cummax()
    f["rv10_vs_climax_peak"] = rv10 / peak_rv_since
    f.loc[clow.isna(), "rv10_vs_climax_peak"] = np.nan
    # range compression: 10-day mean true range / 60-day mean true range
    f["tr_ratio_10_60"] = tr.rolling(10).mean() / tr.rolling(60).mean()
    # breakouts / MA crosses
    f["brk_hi50"] = (C > H.shift(1).rolling(50).max()).astype(float)
    sma50 = C.rolling(50).mean()
    sma20 = C.rolling(20).mean()
    f["x_sma50"] = ((C > sma50) & (C.shift(1) <= sma50.shift(1))).astype(float)
    f["x_sma20"] = ((C > sma20) & (C.shift(1) <= sma20.shift(1))).astype(float)
    f["sma20_gt_50"] = (sma20 > sma50).astype(float)
    # relative-strength line vs sector at a 20-day high while price is not
    xC = sec["Close"].reindex(idx)
    rs = C / xC
    f["rs_at_hi20"] = (rs >= rs.rolling(20).max() * 0.999).astype(float)
    f["px_at_hi20"] = (C >= C.rolling(20).max() * 0.999).astype(float)
    # ---- look-ahead LABELS (event study / opportunity capture only) ----
    c = C.to_numpy()
    n = len(c)
    W = 60
    padl = np.concatenate([np.full(W, np.nan), c, np.full(W, np.nan)])
    win = np.lib.stride_tricks.sliding_window_view(padl, 2 * W + 1)[:n]
    with np.errstate(all="ignore"):
        mn = np.nanmin(win, axis=1)
    lab = (c <= mn) & (np.arange(n) >= W) & (np.arange(n) < n - W)
    f["lab_low60"] = lab.astype(float)
    padr = np.concatenate([c[1:], np.full(250, np.nan)])
    w2 = np.lib.stride_tricks.sliding_window_view(padr, 250)[:n]
    with np.errstate(all="ignore"):
        f["lab_fmax250"] = np.nanmax(w2, axis=1) / c - 1
    f.loc[f.index[-250:], "lab_fmax250"] = np.nan
    return f.astype("float32")


def build_custom():
    P = bt.load_panel(["tix", "sector"])
    uni = panel.stock_universe().set_index("ticker")
    parts = []
    secs = {}
    for tkr, g in P.groupby("ticker", observed=True, sort=False):
        d = panel.load_stock(str(tkr))
        etf = uni.loc[str(tkr), "sector_etf"] if str(tkr) in uni.index else "SPY"
        if not isinstance(etf, str):
            etf = "SPY"
        if etf not in secs:
            secs[etf] = panel.sector_series(etf) if etf != "SPY" else panel.load_etf("SPY")
        f = _custom_one(d, secs[etf])
        f = f.reindex(g["date"].to_numpy())
        assert len(f) == len(g)
        parts.append(f.reset_index(drop=True))
    out = pd.concat(parts, ignore_index=True)
    assert len(out) == len(P)
    out.to_parquet(CUSTOM_PATH)
    return out


def load_custom(cols=None) -> pd.DataFrame:
    return pd.read_parquet(CUSTOM_PATH, columns=cols)


# ----------------------------------------------------------------- helpers ----

def prev(s: pd.Series, tix: np.ndarray, k: int = 1) -> pd.Series:
    """Lag a panel-aligned column by k rows within each stock (NaN across ticker boundaries)."""
    a = s.shift(k)
    a[tix < k] = np.nan
    return a


def first_true(mask: np.ndarray, tix: np.ndarray) -> np.ndarray:
    """True on the first day of each run of True (within a stock)."""
    m = np.asarray(mask, bool)
    pm = np.roll(m, 1)
    pm[0] = False
    pm[tix == 0] = False
    return m & ~pm


SUMMARY_COLS = ["n", "alpha", "t_alpha", "alpha_dd", "t_alpha_dd", "ex_spy", "ex_sector", "hit",
                "mae", "mfe", "ttp_median", "too_early"]


def summarize(tab: pd.DataFrame, name: str) -> dict:
    row = {"variant": name}
    if not len(tab):
        return row
    for split in ("Train", "Validation"):
        s = split[:2]
        for h in (20, 60, 120):
            r = tab[(tab.split == split) & (tab.horizon == h)]
            if not len(r):
                continue
            r = r.iloc[0]
            for c in SUMMARY_COLS:
                if c in ("ttp_median", "too_early") and h != 60:
                    continue
                row[f"{s}_{c}_{h}"] = r[c]
    return row


def monthly_dd(S: pd.DataFrame) -> dict:
    """Equal-weight-by-month alpha_dd (the mean that t_alpha_dd tests), per split and horizon."""
    o = {}
    for h in (20, 60, 120):
        lab = bt._split_labels(S["date"], "uniform", h)
        ad = (S[f"fwd_ret_{h}"] - S[f"fwd_dbase_{h}"]).to_numpy(float)
        mon = S["date"].dt.to_period("M").to_numpy()
        for split in ("Train", "Validation"):
            k = (lab == split) & ~np.isnan(ad)
            if k.any():
                o[f"{split[:2]}_add_m_{h}"] = float(pd.Series(ad[k]).groupby(mon[k]).mean().mean())
    return o


def run(mask, name: str, hypothesis: str, note: str = "", log: bool = True, dedup: int = 20) -> dict:
    S = bt.signal_rows(mask, dedup)
    tab = bt._table(S, name, (20, 60, 120), bt.COST_RT, "uniform", False)
    row = summarize(tab, name)
    row.update(monthly_dd(S))
    row["hypothesis"] = hypothesis
    row["note"] = note
    if log:
        df = pd.DataFrame([row])
        if VARIANT_LOG.exists():
            old = pd.read_csv(VARIANT_LOG)
            old = old[old["variant"] != name]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(VARIANT_LOG, index=False, float_format="%.5f")
        seen = set(pd.read_csv(bt.REGISTRY)["experiment_id"]) if bt.REGISTRY.exists() else set()
        if name in seen:          # re-run of an already-logged variant (same definition): no new row
            return row
        bt.log_experiment(name, AGENT, hypothesis, 1, name, row.get("Tr_alpha_60", np.nan),
                          row.get("Va_alpha_60", np.nan), row.get("Va_t_alpha_60", np.nan), "variant",
                          f"alpha_dd60 Tr={row.get('Tr_alpha_dd_60', np.nan):.4f} (t {row.get('Tr_t_alpha_dd_60', np.nan):.2f}) "
                          f"Va={row.get('Va_alpha_dd_60', np.nan):.4f} (t {row.get('Va_t_alpha_dd_60', np.nan):.2f}); "
                          f"nTr={row.get('Tr_n_60', 0)}; {note}")
    return row


def short(row: dict) -> str:
    g = lambda k: row.get(k, np.nan)
    return (f"{row['variant']:<42s} nTr={g('Tr_n_60'):>6.0f} a60={g('Tr_alpha_60'):+.4f}({g('Tr_t_alpha_60'):+.1f}) "
            f"add60={g('Tr_alpha_dd_60'):+.4f} m={g('Tr_add_m_60'):+.4f}({g('Tr_t_alpha_dd_60'):+.1f}) m120={g('Tr_add_m_120'):+.4f}({g('Tr_t_alpha_dd_120'):+.1f}) "
            f"| Va n={g('Va_n_60'):>5.0f} add60={g('Va_alpha_dd_60'):+.4f} m={g('Va_add_m_60'):+.4f}({g('Va_t_alpha_dd_60'):+.1f}) "
            f"m120={g('Va_add_m_120'):+.4f}({g('Va_t_alpha_dd_120'):+.1f}) te={g('Tr_too_early_60'):.2f}")


if __name__ == "__main__":
    import time
    t = time.time()
    build_custom()
    print("built", CUSTOM_PATH, time.time() - t)
