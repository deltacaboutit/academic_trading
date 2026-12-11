"""Agent 7 (Regime Specialist) - causal regime labels + strategy performance by regime.

RESEARCH ONLY. Not imported by atrade/ or app.py. Writes:
  research/team/regime_labels.csv            daily causal labels (for the team)
  research/team/scripts/a07_out/*.csv        result tables used in 07_regime_specialist.md

Conventions (BRIEFING section 5):
  * Every label on day t uses data up to the close of t only (rolling / running windows).
    The ONE exception is `episode` / `episode_phase`: a hindsight calendar of named
    stress episodes, for REPORTING only - never use it as a feature or a signal.
  * Strategies decide at close t, trade at open t+1 (research/raw_return_timing/engine.py:
    overnight leg earned by the old position), 0.10% per unit traded, cash earns the
    3-month T-bill (FRED DTB3, forward-filled, lagged a day).
  * A day's return is attributed to the regime label known at the PREVIOUS close (t-1),
    i.e. the regime an investor could have seen before that day's open.

Run:  ATRADE_OFFLINE=1 python research/team/scripts/a07_regimes.py   (~1 min, 1 core)
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "raw_return_timing"))
import engine as E  # noqa: E402  (research engine of the raw-return timing study)

OUT = Path(__file__).resolve().parent / "a07_out"
OUT.mkdir(exist_ok=True)
TEAM = ROOT / "research" / "team"
PRICE = ROOT / "price_data"

SPLITS = {"Train": ("2001-10-01", "2016-12-31"), "Validation": ("2017-01-01", "2021-06-30"),
          "Test": ("2021-07-01", "2099-12-31")}
PURGE = 20

# Hindsight calendar of named stress episodes: (name, approx. S&P 500 peak, trough).
# The exact SPY adjusted-close peak/trough INSIDE a +/-15-day window is located from the data.
EPISODES = [
    ("2002 bear", "2002-03-19", "2002-10-09"),
    ("2008-09 GFC", "2007-10-09", "2009-03-09"),
    ("2011 euro/US downgrade", "2011-04-29", "2011-10-03"),
    ("2015-16 China/oil", "2015-05-21", "2016-02-11"),
    ("2018 Q4", "2018-09-20", "2018-12-24"),
    ("2020 Covid", "2020-02-19", "2020-03-23"),
    ("2022 bear", "2022-01-03", "2022-10-12"),
    ("2025 April tariffs", "2025-02-19", "2025-04-08"),
]
RECOVERY_DAYS = 126   # ~6 months after the trough is called the "recovery" phase


# ---------------------------------------------------------------- data -----

def load_panel_closes(index: pd.DatetimeIndex) -> pd.DataFrame:
    """All stock closes (no '_' indices, no SPY) aligned to `index` - same as atrade/regime.py."""
    cols = {}
    for f in sorted(glob.glob(str(PRICE / "*.parquet"))):
        tk = os.path.basename(f)[:-8]
        if tk.startswith("_") or tk == "SPY":
            continue
        s = pd.read_parquet(f, columns=["Close"])["Close"]
        s.index = pd.to_datetime(s.index).normalize()
        cols[tk] = s[~s.index.duplicated(keep="last")]
    return pd.DataFrame(cols).reindex(index)


def rolling_pct_rank(x: pd.Series, win: int, minp: int) -> pd.Series:
    """Percentile of today's value within the trailing window ending today (causal)."""
    return x.rolling(win, min_periods=minp).rank(pct=True)


# ---------------------------------------------------------------- labels ---

def build_labels(df: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    C = df["C"]; vix = df["vix"]
    L = pd.DataFrame(index=df.index)
    L["spy_close"] = C
    L["vix"] = vix
    # 1. trend: SPY vs its 200-day simple moving average
    sma200 = C.rolling(200, min_periods=200).mean()
    L["sma200"] = sma200
    L["trend"] = np.where(sma200.isna(), np.nan, np.where(C > sma200, 1.0, 0.0))
    L["trend_label"] = pd.Series(L["trend"]).map({1.0: "bull", 0.0: "bear"})
    # 2. volatility: VIX percentile within the trailing 3 years (756 days, at least 1 year)
    L["vix_pctile"] = rolling_pct_rank(vix, 756, 252)
    L["vol_label"] = pd.cut(L["vix_pctile"], [0, 1 / 3, 2 / 3, 1.0001], labels=["low", "mid", "high"]).astype(object)
    L["vix_level_label"] = pd.cut(vix, [0, 15, 25, 1000], labels=["<15", "15-25", ">25"]).astype(object)
    # 3. drawdown from the running peak since the data starts (2001-10-29, NOT the 2000 peak)
    L["drawdown"] = C / C.cummax() - 1
    L["dd_label"] = pd.cut(L["drawdown"], [-1, -0.20, -0.10, -0.05, 0.0001],
                           labels=["bear(<-20%)", "correction(-10..-20%)", "pullback(-5..-10%)", "near-high(>-5%)"]).astype(object)
    # combined trend x vol
    comb = L["trend_label"].astype(str) + "/" + np.where(L["vol_label"].astype(str) == "high", "high-vol", "normal-vol")
    L["trend_vol"] = np.where(L["trend"].isna() | L["vix_pctile"].isna(), np.nan, comb)
    # 4. Phase-3 stress as computed by atrade/regime.py (replicated formula, same constants)
    r = np.log(C / C.shift(1))
    sr = np.log(panel / panel.shift(1))
    L["corr20"] = (r.rolling(20).var() / sr.rolling(20).var().mean(axis=1)).clip(0, 1)
    L["corr60"] = (r.rolling(60).var() / sr.rolling(60).var().mean(axis=1)).clip(0, 1)
    L["vspike"] = vix / vix.rolling(50).mean()
    L["p3_stress"] = ((L["vspike"] > 1.15) & (L["corr20"] > 0.22)).astype(float)       # atrade/regime.py:100
    L["p3_stress_corr60"] = ((L["vspike"] > 1.15) & (L["corr60"] > 0.22)).astype(float)  # as tuned (json corr_win=60)
    L["p3_bottom_major"] = ((L["vspike"] > 1.3) & (L["corr20"] > 0.26) & (L["drawdown"] < -0.18)).astype(float)
    L["vix_above_ma20"] = (vix > vix.rolling(20).mean()).astype(float)                   # REGIME_OVERLAY half-rule
    # 5. hindsight episode calendar (REPORTING ONLY)
    L["episode"] = ""; L["episode_phase"] = ""
    for name, pk, tr in EPISODES:
        pk_i = locate(C, pk, "max"); tr_i = locate(C, tr, "min")
        L.iloc[pk_i:tr_i + 1, L.columns.get_loc("episode")] = name
        L.iloc[pk_i:tr_i + 1, L.columns.get_loc("episode_phase")] = "decline"
        end = min(tr_i + 1 + RECOVERY_DAYS, len(L))
        L.iloc[tr_i + 1:end, L.columns.get_loc("episode")] = name
        L.iloc[tr_i + 1:end, L.columns.get_loc("episode_phase")] = "recovery"
    for c in ("vix_pctile", "drawdown", "corr20", "corr60", "vspike", "sma200"):
        L[c] = L[c].round(5)
    return L


def locate(C: pd.Series, date: str, how: str) -> int:
    d = pd.Timestamp(date)
    w = C[(C.index >= d - pd.Timedelta(days=21)) & (C.index <= d + pd.Timedelta(days=21))]
    lab = w.idxmax() if how == "max" else w.idxmin()
    return int(C.index.get_loc(lab))


# ------------------------------------------------------------ strategies ---

def mom_12_1(C: np.ndarray, index) -> np.ndarray:
    """Time-series 12-1 momentum: at each month end, in if the return from 252 to 21 days
    ago is positive; held to the next month end. Fully invested until enough history."""
    me = E.month_end_mask(index)
    s = pd.Series(C)
    m = (s.shift(21) / s.shift(252) - 1).to_numpy()
    dec = np.full(len(C), np.nan)
    dec[me] = np.where(np.isfinite(m[me]), (m[me] > 0).astype(float), 1.0)
    return E.hold_monthly(dec, me)


def banded(w: np.ndarray, band: float = 0.10) -> np.ndarray:
    out = np.empty_like(w); cur = w[0]
    for i, x in enumerate(w):
        if abs(x - cur) >= band or x in (0.0, 1.0) and x != cur:
            cur = x
        out[i] = cur
    return out


def strategies(df: pd.DataFrame, L: pd.DataFrame) -> dict:
    C = df["C"].to_numpy(float)
    vix = df["vix"].to_numpy(float)
    n = len(C)
    w = {}
    w["Buy & hold SPY"] = np.ones(n)
    w["SMA200 filter"] = E.sig_sma(C, 200)
    w["12-1 momentum (TS)"] = mom_12_1(C, df.index)
    w["VIX>20d MA -> cash"] = np.where(np.isfinite(L["vix_above_ma20"]), 1 - L["vix_above_ma20"].to_numpy(), 1.0)
    w["Phase-3 stress -> cash"] = 1 - L["p3_stress"].to_numpy()
    # risk dial: unlevered exposure scaled by VIX so that ~15% implied vol = fully invested
    dial = np.clip(15.0 / np.where(np.isfinite(vix), vix, 15.0), 0.0, 1.0)
    w["VIX risk dial (15/VIX, cap 1)"] = banded(np.round(dial, 2))
    # half-size (not cash) when the trend is down AND vol is in its top tercile
    hv = ((L["trend"] == 0) & (L["vol_label"] == "high")).to_numpy()
    w["Half size in bear/high-vol"] = np.where(hv, 0.5, 1.0)
    return w


# ------------------------------------------------------------ statistics ---

def nw_tstat(x: np.ndarray, lags: int) -> float:
    x = x[np.isfinite(x)]; n = len(x)
    if n < lags + 5:
        return np.nan
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(v / n)) if v > 0 else np.nan


def split_mask(index, name, purge=PURGE):
    a, b = SPLITS[name]
    m = (index >= pd.Timestamp(a)) & (index <= pd.Timestamp(b))
    pos = np.where(m)[0]
    keep = np.zeros(len(index), bool)
    lo = pos[0] + (purge if name != "Train" else 0)
    hi = pos[-1] - (purge if name != "Test" else 0)
    keep[lo:hi + 1] = True
    return keep


def main():
    df = E.market_frame("SPY")
    df = df[df["vix"].notna()]                      # VIX on disk ends earlier than SPY
    df = df[df.index >= "2001-10-29"]
    panel = load_panel_closes(df.index)
    L = build_labels(df, panel)
    L.to_csv(TEAM / "regime_labels.csv", index_label="date")

    W = strategies(df, L)
    res = {k: E.run(df, v) for k, v in W.items()}
    rf = df["rf"].to_numpy(float)
    idx = df.index

    # --- headline stats by split
    rows = []
    for per in ["Full"] + list(SPLITS):
        m = np.ones(len(idx), bool) if per == "Full" else split_mask(idx, per)
        for k, r in res.items():
            st = E.stats(r["ret"][m], rf[m], r["w_eq"][m], r["trade"][m], r["cost"][m])
            st.update(period=per, strategy=k, start=idx[m][0].date(), end=idx[m][-1].date())
            st["calmar"] = st["CAGR"] / abs(st["max_dd"]) if st["max_dd"] < 0 else np.nan
            rows.append(st)
    head = pd.DataFrame(rows)
    head.to_csv(OUT / "headline_by_split.csv", index=False)

    # --- performance by regime (label known at previous close)
    by = []
    for lab in ["trend_label", "vol_label", "vix_level_label", "dd_label", "trend_vol", "p3_stress"]:
        g = L[lab].shift(1)
        for per in ["Full", "Test"]:
            m0 = np.ones(len(idx), bool) if per == "Full" else split_mask(idx, "Test")
            for val in sorted(g.dropna().unique(), key=str):
                if str(val) in ("nan", ""):
                    continue
                m = m0 & (g == val).to_numpy()
                if m.sum() < 20:
                    continue
                spy = res["Buy & hold SPY"]["ret"][m]
                for k, r in res.items():
                    x = r["ret"][m]
                    by.append(dict(label=lab, regime=val, period=per, strategy=k, days=int(m.sum()),
                                   share_days=m.sum() / m0.sum(),
                                   ann_ret=x.mean() * 252, ann_vol=x.std(ddof=1) * np.sqrt(252),
                                   sharpe=(x - rf[m]).mean() / x.std(ddof=1) * np.sqrt(252) if x.std() > 0 else np.nan,
                                   exposure=r["w_eq"][np.where(m)[0] - 1].mean(),
                                   log_contrib_per_yr=np.log1p(x).sum() / (m0.sum() / 252),
                                   minus_spy_per_yr=(np.log1p(x).sum() - np.log1p(spy).sum()) / (m0.sum() / 252)))
    bydf = pd.DataFrame(by)
    bydf.to_csv(OUT / "perf_by_regime.csv", index=False)

    # --- forward SPY returns / volatility by regime (overlapping, HAC t-stats)
    C = df["C"]; logr = np.log(C / C.shift(1))
    fwd20 = np.log(C.shift(-20) / C)
    fwdvol20 = logr[::-1].rolling(20).std()[::-1].shift(-1) * np.sqrt(252)   # vol over t+1..t+20
    trvol20 = logr.rolling(20).std() * np.sqrt(252)
    fw = []
    for lab in ["trend_label", "vol_label", "dd_label", "trend_vol", "p3_stress", "p3_bottom_major"]:
        for per in ["Full", "Train", "Test"]:
            m0 = np.ones(len(idx), bool) if per == "Full" else split_mask(idx, per)
            for val in sorted(L[lab].dropna().unique(), key=str):
                m = m0 & (L[lab] == val).to_numpy()
                if m.sum() < 20:
                    continue
                f = fwd20[m].to_numpy()
                fw.append(dict(label=lab, regime=val, period=per, days=int(m.sum()),
                               fwd20_mean=np.nanmean(f), fwd20_hac_t=nw_tstat(f, 20),
                               fwd20_neg_share=np.nanmean(f[np.isfinite(f)] < 0),
                               fwd_vol20=np.nanmean(fwdvol20[m]), trail_vol20=np.nanmean(trvol20[m])))
    pd.DataFrame(fw).to_csv(OUT / "forward_by_regime.csv", index=False)
    vol_pred = dict(
        corr_trailvol_fwdvol=float(pd.concat([trvol20, fwdvol20], axis=1).dropna().corr().iloc[0, 1]),
        corr_vix_fwdvol=float(pd.concat([df["vix"], fwdvol20], axis=1).dropna().corr().iloc[0, 1]),
        corr_vix_fwd20ret=float(pd.concat([df["vix"], fwd20], axis=1).dropna().corr().iloc[0, 1]),
        corr_trend_fwd20ret=float(pd.concat([L["trend"], fwd20], axis=1).dropna().corr().iloc[0, 1]))
    pd.Series(vol_pred).to_csv(OUT / "vol_vs_return_predictability.csv")

    # --- persistence / transition probabilities
    tr_rows = []
    for lab in ["trend_label", "vol_label", "dd_label", "trend_vol", "p3_stress"]:
        s = L[lab].dropna().astype(str)
        s = s[s != "nan"]
        nxt = s.shift(-1)
        tab = pd.crosstab(s[:-1], nxt[:-1], normalize="index")
        runs = (s != s.shift()).cumsum()
        spell = s.groupby(runs).agg(["first", "size"])
        for a in tab.index:
            sp = spell[spell["first"] == a]["size"]
            d = dict(label=lab, from_state=a, p_stay=tab.loc[a, a] if a in tab.columns else np.nan,
                     n_spells=len(sp), mean_spell_days=sp.mean(), median_spell_days=sp.median(),
                     spells_le_5d=(sp <= 5).mean())
            for b in tab.columns:
                d[f"to_{b}"] = tab.loc[a, b]
            tr_rows.append(d)
    pd.DataFrame(tr_rows).to_csv(OUT / "transitions.csv", index=False)
    # monthly (21-day) persistence for trend_vol
    s = L["trend_vol"].dropna().astype(str); s = s[s != "nan"]
    pd.crosstab(s, s.shift(-21), normalize="index").to_csv(OUT / "trend_vol_21d_transition.csv")

    # --- best / worst days by regime (label at t-1)
    spyr = pd.Series(res["Buy & hold SPY"]["ret"], index=idx)
    bw = []
    for lab in ["trend_label", "vol_label", "p3_stress", "trend_vol"]:
        g = L[lab].shift(1)
        for kind, sel in (("best20", spyr.nlargest(20).index), ("worst20", spyr.nsmallest(20).index),
                          ("best100", spyr.nlargest(100).index), ("worst100", spyr.nsmallest(100).index)):
            vc = g.loc[sel].astype(str).value_counts(normalize=True)
            for k, v in vc.items():
                bw.append(dict(label=lab, set=kind, regime=k, share=v,
                               base_share=(g.astype(str) == k).mean()))
    pd.DataFrame(bw).to_csv(OUT / "best_worst_days_by_regime.csv", index=False)

    # --- episodes: decline vs recovery
    ep = []
    for name, _, _ in EPISODES:
        for ph in ("decline", "recovery"):
            m = ((L["episode"] == name) & (L["episode_phase"] == ph)).to_numpy()
            if not m.any():
                continue
            row = dict(episode=name, phase=ph, start=idx[m][0].date(), end=idx[m][-1].date(), days=int(m.sum()),
                       p3_stress_share=L["p3_stress"].shift(1)[m].mean(),
                       below_sma200_share=(L["trend"].shift(1)[m] == 0).mean(),
                       vix_high_share=(L["vol_label"].shift(1)[m] == "high").mean())
            for k, r in res.items():
                row[k] = np.prod(1 + r["ret"][m]) - 1
                row[f"exp|{k}"] = r["w_eq"][np.where(m)[0] - 1].mean()
            ep.append(row)
    pd.DataFrame(ep).to_csv(OUT / "episodes.csv", index=False)

    # --- 40-stock sample: per-stock SMA200 / 12-1 vs own buy-and-hold, by MARKET regime
    rng = np.random.default_rng(7)
    etfs = {"QQQ", "IWM", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"}
    full = [c for c in panel.columns if c not in etfs and panel[c].first_valid_index() is not None
            and panel[c].first_valid_index() <= pd.Timestamp("2002-01-31")]
    sample = sorted(rng.choice(sorted(full), 40, replace=False))
    stk = {"own B&H": [], "own SMA200": [], "own 12-1": []}
    for tk in sample:
        d = E.load_px(tk).reindex(idx)
        sdf = pd.DataFrame({"O": d["Open"], "C": d["Close"], "rf": df["rf"]}).dropna(subset=["O", "C"])
        Cs = sdf["C"].to_numpy(float)
        for nm, wv in (("own B&H", np.ones(len(Cs))), ("own SMA200", E.sig_sma(Cs, 200)),
                       ("own 12-1", mom_12_1(Cs, sdf.index))):
            stk[nm].append(pd.Series(E.run(sdf, wv)["ret"], index=sdf.index))
    ew = {k: pd.concat(v, axis=1).reindex(idx).mean(axis=1).fillna(0).to_numpy() for k, v in stk.items()}
    srows = []
    for per in ["Full"] + list(SPLITS):
        m = np.ones(len(idx), bool) if per == "Full" else split_mask(idx, per)
        for k, x in ew.items():
            st = E.stats(x[m], rf[m]); st.update(period=per, strategy=k)
            srows.append(st)
    g = L["trend_vol"].shift(1)
    for val in sorted(g.dropna().unique(), key=str):
        if str(val) == "nan":
            continue
        m = (g == val).to_numpy()
        for k, x in ew.items():
            srows.append(dict(period=f"regime:{val}", strategy=k, CAGR=x[m].mean() * 252,
                              vol=x[m].std(ddof=1) * np.sqrt(252), days=int(m.sum())))
    pd.DataFrame(srows).to_csv(OUT / "stock_sample_40.csv", index=False)
    pd.Series(sample).to_csv(OUT / "stock_sample_40_tickers.csv", index=False)

    # --- champion ratings if Agent 6 has produced them
    rat = sorted(glob.glob(str(TEAM / "baseline" / "ratings" / "*.parquet")))
    with open(OUT / "champion_status.txt", "w") as fh:
        fh.write(f"champion rating files found: {len(rat)}\n")
    print("labels:", L.shape, L.index[0].date(), "->", L.index[-1].date())
    print(head[head.period.isin(["Full", "Test"])][["period", "strategy", "CAGR", "max_dd", "sharpe", "pct_days_invested"]]
          .round(3).to_string())
    print(pd.Series(vol_pred).round(3))


if __name__ == "__main__":
    main()
