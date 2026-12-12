"""Agent D shared helpers: vehicles (generic bottom candidates), regime buckets, and a scorer that
uses the harness (bt._outcomes, bt._dedup, bt._split_labels, bt._metrics) with regime groupings."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from research.buy_timing.lib import bt

BT = Path(bt.BT_DIR)
OUT = BT / "results" / "D"
OUT.mkdir(parents=True, exist_ok=True)


def dates() -> pd.DataFrame:
    return pd.read_parquet(BT / "cache" / "D_dates.parquet")


def vehicles() -> dict:
    """Generic bottom candidates (boolean arrays aligned to the panel)."""
    P = bt.load_panel(["tix", "dd_60", "dd_252", "rsi_2", "brk_hi10"])
    first = P["tix"].to_numpy() == 0
    pdd60 = P["dd_60"].shift(1).to_numpy().copy(); pdd60[first] = np.nan
    pdd252 = P["dd_252"].shift(1).to_numpy().copy(); pdd252[first] = np.nan
    pbrk = P["brk_hi10"].shift(1).to_numpy().copy(); pbrk[first] = np.nan
    dd60 = P["dd_60"].to_numpy()
    v = {
        "V0_every_day": np.ones(len(P), bool),
        "V1_decline15_60dhigh": (dd60 <= -0.15) & (pdd60 > -0.15),
        "V2_rsi2lt10_dd60lt10": (P["rsi_2"].to_numpy() < 10) & (dd60 < -0.10),
        "V3_confirmed_reversal": (pdd252 <= -0.15) & (P["brk_hi10"].to_numpy() > 0.5) & (pbrk < 0.5),
    }
    del P
    return v


def champion_mask() -> np.ndarray:
    ev = pd.read_csv(BT.parent / "team" / "baseline" / "buy_horizons" / "buy_events.csv",
                     usecols=["ticker", "signal_date"])
    return bt._to_mask(pd.DataFrame({"date": ev["signal_date"], "ticker": ev["ticker"]}))


_EXTRA = {}


def extras() -> pd.DataFrame:
    """Diagnostics aligned to bt._outcomes() rows: market-timing component and depth-matched
    excess over SPY (removes within-year market timing from alpha_dd)."""
    if "x" in _EXTRA:
        return _EXTRA["x"]
    out = bt._outcomes()
    year = out["date"].dt.year
    bucket = pd.cut(out["dd_252"], bt.DD_BUCKETS, labels=False)
    X = pd.DataFrame(index=out.index)
    d = out.drop_duplicates("date")[["date"] + [f"fwd_spy_{h}" for h in bt.HORIZONS]]
    for h in (20, 60, 120):
        ym = d.groupby(d["date"].dt.year)[f"fwd_spy_{h}"].transform("mean")
        m = pd.Series((d[f"fwd_spy_{h}"] - ym).to_numpy(), index=d["date"].to_numpy())
        X[f"mkt_{h}"] = out["date"].map(m).to_numpy(np.float32)
        ex = (out[f"fwd_ret_{h}"] - out[f"fwd_spy_{h}"])
        X[f"dbx_{h}"] = ex.groupby([year, bucket]).transform("mean").astype("float32")
        # market component vs the ALL-DAYS mean of the same split (no same-year selection bias)
        sp = pd.Series(np.where(d["date"] < "2017-01-01", 0, np.where(d["date"] < "2021-07-01", 1, 2)), index=d.index)
        smean = d[f"fwd_spy_{h}"].groupby(sp).transform("mean")
        ms = pd.Series((d[f"fwd_spy_{h}"] - smean).to_numpy(), index=d["date"].to_numpy())
        X[f"mks_{h}"] = out["date"].map(ms).to_numpy(np.float32)
    _EXTRA["x"] = X
    return X


def kept_index(mask: np.ndarray, dedup_days: int = 20) -> np.ndarray:
    out = bt._outcomes()
    idx = np.flatnonzero(np.asarray(mask, bool))
    if dedup_days > 1 and len(idx):
        codes = out["ticker"].cat.codes.to_numpy()[idx]
        idx = idx[bt._dedup(codes, out["tix"].to_numpy()[idx], dedup_days)]
    return idx


def score(idx: np.ndarray, groups: dict, horizons=(20, 60, 120), splits=("Train", "Validation"),
          extra_cols: pd.DataFrame | None = None, min_n: int = 30) -> pd.DataFrame:
    """groups: {group_name: array of labels aligned to idx}. Returns one row per
    (group, label, split, horizon) with harness metrics + diagnostics."""
    out = bt._outcomes()
    X = extras()
    S = out.iloc[idx].reset_index(drop=True)
    Xs = X.iloc[idx].reset_index(drop=True)
    rows = []
    for h in horizons:
        lab = bt._split_labels(S["date"], "uniform", h)
        valid = (lab != "") & (lab != "Test") & S[f"fwd_ret_{h}"].notna().to_numpy() & S[f"fwd_base_{h}"].notna().to_numpy()
        for gname, g in groups.items():
            g = np.asarray(g, dtype=object)
            for sp in splits:
                for lv in pd.unique(g[valid & (lab == sp)]):
                    k = valid & (lab == sp) & (g == lv)
                    if k.sum() < min_n:
                        continue
                    T = S[k]
                    met = bt._metrics(T, h, bt.COST_RT)
                    xs = Xs[k]
                    r = T[f"fwd_ret_{h}"].to_numpy(float)
                    spy = T[f"fwd_spy_{h}"].to_numpy(float)
                    axs = (r - spy) - xs[f"dbx_{h}"].to_numpy(float)
                    afair = axs + xs[f"mks_{h}"].to_numpy(float)
                    mf = pd.Series(afair).groupby(T["date"].dt.to_period("M").to_numpy()).mean().sort_index().to_numpy()
                    mon = T["date"].dt.to_period("M").to_numpy()
                    mm = pd.Series(axs).groupby(mon).mean().sort_index().to_numpy()
                    rows.append({"group": gname, "level": lv, "split": sp, "horizon": h,
                                 "n": met["n"], "n_months": met["n_months"],
                                 "alpha": met["alpha"], "t_alpha": met["t_alpha"],
                                 "alpha_dd": met["alpha_dd"], "t_alpha_dd": met["t_alpha_dd"],
                                 "mkt_comp": np.nanmean(xs[f"mkt_{h}"]),
                                 "alpha_dd_xspy": np.nanmean(axs),
                                 "t_alpha_dd_xspy": bt.nw_tstat(mm, math.ceil(h / 21) + 1),
                                 "alpha_fair": np.nanmean(afair),
                                 "t_alpha_fair": bt.nw_tstat(mf, math.ceil(h / 21) + 1),
                                 "mean_ret": met["mean_ret"], "ex_spy": met["ex_spy"], "ex_sector": met["ex_sector"],
                                 "hit": met["hit"], "p_beat_spy": met["p_beat_spy"], "mae": met["mae"], "mfe": met["mfe"],
                                 "ttp_median": met["ttp_median"], "too_early": met["too_early"]})
    return pd.DataFrame(rows)


def cut(x, edges, labels):
    s = pd.cut(pd.Series(x, dtype=float), edges, labels=labels).astype(object)
    return s.where(s.notna(), "n/a").to_numpy()


def regime_groups(D: pd.DataFrame) -> dict:
    """Date-level regime labels (Series indexed by date). Bucket edges fixed a priori."""
    g = {}
    g["spy_200"] = pd.Series(np.where(D["spy_above_200"].isna(), "n/a",
                                      np.where(D["spy_above_200"] > 0.5, "above", "below")), D.index)
    g["spy_dd_252"] = cut(D["spy_dd_252"], [-9, -0.2, -0.1, -0.05, 1], ["a<-20", "b-20..-10", "c-10..-5", "d>-5"])
    g["spy_days_since_252h"] = cut(D["spy_days_since_252h"], [-1, 20, 60, 120, 999], ["a0-20", "b21-60", "c61-120", "d121+"])
    dd, ds = D["spy_dd_252"], D["spy_days_since_252h"]
    ph = np.full(len(D), "n/a", dtype=object)
    ph[dd > -0.05] = "a_near_high"
    ph[(dd <= -0.05) & (dd > -0.10)] = "b_pullback"
    ph[(dd <= -0.10) & (ds <= 60)] = "c_early_decline(<=60d)"
    ph[(dd <= -0.10) & (ds > 60) & (ds <= 120)] = "d_mid_decline(61-120d)"
    ph[(dd <= -0.10) & (ds > 120)] = "e_late_decline(>120d)"
    g["bear_phase"] = ph
    g["spy_days_below_200"] = cut(D["spy_days_below_200"], [-1, 0, 20, 60, 120, 999], ["a0(above)", "b1-20", "c21-60", "d61-120", "e121+"])
    g["breadth_a50"] = cut(D["breadth_a50"], [-1, .2, .4, .6, .8, 2], ["a<20%", "b20-40", "c40-60", "d60-80", "e>80"])
    g["breadth_a200"] = cut(D["breadth_a200"], [-1, .2, .4, .6, .8, 2], ["a<20%", "b20-40", "c40-60", "d60-80", "e>80"])
    g["breadth_nhnl"] = cut(D["breadth_nhnl"], [-9, -.2, -.05, .05, .2, 9], ["a<-20%", "b-20..-5", "c-5..5", "d5..20", "e>20"])
    g["breadth_ad_10"] = cut(D["breadth_ad_10"], [-9, -.2, -.1, 0, .1, 9], ["a<-.2", "b-.2..-.1", "c-.1..0", "d0..1", "e>.1"])
    g["a50_chg_10"] = cut(D["a50_chg_10"], [-9, -.3, -.1, .1, .3, 9], ["a<-30pp", "b-30..-10", "c-10..10", "d10..30", "e>30pp"])
    g["vix_pct_252"] = cut(D["vix_pct_252"], [-1, .2, .5, .8, .95, 2], ["a<20", "b20-50", "c50-80", "d80-95", "e>95"])
    g["vix_level"] = cut(D["vix"], [0, 15, 20, 25, 35, 999], ["a<15", "b15-20", "c20-25", "d25-35", "e>35"])
    g["vix_chg_5"] = cut(D["vix_chg_5"], [-9, -.15, -.05, .05, .15, 9], ["a<-15%", "b-15..-5", "c-5..5", "d5..15", "e>15%"])
    g["vix_off_hi20"] = cut(D["vix_off_hi20"], [-9, -.3, -.15, -.03, 1], ["a<-30%", "b-30..-15", "c-15..-3", "d_at_high"])
    g["vix_term"] = cut(D["vix_term"], [0, .85, .95, 1.0, 1.1, 9], ["a<.85", "b.85-.95", "c.95-1.0", "d1.0-1.1", "e>1.1"])
    vt, vm = D["vix_term"], D["vix_term_max10"]
    ts = np.full(len(D), "n/a", dtype=object)
    ts[vt < 1] = "b_contango"
    ts[(vt < 1) & (vm >= 1)] = "c_contango_after_inversion(10d)"
    ts[vt >= 1] = "a_inverted"
    g["term_state"] = ts
    g["baa10y"] = cut(D["baa10y"], [0, 2, 2.5, 3, 4, 99], ["a<2", "b2-2.5", "c2.5-3", "d3-4", "e>4"])
    g["baa10y_chg_20"] = cut(D["baa10y_chg_20"], [-9, -.2, -.05, .05, .2, 9], ["a<-20bp", "b-20..-5", "c-5..5", "d5..20", "e>20bp"])
    g["baa_off_hi63"] = cut(D["baa_off_hi63"], [-99, -.4, -.15, -.05, 1], ["a<-40bp", "b-40..-15", "c-15..-5", "d_at_63d_high"])
    bo, bc, bp = D["baa_off_hi63"], D["baa10y_chg_20"], D["baa_pct_756"]
    cs = np.full(len(D), "n/a", dtype=object)
    cs[bp <= 0.5] = "a_spread_low"
    cs[(bp > 0.5) & (bc > 0)] = "b_elevated_widening"
    cs[(bp > 0.5) & (bc <= 0)] = "c_elevated_flat/narrowing"
    cs[(bp > 0.5) & (bc <= 0) & (bo <= -0.15)] = "d_elevated_peaked(-15bp_off_hi)"
    g["credit_state"] = cs
    g["t10y2y"] = cut(D["t10y2y"], [-9, 0, 1, 2, 9], ["a<0", "b0-1", "c1-2", "d>2"])
    return {k: (v if isinstance(v, pd.Series) else pd.Series(v, index=D.index)) for k, v in g.items()}
