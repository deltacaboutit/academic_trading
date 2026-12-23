"""Agent B -- finalists: full tables, controls, regimes (exp 8), depth buckets, survivorship stress
test, ETF check, portfolio simulation, and the required comparisons. Train + Validation only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt, panel
from research.buy_timing.scripts.B_common import RES, load_custom, run, short, summarize, monthly_dd

PC = ["tix", "dd_252", "dd_20", "dd_60", "dist_sma50_atr", "downvol_chg_20", "ret_5", "ret_20", "rvol_20",
      "vol_z50", "atr_pct", "log_dvol_20", "updown_vol_20", "beta_60"]


def finalist_masks(P, tr):
    below = P.dist_sma50_atr < 0
    F = {
        # F1: quiet decline -- stock >= 15% under its 252d high, under SMA50, >= 8% under its 20d high,
        #     and average volume on down days of the last 20 sessions at least 26% lower (log < -0.3)
        #     than on down days of the 20 sessions before.
        "B_F1_quiet_decline": (P.dd_252 <= -0.15) & below & (P.dd_20 <= -0.08) & (P.downvol_chg_20 < -0.3),
        # F2: quiet decline + range compression (10d mean true range < 0.9 x 60d mean true range)
        "B_F2_quiet_decline_tight": (P.dd_252 <= -0.15) & below & (P.dd_20 <= -0.08) & (P.downvol_chg_20 < -0.2)
                                    & (tr < 0.9),
        # F3: broad quiet decline (moderate drawdowns included: >= 10% under the 252d high)
        "B_F3_quiet_decline_broad": (P.dd_252 <= -0.10) & below & (P.dd_20 <= -0.08) & (P.downvol_chg_20 < -0.2),
    }
    REFS = {
        "REF_nearlow_setup": (P.dd_252 <= -0.15) & below & (P.dd_20 <= -0.08),
        "REF_nearlow_loudselling": (P.dd_252 <= -0.15) & below & (P.dd_20 <= -0.08) & (P.downvol_chg_20 > 0.2),
    }
    return {k: v.to_numpy() for k, v in F.items()}, {k: v.to_numpy() for k, v in REFS.items()}


def fm_controls(P, mask_universe, y, feat="downvol_chg_20"):
    d = P["date"]
    me = d.dt.to_period("M")
    rows = []
    for split, lo, hi in (("Train", "2002-01-01", "2016-06-30"), ("Validation", "2017-01-01", "2020-12-31")):
        last = d.groupby(me).transform("max")
        m = mask_universe & (d == last).to_numpy() & ~np.isnan(y) & (d >= lo).to_numpy() & (d <= hi).to_numpy()
        S = P.loc[m].copy()
        S["y"] = y[m]
        S["month"] = me[m]
        for ctrl in ([], ["ret_5", "ret_20", "dd_60", "dd_252", "rvol_20"],
                     ["ret_5", "ret_20", "dd_60", "dd_252", "rvol_20", "vol_z50", "atr_pct", "log_dvol_20", "beta_60"]):
            cols = [feat] + ctrl
            co = []
            for _, g in S.groupby("month"):
                g = g[cols + ["y"]].dropna()
                if len(g) < 15:
                    continue
                X = g[cols].to_numpy(float)
                X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
                X = np.column_stack([np.ones(len(X)), X])
                co.append(np.linalg.lstsq(X, g["y"].to_numpy(float), rcond=None)[0][1])
            co = np.array(co)
            rows.append({"split": split, "controls": len(ctrl), "months": len(co), "coef_per_sd": co.mean(),
                         "t_nw": bt.nw_tstat(co, 3)})
    return pd.DataFrame(rows)


def by_year(mask):
    S = bt.signal_rows(mask)
    S = S[S["date"] < "2021-01-01"]
    ad = S["fwd_ret_60"] - S["fwd_dbase_60"]
    g = pd.DataFrame({"year": S["date"].dt.year, "ad": ad, "m": S["date"].dt.to_period("M")}).dropna()
    mm = g.groupby(["year", "m"])["ad"].mean().groupby("year").agg(["mean", "count"])
    mm["n"] = g.groupby("year").size()
    return mm


def depth_buckets(mask, P):
    out = []
    dd = P["dd_252"].to_numpy()
    for name, lo, hi in (("-10..-15%", -0.15, -0.10), ("-15..-30%", -0.30, -0.15), ("-30..-50%", -0.50, -0.30),
                         ("<-50%", -9, -0.50), ("ex <-50% (stress test)", -0.50, 1)):
        m = mask & (dd > lo) & (dd <= hi)
        r = summarize(bt.evaluate(m, name, horizons=(20, 60, 120)), name)
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ ETFs ----

def etf_panel():
    spy = panel.load_etf("SPY")
    rows = []
    for t in ["SPY", "QQQ", "IWM", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]:
        d = panel.load_etf(t)
        d["Close_raw"] = d["Close"]
        f = panel.stock_features(d, spy, spy)
        g = panel.stock_outcomes(d, spy, spy)
        x = pd.concat([f[["dd_252", "dd_20", "dist_sma50_atr", "downvol_chg_20"]], g], axis=1)
        x["ticker"] = t
        rows.append(x.reset_index(names="date"))
    E = pd.concat(rows, ignore_index=True)
    year = E["date"].dt.year
    bucket = pd.cut(E["dd_252"], bt.DD_BUCKETS, labels=False)
    for h in (20, 60, 120):
        E[f"base_{h}"] = E.groupby(["ticker", year])[f"fwd_ret_{h}"].transform("mean")
        E[f"dbase_{h}"] = E.groupby([year, bucket])[f"fwd_ret_{h}"].transform("mean")
    return E


def etf_eval(E, mask, name):
    E = E.assign(sig=mask).sort_values(["ticker", "date"])
    keep = []
    for t, g in E.groupby("ticker"):
        last = -999
        for i, (idx, s) in enumerate(zip(g.index, g["sig"].to_numpy())):
            if s and i - last >= 20:
                keep.append(idx)
                last = i
    S = E.loc[keep]
    out = []
    for split, lo, hi in (("Train", "2001-10-01", "2016-06-30"), ("Validation", "2017-01-01", "2020-12-31")):
        s = S[(S["date"] >= lo) & (S["date"] <= hi)]
        r = {"name": name, "split": split, "n": len(s)}
        for h in (20, 60, 120):
            a = s[f"fwd_ret_{h}"] - s[f"base_{h}"]
            ad = s[f"fwd_ret_{h}"] - s[f"dbase_{h}"]
            r[f"ret_{h}"] = s[f"fwd_ret_{h}"].mean() - 0.002
            r[f"ex_spy_{h}"] = (s[f"fwd_ret_{h}"] - 0.002 - s[f"fwd_spy_{h}"]).mean()
            r[f"alpha_{h}"] = a.mean()
            r[f"alpha_dd_{h}"] = ad.mean()
        r["mae_60"] = s["fwd_mae_60"].mean()
        out.append(r)
    return out


def main(stages=("comp", "fm", "year", "reg", "depth", "etf", "port")):
    P = bt.load_panel(PC)
    tr = load_custom(["tr_ratio_10_60"])["tr_ratio_10_60"]
    F, REFS = finalist_masks(P, tr)
    out = bt._outcomes()
    tabs = []
    # ---------------- required comparisons ----------------
    comps = dict(bt.baseline_signals())
    ch = pd.read_csv(bt.BT_DIR.parent / "team" / "baseline" / "buy_horizons" / "buy_events.csv",
                     usecols=["ticker", "signal_date"]).rename(columns={"signal_date": "date"})
    comps["champion_buy"] = bt._to_mask(ch)
    allm = {**F, **REFS, **{k: bt._to_mask(v) for k, v in comps.items()}}
    summ = []
    for k, m in (allm.items() if "comp" in stages else []):
        S = bt.signal_rows(m)
        t = bt._table(S, k, (20, 60, 120), bt.COST_RT, "uniform", False)
        tabs.append(t)
        r = summarize(t, k)
        r.update(monthly_dd(S))
        summ.append(r)
        print(short(r), flush=True)
    if "comp" in stages:
        pd.concat(tabs).to_csv(RES / "final_tables.csv", index=False, float_format="%.5f")
        pd.DataFrame(summ).to_csv(RES / "final_summary.csv", index=False, float_format="%.5f")
    if "fm" in stages:
        _fm(P, out, REFS)
    if "year" in stages:
        yy = pd.concat({k: by_year(F[k]) for k in F}, axis=1)
        yy["REF_nearlow"] = by_year(REFS["REF_nearlow_setup"])["mean"]
        yy.to_csv(RES / "finalists_by_year.csv", float_format="%.4f")
    if "reg" in stages:
        _reg(F, allm)
    if "depth" in stages:
        _depth(F, P)
    if "etf" in stages:
        _etf()
    if "port" in stages:
        _port(F, allm)


def _fm(P, out, REFS):
    y = (out["fwd_ret_60"] - out["fwd_dbase_60"]).to_numpy(float)
    fm = fm_controls(P, REFS["REF_nearlow_setup"], y)
    fm.to_csv(RES / "fm_downvol_nearlow.csv", index=False, float_format="%.5f")
    print(fm.round(4).to_string())


def _reg(F, allm):
    reg = []
    for k in list(F) + ["REF_nearlow_setup"]:
        for h in (60, 120):
            reg.append(bt.regime_breakdown(allm[k], k, horizon=h))
    reg = pd.concat(reg)
    reg.to_csv(RES / "finalists_regimes.csv", index=False, float_format="%.5f")
    print(reg[["name", "split", "regime_type", "regime", "horizon", "n", "alpha", "alpha_dd", "t_alpha_dd"]]
          .round(4).to_string())


def _depth(F, P):
    dep = []
    for k in F:
        d = depth_buckets(F[k], P)
        d.insert(0, "finalist", k)
        dep.append(d)
    dep = pd.concat(dep)
    dep.to_csv(RES / "finalists_depth_survivorship.csv", index=False, float_format="%.5f")
    print(dep[["finalist", "variant", "Tr_n_60", "Tr_alpha_dd_60", "Tr_t_alpha_dd_60", "Va_n_60", "Va_alpha_dd_60",
               "Va_t_alpha_dd_60", "Tr_alpha_dd_120", "Va_alpha_dd_120"]].round(4).to_string())


def _etf():
    E = etf_panel()
    below = E.dist_sma50_atr < 0
    em = {
        "ETF_F1_same_thresholds": (E.dd_252 <= -0.15) & below & (E.dd_20 <= -0.08) & (E.downvol_chg_20 < -0.3),
        "ETF_F3_same_thresholds": (E.dd_252 <= -0.10) & below & (E.dd_20 <= -0.08) & (E.downvol_chg_20 < -0.2),
        "ETF_quiet_halfscale": (E.dd_252 <= -0.075) & below & (E.dd_20 <= -0.04) & (E.downvol_chg_20 < -0.3),
        "ETF_ref_halfscale_nearlow": (E.dd_252 <= -0.075) & below & (E.dd_20 <= -0.04),
        "ETF_loud_halfscale": (E.dd_252 <= -0.075) & below & (E.dd_20 <= -0.04) & (E.downvol_chg_20 > 0.2),
    }
    er = []
    for k, m in em.items():
        er += etf_eval(E, m.to_numpy(), k)
    er = pd.DataFrame(er)
    er.to_csv(RES / "etf_check.csv", index=False, float_format="%.5f")
    print(er.round(4).to_string())


def _port(F, allm):
    ps = []
    for k in list(F) + ["REF_nearlow_setup", "decline_15pct_from_60d_high", "champion_buy"]:
        r = bt.portfolio_sim(allm[k], hold=60, max_positions=20, name=k)
        ps.append(r)
        print(r.round(3).to_string(), flush=True)
    pd.concat(ps).to_csv(RES / "finalists_portfolio.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    import sys
    main(tuple(sys.argv[1:]) or ("comp", "fm", "year", "reg", "depth", "etf", "port"))
