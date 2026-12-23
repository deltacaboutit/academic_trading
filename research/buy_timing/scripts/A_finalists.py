"""Agent A: finalists, comparisons, regimes, portfolio, survivorship stress, decomposition.

FINALISTS (decision at the close of t, buy at the next open; 20-day per-stock de-dup by bt):
  A_F1 "quiet oversold in a washed-out market":
        dd_60 <= -0.10  AND rsi_2 < 5  AND A_vrel_max5 < 1.5  AND breadth_a50 < 0.25
  A_F2 "stabilised oversold in a washed-out market":
        dd_60 <= -0.10  AND rsi_2 (3 rows earlier) < 5  AND A_lo_age20 >= 3  AND breadth_a50 < 0.25
  A_F3 "quiet oversold in a VIX panic" (survivor-free regime gauge):
        dd_60 <= -0.10  AND rsi_2 < 5  AND A_vrel_max5 < 1.5  AND vix_pct_252 >= 0.90
Outputs (results/): A_finalists.csv, A_regimes.csv, A_portfolio.csv, A_decomp.csv, A_baselines_dd.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.A_common import load, prev, split_of

PC = ["tix", "dd_60", "dd_252", "rsi_2", "breadth_a50", "vix_pct_252"]
AC = ["A_vrel_max5", "A_lo_age20"]
R = bt.RESULTS


def masks(P):
    dip = P["dd_60"].to_numpy() <= -0.10
    r2 = P["rsi_2"].to_numpy()
    q = P["A_vrel_max5"].to_numpy() < 1.5
    wash = P["breadth_a50"].to_numpy() < 0.25
    vixp = P["vix_pct_252"].to_numpy() >= 0.90
    M = {
        "A_F1_quiet_oversold_washout": dip & (r2 < 5) & q & wash,
        "A_F2_stabilised_oversold_washout": dip & (prev(P, "rsi_2", 3) < 5) & (P["A_lo_age20"].to_numpy() >= 3) & wash,
        "A_F3_quiet_oversold_vixpanic": dip & (r2 < 5) & q & vixp,
        "CMP_dip_washout_all": dip & wash,
        "CMP_dip_rsi2<5": dip & (r2 < 5),
        "CMP_dip_rsi2<5_washout": dip & (r2 < 5) & wash,
    }
    return M


def champion():
    E = pd.read_csv(bt.BT_DIR.parent / "team/baseline/buy_horizons/buy_events.csv", usecols=["ticker", "signal_date"])
    return pd.DataFrame({"date": pd.to_datetime(E["signal_date"]), "ticker": E["ticker"]})


def monthly_dd(S, h):
    ad = S[f"fwd_ret_{h}"] - S[f"fwd_dbase_{h}"]
    return ad.groupby(S["date"].dt.to_period("M")).mean()


def decomp(m, name, P, O):
    """alpha_dd split into market TIMING (same-date same-bucket mean minus same-year same-bucket mean)
    and stock SELECTION (return minus same-date same-bucket mean); plus a FINE depth benchmark
    (same year, dd_252 in 2.5-point bins) to check the signal is not just 'deepest in its bucket'."""
    out = bt._outcomes()
    idx = np.flatnonzero(bt._to_mask(m))
    codes = out["ticker"].cat.codes.to_numpy()
    idx = idx[bt._dedup(codes[idx], out["tix"].to_numpy()[idx], 20)]
    lab = split_of(out["date"].iloc[idx])
    rows = []
    for h in (20, 60, 120):
        r = out[f"fwd_ret_{h}"].to_numpy()
        db = out[f"fwd_dbase_{h}"].to_numpy()
        dt = O[f"dbdate_{h}"]
        fb = O[f"dbfine_{h}"]
        for part in ("Train", "Validation"):
            ii = idx[lab == part]
            ii = ii[~np.isnan(r[ii])]
            S = out.iloc[ii]
            mon = S["date"].dt.to_period("M").to_numpy()
            mm = pd.Series(r[ii] - db[ii]).groupby(mon).mean()
            fine = pd.Series(r[ii] - fb[ii]).groupby(mon).mean()
            rows.append({"name": name, "split": part, "horizon": h, "n": len(ii), "n_months": len(mm),
                         "alpha_dd": np.nanmean(r[ii] - db[ii]), "alpha_dd_monthly": mm.mean(),
                         "t_alpha_dd": bt.nw_tstat(mm.to_numpy(), int(np.ceil(h / 21)) + 1),
                         "timing": np.nanmean(dt[ii] - db[ii]), "selection": np.nanmean(r[ii] - dt[ii]),
                         "selection_monthly": pd.Series(r[ii] - dt[ii]).groupby(mon).mean().mean(),
                         "t_selection": bt.nw_tstat(pd.Series(r[ii] - dt[ii]).groupby(mon).mean().to_numpy(),
                                                    int(np.ceil(h / 21)) + 1),
                         "alpha_fine_dd": np.nanmean(r[ii] - fb[ii]), "alpha_fine_dd_monthly": fine.mean(),
                         "t_alpha_fine_dd": bt.nw_tstat(fine.to_numpy(), int(np.ceil(h / 21)) + 1),
                         "share_signals_top3_months": pd.Series(mon).value_counts().iloc[:3].sum() / len(ii),
                         "top_months": ",".join(str(x) for x in pd.Series(mon).value_counts().index[:4])})
    return rows


def benchmarks():
    out = bt._outcomes()
    yr = out["date"].dt.year
    b = pd.cut(out["dd_252"], bt.DD_BUCKETS, labels=False)
    fine = np.floor(out["dd_252"].clip(-0.999, 0) / 0.025)
    O = {}
    for h in (20, 60, 120):
        r = out[f"fwd_ret_{h}"]
        O[f"dbdate_{h}"] = r.groupby([out["date"], b]).transform("mean").to_numpy()
        O[f"dbfine_{h}"] = r.groupby([yr, fine]).transform("mean").to_numpy()
    return O


def main(steps):
    P = load(AC, PC)
    M = masks(P)
    surv = P["dd_252"].to_numpy() > -0.5
    if "eval" in steps:
        parts = []
        for k, m in M.items():
            parts.append(bt.evaluate(m, k))
            if k.startswith("A_F"):
                parts.append(bt.evaluate(m & surv, k + "__surv_dd252>-0.5"))
                parts.append(bt.evaluate(m, k + "__dedup60", dedup_days=60))
        parts.append(bt.evaluate(champion(), "CMP_champion_buy"))
        T = pd.concat(parts, ignore_index=True)
        T.to_csv(R / "A_finalists.csv", index=False, float_format="%.5f")
        print("finalists table written")
        B = pd.concat([bt.evaluate(s, n) for n, s in bt.baseline_signals().items()], ignore_index=True)
        B.to_csv(R / "A_baselines_dd.csv", index=False, float_format="%.5f")
        print("baselines written")
    if "regime" in steps:
        parts = []
        for k, m in M.items():
            if k.startswith("A_F") or k == "CMP_dip_rsi2<5":
                for h in (20, 60, 120):
                    parts.append(bt.regime_breakdown(m, k, horizon=h))
        pd.concat(parts, ignore_index=True).to_csv(R / "A_regimes.csv", index=False, float_format="%.5f")
        print("regimes written")
    if "decomp" in steps:
        O = benchmarks()
        rows = []
        for k, m in M.items():
            rows += decomp(m, k, P, O)
        rows += decomp(champion(), "CMP_champion_buy", P, O)
        D = pd.DataFrame(rows)
        D.to_csv(R / "A_decomp.csv", index=False, float_format="%.5f")
        pd.set_option("display.width", 250)
        print(D.round(4).to_string())
    if "port" in steps:
        parts = []
        for k in ("A_F1_quiet_oversold_washout", "A_F2_stabilised_oversold_washout", "A_F3_quiet_oversold_vixpanic",
                  "CMP_dip_rsi2<5", "CMP_dip_washout_all"):
            for hold, mp in ((60, 20), (120, 20), (60, 10)):
                t = bt.portfolio_sim(M[k], hold=hold, max_positions=mp, name=f"{k}_h{hold}_m{mp}")
                t.insert(1, "hold", hold); t.insert(2, "max_pos", mp)
                parts.append(t)
                print(t.round(4).to_string(), flush=True)
        t = bt.portfolio_sim(champion(), hold=60, max_positions=20, name="CMP_champion_buy_h60_m20")
        t.insert(1, "hold", 60); t.insert(2, "max_pos", 20)
        parts.append(t)
        pd.concat(parts, ignore_index=True).to_csv(R / "A_portfolio.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main(sys.argv[1:] or ["eval", "regime", "decomp", "port"])
