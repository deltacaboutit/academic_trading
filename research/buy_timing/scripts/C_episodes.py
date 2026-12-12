"""Agent C: episode study (CIO approaches 5/6, H9). Causal SPY / sector correction triggers;
cross-sectional quintiles on features known at the trigger close; forward returns from the next open.

Only Train + Validation triggers (Test sealed; uniform 120-day purge before each boundary).
Output: results/C/episodes_*.csv and a printed summary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.C_common import add_xs_bench, load, episodes, split_of, etf_close, linked, ETF, RES

H = (20, 60, 120)
RANKERS = {  # name -> (column, sign): sign +1 = high value is "top" quintile Q5
    "rel_spy_peak": ("rel_spy_peak", 1),      # decline-period relative strength vs SPY
    "cap_spy_peak_low": ("cap_spy_peak", -1),  # low downside capture over the drawdown = Q5
    "downcap_60_low": ("downcap_60", -1),     # low 60-day down-market capture = Q5
    "rel_sec_peak": ("rel_sec_peak", 1),      # relative strength vs own sector since sector peak
    "ret_20": ("ret_20", 1),                  # short-term winners = Q5 (reversal says Q1 wins)
    "dd_252": ("dd_252", 1),                  # least drawn-down = Q5; biggest losers = Q1
    "beta_60_low": ("beta_60", -1),           # low beta = Q5
    "ret_252": ("ret_252", 1),                # 12-month momentum
}


def purged_ok(d: pd.Timestamp) -> bool:
    cal = bt.calendar()
    pos = np.searchsorted(cal.values, d.to_datetime64())
    for k, (name, lo, hi) in enumerate(bt.SPLITS[:2]):
        if lo <= d <= hi:
            b = np.searchsorted(cal.values, bt.SPLITS[k + 1][1].to_datetime64())
            return pos <= b - 1 - bt.PURGE_DAYS
    return False


def quintile_table(X: pd.DataFrame, col: str, sign: int) -> pd.DataFrame:
    x = X[col] * sign
    ok = x.notna()
    if ok.sum() < 25:
        return pd.DataFrame()
    q = pd.qcut(x[ok].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    Y = X[ok].assign(q=q.astype(int))
    rows = []
    for qq, g in Y.groupby("q"):
        r = {"q": qq, "n": len(g)}
        for h in H:
            ret = g[f"fwd_ret_{h}"] - bt.COST_RT
            r[f"ex_spy_{h}"] = (ret - g[f"fwd_spy_{h}"]).mean()
            r[f"ex_sec_{h}"] = (ret - g[f"fwd_sector_{h}"]).mean()
            r[f"alpha_{h}"] = (g[f"fwd_ret_{h}"] - g[f"fwd_base_{h}"]).mean()
            r[f"alpha_dd_{h}"] = (g[f"fwd_ret_{h}"] - g[f"fwd_dbase_{h}"]).mean()
            r[f"xs_{h}"] = (g[f"fwd_ret_{h}"] - g[f"fwd_xs_{h}"]).mean()
            r[f"xsdd_{h}"] = (g[f"fwd_ret_{h}"] - g[f"fwd_xsdd_{h}"]).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def run_triggers(P, O, trig: pd.DatetimeIndex, label: str, sector_filter=None):
    """sector_filter: dict date -> sector name (sector episodes) or None (market episodes)."""
    out = []
    for d in trig:
        if not purged_ok(d):
            continue
        m = (P["date"] == d).to_numpy().copy()
        if sector_filter is not None:
            m &= (P["sector"].astype(str) == sector_filter[d]).to_numpy()
        if m.sum() < 25:
            continue
        X = pd.concat([P.loc[m].reset_index(drop=True), O.loc[m].drop(columns=[c for c in O.columns if c in P.columns]).reset_index(drop=True)], axis=1)
        for rk, (col, sign) in RANKERS.items():
            t = quintile_table(X, col, sign)
            if t.empty:
                continue
            t.insert(0, "ranker", rk)
            t.insert(0, "trigger", d.date())
            t.insert(1, "split", split_of(d))
            t.insert(2, "episode_set", label)
            if sector_filter is not None:
                t.insert(3, "sector", sector_filter[d])
            out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def summarise(T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (es, sp, rk), g in T.groupby(["episode_set", "split", "ranker"], sort=False):
        q5 = g[g.q == 5].set_index("trigger")
        q1 = g[g.q == 1].set_index("trigger")
        r = {"episode_set": es, "split": sp, "ranker": rk, "n_episodes": len(q5)}
        for h in H:
            for met in ("ex_spy", "alpha_dd", "xs", "xsdd"):
                c = f"{met}_{h}"
                r[f"Q5_{c}"] = q5[c].mean()
                r[f"Q1_{c}"] = q1[c].mean()
            spread = q5[f"alpha_dd_{h}"] - q1[f"alpha_dd_{h}"]
            r[f"Q5mQ1_add_{h}"] = spread.mean()
            r[f"Q5gtQ1_{h}"] = f"{int((spread > 0).sum())}/{int(spread.notna().sum())}"
            sx = q5[f"xs_{h}"] - q1[f"xs_{h}"]
            r[f"Q5mQ1_xs_{h}"] = sx.mean()
            r[f"Q5gtQ1_xs_{h}"] = f"{int((sx > 0).sum())}/{int(sx.notna().sum())}"
            sd = q5[f"xsdd_{h}"] - q1[f"xsdd_{h}"]
            r[f"Q5mQ1_xsdd_{h}"] = sd.mean()
            r[f"Q5gtQ1_xsdd_{h}"] = f"{int((sd > 0).sum())}/{int(sd.notna().sum())}"
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    P = load()
    O = add_xs_bench(bt._outcomes())
    end = pd.Timestamp("2021-06-30")
    spy = etf_close("SPY")
    sets = []
    for thr in (-0.10, -0.15, -0.20):
        trig, _ = episodes(spy, thr, end=end)
        sets.append(run_triggers(P, O, trig, f"SPY{int(thr*100)}"))
    # sector episodes: each SPDR (proxy-linked) crossing -15% (reset above -5%)
    secmap = {}
    for sname, sym in ETF.items():
        trig, _ = episodes(linked(sym), -0.15, end=end)
        for d in trig:
            secmap.setdefault(d, []).append(sname)
    sec_rows = []
    for d, names in secmap.items():
        for nm in names:
            sec_rows.append(run_triggers(P, O, pd.DatetimeIndex([d]), "SEC-15", {d: nm}))
    sets.append(pd.concat(sec_rows, ignore_index=True))
    T = pd.concat(sets, ignore_index=True)
    T.to_csv(RES / "episodes_quintiles.csv", index=False, float_format="%.5f")
    S = summarise(T)
    S.to_csv(RES / "episodes_summary.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    for h in H:
        cols = ["episode_set", "split", "ranker", "n_episodes", f"Q5_ex_spy_{h}", f"Q1_ex_spy_{h}",
                f"Q5mQ1_xs_{h}", f"Q5gtQ1_xs_{h}", f"Q5_xsdd_{h}", f"Q1_xsdd_{h}", f"Q5mQ1_xsdd_{h}", f"Q5gtQ1_xsdd_{h}",
                f"Q5_alpha_dd_{h}", f"Q1_alpha_dd_{h}"]
        print(f"\n=== horizon {h} ===")
        print(S[cols].round(4).to_string())


if __name__ == "__main__":
    main()
