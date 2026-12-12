"""Agent D step 3: candidate GREEN / RED rules for the bottom-fishing traffic light (H11, H12).
Each candidate is a causal date-level (or stock-level for sector breadth) condition. Scored on
(a) generic bottom vehicles V1-V3 with the harness metrics + alpha_fair, and (b) survivorship-free
SPY / sector-ETF forward returns vs the all-days mean. Train picks, Validation checks."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import D_common as C
from research.buy_timing.scripts.D_market import nw_diff, split_mask, SECT


def candidates(D):
    a50, ad, ch = D["breadth_a50"], D["breadth_ad_10"], D["a50_chg_10"]
    vp, vix, db = D["vix_pct_252"], D["vix"], D["spy_days_below_200"]
    term, tmax = D["vix_term"], D["vix_term_max10"]
    bp, bc, bo = D["baa_pct_756"], D["baa10y_chg_20"], D["baa_off_hi63"]
    dd, ds = D["spy_dd_252"], D["spy_days_since_252h"]
    washout = (a50 < 0.20) | (ad < -0.20)
    red1 = db > 60
    c = {
        # GREEN candidates (H11)
        "G01_a50_lt20": a50 < 0.20,
        "G02_ad10_lt-20": ad < -0.20,
        "G03_a50chg10_lt-30pp": ch < -0.30,
        "G04_vixpct_gt80": vp > 0.80,
        "G05_vixpct_gt95": vp > 0.95,
        "G06_spy_below200_1to60d": (db >= 1) & (db <= 60),
        "G07_washout(a50<20|ad10<-20)": washout,
        "G08_washout_and_not_R01": washout & ~red1,
        "G09_vix_ge25": vix >= 25,
        "G10_a200_lt30": D["breadth_a200"] < 0.30,
        # GREEN candidates (H12: stress resolving)
        "G12_credit_peaked": (bp > 0.5) & (bc <= 0) & (bo <= -0.15),
        "G13_contango_after_inversion": (term < 1) & (tmax >= 1),
        "G14_washout_and_credit_not_widening": washout & (bc <= 0),
        "G15_washout_and_term_contango": washout & (term < 1),
        "G16_vixpct_gt80_and_credit_peaked": (vp > 0.8) & (bp > 0.5) & (bc <= 0) & (bo <= -0.15),
        # RED candidates
        "R01_spy_below200_gt60d": red1,
        "R02_spy_below200_61to120d": (db > 60) & (db <= 120),
        "R03_late_decline(dd<-10,>120d_since_high)": (dd <= -0.10) & (ds > 120),
        "R04_vixterm_gt1.1": term > 1.1,
        "R05_credit_widening_in_downtrend": (bc > 0.20) & (D["spy_above_200"] < 0.5),
        "R06_credit_elev_widening": (bp > 0.5) & (bc > 0),
        "R07_below200_vix_rising": (D["spy_above_200"] < 0.5) & (D["vix_chg_5"] > 0.15),
        "R08_R01_and_not_washout": red1 & ~washout,
        "R09_early_decline(dd<-10,<=60d)": (dd <= -0.10) & (ds <= 60),
    }
    return {k: v.fillna(False).astype(bool) for k, v in c.items()}


def main():
    D = C.dates()
    for h in (20, 60, 120):
        D[f"fwd_SECT_{h}"] = D[[f"fwd_{s}_{h}" for s in SECT]].mean(axis=1)
    cand = candidates(D)
    out = bt._outcomes()
    V = {k: v for k, v in C.vehicles().items() if k != "V0_every_day"}
    idxs = {k: C.kept_index(m) for k, m in V.items()}
    rows_s, rows_m = [], []
    for k, s in cand.items():
        for vn, idx in idxs.items():
            d = pd.DatetimeIndex(out["date"].to_numpy()[idx])
            lab = np.where(s.reindex(d).fillna(False).to_numpy(), "in", "out").astype(object)
            t = C.score(idx, {k: lab})
            t.insert(0, "vehicle", vn)
            rows_s.append(t)
        for sp in ("Train", "Validation"):
            sm = split_mask(D.index, sp)
            dd = s[sm].to_numpy()
            pos = np.flatnonzero(dd)
            n_ep = (1 + int((np.diff(pos) > 20).sum())) if len(pos) else 0
            for asset in ("SPY", "SECT", "IWM", "QQQ"):
                for h in (20, 60, 120):
                    y = D[f"fwd_{asset}_{h}"][sm].to_numpy(float)
                    b, tt = nw_diff(y, dd, h)
                    rows_m.append({"rule": k, "split": sp, "asset": asset, "horizon": h, "days": int(dd.sum()),
                                   "share": dd.mean(), "episodes": n_ep, "mean_fwd": np.nanmean(y[dd]) if dd.any() else np.nan,
                                   "diff_vs_all_days": b, "t_nw": tt})
        print(k, flush=True)
    pd.concat(rows_s).to_csv(C.OUT / "light_candidates_stock.csv", index=False, float_format="%.5f")
    pd.DataFrame(rows_m).to_csv(C.OUT / "light_candidates_market.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
