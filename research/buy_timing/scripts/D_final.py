"""Agent D final: the bottom-fishing traffic light (rules chosen on Train), scored on Train + Validation.

  RED    : SPY has closed below its 200-day SMA for more than 60 consecutive trading days
           (spy_days_below_200 > 60).
  GREEN  : not RED and breadth_ad_10 < -0.20 (10-day net advancers minus decliners, as a share of
           stocks, below -20%: a broad selling washout).
  YELLOW : everything else.
All inputs are known at the close of t; entry is the next open (harness)."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import D_common as C
from research.buy_timing.scripts.D_market import nw_diff, split_mask, SECT


def light(D, ad_thr=-0.20, red_days=60):
    red = (D["spy_days_below_200"] > red_days).fillna(False)
    green = (D["breadth_ad_10"] < ad_thr).fillna(False) & ~red
    lab = np.where(red, "RED", np.where(green, "GREEN", "YELLOW"))
    lab = np.where(D["breadth_ad_10"].isna() | D["spy_days_below_200"].isna(), "n/a", lab)
    return pd.Series(lab, index=D.index)


def main():
    D = C.dates()
    for h in (20, 60, 120):
        D[f"fwd_SECT_{h}"] = D[[f"fwd_{s}_{h}" for s in SECT]].mean(axis=1)
    L = light(D)
    L.to_frame("light").to_csv(C.OUT / "traffic_light_by_date.csv")
    out = bt._outcomes()
    dd252 = out["dd_252"].to_numpy()
    V = C.vehicles()
    V["CH_champion_buy"] = C.champion_mask()
    for k, s in bt.baseline_signals().items():
        if k != "buy_every_day":
            V["BL_" + k] = np.asarray(s, bool)
    rows = []
    for vn, m in V.items():
        idx = C.kept_index(m)
        d = pd.DatetimeIndex(out["date"].to_numpy()[idx])
        lab = L.reindex(d).fillna("n/a").to_numpy().astype(object)
        notred = np.where(lab == "RED", "RED", np.where(lab == "n/a", "n/a", "not_RED")).astype(object)
        groups = {"light": lab, "not_red": notred, "all": np.full(len(idx), "all", dtype=object)}
        t = C.score(idx, groups); t.insert(0, "vehicle", vn); t.insert(1, "universe", "full"); rows.append(t)
        # survivorship stress: drop rows with dd_252 <= -50%
        keep = ~(dd252[idx] <= -0.5)
        t = C.score(idx[keep], {k: v[keep] for k, v in groups.items()})
        t.insert(0, "vehicle", vn); t.insert(1, "universe", "ex_dd252_le_-50"); rows.append(t)
        print(vn, len(idx), flush=True)
    pd.concat(rows).to_csv(C.OUT / "light_stock.csv", index=False, float_format="%.5f")

    # market level (survivorship-free) by light state
    rows = []
    for sp in ("Train", "Validation"):
        sm = split_mask(D.index, sp)
        lab = L[sm]
        for lv in ("GREEN", "YELLOW", "RED"):
            dmask = (lab == lv).to_numpy()
            pos = np.flatnonzero(dmask)
            ne = (1 + int((np.diff(pos) > 20).sum())) if len(pos) else 0
            for a in ("SPY", "QQQ", "IWM", "SECT") + tuple(SECT):
                for h in (20, 60, 120):
                    y = D[f"fwd_{a}_{h}"][sm].to_numpy(float)
                    b, t = nw_diff(y, dmask, h) if dmask.any() else (np.nan, np.nan)
                    rows.append({"split": sp, "light": lv, "asset": a, "horizon": h, "days": int(dmask.sum()),
                                 "share": dmask.mean(), "episodes": ne,
                                 "mean_fwd": np.nanmean(y[dmask]) if dmask.any() else np.nan,
                                 "all_days_mean": np.nanmean(y), "diff": b, "t_nw": t,
                                 "hit": np.nanmean(y[dmask] > 0) if dmask.any() else np.nan})
    pd.DataFrame(rows).to_csv(C.OUT / "light_market.csv", index=False, float_format="%.5f")

    # 1-D sensitivity: GREEN threshold and RED day count (V2 vehicle + SPY), Train and Validation
    idx = C.kept_index(V["V2_rsi2lt10_dd60lt10"])
    d = pd.DatetimeIndex(out["date"].to_numpy()[idx])
    rows = []
    for thr in (-0.10, -0.15, -0.20, -0.25, -0.30):
        Lx = light(D, ad_thr=thr)
        t = C.score(idx, {"light": Lx.reindex(d).fillna("n/a").to_numpy().astype(object)}, horizons=(60,))
        t = t[t.level == "GREEN"].assign(param="ad_thr", value=thr); rows.append(t)
    for rd in (20, 40, 60, 80, 100, 120):
        Lx = light(D, red_days=rd)
        t = C.score(idx, {"light": Lx.reindex(d).fillna("n/a").to_numpy().astype(object)}, horizons=(60,))
        t = t[t.level == "RED"].assign(param="red_days", value=rd); rows.append(t)
    pd.concat(rows).to_csv(C.OUT / "light_sensitivity_V2.csv", index=False, float_format="%.5f")
    rows = []
    for sp in ("Train", "Validation"):
        sm = split_mask(D.index, sp)
        y = D["fwd_SPY_60"][sm].to_numpy(float)
        for thr in (-0.10, -0.15, -0.20, -0.25, -0.30):
            dm = (light(D, ad_thr=thr)[sm] == "GREEN").to_numpy()
            b, t = nw_diff(y, dm, 60); rows.append({"split": sp, "param": "ad_thr", "value": thr, "days": dm.sum(), "spy60_diff": b, "t": t})
        for rd in (20, 40, 60, 80, 100, 120):
            dm = (light(D, red_days=rd)[sm] == "RED").to_numpy()
            b, t = nw_diff(y, dm, 60) if dm.sum() > 5 else (np.nan, np.nan)
            rows.append({"split": sp, "param": "red_days", "value": rd, "days": dm.sum(), "spy60_diff": b, "t": t})
    pd.DataFrame(rows).to_csv(C.OUT / "light_sensitivity_SPY.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
