"""Survivorship-free check of F1/F2 analogues on SPY, QQQ, IWM and the sector SPDRs (ETFs never go
bankrupt or leave the index). Own small evaluator mirroring bt: entry next open, 0.2% cost, 20-day
de-duplication per ETF, alpha vs random entry in the same ETF-year, alpha_dd vs all ETF rows of the
same year and 252-day drawdown bucket, NW t-stat on monthly means. Train + Validation only."""
import math
import numpy as np, pandas as pd
from research.buy_timing.lib import bt, panel as pn
from research.buy_timing.scripts import F_lib as F

ETFS = ["SPY", "QQQ", "IWM", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]
H = (20, 60, 120)


def build():
    P, X = F.data()
    a = F._D["a"]
    share = pd.Series(F.date_share(np.nan_to_num((a["r1"] <= -0.04).astype(float)) > 0), index=P["date"].to_numpy())
    share = share.groupby(level=0).first()
    spy = pn.load_etf("SPY")["Close"]
    spy_r1 = spy.pct_change()
    rows = []
    for e in ETFS:
        d = pn.load_etf(e)
        C, O = d["Close"], d["Open"]
        f = pd.DataFrame(index=d.index)
        f["etf"] = e
        f["r1"] = C.pct_change()
        f["vprior"] = np.log(C).diff().rolling(60).std().shift(1)
        f["z1"] = f["r1"] / f["vprior"]
        f["ret_252"] = C / C.shift(252) - 1
        f["dd_252"] = C / C.rolling(252).max() - 1
        f["spy_r1"] = spy_r1.reindex(d.index)
        f["share"] = share.reindex(d.index)
        for h in H:
            f[f"fwd_{h}"] = C.shift(-h) / O.shift(-1) - 1
        f["tix"] = np.arange(len(f))
        rows.append(f.reset_index())
    E = pd.concat(rows, ignore_index=True)
    E["rs_pct"] = E.groupby("date")["ret_252"].rank(pct=True)
    yr = E["date"].dt.year
    b = pd.cut(E["dd_252"], bt.DD_BUCKETS, labels=False)
    for h in H:
        E[f"base_{h}"] = E.groupby([E["etf"], yr])[f"fwd_{h}"].transform("mean")
        E[f"dbase_{h}"] = E.groupby([yr, b])[f"fwd_{h}"].transform("mean")
    return E


def score(E, m, name):
    S = E[m.fillna(False).to_numpy() if hasattr(m, "fillna") else m].copy()
    S = S.sort_values(["etf", "date"])
    keep, last = [], {}
    for e, t in zip(S["etf"], S["tix"]):
        ok = e not in last or t - last[e] >= 20
        keep.append(ok)
        if ok:
            last[e] = t
    S = S[np.array(keep)]
    out = []
    for h in H:
        lab = bt._split_labels(S["date"], "uniform", h)
        for sp in ("Train", "Validation"):
            G = S[(lab == sp) & S[f"fwd_{h}"].notna().to_numpy()]
            if len(G) == 0:
                continue
            al = G[f"fwd_{h}"] - G[f"base_{h}"]
            ad = G[f"fwd_{h}"] - G[f"dbase_{h}"]
            mon = G["date"].dt.to_period("M")
            out.append({"name": name, "split": sp, "h": h, "n": len(G), "n_months": mon.nunique(),
                        "ret": G[f"fwd_{h}"].mean() - 0.002, "alpha": al.mean(),
                        "t_alpha": bt.nw_tstat(al.groupby(mon.to_numpy()).mean().to_numpy(), math.ceil(h / 21) + 1),
                        "alpha_dd": ad.mean(),
                        "t_alpha_dd": bt.nw_tstat(ad.groupby(mon.to_numpy()).mean().to_numpy(), math.ceil(h / 21) + 1)})
    return out


if __name__ == "__main__":
    E = build()
    res = []
    broad = E["spy_r1"] <= -0.01
    for zt in (-2.0, -2.5, -3.0):
        res += score(E, (E["z1"] <= zt) & broad & (E["rs_pct"] >= 0.7), f"ETF_F1_z{abs(zt)}_rsTop30")
        res += score(E, (E["z1"] <= zt) & broad & (E["rs_pct"] <= 0.3), f"ETF_F1ctrl_z{abs(zt)}_rsBot30")
        res += score(E, (E["z1"] <= zt) & broad, f"ETF_F1ctrl_z{abs(zt)}_all")
        m2 = (E["z1"] <= zt) & (E["share"] >= 0.10)
        m2s = m2.groupby(E["etf"]).shift(5).fillna(False).astype(bool)
        res += score(E, m2s, f"ETF_F2_z{abs(zt)}_panic10_w5")
        res += score(E, m2, f"ETF_F2_z{abs(zt)}_panic10_w0")
    res += score(E, E["rs_pct"] >= 0.7, "ETF_ctrl_rsTop30_everyday")
    res += score(E, E["r1"].notna(), "ETF_ctrl_everyday")
    R = pd.DataFrame(res)
    R.to_csv(bt.RESULTS / "F_etf_check.csv", index=False, float_format="%.5f")
    R2 = R.copy()
    for c in ("ret", "alpha", "alpha_dd"):
        R2[c] = (R2[c] * 100).round(2)
    print(R2.round(2).to_string(index=False))
