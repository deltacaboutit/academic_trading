"""Stage 4: which observable post-shock behaviour (first k days) separates later reversal from drift?
Event-level rank correlation (Spearman) between each feature and alpha_dd of an entry at the close of
day k after the shock (next open), separately in Train and Validation. Descriptive (not a signal)."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import F_lib as F

pd.set_option("display.width", 250)
P, X = F.data()
a = F._D["a"]
out = bt._outcomes()
r1, vz, gap, zgap = a["r1"], a["volz"], a["gap"], a["zgap"]
idio = (a["sec_r1"] > -0.01) & (a["spy_r1"] > -0.01) & (a["idio1"] <= -0.04)
mkt = a["sec_r1"] <= -0.02
S1 = (r1 <= -0.05) & (vz >= 2)
S3 = (gap <= -0.03) & (zgap <= -2.5) & (vz >= 2) & (r1 <= -0.03)
share = F.date_share(np.nan_to_num((r1 <= -0.04).astype(float)) > 0)
ctx = {"rs252_pct": a["rs252_pct"], "dist200": P["dist_sma200_atr"].to_numpy(float),
       "dd_252": P["dd_252"].to_numpy(float), "shock_r1": r1, "shock_idio": a["idio1"],
       "shock_volz": vz, "panic_share": share, "shock_z1": a["z1"]}
lab = None
res = []
for sname, S in (("S1", S1), ("S1idio", S1 & idio), ("S3idio", S3 & idio), ("S1mkt", S1 & mkt)):
    for k in (1, 3, 5, 10):
        Q = F.post(S, k)
        idx = np.flatnonzero(Q["s"])
        codes = out["ticker"].cat.codes.to_numpy()[idx]
        idx = idx[bt._dedup(codes, out["tix"].to_numpy()[idx], 20)]
        E = pd.DataFrame({f: np.asarray(v, float)[idx] for f, v in Q.items() if f != "s"})
        for c, v in ctx.items():
            E[c] = F.sh(v, k)[idx]          # context measured on the shock day
        sp = bt._split_labels(out["date"].iloc[idx], "uniform", 120)
        for h in (20, 60, 120):
            E[f"add{h}"] = (out[f"fwd_ret_{h}"].to_numpy(float) - out[f"fwd_dbase_{h}"].to_numpy(float))[idx]
        E["split"] = sp
        for split in ("Train", "Validation"):
            G = E[E["split"] == split]
            for f in [c for c in E.columns if not c.startswith("add") and c != "split"]:
                x = G[f].astype(float)
                for h in (20, 60, 120):
                    y = G[f"add{h}"]
                    ok = x.notna() & y.notna()
                    if ok.sum() < 50 or x[ok].nunique() < 2:
                        continue
                    rho = x[ok].rank().corr(y[ok].rank())
                    q = pd.qcut(x[ok].rank(method="first"), 3, labels=False)
                    spread = y[ok][q == 2].mean() - y[ok][q == 0].mean()
                    res.append({"shock": sname, "k": k, "split": split, "feature": f, "h": h,
                                "n": int(ok.sum()), "rho": rho, "top_minus_bottom": spread})
R = pd.DataFrame(res)
R.to_csv(bt.RESULTS / "F_post_shock_ic.csv", index=False, float_format="%.4f")
W = R[R.h == 60].pivot_table(index=["shock", "k", "feature"], columns="split", values=["rho", "top_minus_bottom"])
W.columns = [f"{a}_{b[:2]}" for a, b in W.columns]
W["same_sign"] = np.sign(W["rho_Tr"]) == np.sign(W["rho_Va"])
print(W.round(3).to_string())
