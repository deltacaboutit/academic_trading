"""Agent A: survivorship-free stress test on ETFs (SPY, QQQ, IWM and the 11 sector SPDRs).

The finalist rules are rebuilt on each ETF's own OHLCV with the panel's formulas
(dd_60 close-based, Wilder RSI(2), relative volume V/mean(V,50) max over 5 days, lowest-Low age over 20);
the market gauges (breadth_a50, vix_pct_252) are taken from the panel by date. Entry = next open,
outcome r_h = C_{t+h}/O_{t+1} - 1 - 0.2%. 20-day de-dup per ETF.
  alpha    = r_h - mean r_h of the same ETF in the same calendar year (random-entry benchmark)
  alpha_dd = r_h - mean r_h of ALL ETF-days in the same year and the same dd_252 bucket (bt.DD_BUCKETS)
t-statistics: Newey-West on monthly means (as in bt). Train/Validation split dates as in A_common.
Because the gauges are market-wide, signals on different ETFs on the same day are highly correlated:
the monthly t-stat accounts for that only partially. Output: results/A_etf.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt, panel
from research.buy_timing.scripts.A_common import split_of

ETFS = ["SPY", "QQQ", "IWM", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]


def etf_frame(t, mkt):
    d = panel.load_etf(t)
    d = d[d["Volume"] > 0]
    O, H, L, C, V = (d[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    f = pd.DataFrame(index=d.index)
    f["dd_60"] = C / C.rolling(60).max() - 1
    f["dd_252"] = C / C.rolling(252).max() - 1
    f["rsi_2"] = panel.rsi(C, 2)
    f["vrel_max5"] = (V / V.rolling(50).mean()).rolling(5).max()
    f["lo_age20"] = panel.age_of_extreme(L.to_numpy(), 20, "min")
    for h in (20, 60, 120):
        f[f"r{h}"] = C.shift(-h) / O.shift(-1) - 1 - bt.COST_RT
    f = f.join(mkt, how="left")
    f["ticker"] = t
    f["tix"] = np.arange(len(f))
    return f.reset_index().rename(columns={"index": "date"})


def main():
    P = bt.load_panel(["breadth_a50", "vix_pct_252"])
    mkt = P.drop_duplicates("date").set_index("date")[["breadth_a50", "vix_pct_252"]]
    del P
    F = pd.concat([etf_frame(t, mkt) for t in ETFS], ignore_index=True)
    F = F[F["date"] >= "2001-10-01"].reset_index(drop=True)
    yr = F["date"].dt.year
    b = pd.cut(F["dd_252"], bt.DD_BUCKETS, labels=False)
    for h in (20, 60, 120):
        F[f"base{h}"] = F.groupby(["ticker", yr])[f"r{h}"].transform("mean")
        F[f"dbase{h}"] = F.groupby([yr, b])[f"r{h}"].transform("mean")
    prev3 = F.groupby("ticker")["rsi_2"].shift(3)
    dip, q = F["dd_60"] <= -0.10, F["vrel_max5"] < 1.5
    rules = {
        "ETF_F1_quiet_oversold_washout": dip & (F["rsi_2"] < 5) & q & (F["breadth_a50"] < 0.25),
        "ETF_F2_stabilised_oversold_washout": dip & (prev3 < 5) & (F["lo_age20"] >= 3) & (F["breadth_a50"] < 0.25),
        "ETF_F3_quiet_oversold_vixpanic": dip & (F["rsi_2"] < 5) & q & (F["vix_pct_252"] >= 0.9),
        "ETF_dip5_rsi2<5_(no gauge)": (F["dd_60"] <= -0.05) & (F["rsi_2"] < 5),
        "ETF_F1_without_volume_filter": dip & (F["rsi_2"] < 5) & (F["breadth_a50"] < 0.25),
    }
    lab = split_of(F["date"])
    codes = F["ticker"].astype("category").cat.codes.to_numpy()
    rows = []
    for name, m in rules.items():
        idx = np.flatnonzero(m.fillna(False).to_numpy())
        idx = idx[bt._dedup(codes[idx], F["tix"].to_numpy()[idx], 20)]
        for part in ("Train", "Validation"):
            S = F.iloc[idx[lab[idx] == part]]
            for h in (20, 60, 120):
                S2 = S[S[f"r{h}"].notna()]
                mon = S2["date"].dt.to_period("M")
                a = S2[f"r{h}"] - S2[f"base{h}"]
                ad = S2[f"r{h}"] - S2[f"dbase{h}"]
                lags = int(np.ceil(h / 21)) + 1
                rows.append({"name": name, "split": part, "horizon": h, "n": len(S2), "n_etfs": S2["ticker"].nunique(),
                             "n_months": mon.nunique(), "mean_ret": S2[f"r{h}"].mean(),
                             "alpha": a.mean(), "t_alpha": bt.nw_tstat(a.groupby(mon).mean().to_numpy(), lags),
                             "alpha_dd": ad.mean(), "t_alpha_dd": bt.nw_tstat(ad.groupby(mon).mean().to_numpy(), lags),
                             "hit": (S2[f"r{h}"] > 0).mean()})
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / "A_etf.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    print(R.round(4).to_string())


if __name__ == "__main__":
    main()
