"""Agent E: full report numbers for the finalists (Train + Validation only; Test sealed).

F1  E_top5d_lgb_nosize : model, daily top 5% of predicted alpha among bottom candidates (>= 20 that day)
F2  E_R2_winner_pullback_rally1.0 : candidate AND close > 2x its 252-day low close

For each: full evaluate table, regime breakdown, portfolio simulation, survivorship stress tests
(dd_252 <= -50% removed; large/liquid names only = dvol_rank >= 0.4 on the date), and for F2 the same
rule on SPY/QQQ/IWM + sector ETFs (computed here, outcomes up to 2021-06-30 only).

    python -m research.buy_timing.scripts.E_finalists
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.E_data import OUT
from research.buy_timing.scripts.E_eval import signals
from research.buy_timing.scripts.E_util import extra, summarise

ETFS = ["SPY", "QQQ", "IWM", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]


def etf_rule_test():
    rows = []
    for t in ETFS:
        d = pd.read_parquet(bt.BT_DIR.parent.parent / "price_data" / f"{t}.parquet")
        c, o = d["Close"].astype(float), d["Open"].astype(float)
        dd60 = c / c.rolling(60, min_periods=60).max() - 1
        dd252 = c / c.rolling(252, min_periods=252).max() - 1
        rally = c / c.rolling(252, min_periods=252).min() - 1
        fwd = c.shift(-60) / o.shift(-1) - 1 - bt.COST_RT
        df = pd.DataFrame({"sig": ((dd60 <= -0.10) | (dd252 <= -0.15)) & (rally > 1.0),
                           "cand": (dd60 <= -0.10) | (dd252 <= -0.15), "fwd": fwd})
        df = df[(df.index <= "2021-03-31")]          # 60-day window ends before Test
        df["base"] = df.groupby(df.index.year)["fwd"].transform("mean")
        for k in ("sig", "cand"):
            s = df[df[k]]
            # de-duplicate within 20 rows
            keep, last = [], -10 ** 9
            pos = np.flatnonzero(df[k].to_numpy())
            for p in pos:
                if p - last >= 20:
                    keep.append(p)
                    last = p
            s = df.iloc[keep]
            rows.append({"etf": t, "signal": k, "n": len(s), "alpha60": (s["fwd"] - s["base"]).mean(),
                         "ret60": s["fwd"].mean(), "dates": ",".join(str(x.date()) for x in s.index[:6])})
    return pd.DataFrame(rows)


def main():
    out = bt._outcomes()
    n = len(out)
    sig, score = signals("lgb_nosize", n)
    P = bt.load_panel(["dd_60", "dd_252", "rally_252low"])
    cand = ((P["dd_60"] <= -0.10) | (P["dd_252"] <= -0.15)).to_numpy()
    F = {"F1_top5d_lgb_nosize": sig["top5d_lgb_nosize"],
         "F2_winner_pullback": cand & (P["rally_252low"] > 1.0).to_numpy()}
    dv = pd.read_parquet(OUT, columns=["row", "dvol_rank"])
    big = np.zeros(n, bool)
    big[dv["row"].to_numpy()[dv["dvol_rank"].to_numpy() >= 0.4]] = True
    not_deep = ~(P["dd_252"] <= -0.5).to_numpy()
    full, reg, port, stress = [], [], [], []
    for k, m in F.items():
        m = m & (out["date"] <= "2021-06-30").to_numpy()
        full.append(bt.evaluate(m, k))
        reg.append(bt.regime_breakdown(m, k, horizon=60))
        port.append(bt.portfolio_sim(m, hold=60, max_positions=20, name=k,
                                     score=score if k.startswith("F1") else None))
        for tag, mm in (("all", m), ("ex_dd252<=-50%", m & not_deep), ("large_dvol_rank>=0.4", m & big),
                        ("large_and_ex50", m & big & not_deep)):
            r = summarise(bt.evaluate(mm, f"{k}_{tag}", horizons=(20, 60, 120)), k)
            r.update(extra(mm))
            r["subset"] = tag
            stress.append(r)
        print("done", k, flush=True)
    pd.concat(full).to_csv(bt.RESULTS / "E_finalists_full.csv", index=False, float_format="%.5f")
    pd.concat(reg).to_csv(bt.RESULTS / "E_finalists_regime.csv", index=False, float_format="%.5f")
    pd.concat(port).to_csv(bt.RESULTS / "E_finalists_portfolio.csv", index=False, float_format="%.5f")
    pd.DataFrame(stress).to_csv(bt.RESULTS / "E_finalists_stress.csv", index=False, float_format="%.5f")
    E = etf_rule_test()
    E.to_csv(bt.RESULTS / "E_F2_etf.csv", index=False, float_format="%.5f")
    print(E.to_string())


if __name__ == "__main__":
    main()
