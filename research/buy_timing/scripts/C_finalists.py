"""Agent C: finalist definitions + full reporting (tables, regimes, portfolio, survivorship, by-year).
Train + Validation only. Test is NOT touched here (the Alpha Detective runs it)."""
import numpy as np
import pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts.C_common import load, run, xs_eval, RES

P = load(["sector", "tix", "ret_252", "dd_60", "dd_252", "spy_dd_252"])
tix = P["tix"].to_numpy()
P["rk_ret_252"] = P["ret_252"].groupby(P["date"]).rank(pct=True)
d60p = P["dd_60"].shift(1).to_numpy().copy()
d60p[tix < 1] = np.nan
pred = np.load(RES / "model_lgb_pred.npy")
U = ((P["dist_sma200_atr"] < 0) if "dist_sma200_atr" in P else None)

FIN = {
    # F1: momentum leaders during a market correction
    "F1_correction_momentum_leaders": ((P["spy_dd_252"] <= -0.10) & (P["rk_ret_252"] >= 0.8)).to_numpy(),
    # F2: stock-specific fall in a calm market (H16 inverted)
    "F2_fell_alone_calm_market": ((P["dd_60"] <= -0.15) & (d60p > -0.15) & (P["sec_ret_60"] >= -0.02)
                                  & (P["spy_dd_252"] > -0.05)).to_numpy(),
    # F3: RS-bottom-type LightGBM model, top quintile of predictions (fixed cut-off)
    "F3_RSB_model_top20": (np.nan_to_num(pred, nan=-9) >= 0.07815925031900406),
}

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    allt, reg, port, surv, yrs = [], [], [], [], []
    for name, m in FIN.items():
        t = run(m, name, "finalist", log=False, verbose=False)
        allt.append(t)
        reg.append(bt.regime_breakdown(m, name, horizon=60))
        port.append(bt.portfolio_sim(m, hold=60, max_positions=20, name=name))
        for sname, extra in (("all", np.ones(len(P), bool)),
                             ("drop_dd252_le_-50%", (P["dd_252"] > -0.5).to_numpy()),
                             ("large_liquid_rk_dvol>=0.5", (P["rk_dvol"] >= 0.5).to_numpy()),
                             ("stocks_listed_by_2002", P["ticker"].map(P.groupby("ticker", observed=True)["date"].min() <= pd.Timestamp("2002-12-31")).astype(bool).to_numpy())):
            mm = m & extra
            a = bt.evaluate(mm, f"{name}|{sname}", horizons=(20, 60, 120))
            x = xs_eval(mm, f"{name}|{sname}")
            surv.append(a.merge(x.drop(columns=["n"]), on=["name", "split", "horizon"]))
        S = bt.signal_rows(m)
        O = bt._outcomes()
        S = S.merge(O[["date", "ticker", "fwd_xsdd_60"]], on=["date", "ticker"], how="left")
        S["year"] = S["date"].dt.year
        S["alpha_dd_60"] = S["fwd_ret_60"] - S["fwd_dbase_60"]
        S["xsdd_60"] = S["fwd_ret_60"] - S["fwd_xsdd_60"]
        y = S[S["date"] <= "2021-06-30"].groupby("year").agg(n=("alpha_dd_60", "size"), alpha_dd_60=("alpha_dd_60", "mean"),
                                                              xsdd_60=("xsdd_60", "mean"))
        y.insert(0, "name", name)
        yrs.append(y.reset_index())
    pd.concat(allt).to_csv(RES / "finalists_tables.csv", index=False, float_format="%.5f")
    R = pd.concat(reg)
    R.to_csv(RES / "finalists_regimes.csv", index=False, float_format="%.5f")
    PT = pd.concat(port)
    PT.to_csv(RES / "finalists_portfolio.csv", index=False, float_format="%.5f")
    SV = pd.concat(surv)
    SV.to_csv(RES / "finalists_survivorship.csv", index=False, float_format="%.5f")
    Y = pd.concat(yrs)
    Y.to_csv(RES / "finalists_by_year.csv", index=False, float_format="%.5f")
    print(PT.round(4).to_string())
    print(R[["name", "split", "regime_type", "regime", "n", "alpha", "t_alpha", "alpha_dd", "t_alpha_dd", "ex_spy"]].round(4).to_string())
    print(SV[SV.horizon.isin([60, 120])][["name", "split", "horizon", "n", "alpha", "alpha_dd", "t_alpha_dd", "xsdd_alpha", "t_xsdd", "ex_spy", "ex_sector"]].round(4).to_string())
    print(Y.round(4).to_string())
