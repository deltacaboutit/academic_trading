"""Agent F finalists: full tables, regime breakdown, portfolio simulation, survivorship stress test,
controls and required comparisons. Train + Validation only (Test sealed)."""
import numpy as np, pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts import F_lib as F

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
P, X = F.data()
a = F._D["a"]
r1, vz, gap, zgap = a["r1"], a["volz"], a["gap"], a["zgap"]
dd252 = P["dd_252"].to_numpy(float)


def finalists():
    idio = (a["sec_r1"] > -0.01) & (a["spy_r1"] > -0.01) & (a["idio1"] <= -0.04)
    broad = (a["sec_r1"] <= -0.01) | (a["spy_r1"] <= -0.01)
    share = F.date_share(np.nan_to_num((r1 <= -0.04).astype(float)) > 0)
    f1 = (r1 <= -0.05) & broad & (a["rs252_pct"] >= 0.7)
    f2 = F.shb((r1 <= -0.05) & (vz >= 2) & (share >= 0.10), 5)
    f3 = (gap <= -0.03) & (zgap <= -2.5) & (vz >= 2) & (r1 <= -0.03) & idio
    return {"F_WINNER_BROAD_SHOCK": f1, "F_PANIC_SHOCK_W5": f2, "F_GAP_WAIT": f3}


if __name__ == "__main__":
    fin = finalists()
    cols = ["name", "split", "horizon", "n", "n_stocks", "n_months", "mean_ret", "alpha", "t_alpha", "alpha_dd",
            "t_alpha_dd", "ex_spy", "ex_sector", "hit", "p_beat_spy", "mae", "mfe", "ttp_median", "too_early"]
    tabs, regs, sims, surv = [], [], [], []
    for nm, m in fin.items():
        t = bt.evaluate(m, nm); tabs.append(t)
        print(f"\n===== {nm}"); print(t[cols].round(4).to_string(index=False))
        s = bt.evaluate(m & (dd252 > -0.5), nm + "_ex_dd50", horizons=(20, 60, 120)); surv.append(s)
        print(" -- survivorship stress (dd_252 > -50%)"); print(F.show(s))
        r = bt.regime_breakdown(m, nm, horizon=60); regs.append(r)
        print(" -- regimes (h=60)")
        print(r[["regime_type", "regime", "split", "n", "alpha", "alpha_dd", "t_alpha_dd", "ex_spy", "hit"]].round(4).to_string(index=False))
        for mp in (10, 20):
            ps = bt.portfolio_sim(m, hold=60, max_positions=mp, name=f"{nm}_mp{mp}"); sims.append(ps)
            print(ps.round(4).to_string(index=False))
    pd.concat(tabs).to_csv(bt.RESULTS / "F_finalists.csv", index=False, float_format="%.5f")
    pd.concat(surv).to_csv(bt.RESULTS / "F_finalists_survivorship.csv", index=False, float_format="%.5f")
    pd.concat(regs).to_csv(bt.RESULTS / "F_finalists_regimes.csv", index=False, float_format="%.5f")
    pd.concat(sims).to_csv(bt.RESULTS / "F_finalists_portfolio.csv", index=False, float_format="%.5f")

    # required comparisons (same evaluator, alpha_dd added)
    comp = dict(bt.baseline_signals())
    ch = pd.read_csv(bt.BT_DIR.parent / "team" / "baseline" / "buy_horizons" / "buy_events.csv",
                     usecols=["ticker", "signal_date"]).rename(columns={"signal_date": "date"})
    comp["champion_buy"] = ch
    comp["ctrl_rs70_everyday"] = a["rs252_pct"] >= 0.7
    comp["ctrl_rs70_drop3"] = (a["rs252_pct"] >= 0.7) & (r1 <= -0.03)
    rows = []
    for nm, s in comp.items():
        t = bt.evaluate(s, nm, horizons=(20, 60, 120))
        rows.append(t)
    C = pd.concat(rows)
    C.to_csv(bt.RESULTS / "F_comparisons.csv", index=False, float_format="%.5f")
    print("\n===== comparisons"); print(F.show(C))
