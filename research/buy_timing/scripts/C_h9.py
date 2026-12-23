"""Agent C: H9 / CIO approaches 5-6 as row-level signals (Train + Validation only)."""
import numpy as np
import pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts.C_common import load, run, episodes, etf_close

P = load(["sector", "tix", "ret_252", "spy_dd_252", "spy_ret_20", "dist_sma200_atr", "downcap_60"])
P["rk_ret_252"] = P["ret_252"].groupby(P["date"]).rank(pct=True)
dd = P["spy_dd_252"]
rk = P["rk_rel_spy_peak"]
trig10, _ = episodes(etf_close("SPY"), -0.10)
trig15, _ = episodes(etf_close("SPY"), -0.15)
T10 = P["date"].isin(trig10)
T15 = P["date"].isin(trig15)
V = {}
V["C_H9_trig10_rsQ5"] = ("H9", T10 & (rk >= 0.8))
V["C_CIO5_trig10_rsQ1"] = ("CIO5_losers", T10 & (rk <= 0.2))
V["C_H9_trig15_rsQ5"] = ("H9", T15 & (rk >= 0.8))
V["C_CIO5_trig15_rsQ1"] = ("CIO5_losers", T15 & (rk <= 0.2))
for thr in (-0.05, -0.10, -0.15, -0.20):
    k = int(-thr * 100)
    V[f"C_H9_spydd{k}_rsQ5"] = ("H9", (dd <= thr) & (rk >= 0.8))
    V[f"C_CIO5_spydd{k}_rsQ1"] = ("CIO5_losers", (dd <= thr) & (rk <= 0.2))
V["C_H9_spydd10_rsD10"] = ("H9", (dd <= -0.10) & (rk >= 0.9))
V["C_CIO5_spydd10_rsD1"] = ("CIO5_losers", (dd <= -0.10) & (rk <= 0.1))
V["C_H9_spydd10_cap050"] = ("H9", (dd <= -0.10) & (P["cap_spy_peak"] <= 0.5))
V["C_H9_spydd10_downcap60_050"] = ("H9", (dd <= -0.10) & (P["downcap_60"] <= 0.5))
V["C_H9_spydd10_rsQ5_below200"] = ("H9", (dd <= -0.10) & (rk >= 0.8) & (P["dist_sma200_atr"] < 0))
V["C_H9_spydd10_rsQ5_spyup20"] = ("H9", (dd <= -0.10) & (rk >= 0.8) & (P["spy_ret_20"] > 0))
V["C_CIO5_spydd10_rsQ1_spyup20"] = ("CIO5_losers", (dd <= -0.10) & (rk <= 0.2) & (P["spy_ret_20"] > 0))
V["C_CIO6_spydd10_momQ5"] = ("CIO6_momentum", (dd <= -0.10) & (P["rk_ret_252"] >= 0.8))
V["C_CIO6_spydd10_momQ1"] = ("CIO6_momentum", (dd <= -0.10) & (P["rk_ret_252"] <= 0.2))
sdd, rks = P["sec_dd_252"], P["rk_rel_sec_peak"]
V["C_CIO6_secdd15_rsQ5"] = ("CIO6_sector", (sdd <= -0.15) & (rks >= 0.8))
V["C_CIO5_secdd15_rsQ1"] = ("CIO5_losers", (sdd <= -0.15) & (rks <= 0.2))
V["C_CIO6_secdd10only_rsQ5"] = ("CIO6_sector", (sdd <= -0.10) & (dd > -0.05) & (rks >= 0.8))
V["C_CIO5_secdd10only_rsQ1"] = ("CIO5_losers", (sdd <= -0.10) & (dd > -0.05) & (rks <= 0.2))
if __name__ == "__main__":
    for name, (hyp, m) in V.items():
        run(m.to_numpy(), name, hyp)
