"""Agent C: follow-up variants (momentum-leader refinements, H16 in weak markets, references)."""
import numpy as np
import pandas as pd
from research.buy_timing.scripts.C_common import load, run

P = load(["sector", "tix", "ret_20", "ret_252", "dd_60", "spy_dd_252", "dist_sma200_atr"])
tix = P["tix"].to_numpy()
g = P["date"]
P["rk_ret_252"] = P["ret_252"].groupby(g).rank(pct=True)
P["rk_mom121"] = ((1 + P["ret_252"]) / (1 + P["ret_20"]) - 1).groupby(g).rank(pct=True)
P["rk_ret_252_sec"] = P["ret_252"].groupby([g, P["sector"]], observed=True).rank(pct=True)
dd = P["spy_dd_252"]
d60p = P["dd_60"].shift(1).to_numpy().copy(); d60p[tix < 1] = np.nan
ev15 = (P["dd_60"] <= -0.15) & (d60p > -0.15)
V = {
    "C_REF_spydd10_all": ("reference", dd <= -0.10),
    "C_CIO6_spydd5_momQ5": ("CIO6_momentum", (dd <= -0.05) & (P["rk_ret_252"] >= 0.8)),
    "C_CIO6_spydd15_momQ5": ("CIO6_momentum", (dd <= -0.15) & (P["rk_ret_252"] >= 0.8)),
    "C_CIO6_spydd10_mom121Q5": ("CIO6_momentum", (dd <= -0.10) & (P["rk_mom121"] >= 0.8)),
    "C_CIO6_spydd10_momQ5_rsQ5": ("CIO6_momentum", (dd <= -0.10) & (P["rk_ret_252"] >= 0.8) & (P["rk_rel_spy_peak"] >= 0.8)),
    "C_CIO6_spydd10_momQ5_rsQ1": ("CIO6_momentum", (dd <= -0.10) & (P["rk_ret_252"] >= 0.8) & (P["rk_rel_spy_peak"] <= 0.2)),
    "C_CIO6_secdd15_secmomQ5": ("CIO6_sector", (P["sec_dd_252"] <= -0.15) & (P["rk_ret_252_sec"] >= 0.8)),
    "C_H16_dd15_alone_spyweak": ("H16", ev15 & (P["sec_ret_60"] >= -0.02) & (dd <= -0.05)),
    "C_H16_dd15_alone_above200spy": ("H16", ev15 & (P["sec_ret_60"] >= -0.02) & (dd > -0.05)),
}
if __name__ == "__main__":
    for k, (h, m) in V.items():
        run(m.to_numpy(), k, h, log=(h != "reference"))
