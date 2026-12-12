"""Agent A: "buy at the climax" vs "buy after stabilisation" on the SAME events (self-controlled).

For each event (signal at the close of day e, after bt-style 20-day de-dup per stock):
  entry_k = OPEN of row e+1+k (k = 0 means buy next morning, k > 0 means wait k more days)
  exit    = CLOSE of row e+61+10 = e+71 for every k (common exit, so returns differ only by entry price)
  r_k     = C[e+71] / O[e+1+k] - 1 (gross)
  event low = min Low over rows e-4..e;  "held through k" = no Low in rows e+1..e+k below the event low
Policy "wait k days and buy only if it held" vs "buy now":
  * held share, mean r_0 and r_k on the held events (entry-price advantage of buying early = r_0 - r_k),
  * mean r_0 on the broken events (the falling-knife cost avoided by waiting),
  * MAE: min Low over e+1..e+21 / O[e+1] - 1 for k=0; and for k from its own entry.
Event sets (Train = signal dates 2001-10..2016-06, Validation = 2017-01..2020-12):
  CLIMAX      : A_clmx (down day, vol_z50 >= 2, 5-day drop <= -2.5 ATR)
  WASH_OS     : dd_60 <= -10% & rsi_2 < 5 & breadth_a50 < 0.25
  OS_NOWASH   : dd_60 <= -10% & rsi_2 < 5 & breadth_a50 >= 0.25
Output: results/A_entry_timing.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt, panel
from research.buy_timing.scripts.A_common import load, split_of

KS = (0, 1, 2, 3, 5, 10)
EXIT = 71


def main():
    P = load(["A_clmx"], ["tix", "dd_60", "rsi_2", "breadth_a50"])
    lab = split_of(P["date"])
    dip_os = (P["dd_60"].to_numpy() <= -0.10) & (P["rsi_2"].to_numpy() < 5)
    w = P["breadth_a50"].to_numpy()
    sets = {"CLIMAX": P["A_clmx"].to_numpy() > 0.5, "WASH_OS": dip_os & (w < 0.25), "OS_NOWASH": dip_os & (w >= 0.25)}
    codes = P["ticker"].cat.codes.to_numpy()
    tix = P["tix"].to_numpy()
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    ends = np.r_[starts[1:], len(P)]
    # price arrays aligned to panel rows
    Oa, Ha, La, Ca = (np.full(len(P), np.nan) for _ in range(4))
    for s, e in zip(starts, ends):
        t = P["ticker"].cat.categories[codes[s]]
        d = panel.load_stock(t)
        d = d.reindex(P["date"].iloc[s:e].to_numpy())
        Oa[s:e], Ha[s:e], La[s:e], Ca[s:e] = (d[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    end_of = np.repeat(ends, ends - starts)
    rows = []
    for sname, m in sets.items():
        idx = np.flatnonzero(m)
        idx = idx[bt._dedup(codes[idx], tix[idx], 20)]
        idx = idx[(idx + EXIT < end_of[idx]) & (tix[idx] >= 4)]
        for part in ("Train", "Validation"):
            ii = idx[lab[idx] == part]
            evlow = np.min(np.stack([La[ii - j] for j in range(5)]), axis=0)
            e0 = Oa[ii + 1]
            cx = Ca[ii + EXIT]
            r0 = cx / e0 - 1
            mae0 = np.min(np.stack([La[ii + j] for j in range(1, 22)]), axis=0) / e0 - 1
            for k in KS:
                if k == 0:
                    held = np.ones(len(ii), bool)
                else:
                    held = np.min(np.stack([La[ii + j] for j in range(1, k + 1)]), axis=0) >= evlow
                ek = Oa[ii + 1 + k]
                rk = cx / ek - 1
                maek = np.min(np.stack([La[ii + 1 + k + j] for j in range(0, 21)]), axis=0) / ek - 1
                rows.append({"set": sname, "split": part, "k": k, "n_events": len(ii), "held_share": held.mean(),
                             "r0_all": np.nanmean(r0), "r0_held": np.nanmean(r0[held]), "rk_held": np.nanmean(rk[held]),
                             "entry_adv_r0_minus_rk_held": np.nanmean(r0[held] - rk[held]),
                             "entry_price_k_vs_0_held": np.nanmean(ek[held] / e0[held] - 1),
                             "r0_broken": np.nanmean(r0[~held]) if (~held).any() else np.nan,
                             "mae20_from0_held": np.nanmean(mae0[held]),
                             "mae20_from0_broken": np.nanmean(mae0[~held]) if (~held).any() else np.nan,
                             "mae20_fromk_held": np.nanmean(maek[held]),
                             "too_early_share_k0": np.nanmean(mae0 < -0.10),
                             "p_r0_pos_broken": np.nanmean(r0[~held] > 0) if (~held).any() else np.nan})
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / "A_entry_timing.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(R.round(4).to_string())


if __name__ == "__main__":
    main()
