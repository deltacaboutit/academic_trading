"""Agent B -- H17: EARLY vs CONFIRMED vs DELAYED entry on the SAME candidate setups.

Episode (candidate setup): starts on day S when the stock closes >= 20% below its 252-day closing
high AND below its 50-day SMA, at least 120 trading days after the previous episode's start for that
stock. Each entry model may enter at most once, on the first qualifying day in [S, S+120].
All entry conditions use data through the close of the entry day (decision at close, fill next open).

Models
  NAIVE        enter on S itself
  E_QUIET      EARLY: dd_20 <= -8%, downvol_chg_20 < -0.3, below SMA50 (quiet decline, the H5 finding)
  E_CLUES2     EARLY: dd_20 <= -8%, below SMA50, >= 2 buying-pressure clues (B_rules2 definition)
  E_OVERSOLD   EARLY (price-only control): dd_20 <= -8%, RSI(2) < 10, below SMA50
  E_RS         EARLY: relative-strength line vs sector at a 20-day high while price is not, ret_20 < 0
  C_STRUCT     CONFIRMED: latest confirmed swing low is higher than the previous one AND the close
               crosses above the latest confirmed swing high
  C_FAILBD     CONFIRMED-lite: failed breakdown of the 60-day low (close back above within 5 days)
  D_SMA50      DELAYED: close crosses above the 50-day SMA
  D_BRK50      DELAYED: close above the prior 50-day high (breakout)

Episode-level look-ahead measures (evaluation only): episode low = lowest close in [S, S+120];
"big winner" = the max close in the 250 days after the episode low is >= 1.5x the low.
Capture = (peak - entry) / (peak - low) for big winners, 0 if no entry or entry at/above the peak.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt, panel
from research.buy_timing.scripts.B_common import RES, load_custom, run, short

WIN = 120
PC = ["tix", "dd_252", "dd_20", "dist_sma50_atr", "downvol_chg_20", "ad_div_20", "rel_sec_20", "rsi_2",
      "ret_20", "higher_low", "failed_bd_60"]
CC = ["upvol_chg_20", "ll_ad_div", "bars_since_sl_conf", "dist_swing_high_atr", "x_sma50", "brk_hi50",
      "rs_at_hi20", "px_at_hi20"]
MODELS = ["NAIVE", "E_QUIET", "E_CLUES2", "E_OVERSOLD", "E_RS", "C_STRUCT", "C_FAILBD", "D_SMA50", "D_BRK50"]


def conditions(P):
    tix = P["tix"].to_numpy()
    below = P.dist_sma50_atr < 0
    nearlow = (P.dd_20 <= -0.08) & below
    clues = pd.concat([(P.downvol_chg_20 < -0.2), (P.ad_div_20 > 0.3), (P.rel_sec_20 > 0),
                       (P.upvol_chg_20 > 0.3), (P.ll_ad_div > 0) & (P.bars_since_sl_conf <= 10)], axis=1).sum(axis=1)
    sh = P.dist_swing_high_atr.to_numpy()
    psh = np.roll(sh, 1)
    psh[tix == 0] = np.nan
    cross_sh = (sh > 0) & (psh <= 0)
    cond = {
        "NAIVE": np.ones(len(P), bool),
        "E_QUIET": (nearlow & (P.downvol_chg_20 < -0.3)).to_numpy(),
        "E_CLUES2": (nearlow & (clues >= 2)).to_numpy(),
        "E_OVERSOLD": (nearlow & (P.rsi_2 < 10)).to_numpy(),
        "E_RS": ((P.dd_252 <= -0.15) & below & (P.rs_at_hi20 == 1) & (P.px_at_hi20 == 0) & (P.ret_20 < 0)).to_numpy(),
        "C_STRUCT": ((P.higher_low == 1).to_numpy() & cross_sh),
        "C_FAILBD": (P.failed_bd_60 == 1).to_numpy(),
        "D_SMA50": (P.x_sma50 == 1).to_numpy(),
        "D_BRK50": (P.brk_hi50 == 1).to_numpy(),
    }
    start_ok = ((P.dd_252 <= -0.20) & below).to_numpy()
    return cond, start_ok


def episodes(P, cond, start_ok):
    """Returns episode table and, per model, a boolean entry mask aligned to panel rows."""
    codes = P["ticker"].cat.codes.to_numpy()
    cats = P["ticker"].cat.categories
    bounds = np.flatnonzero(np.diff(codes)) + 1
    starts = np.r_[0, bounds]
    ends = np.r_[bounds, len(P)]
    masks = {m: np.zeros(len(P), bool) for m in MODELS}
    rows = []
    for a, b in zip(starts, ends):
        tkr = str(cats[codes[a]])
        d = panel.load_stock(tkr)
        C = d["Close"].to_numpy()
        O = d["Open"].to_numpy()
        assert len(C) == b - a, tkr
        so = start_ok[a:b]
        last = -10 ** 9
        n = b - a
        for s in np.flatnonzero(so):
            if s - last < WIN:
                continue
            last = s
            w_end = min(s + WIN, n - 1)
            lo_i = s + int(np.argmin(C[s:w_end + 1]))
            lo = C[lo_i]
            pk_end = min(lo_i + 250, n - 1)
            if pk_end > lo_i:
                pk_i = lo_i + 1 + int(np.argmax(C[lo_i + 1:pk_end + 1]))
                pk = C[pk_i]
            else:
                pk_i, pk = lo_i, lo
            complete = (s + WIN <= n - 1) and (lo_i + 250 <= n - 1)
            r = {"ticker": tkr, "start_row": a + s, "date": d.index[s], "low_day": lo_i - s,
                 "low": lo, "peak": pk, "rally": pk / lo - 1, "complete": complete}
            for m in MODELS:
                hit = np.flatnonzero(cond[m][a + s:a + w_end + 1])
                if len(hit) and s + hit[0] + 1 < n:
                    e = s + hit[0]
                    masks[m][a + e] = True
                    ep = O[e + 1]
                    r[f"{m}_day"] = e - s
                    r[f"{m}_vs_low"] = ep / lo - 1
                    r[f"{m}_cap"] = max(0.0, (pk - ep) / (pk - lo)) if (pk > lo and e < pk_i) else 0.0
                else:
                    r[f"{m}_day"] = np.nan
                    r[f"{m}_vs_low"] = np.nan
                    r[f"{m}_cap"] = 0.0
            rows.append(r)
    return pd.DataFrame(rows), masks


def episode_summary(E):
    E = E[E["complete"]].copy()
    lab = bt._split_labels(E["date"], "uniform", 120)
    E["split"] = lab
    E = E[E["split"].isin(["Train", "Validation"])]
    E["big"] = E["rally"] >= 0.5
    out = []
    for sp, g in E.groupby("split"):
        for m in MODELS:
            filled = g[f"{m}_day"].notna()
            big = g["big"]
            out.append({"split": sp, "model": m, "episodes": len(g), "fill_rate": filled.mean(),
                        "median_day": g.loc[filled, f"{m}_day"].median(),
                        "before_low_share": (g.loc[filled, f"{m}_day"] < g.loc[filled, "low_day"]).mean(),
                        "median_entry_vs_low": g.loc[filled, f"{m}_vs_low"].median(),
                        "big_winners": int(big.sum()),
                        "big_fill_rate": filled[big].mean(),
                        "capture_big": g.loc[big, f"{m}_cap"].mean(),
                        "capture_big_if_filled": g.loc[big & filled, f"{m}_cap"].mean()})
    return pd.DataFrame(out)


def main():
    P = bt.load_panel(PC)
    C = load_custom(CC)
    for c in CC:
        P[c] = C[c].to_numpy()
    del C
    cond, start_ok = conditions(P)
    E, masks = episodes(P, cond, start_ok)
    E.to_csv(RES / "h17_episodes.csv", index=False, float_format="%.4f")
    print("episodes", len(E))
    summ = episode_summary(E)
    summ.to_csv(RES / "h17_episode_summary.csv", index=False, float_format="%.4f")
    print(summ.round(3).to_string())
    rows = []
    for m in MODELS:
        r = run(masks[m], f"B_h17_{m}", "H17", note="one entry per >=20% drawdown episode (120d window)")
        rows.append(r)
        print(short(r), flush=True)
    pd.DataFrame(rows).to_csv(RES / "h17_models.csv", index=False, float_format="%.5f")
    np.savez_compressed(bt.CACHE / "B_h17_masks.npz", **masks)


if __name__ == "__main__":
    main()
