"""Agent B -- single-feature rule families (H5, H6, H7, H8, CIO experiments 2-5).

All signals: decision at the close of t (features through t), entry next open, harness evaluator,
20-day per-stock de-dup, Train + Validation only. Every variant is logged (registry.csv and
results/B/B_variants.csv).

Candidate-setup universe ("SETUP"): dd_252 <= -15% and close below its 50-day SMA.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.B_common import load_custom, first_true, prev, run, short

PCOLS = ["tix", "dd_252", "dd_20", "dd_60", "ret_20", "ret_120", "dist_sma50_atr", "dist_sma200_atr",
         "downvol_chg_20", "downvol_slope_20", "updown_vol_20", "cmf_20", "ad_div_20", "obv_slope_20",
         "avwap_low60_atr", "days_since_60low", "higher_low", "vol_ratio_10_60", "rs_chg_10", "rel_sec_20",
         "failed_bd_60", "failed_bd_20", "vol_z50", "rsi_2", "clv"]
CCOLS = ["downvol_rel_10", "upvol_rel_10", "upvol_chg_20", "tr_ratio_10_60", "ll_ad_div", "ll_obv_div",
         "bars_since_sl_conf", "climax", "bars_since_climax", "held_climax_low", "rv10_vs_climax_peak",
         "x_sma50", "x_sma20", "brk_hi50", "rs_at_hi20", "px_at_hi20", "dist_swing_high_atr"]


def load():
    P = bt.load_panel(PCOLS)
    C = load_custom(CCOLS)
    for c in CCOLS:
        P[c] = C[c].to_numpy()
    return P


def variants(P):
    tix = P["tix"].to_numpy()
    S15 = (P.dd_252 <= -0.15) & (P.dist_sma50_atr < 0)
    S20 = (P.dd_252 <= -0.20) & (P.dist_sma50_atr < 0)
    V = {}
    # ---- reference: the setup itself and simple depth/reversal controls ----
    V["REF"] = {
        "B_ref_setup15": S15,
        "B_ref_setup20": S20,
        "B_ref_setup15_rsi2lt10": S15 & (P.rsi_2 < 10),
    }
    # ---- H5 down-volume contraction while below SMA50 ----
    V["H5"] = {
        "B_h5_dvchg_lt0": S15 & (P.downvol_chg_20 < 0),
        "B_h5_dvchg_lt-0.2": S15 & (P.downvol_chg_20 < -0.2),
        "B_h5_dvchg_lt-0.4": S15 & (P.downvol_chg_20 < -0.4),
        "B_h5_dvslope_lt-0.02": S15 & (P.downvol_slope_20 < -0.02),
        "B_h5_dvslope_lt-0.04": S15 & (P.downvol_slope_20 < -0.04),
        "B_h5_dvrel10_lt0.8": S15 & (P.downvol_rel_10 < 0.8),
        "B_h5_dvrel10_lt0.7": S15 & (P.downvol_rel_10 < 0.7),
        "B_h5_dvrel10_lt0.6": S15 & (P.downvol_rel_10 < 0.6),
        # contraction while price is STILL near its lows (within 8% of the 20-day high is NOT required)
        "B_h5_dvchg-0.2_nearlow": S15 & (P.downvol_chg_20 < -0.2) & (P.dd_20 <= -0.08),
        "B_h5_dvrel0.7_nearlow": S15 & (P.downvol_rel_10 < 0.7) & (P.dd_20 <= -0.08),
        # first day of contraction (event version)
        "B_h5_dvrel0.7_first": pd.Series(first_true((S15 & (P.downvol_rel_10 < 0.7)).to_numpy(), tix)),
        "B_h5_dvchg-0.3_S20": S20 & (P.downvol_chg_20 < -0.3),
    }
    # ---- H6 accumulation / money-flow divergence ----
    fresh = P.bars_since_sl_conf <= 3
    V["H6"] = {
        "B_h6_addiv_gt0.3": S15 & (P.ad_div_20 > 0.3),
        "B_h6_addiv_gt0.5": S15 & (P.ad_div_20 > 0.5),
        "B_h6_addiv_gt0.3_ret20neg": S15 & (P.ad_div_20 > 0.3) & (P.ret_20 < -0.05),
        "B_h6_cmf_gt0_ret20neg": S15 & (P.cmf_20 > 0) & (P.ret_20 < 0),
        "B_h6_cmf_gt0.1_ret20neg": S15 & (P.cmf_20 > 0.1) & (P.ret_20 < 0),
        "B_h6_obv_gt0_ret20neg": S15 & (P.obv_slope_20 > 0) & (P.ret_20 < 0),
        "B_h6_ll_addiv_pos_fresh": S15 & (P.ll_ad_div > 0) & fresh,
        "B_h6_ll_addiv_gt0.1_fresh": S15 & (P.ll_ad_div > 0.1) & fresh,
        "B_h6_ll_obvdiv_pos_fresh": S15 & (P.ll_obv_div > 0) & fresh,
        "B_h6_ll_both_pos_fresh": S15 & (P.ll_ad_div > 0) & (P.ll_obv_div > 0) & fresh,
        "B_h6_clv5_gt0.2": None,  # filled below
    }
    clv5 = P.clv.groupby(P.ticker, observed=True).transform(lambda s: s.rolling(5).mean())
    V["H6"]["B_h6_clv5_gt0.2"] = S15 & (clv5 > 0.2) & (P.ret_20 < 0)
    # ---- H7 anchored VWAP from the 60-day low reclaim ----
    above = (P.avwap_low60_atr > 0).to_numpy()
    pa = prev(P.avwap_low60_atr, tix)
    xup = pd.Series(above & (pa <= 0).to_numpy())
    S15y = pd.Series(prev(S15.astype(float), tix).to_numpy() == 1)
    V["H7"] = {
        "B_h7_avwap_x_d5": S15y & xup & (P.days_since_60low >= 5),
        "B_h7_avwap_x_d10": S15y & xup & (P.days_since_60low >= 10),
        "B_h7_avwap_x_d20": S15y & xup & (P.days_since_60low >= 20),
        "B_h7_avwap_x_d10_vol": S15y & xup & (P.days_since_60low >= 10) & (P.vol_z50 > 0.5),
        "B_h7_avwap_x_d10_dd20": (P.dd_252 <= -0.20) & xup & (P.days_since_60low >= 10),
        "B_h7_above_avwap1atr_belowsma50": S15 & (P.avwap_low60_atr > 1) & (P.days_since_60low >= 10),
    }
    # ---- H8 volatility contraction + higher lows after an extended decline ----
    ext = (P.dd_252 <= -0.20) & (P.ret_120 < 0)
    V["H8"] = {
        "B_h8_hl_tr0.8": ext & (P.higher_low == 1) & (P.tr_ratio_10_60 < 0.8),
        "B_h8_hl_tr0.7": ext & (P.higher_low == 1) & (P.tr_ratio_10_60 < 0.7),
        "B_h8_hl_vr0.8": ext & (P.higher_low == 1) & (P.vol_ratio_10_60 < 0.8),
        "B_h8_hl_vr0.6": ext & (P.higher_low == 1) & (P.vol_ratio_10_60 < 0.6),
        "B_h8_hl_tr0.8_tight": ext & (P.higher_low == 1) & (P.tr_ratio_10_60 < 0.8) & (P.dd_20 > -0.06),
        "B_h8_hl_only": ext & (P.higher_low == 1),
        "B_h8_tr0.7_only": ext & (P.tr_ratio_10_60 < 0.7),
        "B_h8_hl_tr0.8_belowsma50": ext & (P.higher_low == 1) & (P.tr_ratio_10_60 < 0.8) & (P.dist_sma50_atr < 0),
    }
    # ---- Exp 2: upside volume rising while still below the MAs ----
    below = (P.dist_sma50_atr < 0) & (P.dist_sma200_atr < 0)
    V["EXP2"] = {
        "B_e2_updown20_gt0_below": below & (P.dd_252 <= -0.15) & (P.updown_vol_20 > 0),
        "B_e2_updown20_gt0.3_below": below & (P.dd_252 <= -0.15) & (P.updown_vol_20 > 0.3),
        "B_e2_upvolchg_gt0.3_below": below & (P.dd_252 <= -0.15) & (P.upvol_chg_20 > 0.3),
        "B_e2_upvolrel_gt1.3_below": below & (P.dd_252 <= -0.15) & (P.upvol_rel_10 > 1.3),
        "B_e2_up_gt_down_rel_below": below & (P.dd_252 <= -0.15) & (P.upvol_rel_10 > 1.1) & (P.downvol_rel_10 < 0.9),
    }
    # ---- Exp 3: relative strength improving before absolute momentum ----
    V["EXP3"] = {
        "B_e3_rschg_gt0.03_ret20neg": S15 & (P.rs_chg_10 > 0.03) & (P.ret_20 < 0),
        "B_e3_relsec_gt0_ret20neg": S15 & (P.rel_sec_20 > 0) & (P.ret_20 < 0),
        "B_e3_rshi20_not_pxhi20": S15 & (P.rs_at_hi20 == 1) & (P.px_at_hi20 == 0),
        "B_e3_rshi20_not_pxhi20_ret20neg": S15 & (P.rs_at_hi20 == 1) & (P.px_at_hi20 == 0) & (P.ret_20 < 0),
    }
    # ---- Exp 4: volatility contraction after a selling climax ----
    clw = (P.bars_since_climax >= 5) & (P.bars_since_climax <= 30) & (P.held_climax_low == 1)
    V["EXP4"] = {
        "B_e4_climax_day": (P.climax == 1) & (P.dd_252 <= -0.15),
        "B_e4_postclimax_held": clw & (P.dd_252 <= -0.15),
        "B_e4_postclimax_held_rv0.6": clw & (P.dd_252 <= -0.15) & (P.rv10_vs_climax_peak < 0.6),
        "B_e4_postclimax_held_rv0.4": clw & (P.dd_252 <= -0.15) & (P.rv10_vs_climax_peak < 0.4),
        "B_e4_postclimax_held_rv0.6_hl": clw & (P.dd_252 <= -0.15) & (P.rv10_vs_climax_peak < 0.6) & (P.higher_low == 1),
    }
    # ---- Exp 5: failed breakdowns vs MA crossovers (inside the setup universe) ----
    S15p = pd.Series(prev(P.dd_252, tix).to_numpy() <= -0.15) & (P.dd_252 <= -0.10)
    V["EXP5"] = {
        "B_e5_failedbd60_setup": S15p & (P.failed_bd_60 == 1),
        "B_e5_failedbd20_setup": S15p & (P.failed_bd_20 == 1),
        "B_e5_xsma20_setup": S15p & (P.x_sma20 == 1),
        "B_e5_xsma50_setup": S15p & (P.x_sma50 == 1),
        "B_e5_brkhi50_setup": pd.Series(prev(P.dd_252, tix, 1).to_numpy() <= -0.15) & (P.brk_hi50 == 1),
        "B_e5_swinghigh_break_hl": S15p & (P.higher_low == 1) & (P.dist_swing_high_atr > 0)
                                   & pd.Series(prev(P.dist_swing_high_atr, tix).to_numpy() <= 0),
    }
    return V


def main(groups=None):
    P = load()
    V = variants(P)
    rows = []
    for hyp, d in V.items():
        if groups and hyp not in groups:
            continue
        for name, m in d.items():
            r = run(m.to_numpy() if hasattr(m, "to_numpy") else m, name, hyp)
            rows.append(r)
            print(hyp, short(r), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
