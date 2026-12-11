"""Run the long-only raw-return timing study (research only).

    python research/raw_return_timing/run_study.py            # SPY main study + robustness
Outputs CSV tables next to this file (results_*.csv) and prints a summary.

Design
* Instrument: SPY (total return, 2001-2026). Robustness: QQQ, IWM and the 9 original sector ETFs.
* Evaluation window starts 2003-01-02 (after a one-year warm-up and the start of IEF).
* Split with atrade.validation.blocks() (60% Training / 20% Validation / 20% Final test).
  Parameters are chosen on Training ONLY (best Training CAGR per family); Validation and
  Final test are reported as-is. "OOS" = Validation + Final test.
* Data snooping: White's Reality Check and Hansen's SPA (atrade.validation.reality_check)
  over EVERY rule variant tried in a tier, on OOS daily log excess return over buy-and-hold.
* Three permission tiers, because "can the out-of-market money go elsewhere?" decides
  what is possible:
    A  cash only (cash earns the T-bill; also shown at 0% for the strict version)
    B  rotation: money out of equities goes to IEF (7-10y Treasuries)
    C  leverage: exposure up to 1.5x / 2x, borrowing at T-bill + 1%
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

from atrade.config import DEFAULTS  # noqa: E402
from atrade.validation import blocks, reality_check  # noqa: E402

START = "2003-01-02"
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]


# ------------------------------------------------------------- universe ----

def rule_universe(df: pd.DataFrame, cap_flags: dict, tvol: float) -> dict:
    """{tier: {rule_name: (family, w_eq, w_alt)}} - every variant tried, decided at each close."""
    C = df["C"].to_numpy(float); idx = df.index; rf = df["rf"].to_numpy(float)
    n = len(C)
    binary = {}
    for N in (50, 100, 150, 200, 250):
        for band in (0.0, 0.02):
            binary[f"SMA{N}{'+band2%' if band else ''}"] = ("SMA filter", E.sig_sma(C, N, band))
    binary["MA cross 50/200"] = ("MA cross", E.sig_cross(C, 50, 200))
    for m in (6, 8, 10, 12):
        binary[f"Faber {m}m"] = ("Faber monthly", E.sig_faber(C, idx, m))
    for m in (3, 6, 9, 12):
        binary[f"TSMOM {m}m"] = ("TS momentum", E.sig_tsmom(C, idx, rf, m))
    base200 = E.sig_sma(C, 200); faber10 = E.sig_faber(C, idx, 10)
    for bname, base in (("SMA200", base200), ("Faber10", faber10)):
        for g, flag in cap_flags.items():
            for hold in (20, 60, None):
                hn = "until-trend" if hold is None else f"{hold}d"
                binary[f"{bname} + capit.re-entry dd{int(g*100)} {hn}"] = (
                    "Trend + capitulation re-entry", E.with_reentry(base, flag, hold))
    binary["Halloween (Nov-Apr)"] = ("Seasonality", E.sig_halloween(idx))

    tiers = {"A_cash": {}, "B_rotation": {}, "C_leverage": {}}
    zero = np.zeros(n)
    for k, (fam, w) in binary.items():
        tiers["A_cash"][k] = (fam, w, zero)
        tiers["B_rotation"][k + " ->IEF"] = (fam, w, 1 - w)
    for lb in (20, 60):
        for tm in (0.8, 1.0, 1.2):
            w = E.sig_voltarget(df, lb, tm * tvol, 1.0)
            tiers["A_cash"][f"VolTarget lb{lb} x{tm} cap1"] = ("Vol target (cap 1)", w, zero)
            tiers["B_rotation"][f"VolTarget lb{lb} x{tm} cap1 ->IEF"] = ("Vol target (cap 1)", w, 1 - w)
    # relative (dual) momentum: equity vs IEF vs T-bill
    aC = df["aC"].to_numpy(float)
    for m in (6, 12):
        me = E.month_end_mask(idx); pos = np.where(me)[0]
        dec = np.full(n, np.nan)
        for j, i in enumerate(pos):
            if j - m < 0 or not np.isfinite(aC[pos[j - m]]):
                dec[i] = 1.0; continue
            k = pos[j - m]
            eq_r = np.log(C[i] / C[k]); bd_r = np.log(aC[i] / aC[k])
            rf_r = np.log1p(rf[k + 1:i + 1]).sum()
            dec[i] = float(eq_r > max(bd_r, rf_r))
        w = E.hold_monthly(dec, me)
        tiers["B_rotation"][f"Dual momentum {m}m SPY/IEF"] = ("Dual momentum", w, 1 - w)
    # leverage tier
    for L in (1.25, 1.5):
        tiers["C_leverage"][f"Constant {L}x (benchmark)"] = ("Constant leverage (reference)", np.full(n, L), zero)
    for cap in (1.5, 2.0):
        for lb in (20, 60):
            for tm in (0.8, 1.0, 1.2):
                tiers["C_leverage"][f"VolTarget lb{lb} x{tm} cap{cap}"] = (
                    "Vol target (levered)", E.sig_voltarget(df, lb, tm * tvol, cap), zero)
            tiers["C_leverage"][f"SMA200-gated VolTarget lb{lb} cap{cap}"] = (
                "Trend-gated vol target", E.sig_voltarget(df, lb, tvol, cap, gate=base200), zero)
            reent = E.with_reentry(base200, cap_flags[-0.10], None)
            tiers["C_leverage"][f"SMA200+capit-gated VolTarget lb{lb} cap{cap}"] = (
                "Trend+capit gated vol target", E.sig_voltarget(df, lb, tvol, cap, gate=reent), zero)
    return tiers


# --------------------------------------------------------------- helpers ----

def evaluate(df, rules: dict, sl: slice):
    """Stats of every rule and of buy-and-hold on the slice `sl` of the evaluation window."""
    rf = df["rf"].to_numpy(float)
    bh = E.run(df, np.ones(len(df)))
    rows = []
    rets = {}
    for name, (fam, w, a) in rules.items():
        r = E.run(df, w, a)
        st = E.stats(r["ret"][sl], rf[sl], w[sl], r["trade"][sl], r["cost"][sl])
        st_bh = E.stats(bh["ret"][sl], rf[sl])
        rows.append({"rule": name, "family": fam, **st, "excess_CAGR": st["CAGR"] - st_bh["CAGR"]})
        rets[name] = r["ret"]
    return pd.DataFrame(rows), rets, bh["ret"]


def frame(equity="SPY"):
    df = E.market_frame(equity)
    return df


def window(df):
    return np.where(df.index >= pd.Timestamp(START))[0][0]


def main():
    s = dict(DEFAULTS)
    spy = frame("SPY")
    i0 = window(spy)
    n_eval = len(spy) - i0
    blk = blocks(n_eval, s)
    names = {k: (i0 + a, i0 + b) for k, (a, b) in blk.items()}
    for k, (a, b) in names.items():
        print(f"{k:14s} {spy.index[a].date()} .. {spy.index[b - 1].date()}  ({b - a} days)")
    tr_a, tr_b = names["Training"]
    # vol target level = buy-and-hold realized vol in the TRAINING block only
    lr = np.log(spy["C"] / spy["C"].shift(1)).to_numpy()
    tvol = float(np.nanstd(lr[tr_a:tr_b]) * np.sqrt(252))
    print(f"Target vol (Training-block SPY realized vol): {tvol:.3f}")

    corr20 = E.corr20_proxy(spy)
    cap_flags = {g: E.capitulation_flags(spy, corr20, g) for g in (-0.10, -0.18)}
    print("capitulation flag days:", {g: int(f[i0:].sum()) for g, f in cap_flags.items()})
    tiers = rule_universe(spy, cap_flags, tvol)

    all_rows = []
    chosen = {}
    oos = slice(names["Validation"][0], names["Final test"][1])
    for tier, rules in tiers.items():
        per_block = {}
        for bname in ("Training", "Validation", "Final test"):
            a, b = names[bname]
            t, rets, bh = evaluate(spy, rules, slice(a, b))
            t["block"] = bname; t["tier"] = tier
            per_block[bname] = t
            all_rows.append(t)
        t_oos, rets, bh = evaluate(spy, rules, oos)
        t_oos["block"] = "OOS (Val+Final)"; t_oos["tier"] = tier
        all_rows.append(t_oos)
        # choose one variant per family on TRAINING excess CAGR
        tr = per_block["Training"]
        best = tr.loc[tr.groupby("family")["excess_CAGR"].idxmax(), ["family", "rule"]]
        for _, r in best.iterrows():
            chosen[(tier, r["family"])] = r["rule"]
        # Reality Check / SPA on OOS daily log excess over buy-and-hold, all variants of the tier
        ex = pd.DataFrame({k: np.log1p(v[oos]) - np.log1p(bh[oos]) for k, v in rets.items()
                           if "benchmark" not in k})
        for q in (0.1, 0.02):
            rc = reality_check(ex, B=1000, q=q, seed=7)
            print(f"[{tier}] RC/SPA q={q}: rules={rc['n_rules']} best={rc['best_rule']} "
                  f"mean daily log excess={rc['best_mean_excess']:.6f} RC p={rc['rc_p']:.3f} SPA p={rc['spa_p']:.3f}")
            all_rows.append(pd.DataFrame([{"tier": tier, "block": f"RC q={q}", "rule": rc["best_rule"],
                                           "rc_p": rc["rc_p"], "spa_p": rc["spa_p"],
                                           "best_mean_excess": rc["best_mean_excess"], "n_rules": rc["n_rules"]}]))
        # the training-chosen variants only (the honest, pre-registered set)
        pick = [v for (tt, f), v in chosen.items() if tt == tier and "benchmark" not in v]
        rc = reality_check(ex[pick], B=1000, q=0.02, seed=7)
        print(f"[{tier}] RC/SPA on the {len(pick)} TRAINING-CHOSEN rules (q=0.02): best={rc['best_rule']} "
              f"RC p={rc['rc_p']:.3f} SPA p={rc['spa_p']:.3f}")
        all_rows.append(pd.DataFrame([{"tier": tier, "block": "RC chosen q=0.02", "rule": rc["best_rule"],
                                       "rc_p": rc["rc_p"], "spa_p": rc["spa_p"],
                                       "best_mean_excess": rc["best_mean_excess"], "n_rules": rc["n_rules"]}]))
    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv(HERE / "results_spy_all_rules.csv", index=False)

    # summary of the training-chosen rule per family + benchmarks
    bench = {"Buy & hold": None, "SMA200 (benchmark)": "SMA200"}
    summ = []
    for (tier, fam), rule in chosen.items():
        for bname in ("Training", "Validation", "Final test", "OOS (Val+Final)"):
            r = res[(res["tier"] == tier) & (res["rule"] == rule) & (res["block"] == bname)].iloc[0]
            summ.append({"tier": tier, "family": fam, "rule": rule, "block": bname,
                         **{k: r[k] for k in ("total_return", "CAGR", "excess_CAGR", "max_dd", "sharpe", "sortino",
                                              "pct_days_invested", "avg_exposure", "turnover_per_yr", "cost_drag_per_yr")}})
    rf = spy["rf"].to_numpy(float)
    bh = E.run(spy, np.ones(len(spy)))
    for bname in ("Training", "Validation", "Final test", "OOS (Val+Final)"):
        a, b = (names[bname] if bname in names else (oos.start, oos.stop))
        st = E.stats(bh["ret"][a:b], rf[a:b], np.ones(b - a), bh["trade"][a:b], bh["cost"][a:b])
        summ.append({"tier": "-", "family": "Buy & hold", "rule": "Buy & hold SPY", "block": bname, **st, "excess_CAGR": 0.0})
    summ = pd.DataFrame(summ)
    summ.to_csv(HERE / "results_spy_chosen.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    show = summ[summ["block"].isin(["Training", "OOS (Val+Final)"])].copy()
    for c in ("total_return", "CAGR", "excess_CAGR", "max_dd", "pct_days_invested", "cost_drag_per_yr"):
        show[c] = (100 * show[c]).round(2)
    print(show[["tier", "family", "rule", "block", "CAGR", "excess_CAGR", "max_dd", "sharpe", "sortino",
                "pct_days_invested", "avg_exposure", "turnover_per_yr", "cost_drag_per_yr"]].round(2).to_string(index=False))
    return spy, names, tiers, chosen, res


if __name__ == "__main__":
    main()
