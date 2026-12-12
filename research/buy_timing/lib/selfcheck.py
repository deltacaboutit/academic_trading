"""Self-check of the panel + evaluation harness.  python -m research.buy_timing.lib.selfcheck

1. An always-true signal (no de-duplication) must give primary alpha ~ 0.
2. A signal that PEEKS at the future (fwd_ret_20 > 5%) must give huge alpha (the harness can see leakage).
3. ret_h / spy_h / mae / mfe / ttp re-computed by hand from the raw files for 3 tickers.
4. Look-ahead: the panel rebuilt from data truncated at a cut date (ALL inputs truncated, incl.
   breadth universe, ETFs, VIX, FRED) must give identical features on every date <= cut.
5. Test discipline: evaluate() without reveal_test returns no Test rows.
Writes research/buy_timing/results/selfcheck.txt.
"""
from __future__ import annotations

import io
import sys

import numpy as np
import pandas as pd

from . import bt, panel

OUT = bt.RESULTS / "selfcheck.txt"
LOOK_TICKERS = ["AAPL", "JPM", "XOM", "GOOGL", "PLD"]      # GOOGL/PLD exercise the XLC/XLRE proxies
CUTS = ["2010-06-30", "2019-03-29"]
HAND = ["AAPL", "JPM", "XOM"]
NON_FEATURES = {"date", "ticker", "tix", "sector", "fwd_ttp"} | {
    f"fwd_{p}_{h}" for h in panel.HORIZONS for p in ("ret", "spy", "sector", "mae", "mfe", "base")}


def check_always_true(log):
    P = bt.load_panel(["tix"])
    t = bt.evaluate(np.ones(len(P), bool), "selfcheck_always_true", dedup_days=0)
    log("1) always-true signal, no dedup: primary alpha by split x horizon")
    log(t[["split", "horizon", "n", "alpha", "t_alpha"]].round(5).to_string(index=False))
    ok = t["alpha"].abs().max() < 0.002
    log(f"   max |alpha| = {t['alpha'].abs().max():.5f}  -> {'PASS' if ok else 'FAIL'} (< 0.2%)")
    return ok


def check_peek(log):
    P = bt.load_panel(["fwd_ret_20"])
    t = bt.evaluate(P["fwd_ret_20"] > 0.05, "selfcheck_peek_future")
    log("2) PEEKING signal (fwd_ret_20 > 5%, uses the future): primary alpha")
    log(t[["split", "horizon", "n", "alpha", "t_alpha"]].round(4).to_string(index=False))
    a20, t20 = bt.pick(t, 20, "Train"), bt.pick(t, 20, "Train", "t_alpha")
    ok = a20 > 0.05 and t20 > 5
    log(f"   Train 20d alpha = {a20:.3f} -> {'PASS' if ok else 'FAIL'} (leakage would be obvious)")
    return ok


def check_hand(log):
    P = bt.load_panel()
    spy = panel.load_etf("SPY")
    rng = np.random.default_rng(1)
    worst = 0.0
    n = 0
    for tk in HAND:
        d = panel.load_stock(tk)
        sub = P[P["ticker"] == tk].set_index("date")
        dates = d.index
        for i in rng.choice(np.arange(260, len(d) - 130), 6, replace=False):
            t = dates[i]
            row = sub.loc[t]
            e = d["Open"].iloc[i + 1]
            for h in panel.HORIZONS:
                win = d.iloc[i + 1: i + h + 1]
                exp = {f"fwd_ret_{h}": d["Close"].iloc[i + h] / e - 1,
                       f"fwd_mae_{h}": win["Low"].min() / e - 1,
                       f"fwd_mfe_{h}": win["High"].max() / e - 1,
                       f"fwd_spy_{h}": spy["Close"].loc[dates[i + h]] / spy["Open"].loc[dates[i + 1]] - 1}
                for k, v in exp.items():
                    worst = max(worst, abs(float(row[k]) - v) / max(1.0, abs(v)))
                    n += 1
            fut = d["Close"].iloc[i + 1: i + 121].to_numpy()
            hit = np.flatnonzero(fut > e)
            ttp = hit[0] + 1 if len(hit) else np.nan
            same = (np.isnan(ttp) and np.isnan(row["fwd_ttp"])) or ttp == row["fwd_ttp"]
            worst = max(worst, 0 if same else 1)
            n += 1
            # a feature too: ret_20 and dd_60
            worst = max(worst, abs(row["ret_20"] - (d["Close"].iloc[i] / d["Close"].iloc[i - 20] - 1)))
            worst = max(worst, abs(row["dd_60"] - (d["Close"].iloc[i] / d["Close"].iloc[i - 59:i + 1].max() - 1)))
    ok = worst < 1e-5
    log(f"3) hand re-computation on {HAND}, 6 random dates each, {n} outcome values: "
        f"max rel. error {worst:.2e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_lookahead(log):
    P = bt.load_panel()
    P = P[P["ticker"].isin(LOOK_TICKERS)]
    feats = [c for c in P.columns if c not in NON_FEATURES]
    ok_all = True
    for cut in CUTS:
        Q = panel.build(tickers=LOOK_TICKERS, cut=cut, save=False, verbose=False)
        Q = Q[Q["ticker"].isin(LOOK_TICKERS)]
        A = P[P["date"] <= cut].set_index(["ticker", "date"]).sort_index()
        B = Q.set_index(["ticker", "date"]).sort_index()
        A, B = A.reindex(B.index), B
        bad = []
        for c in feats:
            a, b = A[c].to_numpy(float), B[c].to_numpy(float)
            nan_mismatch = (np.isnan(a) != np.isnan(b)).sum()
            diff = np.nanmax(np.abs(a - b) / np.maximum(1, np.abs(a))) if (~np.isnan(a)).any() else 0
            if nan_mismatch or diff > 1e-5:
                bad.append((c, int(nan_mismatch), float(diff)))
        ok = not bad and len(B) > 0
        ok_all &= ok
        log(f"4) look-ahead, cut {cut}: {len(B)} rows x {len(feats)} features for {LOOK_TICKERS} "
            f"-> {'PASS' if ok else 'FAIL'}" + (f"  mismatches: {bad[:10]}" if bad else ""))
    return ok_all


def check_test_hidden(log):
    P = bt.load_panel(["tix"])
    t = bt.evaluate(np.ones(len(P), bool), "selfcheck_hidden", horizons=(20,))
    ok = "Test" not in set(t["split"])
    log(f"5) evaluate() without reveal_test returns splits {sorted(set(t['split']))} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    buf = io.StringIO()

    def log(s=""):
        print(s, flush=True)
        buf.write(s + "\n")

    res = [check_always_true(log), check_peek(log), check_hand(log), check_lookahead(log), check_test_hidden(log)]
    log(f"\nOVERALL: {'PASS' if all(res) else 'FAIL'} ({sum(res)}/{len(res)})")
    bt.RESULTS.mkdir(exist_ok=True)
    OUT.write_text(buf.getvalue())
    return all(res)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
