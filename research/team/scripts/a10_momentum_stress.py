"""Agent 10: stress tests of Agent 8's momentum top-decile Test result (uses a10_momentum_repro).
(1) which stocks produced the Test gain; (2) drop the top contributors; (3) drop late listings
(first bar after a cut-off, a crude proxy for stocks that joined the index recently);
(4) rebalance-day sensitivity (signal k trading days before month end).
Run: python research/team/scripts/a10_momentum_stress.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import a10_momentum_repro as M

def contributions(a="2021-08-01", b="2026-12-31", frac=0.10):
    Ca, Oa = M.C.to_numpy(), M.O.to_numpy(); idx = M.idx
    hist = np.cumsum(np.isfinite(Ca), axis=0); me = M.month_end_days(idx)
    n, m = Ca.shape; w = np.zeros(m); pend = None; logc = np.zeros(m); held = np.zeros(m)
    for i in range(1, n):
        on = np.nan_to_num(Oa[i] / Ca[i - 1] - 1); id_ = np.nan_to_num(Ca[i] / Oa[i] - 1)
        g1 = 1 + w @ on
        if idx[i] >= pd.Timestamp(a): logc += w * on / g1 * 1.0
        w = w * (1 + on) / g1
        if pend is not None: w = pend; pend = None
        g2 = 1 + w @ id_
        if idx[i] >= pd.Timestamp(a): logc += w * id_; held += (w > 0)
        w = w * (1 + id_) / g2
        if idx[i] in me and i >= 252:
            ok = (hist[i] >= 253) & np.isfinite(Ca[i]); mom = Ca[i - 21] / Ca[i - 252] - 1; ok &= np.isfinite(mom)
            k = max(1, int(round(frac * ok.sum()))); top = np.where(ok)[0][np.argsort(-mom[ok])[:k]]
            pend = np.zeros(m); pend[top] = 1 / k
    return pd.DataFrame({"sum_daily_contribution": logc, "days_held": held}, index=M.names)

def mom_offset(frac, k):
    """signal k trading days before month end (k=0 is Agent 8's design)."""
    me = sorted(M.month_end_days(M.idx)); pos = {d: i for i, d in enumerate(M.idx)}
    alt = {M.idx[pos[d] - k] for d in me if pos[d] - k > 0}
    f = M.mom_top(frac)
    def g(i, Ca, ok):
        return f(i, Ca, ok)
    return alt, g

if __name__ == "__main__":
    out = []
    ct = contributions().sort_values("sum_daily_contribution", ascending=False)
    tot = ct.sum_daily_contribution.sum()
    out.append(f"Momentum top decile, 2021-08..end: sum of daily (weight x return) = {tot:.3f}")
    top = ct.head(15).copy(); top["share_of_total"] = top.sum_daily_contribution / tot
    top["first_bar"] = M.first.reindex(top.index).dt.date.values
    out.append(top.round(3).to_string())
    out.append(f"Top 5 share: {ct.head(5).sum_daily_contribution.sum()/tot:.0%}, top 10 share: {ct.head(10).sum_daily_contribution.sum()/tot:.0%}")
    def test_cagr(r):
        return M.cagr(M.win(r, "2021-07-01", "2026-12-31", 20))[0]
    r_ew = M.backtest(M.ew)
    for k in (5, 10, 20):
        ex = tuple(ct.head(k).index)
        rm = M.backtest(M.mom_top(0.10), exclude=ex); re_ = M.backtest(M.ew, exclude=ex)
        out.append(f"Drop top {k:2d} Test contributors from the universe: Mom top10% Test CAGR {test_cagr(rm):.1%} vs EW {test_cagr(re_):.1%}")
    for cut in ("2005-01-01", "2010-01-01", "2015-01-01"):
        late = tuple(t for t in M.names if M.first[t] is not None and M.first[t] > pd.Timestamp(cut))
        rm = M.backtest(M.mom_top(0.10), exclude=late); re_ = M.backtest(M.ew, exclude=late)
        out.append(f"Drop {len(late):3d} stocks first listed after {cut[:4]}: Mom top10% Test {test_cagr(rm):.1%} vs EW {test_cagr(re_):.1%};"
                   f" Train {M.cagr(M.win(rm,'2002-10-15','2016-12-31',0))[0]:.1%} vs {M.cagr(M.win(re_,'2002-10-15','2016-12-31',0))[0]:.1%}")
    # rebalance-day sensitivity
    orig_me = M.month_end_days
    for k in (0, 5, 10):
        alt, g = mom_offset(0.10, k)
        M.month_end_days = lambda ix, alt=alt: alt
        rm = M.backtest(M.mom_top(0.10)); re_ = M.backtest(M.ew)
        M.month_end_days = orig_me
        out.append(f"Signal {k:2d} trading days before month end: Mom top10% Test {test_cagr(rm):.1%}, EW {test_cagr(re_):.1%}")
    txt = "\n".join(out); print(txt)
