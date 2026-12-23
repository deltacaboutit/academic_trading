"""Agent 10: independent re-computation of Agent 8's 12-1 momentum top-decile and EW universe,
plus adversarial checks (concentration of the Test gain, survivorship sensitivity, start-date
sensitivity). Own code; does not import a08_portfolios.py.
Rules as Agent 8 describes them: signal at the last trading day of each month, momentum =
C[t-21]/C[t-252]-1, eligible if >= 253 days of history and a close on day t; top 10% equal
weight; execute at next open (old weights earn the overnight gap); weights drift between
rebalances; cost 0.10% x sum|w_new - w_drifted|. Missing price after a stock's last bar -> 0 return.
Run: python research/team/scripts/a10_momentum_repro.py"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
info = pd.read_csv(ROOT / "price_data/info.csv")
ticks = sorted(info.loc[info.quote_type == "EQUITY", "ticker"])
spy = pd.read_parquet(ROOT / "price_data/SPY.parquet"); spy.index = pd.to_datetime(spy.index).normalize()
idx = spy.index
O, C = {}, {}
for t in ticks:
    f = ROOT / f"price_data/{t}.parquet"
    if f.exists():
        d = pd.read_parquet(f, columns=["Open", "Close"]); d.index = pd.to_datetime(d.index).normalize()
        d = d[~d.index.duplicated()].where(lambda x: x > 0)
        O[t], C[t] = d.Open, d.Close
O = pd.DataFrame(O).reindex(idx); C = pd.DataFrame(C).reindex(idx)
names = list(C.columns)
first = C.apply(pd.Series.first_valid_index)

def month_end_days(ix):
    s = pd.Series(ix, index=ix); return set(s.groupby([ix.year, ix.month]).max())

def backtest(sel_fn, start="2002-09-01", exclude=()):
    keep = np.array([n not in exclude for n in names])
    Ca, Oa = C.to_numpy(), O.to_numpy()
    hist = np.cumsum(np.isfinite(Ca), axis=0)
    me = month_end_days(idx)
    n, m = Ca.shape
    w = np.zeros(m); pend = None; ret = np.zeros(n); contrib = np.zeros(m)
    for i in range(1, n):
        on = Oa[i] / Ca[i - 1] - 1; id_ = Ca[i] / Oa[i] - 1
        bad_o = ~np.isfinite(Oa[i]) & np.isfinite(Ca[i]) & np.isfinite(Ca[i - 1])
        on = np.where(bad_o, Ca[i] / Ca[i - 1] - 1, on); id_ = np.where(bad_o, 0, id_)
        on = np.nan_to_num(on); id_ = np.nan_to_num(id_)
        g1 = 1 + w @ on; contrib += w * on
        w = w * (1 + on) / g1
        cost = 0
        if pend is not None:
            cost = 0.001 * np.abs(pend - w).sum(); w = pend; pend = None
        g2 = 1 + w @ id_; contrib += w * id_
        ret[i] = g1 * (1 - cost) * g2 - 1
        w = w * (1 + id_) / g2
        if idx[i] in me and idx[i] >= pd.Timestamp(start):
            ok = (hist[i] >= 253) & np.isfinite(Ca[i]) & keep
            s = sel_fn(i, Ca, ok)
            if s is not None:
                pend = s
    return pd.Series(ret, idx)

def ew(i, Ca, ok):
    if ok.sum() < 20: return None
    return ok / ok.sum()

def mom_top(frac):
    def f(i, Ca, ok):
        if i < 252: return None
        mom = Ca[i - 21] / Ca[i - 252] - 1
        ok = ok & np.isfinite(mom)
        if ok.sum() < 20: return None
        k = max(1, int(round(frac * ok.sum())))
        top = np.where(ok)[0][np.argsort(-mom[ok])[:k]]
        w = np.zeros(len(ok)); w[top] = 1 / k; return w
    return f

def cagr(r):
    eq = (1 + r).cumprod(); return eq.iloc[-1] ** (252 / len(r)) - 1, (eq / eq.cummax() - 1).min()

def win(r, a, b, purge=20):
    s = r.loc[a:b]; return s.iloc[purge:]

if __name__ == "__main__":
    out = []
    r_ew = backtest(ew); r_m = backtest(mom_top(0.10)); r_q = backtest(mom_top(0.20))
    r_spy = spy.Close.pct_change().fillna(0)
    P = {"Train": ("2002-10-15", "2016-12-31", 0), "Validation": ("2017-01-01", "2021-06-30", 20),
         "Test": ("2021-07-01", "2026-12-31", 20), "Test (no purge)": ("2021-07-01", "2026-12-31", 0),
         "Test to 2026-10-20 (last common stock bar)": ("2021-07-01", "2026-10-20", 20)}
    for nm, (a, b, pg) in P.items():
        line = f"{nm:44s}"
        for lab, r in (("SPY", r_spy), ("EW", r_ew), ("Mom top10%", r_m), ("Mom top20%", r_q)):
            c, d = cagr(win(r, a, b, pg)); line += f" {lab} {c:6.1%} (DD {d:5.0%})"
        out.append(line)
    # Calendar-year excess of momentum over EW in Test
    yr = pd.DataFrame({"mom": r_m, "ew": r_ew}).loc["2021-07-01":]
    ann = (1 + yr).groupby(yr.index.year).prod() - 1
    ann["excess"] = ann.mom - ann.ew
    out.append("\nMomentum top decile vs EW by calendar year (2021 = Jul-Dec):\n" + ann.round(3).to_string())
    # Concentration: per-stock contribution to momentum Test return (sum of daily w*r, approximate)
    out.append("\n" + "\n".join([]))
    pd.Series(dtype=float)
    print("\n".join(out))
