"""Agent 1 (head quant): power calculations and deflated-Sharpe thresholds.

Research only. Reads price_data/*.parquet directly (no production code changed).
Light by design: SPY, the 9 original SPDR sector ETFs and a fixed random sample of
40 stocks with history from 2002 (seed 1). Run:

    ATRADE_OFFLINE=1 python research/team/scripts/01_power_and_dsr.py

What it estimates (all daily, signal at close t, trade at open t+1, the old position
earns the overnight gap, 0.10% per unit traded, cash earns 0%):
  * tracking error (TE, the volatility of the return difference to the benchmark)
    of typical challengers, and the correlation of the challenger with its benchmark;
  * years of data needed to detect +1%/yr excess return or +0.2 Sharpe with 80%
    power at one-sided 5%, for one stock and for a 500-stock average;
  * the Sharpe ratio that the luckiest of N worthless variants is expected to show
    (the "deflated Sharpe" hurdle of Bailey & Lopez de Prado, 2014).
"""
from __future__ import annotations

import math
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
PD = ROOT / "price_data"
COST = 0.001          # per unit traded (cost_one_way + spread_one_way)
ZA, ZB = stats.norm.ppf(0.95), stats.norm.ppf(0.80)
Z = ZA + ZB           # 2.486


def load(t):
    d = pd.read_parquet(PD / f"{t}.parquet")[["Open", "Close"]].dropna()
    d.index = pd.to_datetime(d.index)
    return d[(d["Open"] > 0) & (d["Close"] > 0)]


def follow(pos, o, c):
    """pos[d] decided at close d, executed at open d+1. Returns daily log returns."""
    pos = np.asarray(pos, float)
    held = np.concatenate([[0.0], pos[:-1]])            # position held during day d (set at open d)
    prev = np.concatenate([[0.0], held[:-1]])
    on = np.zeros(len(c)); intra = np.zeros(len(c))
    on[1:] = np.log(o[1:] / c[:-1]); intra = np.log(c / o)
    return prev * on + held * intra - COST * np.abs(held - prev)


def ann_te_iid(x):
    return float(np.nanstd(x, ddof=1) * math.sqrt(252))


def ann_te_nw(x, idx, lags=6):
    """Long-run (Newey-West, monthly, 6 lags) annualised volatility of a daily series."""
    m = pd.Series(x, index=idx).resample("ME").sum().dropna().to_numpy()
    e = m - m.mean(); n = len(e); S = e @ e / n
    for L in range(1, lags + 1):
        S += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return float(math.sqrt(max(S, 0) * 12))


def years_mean(te, delta):
    return (Z * te / delta) ** 2


def years_sharpe_diff(sr1, sr2, rho, d=0.2):
    v = 2 * (1 - rho) + 0.5 * (sr1 ** 2 + sr2 ** 2 - 2 * sr1 * sr2 * rho ** 2)
    return Z ** 2 * v / d ** 2


def sr(x):
    return float(np.mean(x) / np.std(x, ddof=1) * math.sqrt(252))


def main():
    out = []
    pr = lambda *a: (print(*a), out.append(" ".join(str(x) for x in a)))

    # ---------------- per-instrument timing rules ----------------
    man = pd.read_csv(PD / "manifest.csv") if (PD / "manifest.csv").exists() else None
    etfs = {"SPY", "QQQ", "IWM", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY", "DIA"}
    names = sorted(p.stem for p in PD.glob("*.parquet") if not p.stem.startswith("_") and p.stem not in etfs)
    full = [t for t in names if len(load(t)) > 0 and load(t).index[0] <= pd.Timestamp("2002-12-31")]
    rng = np.random.default_rng(1)
    sample = sorted(rng.choice(full, 40, replace=False))
    pr(f"Stocks with history from 2002: {len(full)} of {len(names)}; sample of 40 (seed 1): {', '.join(sample)}")

    rules = {"SMA200": lambda c: (c > pd.Series(c).rolling(200).mean().to_numpy()).astype(float),
             "MA 10/50 cross": lambda c: (pd.Series(c).rolling(10).mean() > pd.Series(c).rolling(50).mean()).to_numpy().astype(float)}
    rows = []; exc_monthly = {r: {} for r in rules}
    for t in ["SPY"] + sample:
        d = load(t); d = d[d.index >= "2002-01-01"]
        o, c = d["Open"].to_numpy(float), d["Close"].to_numpy(float)
        bh = np.zeros(len(c)); bh[1:] = np.log(c[1:] / c[:-1])
        for rn, f in rules.items():
            pos = f(c); pos[:200] = 1.0
            s = follow(pos, o, c); s[0] = 0
            x = (s - bh)[201:]; ix = d.index[201:]
            rows.append({"ticker": t, "rule": rn, "years": len(x) / 252,
                         "vol_bh": ann_te_iid(bh[201:]), "te_iid": ann_te_iid(x), "te_nw": ann_te_nw(x, ix),
                         "excess_pa": float(np.mean(x) * 252), "rho": float(np.corrcoef(s[201:], bh[201:])[0, 1]),
                         "sr_rule": sr(s[201:]), "sr_bh": sr(bh[201:]), "exposure": float(pos[201:].mean())})
            if t != "SPY":
                exc_monthly[rn][t] = pd.Series(x, index=ix).resample("ME").sum()
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for rn in rules:
        sub = R[(R.rule == rn) & (R.ticker != "SPY")]
        spy = R[(R.rule == rn) & (R.ticker == "SPY")].iloc[0]
        M = pd.DataFrame(exc_monthly[rn]).dropna()
        C = M.corr().to_numpy(); rho_bar = float(C[np.triu_indices_from(C, 1)].mean())
        te1 = float(sub.te_nw.median())
        te500 = te1 * math.sqrt(rho_bar + (1 - rho_bar) / 500)
        pr(f"\n=== Timing rule: {rn} (vs the instrument's own buy-and-hold, 2002-2026, net of costs) ===")
        pr(f"SPY: TE iid {spy.te_iid:.1%}, TE long-run {spy.te_nw:.1%}, corr {spy.rho:.2f}, "
           f"SR rule {spy.sr_rule:.2f} vs B&H {spy.sr_bh:.2f}, excess {spy.excess_pa:+.1%}/yr, exposure {spy.exposure:.0%}")
        pr(f"40 stocks (median): stock vol {sub.vol_bh.median():.1%}, TE iid {sub.te_iid.median():.1%}, "
           f"TE long-run {te1:.1%}, corr {sub.rho.median():.2f}, excess {sub.excess_pa.median():+.1%}/yr "
           f"(mean {sub.excess_pa.mean():+.1%}), stocks beating B&H {int((sub.excess_pa > 0).sum())}/40")
        pr(f"average pairwise correlation of the stocks' monthly excess series: {rho_bar:.2f} -> "
           f"TE of a 500-stock average of this rule ~ {te500:.1%}")
        for lab, te in (("SPY", spy.te_nw), ("one stock", te1), ("500-stock average", te500)):
            pr(f"  years to detect +1%/yr: {lab:18s} {years_mean(te, 0.01):8.0f}   (+2%/yr: {years_mean(te, 0.02):6.0f}, +3%/yr: {years_mean(te, 0.03):6.0f})")
        pr(f"  years to detect +0.2 Sharpe vs B&H: SPY {years_sharpe_diff(spy.sr_rule, spy.sr_bh, spy.rho):.0f}; "
           f"one stock {years_sharpe_diff(sub.sr_rule.median(), sub.sr_bh.median(), sub.rho.median()):.0f}")

    # ---------------- cross-sectional tilts (portfolio level) ----------------
    def xs_test(tick, label, score_fn, k):
        P = pd.DataFrame({t: load(t)["Close"] for t in tick}).dropna(how="all")
        P = P[P.index >= "2002-01-01"]
        O = pd.DataFrame({t: load(t)["Open"] for t in tick}).reindex(P.index)
        r_on = np.log(O / P.shift(1)); r_in = np.log(P / O)
        me = P.resample("ME").last().index
        sig_days = [P.index[P.index <= m][-1] for m in me if (P.index <= m).any()]
        W = pd.DataFrame(0.0, index=P.index, columns=P.columns); WE = W.copy()
        cur = None; cure = None
        score = score_fn(P)
        for i, day in enumerate(P.index):
            if cur is not None:
                W.iloc[i] = cur; WE.iloc[i] = cure
            if day in sig_days:
                sc = score.loc[day].dropna()
                if len(sc) >= k + 2:
                    top = sc.nlargest(k).index
                    cur = pd.Series(0.0, index=P.columns); cur[top] = 1.0 / k
                    av = P.loc[day].dropna().index
                    cure = pd.Series(0.0, index=P.columns); cure[av] = 1.0 / len(av)
        def ret(Wt):
            prev = Wt.shift(1).fillna(0)
            g = (prev * r_on.fillna(0)).sum(1) + (Wt * r_in.fillna(0)).sum(1)
            return (g - COST * (Wt - prev).abs().sum(1))
        a, b = ret(W), ret(WE)
        st = W.sum(1) > 0
        a, b = a[st], b[st]
        x = (a - b).to_numpy()
        te = ann_te_nw(x, a.index); rho = float(np.corrcoef(a, b)[0, 1])
        turn = float((W - W.shift(1).fillna(0)).abs().sum(1)[st].sum() / (len(a) / 252))
        pr(f"\n=== Cross-sectional tilt: {label} vs equal weight of the same names (monthly, net) ===")
        pr(f"years {len(a)/252:.1f}, excess {np.mean(x)*252:+.1%}/yr, TE long-run {te:.1%}, corr {rho:.2f}, "
           f"SR {sr(a):.2f} vs EW {sr(b):.2f}, turnover {turn:.1f} units/yr (cost {turn*COST:.1%}/yr)")
        pr(f"  years to detect +1%/yr: {years_mean(te, 0.01):.0f}; +2%/yr: {years_mean(te, 0.02):.0f}; "
           f"+0.2 Sharpe: {years_sharpe_diff(sr(a), sr(b), rho):.0f}")
        return te, rho

    mom = lambda P: np.log(P.shift(21) / P.shift(252))            # 12-1 month momentum
    lowvol = lambda P: -np.log(P).diff().rolling(63).std()        # low 3-month volatility
    sectors = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    xs_test(sectors, "sector momentum, top 3 of 9 SPDRs by 12-1", mom, 3)
    xs_test(sample, "stock momentum, top 10 of the 40-stock sample by 12-1", mom, 10)
    xs_test(sample, "low volatility, lowest 10 of the 40-stock sample by 63-day vol", lowvol, 10)

    # ---------------- deflated Sharpe hurdle ----------------
    pr("\n=== Expected best annual Sharpe (or information ratio) among N worthless variants ===")
    pr("(Bailey & Lopez de Prado 2014, independent trials; correlated trials act like fewer N)")
    g = 0.5772156649
    hdr = "N \\ years | " + " | ".join(f"{T:>5}" for T in (5.4, 9.9, 15, 24))
    pr(hdr)
    for N in (10, 50, 100, 500, 1000, 2000):
        e = (1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * math.e))
        pr(f"{N:>9} | " + " | ".join(f"{e / math.sqrt(T):5.2f}" for T in (5.4, 9.9, 15, 24)))
    pr("\n=== Minimum detectable effect (80% power, one-sided 5%) for the data we have ===")
    pr("TE = tracking error (long-run). Years: 24 = whole history, 9.9 = Validation+Test, 5.4 = Test only")
    for lab, te in (("one stock, timing (TE 17.6%)", 0.176), ("SPY timing (TE 11.2%)", 0.112),
                    ("500-stock average timing (TE 7.8%)", 0.078), ("long-only stock tilt (TE 8%)", 0.08),
                    ("sector-ETF tilt (TE 6%)", 0.06), ("diversified 500-stock tilt (TE 4%)", 0.04)):
        pr(f"  {lab:38s} " + "  ".join(f"{T:>4}y: {Z*te/math.sqrt(T):5.1%}/yr" for T in (24, 9.9, 5.4)))
    for rho in (0.6, 0.9):
        v = 2 * (1 - rho)
        pr(f"  Sharpe difference, correlation {rho}: " + "  ".join(f"{T:>4}y: {Z*math.sqrt(v/T):.2f}" for T in (24, 9.9, 5.4)))
    Path(__file__).with_name("01_power_and_dsr_output.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
