"""Agent D: how much does a SAME-CALENDAR-YEAR benchmark (as in alpha / alpha_dd) flatter a market-regime
condition that is caused by past returns? Shuffle SPY's daily returns (iid, so the true conditional
edge is zero), rebuild the regimes, and measure fwd_60 minus the same-year mean, and minus the all-days
mean, by regime bucket. 300 shuffles."""
import numpy as np, pandas as pd
from research.buy_timing.scripts import D_common as C
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def regimes(c):
    s = pd.Series(c)
    dd = s / s.rolling(252, min_periods=252).max() - 1
    sma = s.rolling(200).mean()
    below = (s < sma).astype(float)
    grp = (below == 0).cumsum()
    db = below.groupby(grp).cumsum()
    db[sma.isna()] = np.nan
    lab_dd = pd.cut(dd, [-9, -.2, -.1, -.05, 1], labels=["a<-20", "b-20..-10", "c-10..-5", "d>-5"]).astype(str)
    lab_db = pd.cut(db, [-1, 0, 20, 60, 120, 9999], labels=["a0", "b1-20", "c21-60", "d61-120", "e121+"]).astype(str)
    return lab_dd.to_numpy(), lab_db.to_numpy()


def main(nsim=300, h=60):
    spy = pd.read_parquet(ROOT / "price_data" / "SPY.parquet")["Close"]
    spy.index = pd.to_datetime(spy.index)
    r = np.log(spy).diff().dropna().to_numpy()
    year = spy.index[1:].year.to_numpy()
    rng = np.random.default_rng(0)
    acc = {}
    for k in range(nsim):
        rr = rng.permutation(r)
        c = np.exp(np.concatenate([[0], np.cumsum(rr)]))[1:]
        fwd = np.full(len(c), np.nan)
        fwd[:-h] = c[h:] / c[:-h] - 1
        f = pd.Series(fwd)
        ym = f.groupby(year).transform("mean").to_numpy()
        am = np.nanmean(fwd)
        for name, lab in zip(("spy_dd_252", "spy_days_below_200"), regimes(c)):
            lab = np.array([str(x) for x in lab])
            for lv in np.unique(lab):
                if lv == "nan":
                    continue
                m = (lab == lv) & ~np.isnan(fwd)
                if m.sum() == 0:
                    continue
                acc.setdefault((name, lv), []).append((np.mean(fwd[m] - ym[m]), np.mean(fwd[m] - am)))
    rows = [{"group": k[0], "level": k[1], "sims": len(v), "vs_same_year_mean": np.mean([a for a, b in v]),
             "vs_all_days_mean": np.mean([b for a, b in v])} for k, v in sorted(acc.items())]
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "bias_sim_same_year_benchmark.csv", index=False, float_format="%.5f")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
