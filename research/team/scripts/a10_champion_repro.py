"""Agent 10: independent reproduction of Agent 6's champion long/flat portfolio vs EW buy-and-hold.
Uses ONLY the 'rating' column of research/team/baseline/ratings/*.parquet; prices come from
price_data/*.parquet directly (raw adjusted Open/Close, not the cleaned copy in the ratings file).
Own position/return/cost code:
  position p_t = 1 if rating_t == +1 else 0 (decided at close t)
  day t+1 return = (1 + p_{t-1} * overnight_{t+1}) * (1 + p_t * intraday_{t+1} - 0.001*|p_t - p_{t-1}|) - 1
  portfolio = equal-weight mean across stocks with a valid return that day (daily rebalanced, cash 0).
Run: python research/team/scripts/a10_champion_repro.py"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]
ETF = {"SPY", "QQQ", "IWM", "DIA", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"}
SPL = {"Train": ("2001-10-29", "2016-12-01"), "Validation": ("2017-01-03", "2021-06-02"),
       "Test": ("2021-07-01", "2026-11-04"), "Test_from_2021-11": ("2021-11-01", "2026-11-04")}

def per_stock(t, use_saved_prices=False):
    R = pd.read_parquet(ROOT / f"research/team/baseline/ratings/{t}.parquet")
    if use_saved_prices:
        O, C = R["open"], R["close"]
    else:
        px = pd.read_parquet(ROOT / f"price_data/{t}.parquet", columns=["Open", "Close"])
        px.index = pd.to_datetime(px.index).normalize(); px = px[~px.index.duplicated()]
        px = px.where(px > 0)
        O, C = px["Open"], px["Close"]
    rating = R["rating"].reindex(C.index)          # days not rated (none expected) -> NaN -> flat
    p = (rating == 1).astype(float)
    pp = p.shift(1).fillna(0.0)                    # position held before today's open
    on = O / C.shift(1) - 1; intra = C / O - 1
    pos_on, pos_id = pp.shift(1).fillna(0.0), pp   # overnight earns position decided 2 closes ago
    cost = 0.001 * (pos_id - pos_on).abs()
    r_ch = (1 + pos_on * on) * (1 + pos_id * intra - cost) - 1
    r_bh = C / C.shift(1) - 1
    df = pd.DataFrame({"ch": r_ch, "bh": r_bh, "pos": pos_id})
    return df[np.isfinite(df.ch) & np.isfinite(df.bh)]

def stats(r):
    eq = (1 + r).cumprod(); yrs = len(r) / 252
    return eq.iloc[-1] ** (1 / yrs) - 1, (eq / eq.cummax() - 1).min()

if __name__ == "__main__":
    ticks = sorted(p.stem for p in (ROOT / "research/team/baseline/ratings").glob("*.parquet") if p.stem not in ETF and not p.stem.startswith(("^", "_")))
    for saved in (False, True):
        D = {t: per_stock(t, saved) for t in ticks}
        CH = pd.DataFrame({t: d.ch for t, d in D.items()}); BH = pd.DataFrame({t: d.bh for t, d in D.items()})
        POS = pd.DataFrame({t: d.pos for t, d in D.items()})
        spy = pd.read_parquet(ROOT / "price_data/SPY.parquet")["Close"]; spy.index = pd.to_datetime(spy.index)
        print(f"\n== prices from {'ratings-file (cleaned) open/close' if saved else 'price_data (raw adjusted)'}; {len(ticks)} stocks ==")
        for nm, (a, b) in SPL.items():
            ch, bh = CH.loc[a:b].mean(axis=1), BH.loc[a:b].mean(axis=1)
            s = spy.pct_change().loc[a:b]
            (c1, d1), (c2, d2), (c3, d3) = stats(ch.dropna()), stats(bh.dropna()), stats(s.dropna())
            expo = POS.loc[a:b].mean().median()
            print(f"{nm:18s} days {len(ch.dropna()):5d}  champion {c1:6.1%} (DD {d1:6.1%})  EW B&H {c2:6.1%} (DD {d2:6.1%})"
                  f"  SPY {c3:6.1%} (DD {d3:6.1%})  median exposure {expo:.0%}")

# ---- extra variants (sticky; T-bill cash) -----------------------------------------------------
def variants(t):
    R = pd.read_parquet(ROOT / f"research/team/baseline/ratings/{t}.parquet")
    px = pd.read_parquet(ROOT / f"price_data/{t}.parquet", columns=["Open", "Close"])
    px.index = pd.to_datetime(px.index).normalize(); px = px[~px.index.duplicated()].where(lambda x: x > 0)
    O, C = px.Open, px.Close; rt = R["rating"].reindex(C.index).fillna(0).to_numpy()
    st = np.zeros(len(rt)); cur = 0.0
    for i, x in enumerate(rt):
        cur = 1.0 if x == 1 else (0.0 if x == -1 else cur); st[i] = cur
    tb = pd.read_csv(ROOT / "research/raw_return_timing/data/DTB3.csv", index_col=0, parse_dates=True).iloc[:, 0]
    tb = pd.to_numeric(tb, errors="coerce").ffill().reindex(C.index.union(tb.index)).ffill().reindex(C.index).shift(1).bfill()
    rf = (1 + tb / 100) ** (1 / 252) - 1
    on = O / C.shift(1) - 1; intra = C / O - 1; out = {}
    for nm, p in (("lf_tbill", (rt == 1).astype(float)), ("sticky", st)):
        p = pd.Series(p, C.index); pid = p.shift(1).fillna(0); pon = pid.shift(1).fillna(0)
        cash = rf if nm == "lf_tbill" else 0.0
        out[nm] = (1 + pon * on) * (1 + pid * intra + (1 - pid) * cash - 0.001 * (pid - pon).abs()) - 1
    return out

if __name__ == "__main__":
    ticks = sorted(p.stem for p in (ROOT / "research/team/baseline/ratings").glob("*.parquet") if p.stem not in ETF and not p.stem.startswith(("^", "_")))
    V = {t: variants(t) for t in ticks}
    for nm in ("lf_tbill", "sticky"):
        r = pd.DataFrame({t: v[nm] for t, v in V.items()}).loc[SPL["Test"][0]:SPL["Test"][1]].mean(axis=1).dropna()
        c, d = stats(r); print(f"Test {nm:9s} CAGR {c:6.1%}  DD {d:6.1%}")
