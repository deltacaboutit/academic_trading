"""Agent 4 - liquidity / capacity. For each stock and year: median daily dollar volume (ADV,
Close_raw * Volume), median 20-day daily volatility; then the order size that keeps the
square-root market-impact estimate  impact = Y * sigma_daily * sqrt(Q / ADV)  (Y = 1, a
conservative constant from the empirical literature, e.g. Toth et al. 2011; Almgren et al.
2005 find similar magnitudes) below 5 and 10 basis points, and what 1% / 5% of ADV is in dollars.

Data: price_data/*.parquet, today's S&P 500 members only (survivorship), ETFs excluded.

    python research/team/scripts/a04_capacity.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
ETFS = {"SPY", "QQQ", "IWM", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY", "_VIX"}
YEARS = [2003, 2008, 2013, 2019, 2025]


def main():
    rows = []
    for p in sorted((ROOT / "price_data").glob("*.parquet")):
        t = p.stem
        if t in ETFS:
            continue
        d = pd.read_parquet(p)
        if len(d) < 750:
            continue
        d = d[d.Volume > 0]
        dv = d.Close_raw * d.Volume
        vol = np.log(d.Close).diff().rolling(20).std()
        g = pd.DataFrame({"adv": dv, "sig": vol}).groupby(d.index.year).median()
        for y in YEARS:
            if y in g.index:
                adv, sig = g.loc[y, "adv"], g.loc[y, "sig"]
                rows.append({"ticker": t, "year": y, "adv": adv, "sigma": sig,
                             "q_5bp": adv * (0.0005 / sig) ** 2, "q_10bp": adv * (0.0010 / sig) ** 2,
                             "pct1_adv": 0.01 * adv, "pct5_adv": 0.05 * adv})
    R = pd.DataFrame(rows); R.to_csv(OUT / "a04_capacity_by_ticker.csv", index=False)
    q = R.groupby("year")[["adv", "sigma", "q_5bp", "q_10bp", "pct1_adv"]].quantile([0.05, 0.1, 0.5]).unstack()
    q.columns = [f"{a}_p{int(b*100)}" for a, b in q.columns]
    pd.set_option("display.width", 250)
    print(q.to_string(float_format=lambda x: f"{x:,.4g}"))
    # fund capacity: 20 equal positions, each trade = full position, impact <= 10 bp in the 10th-pct stock
    for y in YEARS:
        s = R[R.year == y]
        print(y, "fund size with 20 positions, impact<=10bp: p10 stock $%.3gM, median stock $%.3gM" %
              (20 * s.q_10bp.quantile(0.1) / 1e6, 20 * s.q_10bp.median() / 1e6))


if __name__ == "__main__":
    main()
