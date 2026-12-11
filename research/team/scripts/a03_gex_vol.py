"""Agent 3 - descriptive check: does a stock's GEX reading line up with its FUTURE
realised volatility (what dealer-hedging theory actually predicts), beyond what
past realised vol and implied vol already say? NOT a back-test.

Per date: rank residual of the GEX reading after regressing on ranks of rv20 and
ivx_30d, Spearman-correlated with realised vol over days t+1..t+5 (and t+1..t+10).
Reuses the panels built in a03_options_explore.py.

    python research/team/scripts/a03_gex_vol.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ex", HERE / "a03_options_explore.py")
ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)


def main():
    s = ex.load_summary()
    bad, _ = ex.broken_days(s)
    s = s[~s.ticker.isin(ex.INDEX_ETFS)]
    cal = ex.nyse_days(s.date.min(), s.date.max())
    info = pd.read_csv(ex.ROOT / "price_data/info.csv").set_index("ticker")
    spot = s.pivot_table(index="date", columns="ticker", values="spot").reindex(cal)
    tc = ex.traded_close_panel(spot.columns, cal)
    px = tc.reindex(columns=spot.columns).combine_first(spot)
    lr = np.log(px).diff().mask(lambda x: x.abs() > 0.4)

    def panel(col, rows=None):
        p = (s if rows is None else rows).pivot_table(index="date", columns="ticker", values=col).reindex(cal)
        p.loc[p.index.isin(bad)] = np.nan
        return p
    ivx = panel("ivx_30d", s[(s.ivx_30d > 5) & (s.ivx_30d < 200)]) / 100
    rv20 = lr.rolling(20, min_periods=15).std() * np.sqrt(252)
    gex = panel("gex_total")
    gex_cap = gex / info["market_cap"].reindex(gex.columns)
    flip = panel("gex_flip")
    feats = {"gex_sign": np.sign(gex), "gex_to_mcap": gex_cap, "above_flip": np.sign(px - flip)}
    out = []
    for h in (5, 10):
        fut = lr[::-1].rolling(h, min_periods=h - 1).std()[::-1].shift(-1) * np.sqrt(252)   # days t+1..t+h
        for name, f in feats.items():
            for ctrl_name, ctrl in (("none", None), ("rv20+ivx", [rv20, ivx])):
                ic = ex.daily_ic(f, fut, None, ctrl)
                se, n = ex.nw_se(ic.values, h)
                no = ic.iloc[::h]
                out.append({"feature": name, "h": h, "controls": ctrl_name, "dates": n, "mean_ic": ic.mean(),
                            "t_nw": ic.mean() / se, "nonoverlap_n": len(no), "nonoverlap_mean": no.mean(),
                            "t_nonoverlap": no.mean() / (no.std(ddof=1) / np.sqrt(len(no)))})
    df = pd.DataFrame(out)
    df.to_csv(HERE / "out_a03" / "gex_future_vol.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
