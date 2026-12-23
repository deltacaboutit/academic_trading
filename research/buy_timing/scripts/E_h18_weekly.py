"""Agent E, H18: weekly setup + daily trigger vs daily-only.

Weekly RSI(14, Wilder) on Friday (week-end) closes from cache/prices_close.parquet; on a given day the
value of the latest COMPLETED week (week-end date <= t) is used, so it is known at the close of t.

    python -m research.buy_timing.scripts.E_h18_weekly
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.E_util import summarise, show


def wilder_rsi(x: pd.DataFrame, n=14) -> pd.DataFrame:
    d = x.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def weekly_rsi_panel(P: pd.DataFrame) -> np.ndarray:
    C = pd.read_parquet(bt.CACHE / "prices_close.parquet")
    W = C.resample("W-FRI").last()
    R = wilder_rsi(W, 14)
    cal = C.index
    idx = cal.union(R.index)
    D = R.reindex(idx).ffill().reindex(cal)          # value at a Friday label is known that Friday close
    # mask days where the weekly series was ffilled past a stock's own missing week: acceptable (stale)
    long = D.stack(future_stack=True).rename("rsi_w14")
    key = pd.MultiIndex.from_arrays([P["date"], P["ticker"].astype(str)])
    return long.reindex(key).to_numpy(np.float32)


def main():
    P = bt.load_panel(["dd_60", "dd_252", "rsi_2", "reversal_candle", "failed_bd_20", "clv", "ret_1",
                       "brk_hi10"])
    P["rsi_w14"] = weekly_rsi_panel(P)
    print("weekly RSI coverage", np.isfinite(P["rsi_w14"]).mean())
    setups = {"wRSI<30": P["rsi_w14"] < 30,
              "dd252<=-30": P["dd_252"] <= -0.30,
              "wRSI<35&dd252<=-20": (P["rsi_w14"] < 35) & (P["dd_252"] <= -0.20),
              "daily:dd60<=-10": P["dd_60"] <= -0.10}
    triggers = {"none": pd.Series(True, index=P.index),
                "rsi2<10": P["rsi_2"] < 10,
                "reversal_candle": P["reversal_candle"] > 0.5,
                "failed_bd_20": P["failed_bd_20"] > 0.5,
                "upclose_clv>0.5": (P["ret_1"] > 0) & (P["clv"] > 0.5),
                "brk_hi10": P["brk_hi10"] > 0.5}
    rows = []
    for sn, s in setups.items():
        for tn, t in triggers.items():
            name = f"E_H18_{sn}+{tn}"
            rows.append(summarise(bt.evaluate((s & t).to_numpy(), name, horizons=(20, 60, 120)), name))
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / "E_h18.csv", index=False, float_format="%.5f")
    show(R)
    return R


if __name__ == "__main__":
    main()
