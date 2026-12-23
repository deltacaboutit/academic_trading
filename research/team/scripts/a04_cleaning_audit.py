"""Agent 4 - what atrade.cleaning.clean actually changes on the repo price data (read-only use
of the production function). Counts rows touched by the two hindsight steps (bad-quote
removal and gap interpolation) per ticker. Writes out/a04_cleaning_log.csv.

    python research/team/scripts/a04_cleaning_audit.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from atrade.cleaning import clean, trading_days  # noqa: E402
from atrade.config import DEFAULTS  # noqa: E402
from atrade.data import repo_prices  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
warnings.filterwarnings("ignore")


def main():
    cal = trading_days("2001-01-01", "2026-12-31")
    logs = []
    for p in sorted((ROOT / "price_data").glob("*.parquet")):
        t = p.stem
        raw = repo_prices(t)
        if raw is None or len(raw) < 750:
            continue
        try:
            _, lg, q = clean(raw, DEFAULTS, calendar=cal)
        except Exception as e:  # pragma: no cover
            print(t, "error", e); continue
        for x in lg:
            if x["check"].startswith("Return beyond"):
                continue
            logs.append({"ticker": t, **x})
    df = pd.DataFrame(logs)
    df.to_csv(OUT / "a04_cleaning_log.csv", index=False)
    print(df.groupby("check").agg(rows=("ticker", "size"), tickers=("ticker", "nunique")).to_string())
    for chk in ("Bad quote (big move reversed next day)", "Missing trading day", "High/low/open/close inconsistent"):
        sub = df[df.check == chk]
        print("\n", chk); print(sub[["ticker", "date", "detail"]].head(25).to_string())


if __name__ == "__main__":
    main()
