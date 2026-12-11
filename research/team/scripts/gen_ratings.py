"""Generate the champion's daily rating series for every stock (research only).

    ATRADE_OFFLINE=1 python research/team/scripts/gen_ratings.py [--workers 4] [--variant default|passed]
                                                                 [--tickers AAPL MSFT]

variant "default": atrade.analysis.analyze(ticker, dict(DEFAULTS), prices=...) exactly as the
                   briefing specifies (DEFAULTS has only_passed_rules=False and
                   use_tuned_weights=False, atrade/config.py:104-105).
variant "passed":  the same with only_passed_rules=True and use_tuned_weights=True (the two
                   app checkboxes, app.py:1085-1089) - written to ratings_passed/.
Resumable: an existing output file is skipped. Errors are logged to <outdir>/_errors.csv.
Nothing in atrade/ is modified.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("ATRADE_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

OUT = {"default": ROOT / "research/team/baseline/ratings",
       "passed": ROOT / "research/team/baseline/ratings_passed"}
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def settings(variant: str) -> dict:
    from atrade.config import DEFAULTS
    s = dict(DEFAULTS)
    if variant == "passed":
        s["only_passed_rules"] = True
        s["use_tuned_weights"] = True
    return s


def one(ticker: str, variant: str) -> tuple[str, str, float]:
    out = OUT[variant] / f"{ticker}.parquet"
    if out.exists():
        return ticker, "skip", 0.0
    t0 = time.time()
    try:
        from atrade.analysis import analyze
        from atrade.research import prices
        df = prices(ticker)
        if df is None:
            return ticker, "no data", 0.0
        r = analyze(ticker, settings(variant), prices=df[OHLCV])
        rt = r["rating"]
        d = r["df"]
        res = pd.DataFrame({"T": rt["T"], "R": rt["R"], "S": rt["S"], "score": rt["score"],
                            "raw": rt["raw"], "rating": rt["rating"].astype("int8"),
                            "open": d["Open"].astype(float), "close": d["Close"].astype(float)},
                           index=d.index)
        res.index.name = "date"
        if variant == "passed":
            res.attrs["allowed"] = ",".join(sorted(r["allowed"] or []))
            pd.Series(sorted(r["allowed"] or []), dtype=str).to_csv(OUT[variant] / f"{ticker}.allowed.csv", index=False)
        tmp = out.with_suffix(".tmp")
        res.to_parquet(tmp)
        tmp.rename(out)
        return ticker, "ok", time.time() - t0
    except Exception as e:  # keep going; log
        return ticker, "error: " + repr(e)[:300] + " | " + traceback.format_exc().splitlines()[-1][:200], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variant", default="default", choices=list(OUT))
    ap.add_argument("--tickers", nargs="*")
    a = ap.parse_args()
    OUT[a.variant].mkdir(parents=True, exist_ok=True)
    from atrade.research import universe
    tick = a.tickers or universe()
    todo = [t for t in tick if not (OUT[a.variant] / f"{t}.parquet").exists()]
    print(f"{len(tick)} tickers, {len(todo)} to do, variant={a.variant}", flush=True)
    errs = []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, t, a.variant): t for t in todo}
        for k, f in enumerate(as_completed(futs), 1):
            t, st, dt = f.result()
            if st != "ok":
                errs.append({"ticker": t, "status": st})
            print(f"[{k}/{len(todo)}] {t} {st[:120]} {dt:.1f}s  elapsed {time.time()-t0:.0f}s", flush=True)
    if errs:
        p = OUT[a.variant] / "_errors.csv"
        old = pd.read_csv(p) if p.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(errs)]).drop_duplicates("ticker", keep="last").to_csv(p, index=False)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
