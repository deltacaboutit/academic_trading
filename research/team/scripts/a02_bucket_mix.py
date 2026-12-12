"""Agent 2 - what actually produces BUY / SELL days in the champion rating?

For a few sample stocks: on every raw-BUY (raw-SELL) day, which of the three groups were
positive (negative), and what were the live votes? Also: how long chart-pattern votes stay
live, and a "minimal buy" check (trend state +1 plus a VIX sentiment vote and nothing else).
Research only; uses analyze() with shipped DEFAULTS. Writes research/team/a02_data/bucket_mix.csv
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("ATRADE_OFFLINE", "1")
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "research" / "team" / "a02_data"

from atrade.analysis import analyze  # noqa: E402
from atrade.config import DEFAULTS  # noqa: E402
from atrade.research import prices  # noqa: E402

TICK = sys.argv[1:] or ["MSFT", "WMT", "UNP", "ED", "KLAC", "AIG", "LLY", "NKE"]
rows, pat = [], []
for tk in TICK:
    df0 = prices(tk)
    r = analyze(tk, dict(DEFAULTS), prices=df0[["Open", "High", "Low", "Close", "Volume"]])
    rt = r["rating"]; T, R, S = rt["T"].to_numpy(), rt["R"].to_numpy(), rt["S"].to_numpy()
    raw = rt["raw"].to_numpy(); st = r["state"]
    for side, sgn in (("buy", 1), ("sell", -1)):
        m = raw == sgn
        if not m.any():
            continue
        combo = pd.Series([("T" if sgn * T[i] > 0 else "") + ("R" if sgn * R[i] > 0 else "") + ("S" if sgn * S[i] > 0 else "")
                           for i in np.where(m)[0]]).value_counts(normalize=True)
        rec = {"ticker": tk, "side": side, "days": int(m.sum()),
               "R_zero_share": float((R[m] == 0).mean()),
               "T_from_state_only_share": float((np.abs(T[m] - 0.5 * st[m]) < 1e-12).mean()),
               "S_active_share": float((S[m] != 0).mean())}
        for k, v in combo.items():
            rec[f"groups_{k}"] = float(v)
        rows.append(rec)
    for sg in r["patterns"]:
        tr = sg.extra.get("trade") or {}
        pat.append({"ticker": tk, "rule": sg.rule, "live_days": (sg.live_until or sg.idx) - sg.idx + 1,
                    "outcome": tr.get("outcome")})
out = pd.DataFrame(rows)
out.to_csv(OUT / "bucket_mix.csv", index=False)
pd.DataFrame(pat).to_csv(OUT / "pattern_live_days.csv", index=False)
pd.set_option("display.width", 250)
print(out.fillna(0).round(3).to_string())
p = pd.DataFrame(pat)
print(p.groupby("rule")["live_days"].describe()[["count", "50%", "mean", "max"]].round(1).to_string())
