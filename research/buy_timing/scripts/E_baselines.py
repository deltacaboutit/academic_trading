"""Agent E: required comparisons re-scored with alpha_dd and the extra diagnostics
(CIO baselines from bt.baseline_signals, the champion's Buy, and 'buy every bottom candidate')."""
from __future__ import annotations

import pandas as pd

from research.buy_timing.lib import bt
from research.buy_timing.scripts.E_util import summarise, show, extra
from research.buy_timing.scripts.E_eval import EXTRA


def main():
    sig = bt.baseline_signals()
    ch = pd.read_csv(bt.BT_DIR.parent / "team" / "baseline" / "buy_horizons" / "buy_events.csv",
                     usecols=["ticker", "signal_date"]).rename(columns={"signal_date": "date"})
    sig["champion_buy"] = ch
    P = bt.load_panel(["dd_60", "dd_252"])
    sig["all_candidates(dd60<=-10|dd252<=-15)"] = ((P["dd_60"] <= -0.10) | (P["dd_252"] <= -0.15)).to_numpy()
    rows = []
    for k, s in sig.items():
        m = bt._to_mask(s)
        r = summarise(bt.evaluate(m, k, horizons=(20, 60, 120)), k)
        r.update(extra(m))
        rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(bt.RESULTS / "E_baselines_dd.csv", index=False, float_format="%.5f")
    show(R, EXTRA)


if __name__ == "__main__":
    main()
