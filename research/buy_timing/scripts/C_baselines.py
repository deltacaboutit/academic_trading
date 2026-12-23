"""Agent C: required comparisons (baselines + champion Buy) on the same evaluator, with alpha_dd."""
import pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts.C_common import run

ROOT = bt._panel.ROOT

if __name__ == "__main__":
    for name, s in bt.baseline_signals().items():
        run(s, "BASE_" + name, "baseline", log=False)
    ev = pd.read_csv(ROOT / "research/team/baseline/buy_horizons/buy_events.csv", usecols=["ticker", "signal_date"])
    ev = ev.rename(columns={"signal_date": "date"})
    run(ev, "BASE_champion_buy", "baseline", log=False)
