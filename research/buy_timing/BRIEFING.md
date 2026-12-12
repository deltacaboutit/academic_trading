# Buy-timing program: briefing for every research agent

**Mandate (from the CIO).** Long-only. Find *when to buy* so that our entries beat buying the same
stocks at unselective moments, and beat SPY and the sector, over 20, 60 and 120 trading days (5 and 10 are
secondary). Decisions are **BUY NOW / WAIT / WATCHLIST**. There are no sell signals and no shorting.
We want favourable forward-return distributions, not the exact low tick.

**Read first:**
- `POSTMORTEM.md`: why the first program failed.
- `HYPOTHESES.md`: the register.
- `FEATURES.md`: 73 point-in-time features.
- `DATA_AUDIT.md`: what data exists.

## Rules

1. **Production is untouched.** Do not change `atrade/`, `app.py`, `tests/`, the config or `results/`. Write only in
   `research/buy_timing/` (your report, plus scripts in `scripts/<your_id>_*.py`). Do not commit or push.
2. **Use the shared harness and nothing else for scoring.** This keeps every result comparable:
   ```python
   from research.buy_timing.lib import bt
   P = bt.load_panel([...features...])          # row order is identical on every call
   tab = bt.evaluate(mask, "A_washout_v1")      # Train + Validation only
   bt.regime_breakdown(mask, "A_washout_v1", horizon=60)
   bt.portfolio_sim(mask, hold=60, max_positions=20)
   bt.log_experiment(...)                        # EVERY variant you try goes in registry.csv
   ```
   Entry is the next open. 0.2% round-trip cost. Signals from the same stock within 20 days are de-duplicated.
3. **The two alphas you must report.**
   - `alpha`: our return minus a random entry in the same stock and calendar year.
   - **`alpha_dd`**: our return minus the average of *all* stocks in the same year whose 252-day drawdown is in
     the same depth bucket. **`alpha_dd` is the bar.** The universe is today's S&P 500, so every deep
     drawdown in our data recovered (92% regained their old peak; none went bankrupt). Plain dip-buying
     therefore looks great on `alpha` and almost vanishes on `alpha_dd`. For example, a drop of 15% or more from the 60-day high
     gives `alpha` +4.2% (t 3.4) but `alpha_dd` +1.2% (t 0.7) at 60 days in Train. A signal is
     interesting only if it adds value *beyond depth*.
4. **Test is sealed.** Develop on Train (2001-10 → 2016). Choose at most 3 finalists on Validation (2017 →
   2021-06). **Never call `reveal_test=True`.** The independent Alpha Detective runs the Test once, at the end.
5. **No more than about 30 variants per hypothesis, and log them all.** Prefer one-dimensional parameter sweeps and report
   how sensitive the result is. Report failures as carefully as successes.
6. **For every finding**, state the market behaviour that would explain it and why it might persist.
7. **Required comparisons:**
   - the champion's Buy (it lost to random entry);
   - the baselines in `results/baselines.csv`: buy every day, 5/10/15% declines, SMA20/50 crosses, confirmed reversal, SPY on the same dates.
8. **Survivorship stress test.** Also report each finalist with rows where `dd_252 <= -0.5` removed, and
   separately on the sector ETFs or SPY/QQQ/IWM where the idea allows it (these have no survivorship bias).
9. **Report.** Write `research/buy_timing/<ID>_<name>.md` in plain English. The owner is not an expert, so define jargon.
   Include:
   - what you tried and how many variants;
   - Train and Validation tables at 20/60/120 days (alpha, alpha_dd, t-statistics, excess vs SPY and sector, hit rate, MAE/MFE, time-to-positive, "too early" share, number of signals);
   - regime breakdown;
   - a portfolio simulation;
   - the survivorship stress test;
   - your **finalist definitions written precisely enough to rerun on Test**;
   - what failed and why;
   - new hypotheses for the backlog.

   Your final message to the head of research: a concise summary with the numbers.

## Compute

4 cores are shared by up to 6 agents. Load only the columns you need. The panel has 2.8M rows. Loading the outcome
columns uses about 1 GB of memory, and a full feature set about 3 GB. Avoid holding more than about 3 GB at once.
