# Agent 6: Quant Software Engineer report

Date: 2026-12-11. Code version: commit `a9aa644` on branch `claude/charming-ride-4whsc9`. No
production file was changed. Everything new is under `research/team/`:

* `scripts/gen_ratings.py`: generates the champion's daily ratings for every stock, using 4
  worker processes, and can resume where it left off.
* `scripts/baseline.py`: the shared evaluation harness and the baseline tables.
* `scripts/lookahead_check.py`: an end-to-end look-ahead test of the rating.
* `baseline/`: the ratings, the CSV tables and `BASELINE.md`.

## Summary in plain English

* **The champion is far behind buy-and-hold.** I ran the shipped rating engine on all 518
  usable stocks and followed it long-only: buy on a Buy rating, cash otherwise. Over the Test
  period (July 2021 to November 2026), with 0.2 % round-trip costs, an equal-weight portfolio
  of these positions made **+0.5 % a year**. Simply holding the same stocks made **+13.8 %**,
  and SPY made **+13.0 %**. The champion is in the market only about 13 % of the time, which is
  why its drawdown is small (−5 %).
* **No stock shows a significant result either way.** Neither of the two simple benchmarks
  (the 200-day trend rule and 12-1 momentum) beats buy-and-hold either.
* **The fitted settings switch the rating off.** The app's two "fitted" switches are "use only
  rules that passed" and "use tuned weights". With them on, the rating says Hold on every day
  for every stock: 507 of 518 stocks have no rule that passes.
* **The engineering is good overall.** All 129 tests pass. My end-to-end look-ahead check found
  no leak. The main gaps:
  * no continuous integration (CI): nothing runs the tests automatically when code changes;
  * no recorded provenance for stored results;
  * dependencies are not pinned;
  * nothing yet supports a champion-versus-challenger workflow (the harness built here is a
    first piece).

Jargon used below:

* **CAGR**: compound annual growth rate.
* **Sharpe ratio**: return above the T-bill rate, divided by volatility, per year.
* **Max drawdown (Max DD)**: the worst fall from a previous peak.
* **HAC t-test**: a significance test whose standard errors allow for returns on neighbouring
  days being correlated.
* **Holm correction**: an adjustment to p-values when many tests are run at once, so that
  chance "wins" are not counted.
* **Look-ahead**: using data that would not have been known on the day.
* **Purge**: a gap left between the data used for tuning and the data used for testing.

---

## Part 1: The champion baseline

The full write-up is in `research/team/baseline/BASELINE.md`, and all the tables are CSV files
next to it. The essentials follow.

### 1.1 What "the champion" is (a correction to the briefing)

* `analyze(ticker, dict(DEFAULTS))` runs with `only_passed_rules=False`
  (`atrade/config.py:104`), so **all rules vote**.
* It also runs with `use_tuned_weights=False` (`atrade/config.py:105`). In that case
  `apply_tuned_weights` returns the settings unchanged (`atrade/analysis.py:42-43`), so
  `results/tuned_weights.json` is **not** used.
* The shipped champion therefore uses the book weights 0.35 / 0.40 / 0.25 with cut-offs of
  ±0.40. No code fits any of its settings to price data.

### 1.2 How a rating becomes a position

* **Official long-only champion (`champion`):** long on +1 (Buy), flat on 0 (Hold), flat on −1
  (Sell). I treat Hold as flat because the engine does:
  * its own back-test sets the position equal to the rating, so 0 means no position
    (`atrade/validation.py:556`);
  * its state machine records a move to Hold as an "exit" that closes the position
    (`atrade/rating.py:107-109`).
* **As coded (`champion_longshort`):** −1 is a short position with no borrowing fee, which is
  what the app reports. I show it for comparison, as the head of research asked.
* **Sensitivity check (`champion_sticky`):** keep holding through Hold and sell only on Sell.

### 1.3 Execution and costs

* A signal is formed at the close and traded at the next open; the overnight gap belongs to the
  old position (`baseline.simulate`).
* Costs are 0.10 % per unit traded.
* Cash earns 0 in the main tables and the T-bill rate in the `_tbill` tables.
* The splits are calendar dates with a 20-trading-day purge:
  * Train: 2001-10-15 to 2016-12-01
  * Validation: 2017-01-03 to 2021-06-02
  * Test: 2021-07-01 to 2026-11-04

### 1.4 Headline: Test split, equal-weight portfolio of 503 stocks (ETFs excluded), cash earns 0

| Strategy | CAGR | Sharpe | Max DD |
|---|---|---|---|
| **Champion, long/flat** | **+0.5 %** | −0.99 | −5.0 % |
| Champion, long/short as coded | −1.0 % | −1.42 | −9.2 % |
| Champion, sticky | +9.3 % | 0.51 | −17.1 % |
| Champion, passed rules + tuned weights | 0.0 % (never invested) | – | 0 % |
| Equal-weight buy-and-hold | **+13.8 %** | 0.65 | −20.3 % |
| SPY buy-and-hold | +13.0 % | 0.60 | −24.5 % |
| Price above 200-day SMA | +5.7 % | 0.28 | −11.4 % |
| 12-1 momentum | +9.2 % | 0.56 | −12.9 % |

* **With T-bill cash:** the champion makes +3.6 %, SMA200 +7.1 %, momentum +10.6 %, and
  buy-and-hold +13.8 % (unchanged).
* **Other periods:** the champion also loses badly in Train (+1.2 % vs +17.2 %) and in
  Validation (0.0 % vs +23.5 %).

### 1.5 Results stock by stock

**Test split, 503 stocks, cash earns 0:**

* The champion beats its own buy-and-hold on CAGR in **102** stocks and on Sharpe in **35**.
* With T-bill cash: 145 and 110.
* For comparison, momentum wins 140 / 103 and SMA200 wins 96 / 64.

**Significance:** I ran a per-stock HAC t-test on the daily difference between the champion and
buy-and-hold in the Test split, with a Holm correction across the 518 tickers. **0 tickers are
significantly better and 0 significantly worse.**

### 1.6 Results by market regime (full history)

* **Slow bear markets:** the champion protects capital. It lost −9.3 % in 2008 (buy-and-hold
  −30.4 %) and −3.2 % in 2022 (buy-and-hold −10.1 %).
* **V-shaped crash and recovery (2020):** the champion lost −8.9 % while buy-and-hold made
  +24.5 %.
* **When SPY is below its 200-day average:** the champion earns −1.7 % a year, against +23.5 %
  for buy-and-hold. Those are the days of the big rebounds, and the champion misses them.

### 1.7 Out-of-sample caveat: which data each setting has seen (`baseline/oos_map.csv`)

* **Shipped champion.** Nothing in it is fitted to data, so formally all of 2001-2026 is out of
  sample. Informally, its design was shaped by people who had seen back-tests over the whole
  period. No period is truly untouched; the most recent data is the least contaminated.
* **`select_passed_rules`** (`atrade/analysis.py:54-91`, used only when the switch is on)
  chooses rules on rows 60-80 % of **each stock's own history**
  (`atrade/validation.py:36-42`, `analysis.py:67`).
  * For the 378 stocks with full history, that block runs from about 2016-10 to about 2021-10.
    It overlaps our Validation split and the first ~4 months of our Test split.
  * For late listings it reaches 2025-08.
  * In total it has seen **15.8 % of the stock-days in our Test split**.
  * I therefore added a `Test_post2021_10` split, starting 2021-11-01. On that split the
    champion's results are essentially unchanged (+0.4 % CAGR against +13.3 % for
    buy-and-hold).
* **`results/tuned_weights.json`** (written 2026-10-31, before the PR #13 fixes) was chosen on
  the **old per-stock first-60 %** split. Its own text says
  `"chosen_on": "training block (first 60%) of all stocks"`. That is not the calendar split
  that `atrade/research.py:237-252` now uses.
  * For full-history stocks it has seen 2001-10 to about 2016-10.
  * For 54 late-listed stocks it reaches into our Test split (3.4 % of Test stock-days).
  * It was fitted on rating scores from the pre-fix engine.
* **With both switches on, the rating never leaves Hold.**
  * 507 of 518 stocks have no rule that passes the Validation test. With about 40 rules per
    stock, a 10-day holding period and a Holm correction, the test almost never has enough
    statistical power to pass a rule.
  * The tuned weights set the Reversal weight to 0 with a cut-off of 0.5, which the score
    cannot reach while also meeting the 2-of-3 agreement rule.
  * The app shows no warning about this.

**One extra variant I tried, reported for honesty.** I tested "stay long unless the rating is
Sell" (exit only on Sell). It also lost to buy-and-hold:

* Test: 12.2 % CAGR and Sharpe 0.58, against 13.8 % and 0.65 for buy-and-hold.
* Validation: 22.3 % against 23.5 %.

So even the Sell signal carries no useful timing information. In total I tried 6 ways of turning
the rating into a position; none beats buy-and-hold.

### 1.8 The harness API (for every other agent)

```python
from research.team.scripts.baseline import Harness, champion_positions
h = Harness()                                # tickers = files in baseline/ratings; SPY calendar; VIX; T-bill
px = h.prices("AAPL")                        # open/close, the same cleaned prices the champion saw
pos = {t: my_rule(h.prices(t)) for t in h.tickers}   # pd.Series by date in [0,1] (−1 = short), decided AT that close
out = h.evaluate(pos, name="challenger", cash="zero" | "tbill",
                 extra={"champion": champion_positions(h)})
# out["portfolio"] (by split), out["per_stock"], out["regimes"], out["significance"] (HAC + Holm, Test),
# out["wins"] (counts vs own buy-and-hold), out["daily"] (daily portfolio returns for further tests)
```

* **Built-in benchmarks:** buy-and-hold, SMA200 and 12-1 momentum are added automatically, and
  SPY buy-and-hold is always included.
* **Self-check** (`python research/team/scripts/baseline.py --selfcheck`):
  * always-long equals close-to-close buy-and-hold exactly;
  * always-flat earns 0 (or the T-bill rate with T-bill cash);
  * a signal that cheats by knowing tomorrow beats a legal one;
  * `evaluate()` gives always-long exactly the same CAGR as buy-and-hold.
* **Speed:** about 75 seconds per cash mode for 518 stocks and 7 strategies.

---

## Part 2: Engineering audit

### 2.1 Code structure

* **The layout is clear.** There is one module per framework, settings live in one dict
  (`atrade/config.py:25-116`), and most docstrings explain the reasoning behind the code.
* **`analyze()` does everything at once** (`atrade/analysis.py:102-276`): the rating, two shadow
  ratings, back-tests of every rule, a Reality Check, robustness checks and a trade plan.
  * A research run that only needs the rating pays for all of it.
  * Nothing is separated into "compute the signal" and "evaluate the signal".
* **The same back-test logic exists several times:**
  * `validation.rating_performance` and `_next_open_strategy` (`atrade/validation.py:373-383`,
    `543-573`);
  * `research/raw_return_timing/engine.py:83-116`;
  * now also `baseline.simulate`.

  They use the same timing convention, but the first works in log returns and the others in
  simple returns. Rounding differences can creep in. A single shared module would avoid that.
* **`rating_performance` treats −1 as a short with no borrowing fee**
  (`atrade/validation.py:556`). The app advises cash on Sell, so what the app reports as the
  rating's performance is not what a long-only user would get.

### 2.2 Tests

* `python -m pytest tests/ -q`: **129 passed, 2 deprecation warnings, 58 s.**
* There are 121 test functions in 11 files.
* There is **no coverage tool** (`pytest-cov` is not installed) and **no CI job runs the
  tests**. The four workflows in `.github/workflows/` collect data and run research; none calls
  pytest.
* `atrade/rating.py` has **no direct unit test** of its combination logic: the 2-of-3
  agreement rule, the veto at 0.5, the 2-day confirmation and volume weighting. It is exercised
  only indirectly through `analyze`. `regime.py`, `trades.py`, `volume.py` and `results.py`
  are not imported by any test.
* **The look-ahead test checks signals but not the rating.** `tests/test_core.py:120-160`
  compares the (rule, day, direction) of each signal with and without later data. It does not
  check the rating series, so a leak through the vote lifetimes (`live_until`, set from trade
  exits at `atrade/analysis.py:149-153`) would pass it.
* **My end-to-end check fills that gap** (`scripts/lookahead_check.py`). I compared T, R, S,
  score and rating computed on prices cut at 2012-06, 2019-03 and 2023-09 with the
  full-history run, for AAPL, MSFT, XOM, JPM, ABNB and SPY. They were **identical on every
  day** (`baseline/lookahead_check.csv`). It would make a good permanent test.

### 2.3 Reproducibility

* **Random seeds are fixed everywhere they are used:**
  * `atrade/research.py:73` (seed 0)
  * `atrade/validation.py:313` and `447` (Reality Check, seed 7)
  * `atrade/bootstrap.py:273` (seed 0)
  * `atrade/twins.py:202`

  The baseline involves no randomness.
* **Offline mode works.** `ATRADE_OFFLINE=1` makes `load_prices` read `price_data/` only
  (`atrade/data.py:43-47`). The run made no downloads.
* **The app and a research run see different histories.**
  * The app downloads `history_years=20` years from Yahoo (`atrade/config.py:27`,
    `data.py:53-55`).
  * Offline and research runs use the full ~25 years in `price_data/`, ignoring
    `history_years`.
  * A different start date changes the indicator warm-ups and the per-stock row-fraction
    blocks. So the app's rating and back-test for a stock are not the ones the research run
    produced.
* **The champion depends on files that are not in git.** `load_sentiment` reads put/call
  import files from `data/sentiment/` (`atrade/data.py:315-319`, `380-392`), and `data/` is
  git-ignored (`.gitignore:224`). Here it is empty, so before 2026-06 the Sentiment group comes
  from the VIX alone. On the owner's computer it may not be.
* **Dependencies are not pinned.** `requirements.txt` uses `>=` everywhere, yet
  `atrade/cleaning.py:19` describes `pandas_market_calendars` as "a pinned dependency". This
  environment has pandas 3.0.5, numpy 2.5.3, scipy 1.18.1 and pandas_market_calendars 5.7.1. A
  future pandas release could silently change results.
* **Stored results record no provenance.** `results/*.json` (for example
  `results/tuned_weights.json`, written by `atrade/results.py:66-70`) has no commit hash, no
  hash of the settings, no data end date and no engine version. That is exactly how a stale
  file can be used without anyone noticing.
* **App caching.** The app caches `analyze` for 6 hours, keyed on the settings JSON and the day
  (`app.py:53-56`). The key does not include the `results/` files that `analyze` reads, so
  after a research re-run the app can show old results until the cache expires.

### 2.4 Remaining look-ahead risks (none found to bias the rating)

* **Cleaning uses the next day's price in two places, and documents it**
  (`atrade/cleaning.py:53-63`, `97`, `127`): the bad-quote fix and the gap interpolation. They
  touch few rows, but the back-test runs on slightly cleaner data than a live user sees.
* **Prices are adjusted backwards for dividends.** Every past price level depends on dividends
  paid later. Returns are correct, but anything that uses absolute price levels (zones, pattern
  targets, round numbers) sees slightly different levels than a trader did at the time. The
  effect is small, but it is never mentioned.
* **The rule-selection and weight-tuning blocks are row fractions per stock, not calendar
  dates** (`atrade/validation.py:36-42` used by `analysis.py:67`). A late-listed stock's
  "Validation" block can fall inside another stock's test period. This only matters when the
  switches are on (see 1.7).
* **The weight-tuning Training block has no purge.** This is already known from the accuracy
  review.
* **Turning points are handled correctly.** A turning point is only confirmed `w` days later,
  and the code tracks this explicitly (`atrade/turning_points.py:8-9`, `44-47`).

### 2.5 Speed

I profiled one `analyze` call on MSFT (`cProfile`, 8.0 s):

* `run_rating`: 2.8 s (35 %). It is called three times (the official rating plus shadow
  ratings B and C, `atrade/analysis.py:208`, `217-218`), and each call loops over every day in
  Python (`atrade/rating.py:67-71`), calling `live_votes` → `np.searchsorted` for every rule.
* `evaluate_rules`: 2.1 s (26 %).
* The Reality Check bootstrap: 1.0 s (13 %), `atrade/validation.py:421`.

A "rating only" entry point that skips the shadow ratings, back-tests and Reality Check would
make research runs about **3× faster**. Vectorising the vote lifetimes would make them faster
still. The full universe took about 14.5 minutes on 4 workers.

### 2.6 What a champion/challenger workflow needs

1. **A frozen champion snapshot.** Store `baseline/ratings/*.parquet` together with the git
   SHA, a hash of `DEFAULTS` and a hash of `price_data/`. Challengers would always be compared
   with this snapshot, not with a live re-run that may have changed.
2. **One evaluator.** Use `research/team/scripts/baseline.py` (or a promoted copy of it) as the
   only source of execution, costs, splits and statistics. Retire the duplicate back-test code
   paths, or test them against it.
3. **An experiment registry.** Keep an append-only CSV or JSON log with: experiment id, author,
   hypothesis, code SHA, settings hash, number of variants tried, splits looked at, and result.
   This gives an honest count of how many variants were tried, which a multiple-testing
   correction (Holm or the Reality Check) needs.
4. **Versioned settings.** Add a `settings_version` field and a hash to every results file and
   every saved `data/settings.json`. Refuse, or at least warn, when a results file was produced
   by a different engine or data version, as happened with `tuned_weights.json`.
5. **CI.** A workflow should run `pytest`, the harness self-check and the end-to-end
   look-ahead check on every push.

---

## Top 3 weaknesses of my own work

1. **The universe is survivor-biased.** It contains only today's S&P 500 members, which
   flatters equal-weight buy-and-hold (+17.6 % a year from 2001 to 2026, against +10.2 % for
   SPY). That makes every timing rule, the champion included, look relatively worse against
   it. Against SPY the champion still loses by about 12.5 points a year in Test. The verdict
   does not change, but the size of the gap is overstated.
2. **The portfolio is simplified.** It is an equal-weight average of per-stock returns,
   rebalanced daily, with no rebalancing costs between stocks. Uninvested money earns 0 (or the
   T-bill rate) and is not moved to other stocks. A real "follow the ratings" portfolio would
   put the cash into the stocks rated Buy. That is a different strategy, and I did not test
   it.
3. **The look-ahead check covers only 6 tickers and 3 cut dates, and the per-stock tests have
   little power.** With about 5 years of daily data, the HAC t-test is unlikely to flag any
   single stock, so the "0 significant" result says more about the sample length than about
   the rule. The pooled portfolio and the win counts are the stronger evidence.

## Testable hypotheses

1. **A rating-only fast path gives identical ratings at least 3× faster.**
   * Idea: compute only the official rating, skipping shadow ratings B/C, `evaluate_rules`,
     the Reality Check and robustness checks.
   * Why it might work: those steps take about 75 % of the run time (section 2.5) and do not
     feed into the rating.
   * Test: implement it in `research/team/scripts/`, then compare its output with
     `baseline/ratings` on all 518 stocks.
   * Pass/fail: bit-identical T, R, S, score and rating on every day, and at least 3× faster.
     Any difference means fail.
   * Data: we have it.
2. **Pooled, calendar-based rule selection gives a rating that actually trades and beats the
   DEFAULTS champion.**
   * Idea: select rules on the calendar Train block, pooled across all stocks, instead of
     per-stock row-fraction Validation tests.
   * Why it might work: per-stock selection has almost no statistical power (507 of 518 stocks
     select nothing). Pooling multiplies the sample size by about 500.
   * Test: select on Train only, check once on Validation, then report Test with the harness.
   * Pass/fail: Test portfolio Sharpe above the champion's (−0.99) **and** within 0.1 of
     buy-and-hold's (0.65), with Validation pointing the same way. Otherwise fail.
   * Data: we have it.
3. **The champion works better as a crash-insurance overlay than as a timing rule.**
   * Idea: the champion did well in 2008 and 2022 (section 1.6). Hold buy-and-hold, but move to
     cash only when the champion is Sell **and** SPY is below its 200-day average.
   * Test: run the harness on Validation and Test.
   * Pass/fail: higher Sharpe than buy-and-hold on both splits, with the HAC test on the daily
     portfolio difference at p < 0.05. Report the CAGR given up.
   * Data: we have it.
   * My prior: likely to fail. The "exit only on Sell" variant already lost (section 1.7).

## What I need from other team members

* **The head of research:** decide whether the `Test_post2021_10` window or the full Test
  window is the official out-of-sample period for fitted challengers.
* **Strategy and signal agents:** send challengers as position series decided at each close,
  in the format `Harness.evaluate` takes, and record every variant tried so the
  multiple-testing count is honest.
* **The data agent:** a survivorship-free universe, or at least the S&P 500 membership history
  as it stood on each date, so the equal-weight buy-and-hold benchmark is not flattered.
* **The statistics agent:** a review of the HAC lag choice (Newey-West rule of thumb) and a
  pooled, portfolio-level Reality Check or SPA test over all challengers that use the
  `daily` output.
