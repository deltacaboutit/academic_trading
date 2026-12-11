# Production code review: what makes the numbers less trustworthy

*Review date: 2026-12-11. Scope: the shipped engine (`atrade/`) and `app.py`. Nothing in
`atrade/` was changed by this review; every item below is a proposal.*

The engine follows its own rules well in most places. The turning points, patterns, trend
filters, zones and the sentiment oscillators all wait until a value is known before using it.
Costs are included in every back-test. The test suite (103 tests) passes. The items below are
the places where the numbers the user sees are still **biased or overstated**. They are
ranked by how much they can change what the user concludes.

"Confidence" means how sure I am that the problem is real. The size of the effect is
estimated separately.

---

## 1. The Forward tab's top/bottom accuracy is mostly hindsight that is already visible on the day

- **Where:** `atrade/forward_labels.py:96–104` (label), scored in `atrade/forward_backtest.py`
  and quoted in README §2a ("AUC near 0.87–0.90 … 5–7× the base rate").
- **What is wrong:** a day is labelled a "top" only if its close is higher than the 10 closes
  **before** it and the 10 closes after it (and then a 2-ATR fall follows). The "before" half of
  that condition is already known on the day. So any model can score well just by noticing
  "today is a 10-day closing high". That is not a forecast.
- **Evidence (measured):** on 80 stocks, in the same later-30% test period, the single clue
  "close ÷ highest of the previous 10 closes" scores **AUC 0.914 for tops and 0.943 for
  bottoms**. Its lift is about **5×** the base rate. That matches or beats the shipped
  models. Every labelled top in the test period was at a 10-day closing high. (AUC, the "area
  under the curve", is a 0.5-to-1 score of how well a number ranks true events above
  non-events; 0.5 means no skill.)
- **Why it hurts:** the user is told the indicators find tops and bottoms 5–7× better than
  chance. Most of that is the label's own definition, so the real forward-looking skill is
  unknown and probably small.
- **Fix:** score and train only on days that already pass the backward half (today is a
  10-day high, or low). Then the question becomes "given a fresh high, will it be the top?".
  Report the model's AUC **next to this trivial baseline**. Retrain and re-commit the shipped
  models afterwards (see CLAUDE.md).
- **Confidence:** high.

## 2. Train/test overlap in calendar time (forward models and the rating-weight tuning)

- **Where:** `atrade/forward_backtest.py:120` (`cut = int(n * split_frac)` per stock) and
  `atrade/research.py:210` (`blocks(n, s)` per stock, used by `tune_weights`).
- **What is wrong:** each stock is split at a fraction of **its own** history. 133 of the 529
  stocks start after 2005, and 79 start after 2012. For a stock listed in 2015, "training" runs
  to about 2022–2023. For a stock with full history, "test" starts in 2016–2019. So the same
  market events (the 2020 crash, the 2022 bear market) are in training for some stocks and in
  test for others. Stock tops and bottoms are largely market-driven, so this leaks test
  information into training. There is also **no gap ("embargo")** between training and test.
  The labels of the last training days look up to 40 days ahead, which is into the test period.
- **Why it hurts:** the out-of-sample scorecards (forward AUC, tuned-weight final-test excess)
  are optimistic.
- **Fix:** use one calendar cut date for every stock, and drop the `max(window, horizon)` = 40
  days before it from training (a "purge"). For `tune_weights`, define Training, Validation
  and Final test by calendar dates, not by fractions.
- **Confidence:** high that the overlap exists; the size of its effect is unknown.

## 3. The buy-and-hold t-tests treat overlapping returns as independent

- **Where:** `atrade/validation.py:99` (`_welch(nt, mk)` in `evaluate_rules`), and the pass
  rule built on it (`pass_table`, `full_pass_table`).
- **What is wrong:** with a 10-day holding period, signals on neighbouring days share 9 of
  their 10 days. The market benchmark is every day's overlapping 10-day return. The Welch
  t-test assumes independent observations. The effective sample is about `n / h`, so the
  t-statistic is inflated by roughly √h (about 3× at h = 10).
- **Why it hurts:** p-values are too small, so rules "pass step 2" more often than they should.
- **Fix:** use Newey–West (HAC) standard errors with `h − 1` lags, or test non-overlapping
  returns only (every h-th day), or use a block bootstrap.
- **Confidence:** high.

## 4. "Use only rules that passed" chooses rules on the final test, then reports the final test

- **Where:** `atrade/analysis.py:166–167` picks `allowed` from the **Final test** pass table.
  The rating built from those rules is then back-tested on the same Final test block
  (`analysis.py:182` `res_rating`, and `:195` the variants head-to-head).
- **Why it hurts:** with the option on, the rating's final-test numbers are in-sample. The
  rating is graded on the same data used to pick its rules. The option is off by default.
- **Fix:** choose the passing rules on Training + Validation only, or label the final-test
  numbers "in-sample" whenever this option is on.
- **Confidence:** high.

## 5. The Reality Check and the rating head-to-head enter at the signal day's close, not the next open

- **Where:** `atrade/validation.py:263` (`rule_daily_excess`: `pos[g.idx + 1 : …]` applied to
  close-to-close returns) and `:394` (`rating_performance`: `pos[1:] = rating[:-1]`).
- **What is wrong:** both give the rule the return from the signal day's close to the next
  close. That includes the overnight gap, which the convention says the rule cannot get (entry
  is the next day's **open**). `evaluate_rules` does this correctly, but these two functions do
  not.
- **Why it hurts:** the White's Reality Check / SPA p-values and the "rating variants" table
  give rules credit for overnight moves they could not capture. Overnight returns are a large
  part of equity returns, so the bias favours long rules.
- **Fix:** split each day into an overnight part (the old position) and an intraday part (the
  new position), as `research/raw_return_timing/engine.py: run()` does.
- **Confidence:** high; the size is small to moderate.

## 6. Survivorship bias in every cross-stock statistic

- **Where:** the universe is today's S&P 500 (`options_data/universe.txt`; `research.py:37`
  takes every ticker in `price_data/manifest.csv`). It feeds the Bernoulli test, the tuned
  weights, the forward models, the earlier sentiment studies, and the correlation panel in
  `atrade/regime.py`.
- **Why it hurts:** stocks that went bankrupt, were bought out, or dropped out of the index are
  missing. Buy-and-hold looks better than it was. Bottom patterns look more reliable, because
  the stocks whose "bottoms" kept falling are gone.
- **Fix:** use point-in-time index membership, including delisted tickers. At minimum, print a
  survivorship warning next to every pooled result.
- **Confidence:** high that the bias exists; its size is unknown.

## 7. No correction for testing many rules in the per-stock pass rule

- **Where:** `atrade/validation.py:117` `pass_table`. Each of about 25 rules is judged at
  p < 0.05 on its own.
- **Why it hurts:** on a stock where nothing works, you still expect about one rule to "pass"
  by luck. The Reality Check is computed, but it does not feed the verdict.
- **Fix:** apply Holm or Benjamini–Hochberg across the rules in `pass_table`, or require the
  stock's Reality Check / SPA p-value to be below alpha before any rule can pass.
- **Confidence:** high.

## 8. GEX levels (raw strike dollars) are compared with dividend-adjusted prices

- **Where:** `atrade/gex.py:193` (put-wall, call-wall and flip tests) and
  `atrade/forward_features.py:168–172`.
- **What is wrong:** the walls and the gamma flip are in **actual** strike dollars. The
  High/Low/Close they are compared with come from `auto_adjust=True` prices. Those are lowered
  by every dividend paid since, and divided by any later split. The walls are often within
  about 1% of the price, so a 0.3–1% offset can flip a "touched the put wall" test. A split
  inside the options window breaks the test completely.
- **Fix:** compare with the raw prices (`price_data/` already stores `Close_raw`; store raw
  High/Low too), or scale the levels by the same adjustment factor.
- **Confidence:** high; the size is small today because there are only ~5 months of options
  data.

## 9. Smaller items

| # | Where | Issue | Fix | Confidence |
| --- | --- | --- | --- | --- |
| 9a | `atrade/sentiment.py:283` | With `sp2a_extended_enable = True`, the extended Squeeze Play II-A system **votes** in the live rating. CLAUDE.md and the config comment say it stays back-test only. Turning it on would add a system known to lose to buy-and-hold. | Always `mute(x)` it, or correct the docs. | high |
| 9b | `atrade/cleaning.py:93, :117` | The bad-quote test and the gap-filling interpolation use the **next** day's price. Historical bad prints are removed with hindsight that does not exist on the latest day, so back-tests run on slightly cleaner data than live ratings. | Accept and document it, or on the last bar flag the print without fixing it. | high; small |
| 9c | `atrade/forward_backtest.py:84` | The sector fund for the forward models' training features is chosen from whole-history correlation (`window=None`), so it uses future data. | Assign the sector with data up to the training cut. | high; small |
| 9d | `atrade/regime.py:9` vs `:87` | The docstring says drawdown is measured from the "trailing 252-day peak", but the code uses the all-time running peak. The code matches the Phase 3 research, so the reading is right. Note that the all-time peak keeps the drawdown gate open for years after a crash (2009–2012). | Fix the docstring. | high |
| 9e | `atrade/validation.py:73–115` | "Beats buy-and-hold" in Framework 9 compares the **average return per trade** with the average market return. A rule that is in the market only 10% of the time can "beat" buy-and-hold per trade and still end with much less money. | Report total-return CAGR and time invested next to the per-trade test (see Part B). | n/a (framing) |
| 9f | `atrade/sentiment.py:196` | `have(name, need)` decides whether a system runs from the number of data days in the **whole** history, including future days. The effect is tiny, because signals only appear where data exists. | Count only the days up to t. | high; negligible |
