# Official champion baseline (Agent 6, 2026-12-11)

**Bottom line.** The shipped Framework 7 rating ("the champion") does not beat buy-and-hold
when run long-only. In the Test period (2021-07-01 to 2026-11-04), an equal-weight portfolio
that follows the champion on every stock returned **+0.5 % a year**. Buying and holding the same
stocks returned **+13.8 % a year**, and SPY returned **+13.0 % a year**. The champion's only
real advantage is a small drawdown (−5 %, against −20 % for buy-and-hold). It gets that by
sitting in cash about 87 % of the time. No single stock shows a statistically significant gain
over its own buy-and-hold after the multiple-testing correction. The two simple benchmarks
(200-day average and 12-1 momentum) also lose to buy-and-hold, but they lose by much less.

## 1. What was run

* **Champion = `DEFAULTS` exactly as shipped.** Each stock was run through
  `atrade.analysis.analyze(ticker, dict(DEFAULTS), prices=...)` with `ATRADE_OFFLINE=1`
  (script `research/team/scripts/gen_ratings.py`). That covers 518 of the 519 tickers in
  `atrade.research.universe()`; XLG was skipped because it has fewer than 750 days. The daily
  ratings are saved in `research/team/baseline/ratings/<ticker>.parquet`.
* **What DEFAULTS means (a correction to the briefing).** `only_passed_rules` is False
  (`atrade/config.py:104`), so **every rule votes**, not only the rules that passed validation.
  `use_tuned_weights` is also False (`atrade/config.py:105`), and `apply_tuned_weights` returns
  the settings unchanged in that case (`atrade/analysis.py:42-43`). So the shipped champion uses
  the book weights 0.35 / 0.40 / 0.25 with a cut-off of ±0.40. It does **not** use
  `results/tuned_weights.json`.
* **The fully fitted variant.** I also ran the version with both app check-boxes switched on
  (`only_passed_rules=True`, `use_tuned_weights=True`; see `app.py:1085-1089`). Its ratings
  are in `ratings_passed/`, and the rules allowed to vote for each stock are in
  `ratings_passed/<ticker>.allowed.csv`.

## 2. Execution and costs (identical for every strategy)

* **Timing.** A signal is formed at the close of day *t* and traded at the open of day *t+1*.
  The overnight gap is earned by the position held before the trade.
* **Costs.** 0.10 % per unit of position traded, so a full round trip costs 0.20 %.
* **Cash.** Cash earns 0 in the main tables. The `_tbill` tables credit the 3-month T-bill
  rate (FRED DTB3) instead. Sharpe and Sortino always measure return above the T-bill rate.
* **How the rating becomes a position.**
  * **`champion` (official long-only):** long while the rating is +1 (Buy), flat on 0 (Hold)
    and flat on −1 (Sell). Treating Hold as flat matches the engine's own back-test, where the
    position equals the rating, so 0 means no position (`atrade/validation.py:556`). It also
    matches the rating state machine, where a move to Hold is an "exit" that closes the position
    (`atrade/rating.py:107-109`). In other words, the engine itself treats Hold as "no position",
    not as "keep what you had".
  * **`champion_longshort` (as coded):** +1 long, 0 flat, −1 short with **no borrowing fee**.
    This is what `validation.rating_performance` back-tests and what the app reports. It is
    shown only for comparison.
  * **`champion_sticky` (sensitivity check only):** buy on +1, keep holding through Hold, and
    sell only on −1.
  * **`champion_passed_tuned`:** the official long-only mapping applied to the fully fitted
    variant.
* **Benchmarks.**
  * Each stock's own buy-and-hold.
  * SPY buy-and-hold.
  * `sma200`: long when the close is above its 200-day simple moving average (the average
    closing price of the last 200 days), checked daily.
  * `mom_12_1`: 12-1 momentum. At each month-end close, be long if the stock rose over the past
    12 months, leaving out the most recent month (close 21 days ago ÷ close 252 days ago − 1 > 0).
    The decision is held for the following month.
  * Both benchmarks are long during their warm-up period.
* **Portfolio.** An equal-weight average of the per-stock daily strategy returns over all
  stocks trading that day, rebalanced daily. The 15 ETFs (SPY, QQQ, IWM and the sector funds)
  are excluded. Costs of rebalancing between stocks are ignored.
* **Splits** are calendar dates, with the 20 trading days before each boundary dropped from the
  earlier block (`splits.csv`):
  * Train: 2001-10-15 to 2016-12-01
  * Validation: 2017-01-03 to 2021-06-02
  * Test: 2021-07-01 to 2026-11-04
  * Test_post2021_10: from 2021-11-01 (explained in section 5)

## 3. Headline numbers: equal-weight portfolio, cash earns 0 (`portfolio.csv`)

CAGR is the compound annual growth rate. Sharpe is excess return divided by volatility, per
year. MaxDD (maximum drawdown) is the worst fall from a previous peak.

| Split | Strategy | CAGR | Sharpe | Max DD | Exposure* |
|---|---|---|---|---|---|
| **Test** | **champion (long/flat)** | **+0.5 %** | −0.99 | −5.0 % | 13 % |
| Test | champion long/short (as coded) | −1.0 % | −1.42 | −9.2 % | 17 % |
| Test | champion sticky | +9.3 % | 0.51 | −17.1 % | 73 % |
| Test | champion passed+tuned | 0.0 % | – | 0 % | **0 %** |
| Test | EW buy-and-hold | **+13.8 %** | 0.65 | −20.3 % | 100 % |
| Test | SPY buy-and-hold | +13.0 % | 0.60 | −24.5 % | 100 % |
| Test | SMA200 | +5.7 % | 0.28 | −11.4 % | 62 % |
| Test | 12-1 momentum | +9.2 % | 0.56 | −12.9 % | 66 % |
| Validation | champion | 0.0 % | −0.11 | −18.2 % | 15 % |
| Validation | EW buy-and-hold | +23.5 % | 1.05 | −38.0 % | 100 % |
| Train | champion | +1.2 % | 0.01 | −13.5 % | 13 % |
| Train | EW buy-and-hold | +17.2 % | 0.82 | −50.6 % | 100 % |
| Full 2001-2026 | champion | +0.8 % | −0.17 | −18.2 % | 13 % |
| Full 2001-2026 | EW buy-and-hold | +17.6 % | 0.83 | −50.6 % | 100 % |

\*Exposure is the median share of days a stock is held (from `per_stock.csv`).

**With T-bill cash** (`portfolio_tbill.csv`), the Test CAGR rises to +3.6 % for the champion,
+7.1 % for SMA200 and +10.6 % for momentum. Buy-and-hold is unchanged at +13.8 %.

**How the champion trades** (median per stock, Test split): 27 trades, a 50 % per-trade win
rate, a profit factor of 1.03 (gross gains ÷ gross losses), and turnover of about 10 units a
year. Over the full history it buys on only about 13 % of days. The book weights and the
2-of-3 agreement rule rarely let the score reach +0.40.

## 4. Stock-level results (`wins_all.csv`, `significance*.csv`)

Results for the Test split, with cash earning 0, over 503 stocks:

| Strategy | Beats own B&H on CAGR | on Sharpe | Smaller max DD | Median CAGR gap |
|---|---|---|---|---|
| champion | 102 | 35 | 464 | −8.8 pts |
| champion long/short | 88 | 25 | 412 | −11.1 pts |
| champion sticky | 140 | 118 | 297 | −3.3 pts |
| SMA200 | 96 | 64 | 307 | −6.9 pts |
| 12-1 momentum | 140 | 103 | 344 | −3.3 pts |

With T-bill cash the champion beats buy-and-hold on CAGR in 145 stocks and on Sharpe in 110.

**Significance.** For each of the 518 tickers (ETFs included), I tested the daily difference
between the champion and that ticker's own buy-and-hold over the Test split. The test uses
Newey-West (HAC) standard errors, which allow for correlation between neighbouring days, and a
Holm correction across stocks. The result: **0 tickers are significantly better and 0 are
significantly worse**. The median gap is −13 percentage points a year. Five years of daily data
is too short and too noisy for any single stock to reach significance. The useful evidence is
the pooled portfolio and the win counts above.

## 5. Which part of the history has each setting seen?

* **The shipped champion (DEFAULTS).** No setting was fitted to price data by any code path:
  the weights, cut-offs, windows and Squeeze Play II-A defaults are all book values. In the
  narrow sense of formal fitting, all of 2001-2026 is out of sample. **The caveat** is that the
  rule set, the context check and the other design choices were made by people who had seen
  results covering 2001-2026 (PR #13 and earlier). So no period is free of informal
  hindsight; the latest data is the least contaminated.
* **`select_passed_rules`** (`atrade/analysis.py:54-91`) runs only when
  `only_passed_rules=True`. It chooses rules on the **Validation block by row fraction**
  (`atrade/validation.py:36-42`: rows 60-80 % of each stock's own history).
  * For the 378 stocks with full history, that block runs from about 2016-10-12 to about
    2021-10-29. It therefore overlaps our calendar Validation split and the **first ~4 months
    of our Test split**.
  * For late-listed stocks it reaches as far as 2025-08.
  * Overall, it has seen **15.8 % of all stock-days in our Test split** (`oos_map.csv`).
  * For this variant, only Test_post2021_10 (from 2021-11-01) is clean for the full-history
    stocks.
* **`results/tuned_weights.json`** runs only when `use_tuned_weights=True`. It was written on
  2026-10-31 (commit 91d2659), before the PR #13 fixes, and says
  `"chosen_on": "training block (first 60%) of all stocks"`. That is the **old per-stock
  row-fraction split**, not the calendar split that `research.tune_weights` now uses
  (`atrade/research.py:237-252`).
  * For full-history stocks it has seen 2001-10 to about 2016-10.
  * For 54 late-listed stocks it reaches into our Test split, covering 3.4 % of Test
    stock-days.
  * It was also fitted on rating scores produced by the pre-fix engine.
* **A striking result for the fitted variant.** With both switches on, **507 of 518 stocks
  have no rule that passes** the Validation-block test, and the rating is **Hold on every day
  for every stock**. The tuned weights set the Reversal weight to 0.0 with a cut-off of 0.5.
  Even where a few rules pass, the score cannot reach the cut-off while also meeting the
  2-of-3 agreement rule. So "use only passed rules + tuned weights" switches the rating off
  completely. The app user is not told this.

## 6. Results by market regime (full 2001-2026 history, `regimes.csv`)

Each day is labelled using information from the previous close. Annualised return is shown as
champion / EW buy-and-hold / SPY:

* **SPY above its 200-day average:** +1.6 % / +16.8 % / +10.8 %
* **SPY below its 200-day average:** −1.7 % / +23.5 % / +12.6 %. Buy-and-hold earns its biggest
  rebounds here, and the champion misses them.
* **VIX below 20:** +1.2 % / +13.6 % / +7.6 %
* **VIX at or above 20:** +0.2 % / +25.6 % / +15.3 %
* **Calendar years (total return, max drawdown):**
  * 2008: champion −9.3 % (DD −11.9 %), B&H −30.4 % (DD −48.2 %), SPY −36.8 %
  * 2020: champion −8.9 % (DD −18.2 %), B&H +24.5 %, SPY +18.3 %
  * 2022: champion −3.2 % (DD −3.6 %), B&H −10.1 %, SPY −18.2 %

The champion protects capital in slow bear markets (2008, 2022). It loses money in a V-shaped
crash and recovery (2020): it sells into the fall and is not back in for the rebound.

## 7. Limitations

* **Survivorship bias.** The universe is today's S&P 500, so equal-weight buy-and-hold is
  flattered. It returned +17.6 % a year from 2001 to 2026, against +10.2 % for SPY. The bias
  helps every long strategy, the champion included, but it helps the always-invested
  benchmark most.
* **Sentiment data in this environment.** Before 2026-06 the champion's Sentiment group comes
  from the VIX only. `data/sentiment/` is empty and git-ignored (`.gitignore:224`), and the
  options summary starts in 2026-06. A user with local put/call import files would get a
  different champion.
* **No borrowing fee** is charged on the long/short variant. Rebalancing costs between stocks
  in the portfolio are not charged.
* **End-to-end look-ahead check.** I compared ratings computed on prices cut at 2012-06,
  2019-03 and 2023-09 with the full-history ratings for AAPL, MSFT, XOM, JPM, ABNB and SPY. They
  were identical up to each cut on every day (`lookahead_check.csv`). This is not a proof for
  every stock, but no leak was found.

## 8. Re-using the harness

```python
from research.team.scripts.baseline import Harness, champion_positions
h = Harness()                                    # 518 tickers, SPY calendar, VIX, T-bill
pos = {t: my_rule(h.prices(t)) for t in h.tickers}   # Series by date: 0..1 (or -1), decided at that close
out = h.evaluate(pos, name="challenger", cash="zero",          # or cash="tbill"
                 extra={"champion": champion_positions(h)})    # optional: score the champion alongside
out["portfolio"], out["per_stock"], out["regimes"], out["significance"], out["wins"], out["daily"]
```

`python research/team/scripts/baseline.py --selfcheck` runs the following checks:

* always-long equals close-to-close buy-and-hold exactly;
* always-flat earns 0 (or the T-bill rate with T-bill cash);
* a cheating signal that knows tomorrow beats a legal signal;
* `evaluate()` gives always-long exactly the same Test CAGR as buy-and-hold.

Running all the baseline tables takes about 2 minutes once the ratings exist.
