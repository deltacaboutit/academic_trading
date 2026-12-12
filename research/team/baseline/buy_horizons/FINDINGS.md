# Champion Buy signals, long only, against a random-day baseline

**Question from the owner.** Leave short selling out completely. A Sell only closes a Buy that is already
open. For each Buy, measure the return after 7, 30, 60 and 90 days. Compare it with buying the same stock
on a random day in the same year and holding it for the same time.

**Script:** `research/team/scripts/buy_signal_horizons.py`. It runs in about 10 seconds using the saved ratings in
`research/team/baseline/ratings/`. Those ratings come from the shipped champion: all rules vote, with the book weights.

**How it was measured**
- **What counts as a Buy:** a "new Buy" is a day rated +1 when the day before was not +1. That gives 57,581 Buys on 504
  stocks from 2001 to 2026.
- **Entry and exit:** entry is at the next day's open. Exit is at the close N **calendar** days later; 7 calendar days is about 5 trading days.
- **Baseline:** the average return from *every* possible entry day of that stock in that calendar year, held for
  the same N days. This average is exactly what buying on a random day in that year would earn on average.
- **Costs:** 0.2% round trip is taken off both sides, so it cancels out in the difference.
- **Significance:** Buys overlap in time, so the t-statistic uses one average per calendar month, with
  Newey-West errors. A t-statistic of about −2 or lower means "reliably worse than random".

## Result 1: return after each Buy

"Beat random" is the share of Buys that did better than the random-day average. A negative extra return means the Buy did worse than a random day.

| Period | Days | Buys | After a Buy | Random day | Extra return | Beat random | t-statistic |
|---|---|---|---|---|---|---|---|
| Full 2001–26 | 7 | 57,475 | +0.12% | +0.27% | −0.15% | 49% | −0.2 |
| | 30 | 57,392 | +1.08% | +1.65% | −0.57% | 48% | −2.6 |
| | 60 | 57,229 | +2.24% | +3.35% | −1.11% | 46% | −3.2 |
| | 90 | 57,105 | +3.54% | +5.06% | −1.52% | 45% | −3.7 |
| Test 2021-07 → | 7 | 13,528 | −0.07% | +0.28% | −0.35% | 45% | −2.9 |
| | 30 | 13,445 | +0.94% | +1.74% | −0.80% | 45% | −2.7 |
| | 60 | 13,282 | +1.98% | +3.55% | −1.57% | 43% | −2.2 |
| | 90 | 13,158 | +3.10% | +5.35% | −2.25% | 42% | −2.5 |

Train and Validation tell the same story; all four periods are in `horizon_summary.csv`. The extra return is
negative in every period at 30, 60 and 90 days. It gets more negative the longer the stock is held.

## Result 2: buy and hold until the next Sell (no shorting)

These trades hold through Hold days and exit at the next open after the first Sell. The comparison is a random
entry day in the same stock and year, held for the same number of days.

"Won" is the share of trades with a positive return. "Beat random" is the share that did better than the random-day comparison.

| Period | Trades | Median length | Average trade | Random entry, same length | Extra return | Won | Beat random | t-statistic |
|---|---|---|---|---|---|---|---|---|
| Full | 7,565 | 176 trading days | +21.3% | +27.9% | −6.6% | 57% | 32% | −6.3 |
| Train | 4,339 | 195 | +24.4% | +31.6% | −7.2% | 59% | 31% | −5.3 |
| Validation | 1,487 | 202 | +24.1% | +29.5% | −5.3% | 63% | 38% | −2.1 |
| Test | 1,739 | 129 | +11.0% | +17.2% | −6.2% | 48% | 32% | −5.1 |

## What it means

Without shorting, the Buy signal does **worse than buying the same stock on a random day**, and this is
statistically reliable at 30 days and longer. Most Buy trades still make money (57% won) only because stocks
rose over this period. A random entry made more, and only about 1 trade in 3 beat it. The champion's Buy
signal therefore carries no useful timing. If anything, it tends to fire when the next few months are
weaker than average for that stock.

**Limits**
- The universe is today's S&P 500 members (survivorship bias). This raises both sides about equally, so the
  comparison is fairer than a comparison with SPY.
- A Buy that flickers off and back on counts as a new Buy. That is why there are 57,581 Buys but only 7,565
  completed Buy-until-Sell trades.
- This is one more variant measured on data the team has already used, so it should be logged as such.
