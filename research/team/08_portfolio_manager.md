# 08 — Portfolio Manager: from per-stock ratings to a portfolio

Agent 8, first assignment, 2026-12-11. Research only: no production file was changed.
Script: `research/team/scripts/a08_portfolios.py` (runs in ~10 s on one core).
Outputs: `research/team/scripts/a08_out/` (`portfolio_stats.csv`, `portfolio_regimes.csv`,
`momentum_sector_concentration.csv`, `daily_returns.parquet`, `run_info.json`).

## 0. Words used in this report

- **Portfolio**: the whole set of stocks you own at one time, and how much money is in each.
- **Weight**: the share of the portfolio's money in one stock (5% = 0.05). Weights of all
  stocks plus cash add up to 100%.
- **Equal-weight**: every stock held gets the same weight (50 stocks → 2% each).
- **Rebalance**: the day you sell and buy to bring the weights back to the target. Between
  rebalances the weights drift as prices move (winners grow, losers shrink).
- **Decile / quintile**: sort all stocks by a score and cut the list into 10 (decile) or 5
  (quintile) equal groups. "Top decile" = the best-scoring 10% of stocks (≈ 45–50 stocks here).
- **Turnover**: how much of the portfolio is traded. One-way turnover of 100%/yr means you
  replace, on average, the whole portfolio once a year. Cost per year ≈ 2 × one-way turnover
  × 0.10%.
- **12-1 momentum**: a stock's return from 12 months ago to 1 month ago (the most recent month
  is skipped because very short-term moves tend to reverse).
- **Low volatility**: the stocks whose daily price swings over the last 60 days were smallest.
- **52-week-high proximity**: today's price divided by the highest close of the last year;
  1.0 means the stock is at its yearly high.
- **Survivorship bias**: our 513 stocks are *today's* S&P 500. Companies that went bankrupt,
  were bought or dropped out of the index are missing, and companies that were added because
  they had already risen a lot are present for their whole history. Any long-only
  stock-picking result on this list looks better than it really was.

## 1. Summary (plain English)

1. **The tool has no portfolio layer.** It rates one stock at a time, attaches a fixed 4%
   stop and a 10-day (or pattern) time limit, and stops there. There is no position sizing,
   no ranking across stocks, no limit on how many names or how much in one sector, no cash
   rule, and no rebalancing schedule. The "Watch list" tab rates a list of tickers in a table
   but does not turn it into holdings. Every back-test inside the app measures one stock at a
   time (average return per trade, or a single stock's equity curve), never a portfolio.
2. **Equal-weighting our 513 survivors beat SPY by ≈ 5.4%/yr (2002-10 → 2026-11)**. That is
   mostly survivorship bias (plus the known small/value tilt of equal weighting), not skill.
   So the honest yardstick for any stock-selection rule on this data is the **equal-weight
   universe**, not SPY.
3. Against that yardstick, using only prices, monthly rebalancing, next-open execution and
   0.10% cost per unit traded:
   - **12-1 momentum, top decile** is the only simple rule that beat the equal-weight
     universe in all three calendar periods (+2.1, +5.8, +15.2 %/yr in Train / Validation /
     Test), but **none of these gaps is statistically significant after correcting for the 8
     variants tried** (Holm p = 1.0, 1.0, 0.27). It had the deeper crashes (−44% in 2008,
     −30% vs the universe in 2009, the classic "momentum crash"), and survivorship bias
     probably helps momentum more than any other rule (stocks added to the index after a big
     run are exactly the past winners it buys). Treat it as the best *baseline to beat*, not
     as an edge.
   - **Low 60-day volatility** cut drawdowns (−38% vs −53% max drawdown; +1% in 2022 vs −11%)
     but lost 6–7 %/yr of return to the universe and had a *lower* Sharpe ratio. A risk dial,
     same story as the earlier volatility-overlay research.
   - **52-week-high proximity** lost to the universe in every period (−5 to −10 %/yr) and had
     the highest turnover (≈ 8.7× per year one-way, ≈ 1.7%/yr in costs).
4. **The champion rating, wrapped in two simple portfolios** (503 stocks, Agent 6's
   ratings, see §4.3): fully investing in whichever stocks are rated +1 is a disaster
   (≈ 57× one-way turnover per year ≈ 11%/yr in costs; Test CAGR −8.1%, drawdown −50%);
   giving each stock a fixed slot and holding cash when it is not rated +1 is safe (Test
   drawdown −4%) but earns about the T-bill rate, because only ≈ 14% of the money is ever
   invested. Neither comes close to simply holding
   the same stocks equally weighted. The portfolio wrapper matters a lot, but there is no
   portfolio wrapper under which the current rating adds value.

## 2. Audit: how the app gets from a rating to positions

| Question | What the code does | Where |
|---|---|---|
| What is a "position"? | A single-stock trade: enter at the next open, exit at target, time limit or stop. Direction +1 (buy) or −1 (sell). No size. | `atrade/trades.py:20-51`, `trades.py:59-77` |
| Stops / targets | Fixed 4% stop-loss from entry, or a close back across the broken pattern line for 2 days; target only if a chart pattern supplies one; otherwise a 10-day time limit. | `atrade/config.py:109`, `trades.py:36-47`, `trades.py:61-76` |
| Which signal drives the plan? | The most recent live chart pattern in the rating's direction, else the heaviest same-direction vote. | `atrade/analysis.py:245-260` |
| Position sizing (how much money per trade) | **None.** `trade_plan` returns entry, target, stop %, approximate stop price and time limit — no shares, no % of capital, no risk-per-trade. | `trades.py:59-77`; shown in `app.py:268-283` |
| Cross-stock ranking | **None** that leads to action. "Rate all" on the Watch list builds a table (rating, score, T/R/S, close, target) for the tickers you typed; it is not sorted by score and not turned into weights. | `app.py:922-951` |
| Diversification / sector limits | **None.** Sector data exists only as information (which sector a stock tracks, 63-day sector momentum, sector correlation heat-map) on the Forward tab. | `atrade/sectors.py:1-19`, `sectors.py:134`, `app.py:1299-1345` |
| Cash management | **None.** No notion of total capital, cash balance, or what to do with money not in a trade. | (absent from `trades.py`, `rating.py`, `analysis.py`) |
| Rebalancing schedule | **None.** Ratings change daily after a 2-day confirmation; nothing decides when a whole book is re-weighted. | `atrade/rating.py:82-92` |
| Long-only? | The book/tool is described as long-only, but the rating back-test treats a SELL (−1) as a **short** position and the rule tests score sell signals as short trades. A long-only investor can only go to cash on SELL. | `atrade/validation.py:556`, `validation.py:52-80` (direction `g` multiplies the return) |
| How is the rating judged / tuned? | Per stock: total log return of following the rating vs that stock's buy-and-hold (`rating_performance`), and for weight tuning, **average net return per trade minus the average h-day market return** — a per-trade number that ignores how much of the time money is invested and how many trades overlap. | `validation.py:543-575`, `atrade/research.py:184-199` |
| All-stocks results | Pooled per-stock statistics ("excess per trade", "stocks that beat buy-and-hold" coin-flip test). No combined equity curve. | `app.py:847-870`, `app.py:957-975` |
| `report.py`, `watchtower.py` | `report.py` writes the plain-English text for one stock; `watchtower.py` only imports option chains from the Watchtower repo. Neither touches positions. | `atrade/report.py:293`, `atrade/watchtower.py:1-25` |

**Verdict:** the tool is a *per-stock signal viewer with an exit plan*. A long-only fund needs
four more things it does not have: (1) a rule to pick which N stocks to own out of 500, (2) a
rule for how much of each (weights, with a cap per stock and per sector), (3) a schedule and a
turnover budget, and (4) a cash rule. Without these, "the rating works" cannot even be
measured the way an investor experiences it: the per-trade averages in the app do not say how
much money was at work, how many positions overlapped, or what the costs did to the whole
account.

## 3. Experiment design

- **Data:** `price_data/*.parquet`, the 513 tickers marked EQUITY in `price_data/info.csv`
  (ETFs, the VIX and SPY excluded from selection), adjusted Open/Close, 2001-10-15 →
  2026-11-04 (most stocks end 2026-10-20; after a stock's last price its return is set to 0). One zero Open (WBD) treated as missing. SPY buy-and-hold from the same folder.
  Cash rate (for Sharpe, and for cash in the champion "slot" portfolio): FRED 3-month T-bill,
  `research/raw_return_timing/data/DTB3.csv`.
- **Eligible stocks:** a stock enters the sort once it has 253 trading days of history and a
  price on the signal day. The number of eligible stocks grows from ≈ 400 (2002) to ≈ 500.
- **Signal day:** last trading day of each month, using closes up to that day only.
- **Execution:** trade at the **next day's open**; on that day the old weights earn the
  overnight gap and the new weights earn the open-to-close move. Between rebalances weights
  drift with prices.
- **Cost:** 0.10% × sum of |weight changes| at each trade (0.2% for a full round trip), so
  rebalancing drift back to equal weight is charged too.
- **Portfolios (8 variants, + 3 champion variants; Holm correction is over all 11 non-benchmark lines in each period):** equal-weight universe (monthly);
  top decile and top quintile, equal-weight, monthly, of 12-1 momentum, low 60-day volatility
  and 52-week-high proximity; momentum top decile rebalanced quarterly (turnover check).
- **Periods (briefing §5):** Train 2002-10 → 2016-12 (first signal 2002-09-30), Validation
  2017-01 → 2021-06, Test 2021-07 → 2026-11, first 20 trading days of Validation and Test
  dropped (purge). Nothing was tuned, so the periods are just three independent looks.
- **Statistics:** daily return difference vs SPY and vs the equal-weight universe; Newey-West
  (HAC, 10 lags) t-test; Holm correction across all variants within each period.

## 4. Results

### 4.1 Main table (CAGR = compound annual growth; Sharpe uses T-bill; turnover one-way per year)

Excess = average daily return difference × 252 (arithmetic, %/yr). Holm p corrects for all
portfolios tested in that period.

| Portfolio | Period | CAGR | Sharpe | Max DD | Calmar | Turnover/yr | Cost/yr | Excess vs SPY | Holm p | Excess vs EW | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY buy-and-hold | Train | 9.2% | 0.50 | −55% | 0.17 | – | – | – | – | −7.8% | – |
| EW universe | Train | 17.8% | 0.85 | −53% | 0.34 | 36% | 0.07% | +7.8% | <0.001 | – | – |
| Momentum top decile | Train | 19.6% | 0.84 | −56% | 0.35 | 372% | 0.74% | +9.9% | 0.01 | +2.1% | 1.00 |
| Momentum top quintile | Train | 16.6% | 0.78 | −55% | 0.30 | 315% | 0.63% | +6.9% | 0.02 | −0.9% | 1.00 |
| Low-vol top decile | Train | 10.7% | 0.78 | −38% | 0.29 | 343% | 0.69% | +0.4% | 1.00 | −7.4% | 0.05 |
| Low-vol top quintile | Train | 10.9% | 0.75 | −42% | 0.26 | 258% | 0.52% | +0.6% | 1.00 | −7.2% | 0.02 |
| 52w-high top decile | Train | 7.7% | 0.47 | −49% | 0.16 | 865% | 1.73% | −1.9% | 1.00 | −9.7% | 0.001 |
| 52w-high top quintile | Train | 9.8% | 0.59 | −46% | 0.21 | 641% | 1.28% | −0.0% | 1.00 | −7.8% | 0.002 |
| Momentum decile, quarterly | Train | 16.7% | 0.73 | −59% | 0.28 | 194% | 0.39% | +7.5% | 0.09 | −0.3% | 1.00 |
| SPY buy-and-hold | Validation | 17.6% | 0.86 | −34% | 0.52 | – | – | – | – | −3.7% | – |
| EW universe | Validation | 21.7% | 0.99 | −38% | 0.57 | 32% | 0.06% | +3.7% | 0.82 | – | – |
| Momentum top decile | Validation | 27.3% | 1.01 | −38% | 0.72 | 361% | 0.72% | +9.5% | 0.82 | +5.8% | 1.00 |
| Momentum top quintile | Validation | 25.3% | 1.03 | −36% | 0.70 | 310% | 0.62% | +7.2% | 0.70 | +3.4% | 1.00 |
| Low-vol top decile | Validation | 15.2% | 0.86 | −33% | 0.47 | 400% | 0.80% | −2.6% | 1.00 | −6.3% | 1.00 |
| Low-vol top quintile | Validation | 15.9% | 0.88 | −34% | 0.47 | 311% | 0.62% | −1.9% | 1.00 | −5.6% | 1.00 |
| 52w-high top decile | Validation | 15.8% | 0.82 | −29% | 0.55 | 917% | 1.83% | −1.8% | 1.00 | −5.5% | 1.00 |
| 52w-high top quintile | Validation | 16.1% | 0.84 | −32% | 0.51 | 692% | 1.38% | −1.5% | 1.00 | −5.2% | 1.00 |
| Momentum decile, quarterly | Validation | 27.2% | 0.99 | −38% | 0.72 | 186% | 0.37% | +9.5% | 0.82 | +5.8% | 1.00 |
| SPY buy-and-hold | Test | 12.6% | 0.57 | −25% | 0.52 | – | – | – | – | −0.4% | – |
| EW universe | Test | 13.1% | 0.61 | −21% | 0.64 | 36% | 0.07% | +0.4% | 1.00 | – | – |
| Momentum top decile | Test | 28.9% | 0.96 | −29% | 0.99 | 343% | 0.69% | +15.6% | 0.17 | +15.2% | 0.27 |
| Momentum top quintile | Test | 19.8% | 0.80 | −26% | 0.77 | 303% | 0.61% | +7.0% | 0.80 | +6.6% | 0.72 |
| Low-vol top decile | Test | 7.1% | 0.32 | −15% | 0.48 | 387% | 0.77% | −5.8% | 1.00 | −6.1% | 0.72 |
| Low-vol top quintile | Test | 7.0% | 0.32 | −16% | 0.45 | 291% | 0.58% | −5.8% | 1.00 | −6.1% | 0.72 |
| 52w-high top decile | Test | 7.8% | 0.34 | −23% | 0.35 | 851% | 1.70% | −4.7% | 1.00 | −5.1% | 0.72 |
| 52w-high top quintile | Test | 10.2% | 0.51 | −20% | 0.52 | 595% | 1.19% | −2.7% | 1.00 | −3.0% | 0.72 |
| Momentum decile, quarterly | Test | 30.5% | 0.99 | −29% | 1.05 | 181% | 0.36% | +17.0% | 0.12 | +16.6% | 0.20 |
| SPY buy-and-hold | Full 2002-10→2026-11 | 11.6% | 0.59 | −55% | 0.21 | – | – | – | – | −5.4% | – |
| EW universe | Full | 17.6% | 0.84 | −53% | 0.34 | 36% | 0.07% | +5.4% | <0.001 | – | – |
| Momentum top decile | Full | 23.1% | 0.91 | −56% | 0.41 | 364% | 0.73% | +11.0% | <0.001 | +5.6% | 0.13 |
| Low-vol top decile | Full | 10.8% | 0.71 | −38% | 0.29 | 363% | 0.73% | −1.5% | 1.00 | −6.9% | 0.01 |
| 52w-high top decile | Full | 9.4% | 0.53 | −49% | 0.19 | 873% | 1.75% | −2.4% | 0.75 | −7.8% | 0.001 |

(Full CSV with Sortino, win-days, profit factor and average names:
`a08_out/portfolio_stats.csv`. Exposure is 100% for every portfolio in this table — always
fully invested, no cash.)

### 4.2 Regimes (full sample; regime known at the previous close)

Annualised average daily return inside each regime, and the total return over named crises.

| Portfolio | Bull (SPY>200d) | Bear (SPY<200d) | VIX>20 | VIX≤20 | 2008 | 2020 Feb 19–Mar 23 | 2020 | 2022 |
|---|---|---|---|---|---|---|---|---|
| SPY | 11.1% | 19.2% | 21.4% | 8.6% | −36.8% | −33.4% | +18.3% | −18.2% |
| EW universe | 16.1% | 26.1% | 27.8% | 13.5% | −32.5% | −37.6% | +21.4% | −10.8% |
| Momentum top decile | 23.6% | 24.3% | 33.6% | 19.0% | −44.1% | −37.0% | +42.7% | −4.0% |
| Low-vol top decile | 10.7% | 13.0% | 14.4% | 9.7% | −21.8% | −32.6% | +10.6% | +1.1% |
| 52w-high top decile | 11.0% | 7.5% | 14.2% | 8.4% | −33.4% | −28.8% | +22.4% | −8.4% |

(The "bear" and "high VIX" averages are high for SPY because the big rebounds happen while
the market is still below its 200-day average / VIX is still high — the same reason the
earlier timing study found that stepping out after a fall misses the best days.)

Other diagnostics: momentum's top decile beat the universe in 16 of 26 calendar years but lost
−30% to it in 2009 (the rebound bought the beaten-down stocks it did not own), and its best
years are 2024–2026 (+37%, +20%, +26% vs the universe) — the period where the survivorship
effect on momentum is likely strongest. Its largest single sector averaged 30% of the
portfolio and reached 51% at one point (`a08_out/momentum_sector_concentration.csv`) — a
sector cap would matter. Beta to the universe: momentum 1.03, low-vol 0.55, 52-week-high 0.70.

### 4.3 The champion rating as a portfolio

Source: Agent 6's rating files `research/team/baseline/ratings/*.parquet` (variant
"default" of `scripts/gen_ratings.py`: `analyze()` with `DEFAULTS`, all rules voting, default
weights), **503 of the 513 stocks** when this ran. The rating is known at the close of day t;
positions change at the open of t+1; same cost and drift rules as above. Two wrappers:

- **Fully invested in the +1 stocks:** every day, equal weight across whichever stocks are
  rated BUY (+1); re-weight whenever that set changes (only when it changes).
- **Fixed slot:** each of the 503 stocks owns a permanent 1/503 slot; the slot is in the stock
  while it is rated +1 and in cash (T-bill) otherwise. This is the honest "sum of the
  per-stock back-tests" and shows how much money the rating actually puts to work.
- Benchmark: the same 503 stocks, equal-weight, rebalanced monthly.

| Portfolio | Period | CAGR | Sharpe | Max DD | Turnover/yr | Cost/yr | Avg names | Excess vs EW | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| Champion, fully invested in +1 | Train | 3.1% | 0.19 | −55% | 5,720% | 11.4% | 54 | −13.5% | <0.001 |
| Champion, fixed slot + cash | Train | 2.2% | 0.35 | −10% | 440% | 0.9% | 54 | −16.2% | 0.001 |
| EW of the same 503 stocks | Train | 17.8% | 0.85 | −53% | 36% | 0.07% | 411 | – | – |
| Champion, fully invested in +1 | Validation | 10.9% | 0.55 | −37% | 5,517% | 11.0% | 72 | −9.3% | 0.12 |
| Champion, fixed slot + cash | Validation | 0.8% | −0.02 | −18% | 559% | 1.1% | 72 | −20.8% | 0.03 |
| EW of the same 503 stocks | Validation | 21.7% | 0.99 | −38% | 32% | 0.06% | 477 | – | – |
| Champion, fully invested in +1 | Test | −8.1% | −0.60 | −50% | 5,825% | 11.6% | 67 | −20.6% | <0.001 |
| Champion, fixed slot + cash | Test | 3.7% | 0.01 | −4% | 525% | 1.1% | 67 | −10.0% | 0.55 |
| EW of the same 503 stocks | Test | 13.0% | 0.61 | −21% | 36% | 0.07% | 499 | – | – |
| Champion, fully invested in +1 | Full | 2.2% | 0.12 | −55% | 5,719% | 11.4% | 60 | −14.1% | <0.001 |
| Champion, fixed slot + cash | Full | 2.3% | 0.15 | −18% | 482% | 1.0% | 60 | −15.7% | <0.001 |

Crisis returns (fully invested / slot / EW universe): 2008 −41.5% / −6.3% / −32.5%;
2022 −27.4% / −1.4% / −10.8%; 2020 +6.7% / −8.8% / +21.4%.

What this says:

- On an average day only ≈ 60 of ≈ 440 eligible stocks (≈ 14%) are rated BUY, and the set
  changes almost every day. Concentrating all money in that churning set trades the whole
  portfolio ≈ 57 times a year one-way, so **costs alone are ≈ 11%/yr** — more than the
  universe's whole return in the Test period. Adding the cost back, its return would be about equal to the universe's in Validation
  and well below it in Train and Test.
- The slot version is cheap (≈ 1%/yr cost) and very low-risk (max drawdown −4% in Test),
  but only because ≈ 86% of the money sits in T-bills. Its Sharpe ratio is ≈ 0 out of sample:
  the 14% that is invested earns about what cash earns, after costs.
- Neither version beats the plain equal-weight holding of the same stocks in any period.
  This agrees with Agent 6's per-stock baseline: the rating does not add value; a portfolio
  wrapper can change the risk and the cost dramatically, but not the sign of the result.

## 5. What this means and a recommended framework for challengers

Every challenger should be judged as a **portfolio**, built the same way, so that a better
rating — not a different wrapper — is what changes the number. Recommended default:

1. **Universe and benchmark.** All eligible EQUITY stocks in `price_data` with ≥ 253 days of
   history. Report against three benchmarks: SPY buy-and-hold, the **equal-weight universe
   rebalanced monthly** (main yardstick: it carries the same survivorship bias), and the
   12-1 momentum top decile (the best simple price-only portfolio — a challenger that cannot
   beat it has nothing to add).
2. **Number of names: 25–50.** Below ≈ 20 the result is dominated by a few stocks' luck; above
   ≈ 100 it converges to the universe. Top decile (≈ 50) is a good default; also show 25.
3. **Weighting: equal weight**, cap 5% per stock at rebalance (only binds if fewer than 20
   names qualify), **cap 25% per sector** (`price_data/info.csv` sector; momentum hit 51%
   without one). Do not start with volatility- or score-weighting: they add parameters, and
   low-volatility tilts already proved to cut return here.
4. **Rebalance monthly** on the last close, trade the next open; quarterly as a robustness
   check. Positions held between rebalances, weights allowed to drift. A daily-changing
   rating should be turned into a monthly *ranking* (e.g. average score over the month or the
   score on the last day), not traded daily.
5. **Turnover budget: ≤ 400% one-way per year** (≤ 0.8%/yr in costs at 0.10%) and report it.
   Use a **buffer rule**: a held stock is only sold if it falls out of the top 2× N
   (e.g. top 20% when buying the top 10%). Quarterly rebalancing halved momentum's turnover
   (372% → 194%); return was mixed (−2.9%/yr in Train, equal in Validation, +1.6%/yr in
   Test), so turnover can be cut cheaply but not for free.
6. **Cash rule: fully invested by default** (the earlier timing work found no cash rule that
   beat buy-and-hold). If fewer than N stocks qualify, the empty slots hold **the equal-weight
   universe** (or SPY), not cash — otherwise a "selective" rating is mostly measuring time out
   of the market, as the champion slot portfolio shows. A cash/regime overlay may be tested
   only as a separately labelled risk dial.
7. **Costs and execution:** 0.10% per unit traded, next-open execution, charge rebalancing to
   equal weight too. Report CAGR, Sharpe, Sortino, max drawdown, Calmar, turnover, cost drag,
   regimes, and HAC + Holm p-values versus the equal-weight universe, counting every variant.
8. **Pass bar:** beat the equal-weight universe in Validation *and* Test after costs, with
   Holm-corrected p < 0.05 on the full out-of-sample period (2017-01 → end), **or** an equal
   return with a materially lower drawdown stated as a trade-off. And state survivorship bias
   every time.

## 6. Survivorship bias — read this before trusting any number above

- The universe is the S&P 500 of late 2026. The equal-weight universe beating SPY by
  5.4%/yr over 24 years is the clearest sign: a real equal-weight S&P 500 index has beaten
  the cap-weighted one by roughly 1–2%/yr over long periods in published data (from memory,
  not verified here; we have no equal-weight index file such as RSP). Most of the rest is
  likely survivorship. Agent 1's separate check (`scripts/01_survivor_ew_vs_spy_output.txt`)
  finds the same pattern: a gap of +10%/yr in 2002–2016 shrinking to +0.8%/yr in 2021-07 →
  2026, as expected when the bias is largest far back in time.
- The bias is not the same for every rule. It **favours momentum** (index additions are
  stocks that already rose) and **hurts the honesty of any bottom-fishing rule** (the stocks
  that kept falling and were delisted are missing, so buying weakness looks safe).
- Comparing each portfolio with the equal-weight universe removes the common part of the
  bias, but not the rule-specific part. Nothing here can remove it fully without a
  point-in-time membership list and delisted-stock prices, which we do not have.

## 7. Top 3 weaknesses of this study

1. **Survivorship bias, rule-specific.** The momentum result in particular could be largely
   an artefact of using today's index members; I cannot measure how much without delisted
   data and historical membership.
2. **Only 8 simple price-only variants, no parameter search, one cost level.** The 0.10%
   cost is realistic for large caps; a monthly decile portfolio of 50 names is easy to trade,
   but no market impact or tax is modelled. Holm p-values versus the universe are not
   significant for any rule, so the "momentum wins" reading is a point estimate, not a
   finding.
3. **The champion section uses only the "default" rating variant** (all rules vote, default
   weights; 503 stocks) — Agent 6's "passed rules + tuned weights" variant was not finished —
   and two simple wrappers I chose; a rating built to rank stocks (rather
   than to say buy/hold/sell) might do better inside a top-N portfolio.

## 8. Testable hypotheses

**H1 — The champion score is useful as a ranking, not as a buy signal.**
Idea: take the continuous rating `score` (not the ±1 rating) on each month-end, buy the top
decile, equal-weight, monthly, under §5 rules. Why it might work: ranking uses all 500 stocks
every month and keeps money invested; the buy/hold/sell thresholds throw away most
information and leave the money idle ~88% of the time. Test: Validation and Test CAGR and
HAC/Holm excess vs the equal-weight universe and vs momentum decile. Pass: beats the
equal-weight universe in both periods with Holm p < 0.05 over 2017-01 → end. Data: needs
Agent 6's full-universe `score` series (have prices; ratings are being produced).

**H2 — A turnover buffer keeps momentum's return at half the cost.**
Idea: momentum top decile but only sell a holding when it falls out of the top 20%. Why:
most monthly turnover is churn at the edge of the cut-off. Test: same harness, report
turnover and excess vs plain top decile. Pass: turnover ≤ 50% of plain with CAGR no more
than 0.5%/yr lower in Validation and Test. Data: have it.

**H3 — A 25% sector cap reduces momentum's crash risk without costing return.**
Idea: cap any sector at 25% of the momentum portfolio. Why: momentum piles into one sector
(up to 51%) before crashes like 2009. Test: max drawdown, 2008/2009/2022 returns and CAGR vs
uncapped. Pass: max drawdown at least 5 points better and CAGR within 1%/yr in both
out-of-sample periods. Data: have it (`info.csv` sector is today's classification — small
look-ahead, state it).

**H4 — Filling idle slots with the universe makes any selective signal measurable.**
Idea: for the champion (and any challenger that is "long only some of the time"), hold the
equal-weight universe instead of cash in empty slots. Why: then the portfolio differs from
the benchmark only when the signal has an opinion, so the excess return isolates the
signal's skill instead of its time out of the market. Test: slot portfolio with universe
filler vs the equal-weight universe, HAC/Holm. Pass: positive excess with Holm p < 0.05 over
2017-01 → end. Data: have prices; needs full champion ratings.

## 9. What I need from other team members

- **Agent 6 (baseline/champion):** the full-universe rating files, including the continuous
  `score` column, and the "passed rules + tuned weights" variant, so H1 and H4 can be run on both variants.
- **Data agent:** any source of historical S&P 500 membership and delisted-stock prices, even
  partial, to measure the survivorship effect on the equal-weight universe and on momentum.
- **Statistics / validation agent:** agreement on one portfolio harness (the simulator in
  `a08_portfolios.py`: drift, next-open, cost on all weight changes) so every challenger is
  scored on the same wrapper, and a Reality Check / SPA across all portfolio variants the
  team tries.
- **Risk / regime agent:** whether the Phase 3 stress card or the volatility overlay can be
  added to a top-N portfolio as a labelled risk dial (separate line in the table, not mixed
  into the main result).
