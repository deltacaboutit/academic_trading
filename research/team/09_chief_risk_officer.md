# 09 — Chief Risk Officer: investment risk, model risk, risk baseline, kill criteria

Agent 9, 2026-12-11. Research only: no production file was changed. Script:
`research/team/scripts/a09_risk_baseline.py` (outputs in `research/team/scripts/out/a09_*.csv`).
Run with `ATRADE_OFFLINE=1 python research/team/scripts/a09_risk_baseline.py` (about 3 minutes, one core).

## 0. Words used in this report

- **Drawdown** — how far an account has fallen from its highest value so far. A drawdown of −55%
  means $100 that had grown to its peak is now worth $45 of that peak. **Max drawdown** is the
  worst such fall over the period. **Drawdown duration** is the time from the old peak until the
  account is back above it (the "time under water"). **Recovery time** is the part of that from
  the bottom back to the old peak.
- **VaR 5% (Value at Risk)** — the loss you exceed on the worst 5% of days (or months).
  **CVaR 5% / expected shortfall** — the *average* loss on those worst 5% of days. CVaR says how
  bad the bad days are, not just where they start.
- **Beta** — how much a strategy moves when the market (SPY) moves 1%. Beta 1 = moves with the
  market; beta 0.4 = moves 0.4% for each 1% of market move (on average, day by day).
- **Exposure** — the share of money invested in stocks on an average day (the rest is cash).
- **Calmar ratio** — yearly growth divided by the max drawdown (growth per unit of worst pain).
- **Ulcer index** — a single number for how deep and how long the drawdowns are (lower is calmer).
- **Gap risk** — the price jumps past your stop level overnight or between closes, so you get out
  at a worse price than the stop.
- **Model risk** — the chance that a back-test number is wrong or misleading because of how it
  was computed (bias in the data, peeking at the answer, testing too many ideas), not because of
  the market.
- **Champion / challenger** — the champion is the model the app uses today (the Framework 7
  rating). A challenger is any new model proposed to replace it.
- **Kill criteria** — rules written down *in advance* that say when a model must be switched off
  or not promoted, so the decision is not made by hope after the fact.

## 1. Investment-risk audit of the code

### 1.1 What risk controls exist

| Control | Where | What it does | Assessment |
|---|---|---|---|
| 4% stop-loss on pattern trades | `atrade/trades.py:38`, setting `stop_loss` `atrade/config.py:109` | Exit when a **close** is 4% below the entry open | Checked on closes only, filled at that close, so real losses are bigger than 4% (gap risk, measured in §3.4) |
| "Line" stop | `atrade/trades.py:40-45` | Exit after `stop_days`=2 closes back across the broken pattern line | Reasonable, but also close-based |
| Time limit | `atrade/trades.py:27-28,46-47`; `default_hold`=10 `config.py:109` | Exit at the pattern's time limit, or 10 days | Fine |
| Trade-plan stop shown to the user | `atrade/trades.py:59-77`, shown at `app.py:278-283` | Shows "4% stop" and an approximate stop price | The approximate stop price is computed from **today's close** (`trades.py:76`), but the entry is the **next open**, so the real stop level differs by the overnight gap |
| Rating hysteresis | `atrade/rating.py:82-92` (`confirm_days`=2) | Rating changes only after 2 days in a row | Reduces whipsaw (and costs), not a risk limit |
| Veto | `atrade/rating.py:77-80` (`veto_level` 0.5) | No Buy if any group score < −0.5 | A signal filter, not a risk limit |
| Market stress card | `atrade/regime.py:1-22`, `app.py:300-320` | Shows S&P 500 drawdown and a stress/capitulation flag | **Information only, no vote and no position change** (`regime.py:15-17`) |
| Costs | `analysis.py:71,227`, `validation.py:373-383` | 0.2% round trip | Good; no borrow cost on the short side (see 1.2) |

### 1.2 What is missing (investment risk)

1. **No stop or loss limit on the rating itself.** The champion's own back-test
   (`validation.rating_performance`, `atrade/validation.py:543-573`) holds a Buy until the rating
   changes. The 4% stop the app shows in the trade plan (`app.py:278`) is **not part of the
   rating's back-test**. The user is shown one strategy (rating + 4% stop) and the numbers come
   from another (rating, no stop).
2. **Sell = short in every back-test, although the tool is long-only.** `rule_trades` books a sell
   as `direction × log(exit/entry)` (`validation.py:65`), `rating_performance` holds −1 positions
   (`validation.py:556`), and the app says so in small print ("Sell signals count as short
   sales", `app.py:608`). There is no borrow fee and no short-squeeze risk in the model. A long-only
   investor who goes to cash on a Sell gets a different result from the one reported.
3. **No position sizing, no position limits, no portfolio.** Nothing in `atrade/` sizes a position
   or caps the total (grep for position/sector/concentration finds none). Each stock is analysed
   alone; the Watch list (`app.py:922+`) shows ratings side by side, with no check on how many
   Buys are in the same sector or move together. Concentration and correlation risk are left
   entirely to the user.
4. **No volatility scaling.** A Buy on a stock with 60% yearly volatility is presented the same way
   as a Buy on one with 15%. The same 4% stop is a tiny move for one and a large move for the
   other.
5. **No drawdown control.** The stress detector (`regime.py`) and the volatility overlays
   (`results/sentiment_tuning/REGIME_OVERLAY.md`) exist but are research/information only.
6. **Two inconsistent fill models.** `trades.py` fills stops at the close of the day the close
   breaches them (`trades.py:36-39`); `twins.py` uses intraday highs/lows and exits gaps at the open
   (`atrade/twins.py:18-21`). Pattern statistics in the Back-test tab and in the random-twin test
   are therefore not comparable. The close-fill also assumes you can trade at the same close that
   triggered the exit (a market-on-close order that knows the close in advance) — a small
   look-ahead, inconsistent with the "next open" rule used for entries.

### 1.3 Risk metrics the app shows vs what is missing

Shown: the 4% stop and line stop (`app.py:278-283`); total return, buy-and-hold, excess and
**max drawdown** of the rating variants in the final test (`app.py:785-788`, computed at
`validation.py:567`, note: on summed log returns, not on the account value); hit rate; pattern
outcome shares (target/time/stopped, `app.py:623-632`); S&P 500 drawdown and stress state
(`app.py:308-318`).

Missing: drawdown **duration** and recovery time; **CVaR / expected shortfall**; worst day/month;
**volatility** of the strategy; **beta** to SPY; **exposure** (days in the market is computed,
`validation.py:570`, but never shown as a share); turnover and cost drag; Sharpe/Sortino/Calmar;
drawdown of the stock's own buy-and-hold over the same period (so the user can compare pain, not
only return); and any portfolio-level number.

## 2. Model-risk register (ranked)

Score = severity (1–5, how much it can distort a decision) × likelihood (1–5, how likely it is
to distort a number the owner actually looks at). Ranked highest first.

| # | Risk | Where | Sev | Lik | Score | Why it matters / mitigation |
|---|---|---|---|---|---|---|
| 1 | **Survivorship bias** — the universe is today's S&P 500 | `price_data/`; note at `app.py:126` | 5 | 5 | 25 | Every cross-stock number and every buy-and-hold benchmark is flattered. Measured: a random 20-stock equal-weight basket of today's survivors made 14.8%/yr vs SPY 10.2% (2001-10→2026-11, §3.2); no surviving stock went to zero; median survivor 11.0%/yr. Bottom-picking rules look safer than they were. Mitigation: always benchmark against SPY too, not only the stock's own buy-and-hold; never quote cross-stock hit rates without this warning; get a point-in-time member list if possible. |
| 2 | **Data snooping across many studies** | raw-return timing, sentiment sweeps (10 indices), regime/sector overlays, Phase 3, forward indicators, LMW, twins, now 10 agents | 5 | 4 | 20 | Reality Check/SPA (`validation.py:436`) is run *within* a study, never across all ideas tried on the same 25 years of SPY. If 200 ideas are tried, a few will "pass" by luck. Concrete example: the Phase 3 correlation window was changed from 60 to 20 days after seeing it missed the 2025-04-08 low by 0.01 (CLAUDE.md, Phase 3) — the test period informed the design. Mitigation: a team-wide trial log (count of every variant tried), Holm/RC over the whole log, and a sealed hold-out (§4). |
| 3 | **Back-tested strategy ≠ advised strategy** | rating back-test `validation.py:543-573` vs trade plan `trades.py:59-77`; shorts `validation.py:65,556` | 4 | 5 | 20 | Reported rating results include short sales (no borrow cost) and no stop; the user is advised to buy, use a 4% stop and go flat on Sell. Mitigation: report a long/flat version with the shown stop as the headline. |
| 4 | **Stale shipped results** — `results/tuned_weights.json` and `results/summary/*` dated 2026-10-31, before the PR #13 fixes (next-open entry, HAC+Holm, validation-only rule choice) | shown at `app.py:847-920`; offered as a setting `app.py:1085`, applied by `analysis.py:40-51` | 4 | 4 | 16 | The All-stocks tab shows numbers computed with the old close-entry rules (which credited the overnight gap). The tuned weights set reversal weight to 0 and still lost −0.76% per trade vs buy-and-hold in the final test (`tuned_weights.json`), yet the app invites the user to switch them on. Mitigation: banner "computed before fixes — rerun", or hide until rerun. |
| 5 | **Per-stock percentage splits, not calendar splits** | `validation.py:36-39` (`split_train` 0.60, `split_valid` 0.20) | 3 | 5 | 15 | Each stock's "final test" is a different calendar window (stocks listed after 2005 test on later years). Cross-stock averages mix eras, and the purge between blocks is missing. The briefing's protocol (common calendar dates + 20-day purge) is not what the app shows. |
| 6 | **App shows results whose period overlaps tuning or choice** | Back-test tab lets the user browse Training/Validation/Final/Whole (`app.py:587`); config defaults like `sp2a_vix_*` (`config.py:90-91`) and Phase 3 gates (`regime.py:36-40`) were chosen by sweeps | 3 | 4 | 12 | "Whole history" mixes in-sample and out-of-sample; a user picking rules by eye from the Final-test table turns the final test into a training set. Sentiment and regime settings were tuned pre-2016 (good), but the 20-day window change used 2025 (risk #2). Mitigation: default the view to Final test, label in-sample blocks clearly. |
| 7 | **Gap risk / fills on stops** | `trades.py:38` (close-based stop, close fill) | 3 | 4 | 12 | Measured (§3.4): stop exits average −5.6%, not −4%; 1 in 20 is worse than −9.1%, 1 in 100 worse than −14%. Back-tested pattern returns are roughly right for a close-based stop, but the "4% max loss" message is wrong. |
| 8 | **Six-month options window** | `options_data/summary/2026-06-02 → 2026-12-10`; per-stock put/call/IV votes in `sentiment.py` via `data.load_sentiment` (`data.py:340-349`) | 3 | 3 | 9 | Per-stock options sentiment and GEX have no testable history. Where they vote, the live rating includes inputs the back-test never saw (the back-test's sentiment group is mostly VIX-driven over history). Mitigation: keep them information-only until ≥ 5 years of data exist. |
| 9 | **Deprecated close-entry paths still callable** | `rule_daily_excess` without `open_` (`validation.py:386-418`), `rating_performance` without `open_` (`validation.py:543-563`); still exercised by `tests/test_v2.py:97-99` | 4 | 2 | 8 | Production calls pass `open_` (`analysis.py:229,233`), but any research script that forgets it silently gets the old, flattering timing with only a `DeprecationWarning` (hidden by default outside tests). Mitigation: make `open_` required (raise), keep the old path behind an explicit `legacy=True` flag. |
| 10 | **Adjusted-price fills and levels** | Open/Close adjusted for splits and dividends (briefing §2; `data.py:398-413` for `Close_raw`) | 2 | 4 | 8 | Returns are correct total returns, but old price levels (pattern lines, zones, round numbers, the 4% stop in dollars) are not the prices traders saw; dividend adjustment shifts old levels by up to ~2–3% a year for high-yield stocks. Small, but patterns defined on price levels can differ from the live chart. |
| 11 | **Look-ahead risks still present** | same-close stop fill `trades.py:36-39`; regime drawdown from all-time peak is causal (`regime.py:9-11`) | 3 | 2 | 6 | Mostly fixed in PR #13 and guarded by tests; the remaining one is the same-close exit (see 1.2 item 6). |
| 12 | **Local settings silently change results** | `config.load_settings` overrides DEFAULTS from `data/settings.json` (`config.py:120-130`) | 2 | 3 | 6 | Two people (or two days) can see different "back-tests" for the same stock. Show a "non-default settings" badge. |
| 13 | **Max drawdown on summed log returns** | `validation.py:566-567` | 1 | 5 | 5 | A −0.69 "log drawdown" is a −50% account drawdown; shown as a percent (`app.py:787`) it reads as −69%. Overstates pain, so it errs on the safe side, but it is mislabeled. |
| 14 | **Mann-Whitney p without overlap correction** | `validation.py:275-294` | 2 | 2 | 4 | Known leftover (ACCURACY_REVIEW); robustness table only. |

## 3. Risk baseline (numbers the team should beat or at least match)

Data: `price_data/` (dividend-adjusted), SPY 2001-10-29 → 2026-11-04. Signal at close, trade at
next open, 0.10% per unit traded (0.2% round trip), cash earns the 3-month T-bill (FRED DTB3,
`research/raw_return_timing/data/DTB3.csv`). Engine: `research/raw_return_timing/engine.py`.
"SMA200 filter" = hold SPY when its close is above its 200-day average, else T-bills. The first
200 days have no average yet (the filter is fully invested then), so the headline row starts at
2002-08-19 after that warm-up. Full tables (all blocks and crisis windows):
`research/team/scripts/out/a09_spy_risk.csv`, `a09_ew20_risk.csv`.

### 3.1 SPY buy-and-hold vs SMA200 filter, 2002-08-19 → 2026-11-04

| Metric | SPY buy-and-hold | SMA200 filter |
|---|---|---|
| Growth per year (CAGR) | **11.1%** | 7.7% |
| Volatility per year | 18.7% | 11.5% |
| Sharpe (over T-bills) | 0.57 | 0.55 |
| Max drawdown | **−55.2%** (2007-10-09 → 2009-03-09) | **−24.9%** (2010-04 → 2010-09) |
| Max-drawdown duration (peak → back above peak) | 4.9 years (recovered 2012-08-16) | 3.0 years (recovered 2013-04-29) |
| Recovery time (bottom → old peak) | 869 trading days | 659 trading days |
| Daily CVaR 5% (avg loss on worst 5% of days) | −2.83% | −1.87% |
| Monthly CVaR 5% | −9.4% | −6.6% |
| Worst month | −16.5% (2008-10) | −12.1% (2010-05) |
| Worst calendar year | −36.8% (2008) | −12.5% |
| Beta to SPY (daily) | 1.00 | 0.38 |
| Average exposure | 100% | 79% |
| Turnover (units traded per year) | 0 | 6.4 |
| Total growth of $1 | $12.78 | $5.99 |

Calendar blocks (from the CSV): **Test 2021-07 → end**: SPY 13.0%/yr, max DD −24.5%, recovered in
1.9 years; SMA200 10.3%/yr, max DD −18.7%, but its drawdown lasted *longer* (2.05 years) because it
sold low and bought back higher. **2022 bear**: SPY −18.2%, SMA200 −12.6%. **GFC (2007-10 →
2009-06)**: SPY drawdown −55%, SMA200 −18%. **COVID (2020-02 → 06)**, growth annualised over the 5-month window: SPY −7.5%,
SMA200 −28.7% (it sold near the bottom and missed the rebound, though its max drawdown was smaller,
−19.7% vs −33.7%) — the filter can *add* loss in V-shaped crashes.

Plain-English reading: the 200-day filter cuts the worst loss by more than half and the tail
(CVaR) by about a third, but costs about 3.4 percentage points of growth a year, so $1 grows to
$6 instead of $13. Risk-adjusted (Sharpe) it is a tie. It is a risk dial, not a return engine —
the same conclusion as `research/raw_return_timing/FINDINGS.md`.

### 3.2 A 20-stock equal-weight basket (seed 9), 2002-08-19 → 2026-11-04

Stocks (random from the 365 with full history): ACN, ADSK, BAX, DIS, GE, HD, MCHP, MSFT, NEM, PCG,
PG, QCOM, SBUX, STE, SYY, TSM, TSN, TYL, UNH, XEL. Weights held at 1/20 each (daily rebalance
approximation; drift ignored). Per-stock SMA200: each stock is either 1/20 or in T-bills.

| Metric | EW buy-and-hold | EW + per-stock SMA200 |
|---|---|---|
| CAGR | 15.5% | 7.2% |
| Volatility | 18.1% | 9.6% |
| Sharpe | 0.79 | 0.60 |
| Max drawdown | −41.7% (2007-10 → 2008-11) | −23.7% |
| Max-DD duration | 2.0 years | 2.7 years |
| Daily CVaR 5% | −2.62% | −1.43% |
| Monthly CVaR 5% | −8.3% | −5.1% |
| Worst month | −13.6% (2008-10) | −9.8% (2020-03) |
| Worst year | −23.0% | −14.8% |
| Beta to SPY | 0.90 | 0.36 |
| Average exposure | 100% | 67% |
| Turnover per year | ~0 | 8.7 |

Test block 2021-07 → end: EW 7.9%/yr (max DD −26.6%), per-stock SMA200 2.3%/yr (max DD −11.2%).
**Survivorship warning:** 15.5%/yr for a random basket of *today's* winners is far above SPY's
11.1% — that gap is mostly survivorship (plus the equal-weight effect), not skill.

### 3.3 Single-stock risk (what an app user actually holds)

Buy-and-hold of each of the 365 full-history stocks, 2001-10 → 2026-11
(`out/a09_single_stock_risk.csv`):

| | 5th pct | median | 95th pct | worst |
|---|---|---|---|---|
| Max drawdown | −94% | **−67%** | −42% | −99.6% |
| Max-DD duration (years) | 1.5 | **4.8** | 14.5 | 24.9 (never recovered) |
| Daily CVaR 5% | −7.0% | −4.5% | −3.1% | −8.2% |
| Worst month | −58% | −29% | −17% | −84% |
| Beta to SPY | 0.52 | 0.98 | 1.46 | — |

Even among survivors, the typical single stock fell two-thirds from a peak at some point and
took almost five years to recover. One stock is far riskier than SPY; any single-stock rating needs
a risk warning sized to that.

### 3.4 Gap risk of the 4% stop (Framework 8 as coded)

120 random stocks, a long entry at the next open every 5th day (140,969 trades), exit at the
first close ≤ 4% below entry (as `trades.py:38`) or after 10 days. No costs.

- 28.7% of trades were stopped out.
- Stop exits averaged **−5.6%** (median −5.0%); 5% of them were worse than **−9.1%**, 1% worse
  than **−14.1%**, the worst **−47.5%**.
- 24.6% of stop exits lost more than 6%; 3.6% lost more than 10%.
- In 21% of stop exits the stock *opened* already below the stop (a pure overnight gap — no
  intraday stop order could have saved it either).

So the "4% stop" is really a "≈5–6% typical, 9% bad-case, 14% very-bad-case" stop.

## 4. Proposed policy: risk limits and kill criteria for any challenger

The policy is written now, before any challenger exists, so it cannot be bent to fit a result.

### 4.1 Before testing (pre-registration)
1. Write down the rule, its parameters, the universe, the benchmark and the pass bar in
   `research/team/` **before** looking at test-period results. Log every variant tried in a shared
   trial log (count matters for the multiple-testing correction).
2. **Sealed hold-out:** the last 18 months of data (2025-06 → end) are not used by anyone for
   design. They are opened once per challenger, at the end.

### 4.2 Gate 1 — back-test (all must pass)
1. **Protocol:** briefing §5 exactly (calendar splits with 20-day purge, next-open fills, 0.2%
   round trip, T-bill cash, long/flat — no shorts unless borrow cost is modelled).
2. **Return or risk-adjusted edge:** beats the champion **and** SPY buy-and-hold out of sample
   either on raw CAGR, or on Sharpe *and* Calmar, with the trade-off stated in plain words.
3. **Statistics:** HAC t-test p < 0.05 after Holm across all variants in the trial log, **and**
   White Reality Check / SPA p < 0.10 against the champion over the same log.
4. **Drawdown limits (vs the benchmark in the same period):** max drawdown no worse than
   benchmark max drawdown + 5 percentage points; max-drawdown duration no longer than benchmark
   duration + 12 months; monthly CVaR 5% no worse than 1.2× the benchmark's.
5. **Stability:** passes in at least 2 of 3 sub-periods (Train/Validation/Test) and in at least
   2 of the 3 crisis windows (2008, 2020, 2022) it must not lose more than the benchmark + 5 points.
6. **Minimum out-of-sample length:** at least 5 calendar years and 100 independent trades (or 60
   monthly observations for an always-invested rule). Be honest about what that can prove: the
   years needed to show an edge with 95% confidence is about (2 ÷ information ratio)². An
   information ratio of 0.5 needs ~16 years; 0.3 needs ~44 years. Short tests cannot prove small
   edges, so Gate 1 is necessary, not sufficient.
7. **Costs:** still passes at double costs (0.4% round trip); turnover reported.
8. **Survivorship:** cross-stock results also reported vs SPY, with the survivorship gap stated.

### 4.3 Gate 2 — sealed hold-out
Run once on the sealed 18 months. Pass = excess vs benchmark not below the 10th percentile of the
challenger's own back-test distribution of 18-month excess, and no drawdown limit (4.2.4) breached.
A failure ends the challenger (no re-tuning on the hold-out).

### 4.4 Gate 3 — paper trading (live, no money)
Minimum **6 months and 30 signals**, recorded daily with timestamps before the next open,
using the same code and data path the app uses. Pass = realised fills within 0.1% per trade of
modelled fills on average, no drawdown limit breach, excess vs benchmark not below the 10th
percentile of its back-test 6-month distribution.

### 4.5 Promotion
Only after Gates 1–3, and only by adding it as a labelled option next to the champion (never
overwriting the champion, briefing rule 5).

### 4.6 Kill criteria (retire or demote a live or paper model) — any one triggers
1. Drawdown more than **1.5×** its worst back-tested drawdown, or more than benchmark drawdown
   + 10 points over the same period.
2. Rolling 36-month excess vs benchmark below the **5th percentile** of its back-tested 36-month
   distribution.
3. Time under water longer than its longest back-tested drawdown duration + 12 months.
4. Realised costs or turnover more than **2×** modelled for 3 months.
5. Any failure of the look-ahead / data tests (`tests/`), any data-source change not re-validated,
   or the inputs it depends on stop updating (stale data).
6. The behaviour it relies on is shown to have disappeared (e.g. a signal's hit rate falls to the
   level of random twins for 12 months).
A killed model can come back only as a new challenger through all gates.

## 5. My top 3 weaknesses (of this report)
1. The 20-stock basket uses constant target weights (daily rebalance approximation) and one
   random seed; a different 20 stocks could give quite different numbers. Survivorship inflates it.
2. I did not re-run the champion rating across the universe (25 min), so I give no risk numbers
   for the champion itself — only for the benchmarks and for the stop mechanics.
3. The gap-risk test uses random entries, not the patterns' actual entries; patterns may enter at
   more (or less) volatile moments. The severity × likelihood scores are judgement, not measurement.

## 6. Hypotheses (testable)

**H1 — The rating's reported edge shrinks or flips when run long/flat with the shown stop.**
Idea: back-tests count sells as shorts and ignore the 4% stop the app advises. Test: re-run
`rating_performance` on the calendar Test block for all stocks, (a) as now, (b) long/flat
(Sell → cash at T-bill), (c) long/flat + 4% close stop. Pass/fail bar: report the per-stock
median excess vs buy-and-hold for each; H1 confirmed if (b) or (c) differs from (a) by more than
0.5%/yr. Data: yes (`price_data/`, DTB3).

**H2 — Volatility-scaled position size reduces single-stock tail risk without cutting Sharpe.**
Idea: same signal, size = target vol (e.g. 15%) ÷ the stock's 60-day vol, cap 1.0. Test: on the
365 full-history stocks with the SMA200 signal, compare median max DD, monthly CVaR and Sharpe on
the Test block with and without scaling, at 0.2% round trip. Pass: median monthly CVaR improves by
≥ 20% and median Sharpe falls by no more than 0.05. Data: yes.

**H3 — An ATR-based stop has a smaller worst-case loss per unit of risk than the fixed 4% stop.**
Idea: a fixed % stop is too tight for volatile stocks and too loose for calm ones. Test: repeat §3.4
with a 2×ATR(14) stop; compare the ratio (actual stop loss ÷ intended stop distance) at the 5th and
1st percentile, and the twin-test edge (`atrade/twins.py`). Pass: 1st-percentile ratio improves by
≥ 20% with no worse twin edge. Data: yes (High/Low in `price_data/`).

**H4 — A watch-list concentration cap would have reduced drawdowns in 2008/2020/2022.**
Idea: Buy ratings cluster in one sector before sector crashes. Test: for an equal-weight portfolio
of all champion Buy ratings, compare max DD with and without a 30% per-sector cap (sectors from
`price_data/info.csv`). Pass: max DD lower by ≥ 3 points in at least 2 of 3 crises, CAGR not lower
by more than 0.5%/yr. Data: yes, but needs a full-universe champion run (~25 min).

## 7. What I need from other team members
- From whoever owns validation/statistics: a shared **trial log** (one row per variant tested,
  by any agent) so Reality Check / Holm can be applied across the whole team's work.
- From the champion/quant owner: a full-universe champion run on calendar blocks (long/flat and
  long/short) so H1 and H4 can be tested and the champion gets its own risk baseline.
- From the data owner: any source for point-in-time S&P 500 membership / delisted prices, to size
  the survivorship bias properly.
- From the app/product owner: agreement to show drawdown duration, CVaR, exposure and beta next
  to the existing max drawdown, and a "stale results" banner on the All-stocks tab (proposal
  only — no production change in this assignment).
