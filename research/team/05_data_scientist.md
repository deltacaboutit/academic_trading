# 05 — Data Scientist / Machine-Learning audit

Agent 5, 2026-12-11. Research only: no production file was changed, the shipped
`results/forward_*.json` models were only *read*, and nothing was retrained or saved
outside `research/team/`. Scripts: `research/team/scripts/a05_ic_experiment.py`,
`research/team/scripts/a05_auc_check.py`; outputs in `research/team/scripts/out/a05_*`.

## 0. Words used in this report

- **Feature / clue** — one number per stock per day that a model reads (e.g. RSI).
- **Label / target** — what the model tries to predict (e.g. "was this day a top?",
  or "the stock's return over the next 20 days").
- **AUC** (area under the ROC curve) — for a yes/no forecast: pick one real "yes" day
  and one real "no" day at random; AUC is the chance the model gave the "yes" day the
  higher score. 0.5 = coin flip, 1.0 = perfect. It measures *ranking* only; it says
  nothing about how much money a correct call is worth.
- **IC (information coefficient), rank IC** — on one date, rank the stocks by the
  model's score and by what they really returned afterwards; the rank IC is the
  correlation between the two rankings (Spearman correlation). +1 = perfect order,
  0 = no relation. We average it over many dates. In professional equity research an
  average IC of 0.02–0.05 that is *stable* is considered a useful signal.
- **HAC / Newey-West t-stat** — a t-statistic whose error bar is widened for the fact
  that neighbouring observations overlap (20-day returns measured every 5 days share
  15 days). |t| > 2 is the usual rough bar *for one test*.
- **Holm correction** — when many things are tested, a few look good by luck; Holm
  raises each p-value to allow for the number of tests.
- **Overfitting** — a model memorises noise in the training data, so it looks good
  on the data it was fitted on and fails on new data. The more knobs (features,
  tree depth, tuning runs) relative to genuinely independent information, the worse.
- **Purge** — dropping training rows whose label looks into the test period (a
  20-day forward return on 20 December 2016 uses January 2017 prices; if it were in
  training, the model would have seen a slice of the test period).
- **Walk-forward** — fit on years up to Y−1, test on year Y, step forward a year,
  repeat. Every test prediction is made by a model that never saw that year.
- **Calibration** — whether a predicted "30% chance" really happens about 30% of the time.

## 1. Bottom line (plain English)

1. **The machine-learning code is now mostly honest.** After PR #13 I found no
   remaining *test-period* leakage in the forward models: features are standardised
   with trailing windows only, the calendar cut and purges are correct, and the sector
   fund is picked from pre-cut prices. I found smaller problems: untested option-clue
   weights in the shipped models, no confidence intervals, a metric (AUC) that is not
   tied to money, and one genuine look-ahead in the *similarity* (DTW) panel.
2. **The honest AUC lift is not statistically distinguishable from zero.** Re-running
   the forward evaluation on 60 stocks with the shipped cut (2019-04-16), a
   month-clustered bootstrap gives AUC(model) − AUC(trivial baseline) = **+0.010
   (95% CI −0.009 to +0.030) for tops, +0.004 (−0.022 to +0.031) for bottoms, +0.028
   (−0.003 to +0.066) for continuation**. All three intervals include zero.
3. **It does not translate into money.** On test-period fresh 10-day highs, the 10% the
   top model flags most strongly went on to return −0.33 percentage points less over
   20 days than the other fresh highs (standard error 0.41 pp, i.e. not significant).
   Selling on that flag and buying back costs 0.20% round trip, so the best case is
   roughly break-even before taxes and the honest case is "noise".
4. **Cross-sectional experiment: no reliable predictable signal.** With purged yearly
   walk-forward, 2008–2026, 60 stocks, the engine's own features give an average rank IC
   of **−0.007 (ridge, t −0.8) and +0.003 (boosted trees, t +0.4)** for the next 20-day
   relative return. In the briefing's Test period (2021-07 → 2026-10) both are
   *significantly negative* (ridge −0.056, t −3.7) — what the model learned flipped
   sign. The best of 27 scored configurations (boosted trees on engine features + three
   classic factors, IC +0.017, t 1.93) does not survive Holm correction (adjusted
   p = 1.0) and its signal comes from betting on *high-volatility* stocks — which in a
   list of today's survivors is mostly survivorship bias, not skill.

## 2. Audit of the ML code (with file:line)

### 2.1 Leakage checks — what is clean

| Check | Verdict | Evidence |
|---|---|---|
| Feature standardisation fitted on full history? | **Clean.** Trailing 252-day mean/sd that include today only. | `atrade/forward_features.py:38-48` (`_ztrail`, rolling windows), applied at `:247-250` |
| Price/volume clues causal? | **Clean.** SMA, RSI, Bollinger, MACD, OBV, rolling max/min all backward. Volume point of control uses days t−60..t. | `forward_features.py:90-147`, `:63-66`; `atrade/indicators.py:60-71` |
| Cleaning causal? | **Clean.** 3-sigma check uses a trailing window. | `atrade/cleaning.py:139-143` |
| Trend state (used by continuation) causal? | **Clean.** Slope and share over the last 100 closes. | `atrade/trend.py:58-83` |
| Candidate days / baseline causal? | **Clean.** Prior-10-close window excludes today's future. | `atrade/forward_labels.py:55-87`, `:90-108` |
| Calendar split + purge | **Clean.** One date for all stocks; last 40 (tops/bottoms) / 20 (continuation) trading days before the cut dropped from training. | `atrade/forward_backtest.py:90-107`, `:78-87`, `:243-244`, `:252-253` |
| Sector assignment (ACCURACY_REVIEW 9c) | **Fixed for the test.** Walk-forward picks the sector ETF from pre-cut prices. | `forward_backtest.py:150-152`; `atrade/sectors.py:90-131` |
| Cross-sectional features using future membership | **None in the features** (no cross-sectional normalisation is done). But the *universe itself* is today's S&P 500 list, so every pooled result is survivorship-biased. | `forward_backtest.py:62-67` |

### 2.2 Leakage / bias that remains

1. **Similarity panel (DTW) uses ~10 future days to choose historical matches —
   genuine look-ahead.** `atrade/similarity.py:32` smooths prices with a centred 21-day
   Savitzky-Golay filter. At a historical day *m* in the middle of the series, the
   smoothed slope uses prices *m+1 … m+10*. The query (today's last 61 days) cannot use
   future days (the filter falls back to a one-sided fit at the end). Matches are then
   chosen by the shape of the slope series, and their "return after the match" is
   measured from `close[m]` (`similarity.py:66`). So a past stretch is preferentially
   picked when its *next 10 days* happen to resemble the query's trend, which leaks
   into the 5- and 10-day "average return after matches" (`similarity.py:102-110`).
   The panel never votes, but its summary table is biased. Fix (for the owner to
   decide, not done here): compute the slope series causally (one-sided filter per
   day) or measure returns from *m+10*.
2. **Shipped models carry option weights that were never tested.** The training rows
   before 2026-06 have every option clue missing, imputed as 0 (`atrade/forward_model.py:101-107`).
   The walk-forward cut is 2019, so the test also has (almost) no option data. But the
   final `--save` fit includes the last few months, and the shipped models have
   non-zero weights on `below_flip` (top −0.035, bottom +0.064 in
   `results/forward_top.json` / `forward_bottom.json`) learned from roughly two months
   of labelled option history. Those weights are applied live and were never
   validated. In addition, wall/flip distances compare raw strike prices with
   dividend-adjusted closes (`forward_features.py:168-172`; ACCURACY_REVIEW item 8 leftover).
3. **Training-period sector choice uses data up to the cut** (`forward_backtest.py:151`):
   a 2004 training row uses a sector picked with 2004–2019 prices. Harmless for the test
   score, but it is in-sample hindsight inside training.
4. **Continuation label is measured from today's close, not the next open**
   (`forward_labels.py:211-212`); a trader enters at the next open. Small, but it means
   the label is not exactly a tradable event.
5. **Bootstrap (Framework 9 step 3):** the null models are fitted on the whole history,
   test block included (`atrade/bootstrap.py:237`) — standard in Brock-Lakonishok-LeBaron
   but worth knowing; trades enter at the signal day's *close*, not the next open
   (`bootstrap.py:334`, documented at `:24-25`); and `verdict_table`
   (`bootstrap.py:397-416`) applies no multiple-testing correction across the many rules.
6. **Random twins / edge stats** (`atrade/twins.py`, `atrade/edge_stats.py`) are sound:
   twins are a null comparison, not a forecast, so drawing them from ±250 days
   (`twins.py:172-175`) is fine; standard errors are clustered by month
   (`edge_stats.py:34-44`, `:102-108`). Minor: a trade that spans two months is
   correlated with both, so month clusters slightly understate the error.

### 2.3 Modelling choices

- **Class imbalance:** not re-weighted (`forward_model.py:110-123`). That is the
  *right* choice for probabilities and AUC; re-weighting would only distort
  calibration. Calibration-in-the-large on my 60-stock rerun: tops predicted 13.9% vs
  14.4% observed (fine); bottoms 21.4% vs 20.7% (fine); continuation 45.8% vs 50.0%
  (off by 4 pp because the base rate drifted after 2019). Deciles are nearly flat —
  the model's probabilities move only between ~12% and ~17% for tops.
- **Regularisation is effectively off and never tuned.** The penalty `l2·Σw²`
  (`forward_model.py:115`) is added to a log-likelihood *summed* over ~0.5 million rows,
  so `l2 = 2` (`forward_backtest.py:331`, `:491`) is negligible. With 29 clues and
  500k rows this does not cause overfitting — the problem is lack of signal, not too
  many knobs.
- **The skill that exists is mostly "which market regime", not "which stock".** The
  largest weights in all three shipped models are `market_trend` and `sector_trend`
  (e.g. continuation −0.83 and −0.29), clues that are identical for every stock on a
  date. Pooled AUC (`forward_backtest.py:302`, `:310-318`) therefore rewards ranking
  *dates*, and with ~7 test years there are only a handful of independent regimes.
- **No uncertainty is reported.** `_eval_binary` (`forward_backtest.py:280-307`)
  gives point AUCs only; test rows overlap heavily (40-day label windows; hundreds of
  stocks per date), so n = 184,221 badly overstates the information.
- **Is AUC the right metric?** Not for a trading decision. The top label is "a 2-ATR
  fall comes before a 2-ATR rise" — a path event, not a return; AUC ignores how big the
  move is, ignores costs, and treats a correct flag in a quiet stock the same as one in
  a crash. The decision-relevant metrics are (a) the forward *return* difference
  between flagged and unflagged days after costs, and (b) for cross-sectional use, the
  rank IC and a long-only top-k portfolio vs equal weight. Section 3 uses both.

### 2.4 Could AUC 0.528 vs 0.513 make money? (rerun, `a05_auc_check.py`)

60 stocks (same random draw as §3), cut 2019-04-16, shipped purges, l2 = 2. Test period
2019-04-16 → ~2026-08 (labels need 40 days). Bootstrap: 300 resamples of calendar months.

| Model | Test rows | Base rate | AUC model (95% CI) | AUC baseline | Difference (95% CI) | 20-day fwd return, flagged 10% vs rest |
|---|---|---|---|---|---|---|
| Top (fresh 10-day highs) | 22,180 | 14.4% | 0.523 (0.506–0.542) | 0.513 | +0.010 (−0.009 to +0.030) | −0.33 pp (SE 0.41) |
| Bottom (fresh 10-day lows) | 15,897 | 20.7% | 0.515 (0.486–0.544) | 0.511 | +0.004 (−0.022 to +0.031) | −1.70 pp (SE 3.21) |
| Continuation (reverse = 1) | 45,454 | 50.0% | 0.535 (0.509–0.561) | 0.508 | +0.028 (−0.003 to +0.066) | +1.92 pp (SE 1.24) |

The full-universe numbers (0.528 / 0.513 etc.) are reproduced closely. None of the
improvements over the trivial baseline is significant. The forward-return column is
the money question: the top flag's −0.33 pp is smaller than its own standard error and
only slightly bigger than the 0.20% round-trip cost; the bottom flag points the *wrong*
way for a buyer; the continuation "reversal" flag's +1.9 pp is a market-regime effect
(high reversal odds cluster in down-trending markets that later rebounded, e.g. 2020)
and is not significant (t ≈ 1.5). Costs: not deducted in the table (they would make all
three worse). Survivorship: universe is today's members.

## 3. Experiment: any predictable cross-sectional signal? (`a05_ic_experiment.py`)

**Set-up (fixed before running; run once, no re-tuning).**
- Data: 60 stocks drawn at random (seed 5) from `options_data/universe.txt`
  (today's S&P 500 → survivorship bias, biases results *upward*), daily prices
  2001-10 → 2026-10 from `price_data/`. Grid: every 5th trading day; on average 55
  stocks per date (late listings).
- Features: the forward-model clues from `atrade/forward_features.build_features`
  (20 that vary across stocks; options clues omitted — no history). Sector ETF from the
  metadata sector in `price_data/info.csv` (today's classification — mild hindsight, but
  no price-based whole-history choice). All features ranked across stocks on each date.
- Baselines: 12-1 momentum (return from 12 months to 1 month ago), 1-month reversal
  (minus last month's return), low 60-day volatility.
- Target: open(t+21)/open(t+1) − 1 (signal at close t, buy next open, hold 20 trading
  days), ranked across stocks on each date = **relative** return.
- Walk-forward: expanding window, test years 2008…2026, a training row is used only if
  its 20-day target ends before the test year begins (exact purge).
- Models: ridge regression (penalty 0.01 × rows, fixed a priori) and a small
  hand-written gradient-boosted-tree model (depth 2, 150 trees, learning rate 0.05,
  min 300 rows per leaf, 50% subsampling; no scikit-learn is installed), each on
  A = engine features and B = engine features + 3 baselines.
- **Configurations scored: 27** (4 models + 3 baselines + 20 single features), each over
  4 periods. Holm correction across the 27 in the full walk-forward period.

**Rank IC (mean over test dates; HAC t with 5 lags).**

| Score | WF 2008–2026 | t | 2008–2016 | 2017–2021-06 | **Test 2021-07→2026-10** | t (Test) |
|---|---|---|---|---|---|---|
| Ridge, engine features | −0.007 | −0.8 | +0.009 | +0.018 | **−0.056** | −3.7 |
| Ridge, engine + factors | +0.011 | +1.1 | +0.016 | +0.029 | −0.014 | −0.8 |
| Trees, engine features | +0.003 | +0.4 | +0.013 | +0.025 | **−0.036** | −3.0 |
| Trees, engine + factors | +0.017 | +1.9 | +0.027 | +0.026 | −0.007 | −0.5 |
| 12-1 momentum | +0.003 | +0.3 | −0.009 | −0.005 | +0.032 | +1.2 |
| 1-month reversal | +0.004 | +0.4 | +0.007 | +0.034 | −0.027 | −1.4 |
| Low 60-day volatility | −0.040 | −2.6 | −0.035 | −0.033 | −0.053 | −2.0 |

942 test dates in the full walk-forward, 262 in the Test period. Holm-adjusted p for the
best model (trees, engine + factors) = 1.0; for the strongest single score (low
volatility, *negative*) = 0.22. No single engine clue has |IC| above 0.015 or |t| above
1.3 (full table: `out/a05_ic_table.csv`).

**Money check (long-only).** Every 20 trading days (non-overlapping) hold the top 12 of
the ~55 stocks by score, equal weight, vs. equal weight in all of them; 0.10% per unit
traded deducted; cash not used (always fully invested). Annualised excess return:

| Score | WF 2008–2026 | t | Test 2021-07→end | t | Avg turnover per rebalance |
|---|---|---|---|---|---|
| Ridge, engine | −1.1% | −0.6 | −7.6% | −2.1 | 122% |
| Trees, engine | +0.4% | +0.2 | −5.6% | −2.0 | 117% |
| Trees, engine + factors | +4.8% | +2.2 | −0.9% | −0.2 | 95% |
| Low volatility | −6.7% | −2.6 | −9.9% | −1.8 | 43% |

**Reading it honestly.** The engine's own clues carry no stable cross-sectional
information about the next 20 days: IC near zero over 19 years and significantly
negative in the most recent 5. The only configuration with |t| near 2 owes most of its
signal to the low-volatility factor with a *negative* sign (its most-used split, and the
largest ridge weight) — i.e. "prefer high-volatility stocks". In a list chosen because
the companies are in the S&P 500 *today*, past high-volatility stocks are exactly the ones
that rose enough to get (or stay) in the index; that is survivorship bias, and it also
failed in the Test period. The +4.8%/yr portfolio figure is one of 27 tries, was not
significant after correction, and was −0.9%/yr in the Test period.

Rough sanity check (Grinold's "fundamental law": information ratio ≈ IC × √breadth):
an IC of 0.017 over 60 stocks × 12.6 rebalances a year would give at most ~0.4–0.5 before
costs *if it were real and stable*; at ~1.2%/yr of cost from turnover and with sign flips
across eras, nothing remains.

## 4. Which ML approaches are worth it here, and which are traps

The data: ~25 years × ~500 surviving large caps, daily OHLCV, no fundamentals, no
delisted stocks, 6 months of options data. For a 20-day horizon that is only ~300
non-overlapping periods in time — and markets have maybe 5–8 distinct regimes in it. That
is *small* data for anything that learns its own features.

**Worth trying (cheap, hard to fool yourself with):**
1. **Linear / ridge or logistic models on a few pre-registered, economically motivated
   features**, scored by rank IC and a long-only top-k vs equal-weight portfolio, with
   yearly purged walk-forward and HAC errors. This is what §3 does; it is the right
   default because it has few knobs.
2. **Shallow gradient boosting (depth ≤ 3, strong leaf minimums) only as a check for
   non-linearity** on the same features — if it does not beat ridge out of sample, stop.
3. **Volatility / risk forecasting rather than return forecasting.** Volatility is
   genuinely predictable (it clusters); the team's own regime overlay work already shows
   risk control works while return timing does not. An ML model that predicts next-month
   realised volatility or drawdown risk per stock (scored by forecast error vs a GARCH /
   EWMA baseline) is far more likely to be honest and useful for position sizing.
4. **Meta-labelling of the existing champion**: instead of a new signal, predict *when
   the champion's buy signals fail* (label = trade return after costs < 0), with few
   features. Small, auditable, and it directly answers a money question.

**Traps (overfitting or leakage magnets with this data):**
1. **Deep learning / LSTMs / transformers on daily bars.** Thousands of parameters,
   ~300 independent periods; they will fit noise and the regime of the training years.
2. **Feature-zoo + automated selection** (hundreds of TA indicators, pick the best by
   validation): the selection step *is* the overfitting. The team has already tried
   hundreds of rule variants (sentiment sweeps, alternative indices); each new try must
   be counted in the multiple-testing correction.
3. **Hyper-parameter search on the test period** or repeated "one more tweak" runs on the
   same 2021–2026 window — the test set stops being a test after a few looks.
4. **Pooled AUC on overlapping, path-defined labels** (tops/bottoms in ATRs): looks
   precise because n is huge, but rows are not independent and the label is not a return.
5. **Pattern-matching / nearest-neighbour "this chart looks like 2008"** (DTW
   similarity): very few independent analogues, plus the look-ahead in §2.2-1.
6. **Training on today's S&P 500 list for anything cross-sectional**: any learner will
   discover "buy what later became big" (high-volatility, high-momentum survivors).
7. **Options-based ML** until there are at least 2–3 years of options history: 6 months
   is one regime.

## 5. Top 3 weaknesses of this report

1. **Sample size and survivorship.** 60 of ~500 stocks, all current S&P 500 members; the
   cross-sectional IC standard error is large (an IC of ±0.02 is within noise), and the
   survivor list biases toward finding *positive* signals (which we did not find) and
   toward the high-volatility tilt.
2. **Only one model family per type and one fixed hyper-parameter set.** I deliberately
   did not tune (to stay honest), so a better-regularised or differently-specified model
   could find a slightly larger IC; I judge it unlikely to change the conclusion, but it
   is not proven. The hand-written boosting code is not a battle-tested library.
3. **Sector mapping uses today's metadata sector** (mild hindsight) and the money check
   ignores T-bill cash (always invested) and taxes; the AUC rerun reports forward returns
   without deducting costs.

## 6. Testable hypotheses

**H1 — Volatility is predictable; returns are not.**
- Idea: a ridge model on the existing clues (plus VIX, realised vol at 5/20/60 days)
  forecasts next-20-day realised volatility per stock better than a plain EWMA/GARCH.
- Why: volatility clustering is one of the most robust facts in finance.
- Test: purged yearly walk-forward 2008–2026, all stocks; metric = QLIKE / mean squared
  log error vs EWMA(λ=0.94); Diebold-Mariano test with HAC errors.
- Pass: loss lower than EWMA in ≥ 14 of 19 years and DM p < 0.05 after Holm across the
  ≤ 3 variants tried. Fail otherwise.
- Data: price_data + _VIX.parquet — **we have it.**

**H2 — Meta-labelling the champion's buys reduces losers.**
- Idea: predict whether a champion buy signal's trade (next open, champion's exit, after
  0.2% costs) ends positive, using ≤ 8 pre-registered clues; take only buys with predicted
  probability above the training median.
- Why: filters can cut bad trades even when they cannot find new ones.
- Test: champion trades from `analyze()` on ≥ 200 stocks; train 2002–2016, validate
  2017–2021-06, test 2021-07→end (20-day purge); compare filtered vs unfiltered
  per-trade return and portfolio CAGR / max drawdown vs buy-and-hold.
- Pass: filtered trades' mean return after costs higher than unfiltered with clustered
  t > 2 in the test period, and portfolio not worse than buy-and-hold on Sharpe. Fail otherwise.
- Data: we have it (needs ~25 min of CPU per full-universe champion run).

**H3 — The DTW look-ahead materially flatters the similarity panel.**
- Idea: recompute the similarity panel's 5/10-day "average return after matches" with a
  causal (one-sided) slope series and compare with the current centred version.
- Why: §2.2-1 — the current version picks matches partly on their next 10 days.
- Test: 60 stocks, 200 random query dates each (query ending before the last 40 days);
  compare the hit rate (share of matches whose post-match sign equals the query's
  subsequent sign) for centred vs causal versions.
- Pass (bias confirmed): centred hit rate exceeds causal by ≥ 3 pp with clustered
  t > 2; causal hit rate within ±2 pp of 50%. Data: we have it.

**H4 — Forward-model "skill" is regime timing, not stock selection.**
- Idea: within each date, the top/continuation models rank stocks no better than chance.
- Test: compute AUC *within* each month (only stocks on that month's candidate days),
  average across months, with a bootstrap CI, on the 60-stock rerun; compare with
  `market_trend` alone.
- Pass (hypothesis confirmed): within-month mean AUC CI includes 0.5. Data: we have it.

## 7. What I need from other team members

- **Data engineer (survivorship):** any list of historical S&P 500 membership or delisted
  tickers, even partial — without it no cross-sectional ML result can be trusted.
- **Quant / validation lead:** a shared, append-only *trial log* (every variant anyone
  runs) so the Holm / Reality-Check correction counts the whole team's search, not just
  one report's.
- **Champion owner:** a cached table of champion buy/sell trades per stock (dates, next-open
  entry/exit, return after costs) so H2 does not need the 25-minute full run each time.
- **Risk / regime analyst:** the realised-volatility and regime series used in the
  overlay study, to align H1's targets with what they already validated.
