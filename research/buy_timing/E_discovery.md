# Agent E: statistical pattern discovery / machine learning (H13, H14, H18, H19)

Date: 2026-12-13. Everything here is Train (2001-10 → 2016) and Validation (2017 → 2021-06). Test is sealed:
`reveal_test` was never used, and the Test rows in my data file (`cache/E_cand.parquet`) carry features only, with every outcome set to blank.
Scripts: `scripts/E_*.py`. Results: `results/E_*.csv`. Models: `models/E_*`.

## 1. Plain-English summary

* **Question.** Take only stocks that are already in a dip. These are the *bottom candidates*: down 10% or more from their
  60-day high, or 15% or more from their 52-week high. Can a model learn which of them to buy, and when?
* **The model does find something.** A gradient-boosting model ranks the candidates each day. The top 5% of its
  daily ranking (finalist **F1**) beat other stocks that were *equally deep in a drawdown on the same date*:
  **+2.4% at 60 days in Train (out of sample, t 3.0) and +2.35% in Validation (t 2.4)**. At 120 days it was
  **+4.1% (Train) and +4.2% (Validation, t 2.6)**. This survives removing the deepest crashes and restricting to large,
  liquid stocks.
* **But on the program's bar, `alpha_dd`, it is weak.** F1 makes +2.95% (Train) and +2.57% (Validation) at 60 days,
  but the t-statistics are only 1.9 and 0.55. Almost all of it comes when the market is under stress (S&P below its
  200-day average, or VIX in its top third). In calm markets F1 adds about nothing. In a 20-slot portfolio it
  matched random dip-buying in Train (17.9% vs 17.8%/yr, with a deeper drawdown). In Validation it beat random dip-buying,
  44% vs 30%/yr, but that period contains the 2020 crash and rebound.
* **The biggest finding is a trap we avoided.** The model's best single input at first was *size/liquidity*:
  among today's S&P 500 names, the smaller ones of the past did better, in every Train year. That is survivorship,
  not skill. The small companies of 2005 that are in our list are the ones that later grew into the index. Size was
  removed from all final models. **Any future model on this universe must exclude size proxies.**
* **Market context drives the model; the stock's own chart patterns add little.** The most important inputs were the VIX term
  structure, breadth (the share of stocks above their 200-day average, and new highs minus new lows) and the S&P drawdown.
  Volume and candle patterns (washouts, accumulation, reversal candles, failed breakdowns) carried almost no
  information once those were known.
* **Bottom "types" (H14).** Clusters built from the stock's own behaviour flipped sign between 2001-08 and 2009-16, so
  they are useless. Only the market-context split was stable: dips during a *market-wide* sell-off beat dips in a calm
  market. That gain disappears after adjusting for beta (the stock's sensitivity to the market). One sub-finding held in both periods: an **idiosyncratic high-volume
  shock** (a big gap down on 3× normal volume while the sector is flat) under-performed (alpha_dd −1.4% Train,
  −0.9% Validation). This fits post-news drift: a stock-specific shock often keeps falling.
* **Weekly setups (H18)** such as weekly RSI < 30 have large average alpha_dd (+6–8%). Nearly all of it comes from a few crash months, so the
  monthly t-statistic stays below 1. In every setup, adding a "breakout" trigger made things worse.
* **Historical analogs (H19)** (k-nearest-neighbours on 15 setup features) were clearly worse than boosting
  (information coefficient 0.02–0.04 vs 0.076) and were dropped.
* **Simple rule from the model (F2): a "dip in a big winner".** The rule is a bottom candidate whose price is still more than double its 52-week low.
  It beat same-date, same-depth peers by +3.3% (Train) and +4.7% (Validation) at 60 days, and by +7–9% at 120 days.
  However, it **loses to a random entry in the same stock and year** (−4.3% in Train, t −2.1). So it picks *stocks*
  (momentum), not *moments*. Momentum in a survivor list is inflated, so treat F2 as a watch-list ranking idea, not a
  timing signal.

Verdict: **H13 partly supported.** The model ranks dips better than chance, mostly in stressed markets. It does not
clear `alpha_dd` with statistical confidence in Validation. **H14 and H19 are rejected. H18 is not supported.**

## 2. Definitions used in this report

* **Bottom candidate**: `dd_60 <= -0.10` or `dd_252 <= -0.15`. That is 37% of all stock-days.
* **alpha** (program metric): our return minus a random entry in the same stock and calendar year.
* **alpha_dd** (the bar): our return minus the average of all stocks in the same calendar year whose 252-day
  drawdown is in the same depth bucket.
* **alpha_sd** ("same-date, same-depth"; added by me, computed in `scripts/E_util.py`): our return minus the average
  return of all stocks on the **same date** in the same `dd_252` bucket. This removes market timing entirely and asks
  only: *among stocks equally deep in a drawdown on this day, did we pick better ones?*
* **beta-adjusted** (`badj`): (return − beta_60 × SPY return), minus that residual's mean in the same year and depth bucket.
  A beta of 1 means the stock tends to move with the market; 2 means twice as much.
* **IC** (information coefficient): the correlation between the model's ranking and what actually happened, computed each day and then averaged.
  0.02–0.05 is normally considered useful.
* **t**: Newey-West t-statistic on monthly averages (the harness default). Roughly, |t| > 2 means "unlikely to be luck".
* **Purged walk-forward**: fit on data up to 120 trading days before year Y, predict year Y, then repeat for each year
  (Y = 2009 … 2016). All "Train" numbers for F1 are these out-of-sample predictions, so 2001–2008 has no F1 signals.
  For comparison, the frozen final model scored *in-sample* on Train shows alpha_dd +7.6%. This shows why
  in-sample numbers must never be quoted.

## 3. What I tried (74 logged variants, `registry.csv` rows `E_*`)

| Block | Variants | What |
|---|---|---|
| H13 models | 21 | LightGBM: leaves 7/15/31/63, min-leaf 200/1000/3000, trees 150/300/600, Huber loss, rank target, sign target, 20/120-day targets, no-market features, market-only features; ridge regression; then 5 reruns without size (`lgb_nosize`, its rank and 31-leaf versions, `ridge_nosize`, no-size no-market) |
| H13 signal rules | 6 | on `lgb_nosize`: daily top 10% / top 5%; fixed cut-offs at the 90/95/97.5/99th percentile of training predictions |
| H19 analogs | 3 | kNN, k = 50 / 200 / 1000 |
| H14 clusters | 10 | k-means k = 3,4,5,6,8 × {full descriptors, stock-only descriptors} |
| H18 multi-timeframe | 24 | 4 setups (weekly RSI<30, dd_252≤−30%, weekly RSI<35 & dd_252≤−20%, daily dd_60≤−10%) × 6 triggers (none, rsi_2<10, reversal candle, failed breakdown, up close in top half, 10-day breakout) |
| Rules from the model | 10 | washout timing ×3, washout laggard/resilient ×2, crash (ret_120 ≤ −50%), winner pullback with rally > 0.8/1.0/1.2/1.5 |

Model settings were chosen on the walk-forward only (`results/E_wf_folds.csv`). Validation was used once per finalist.
The config was not chosen for the best score: `lgb_nosize` uses the default settings with size removed. The settings mattered little.
Walk-forward IC across all LightGBM settings was 0.08–0.10 with size and 0.076–0.080 without.

### Walk-forward (Train years 2009–2016, among candidates, target alpha_dd at 60 days)

| Config | mean daily IC | years IC > 0 | top-decile alpha_dd | bottom-decile |
|---|---|---|---|---|
| lgb_base (with size) | 0.095 | 8/8 | +3.1% | −3.0% |
| ridge (with size) | 0.084 | 7/8 | +3.1% | −1.7% |
| **lgb_nosize** | **0.076** | 7/8 | **+2.9%** | −2.4% |
| ridge_nosize | 0.040 | 7/8 | +2.2% | −1.4% |
| lgb_nosize_nomarket | 0.045 | 6/8 | +1.6% | −1.4% |
| lgb_marketonly | 0.052 | 6/8 | +0.7% | −2.0% |
| knn200 / knn1000 | 0.031 / 0.044 | 8/8 / 7/8 | +2.3% / +2.4% | −0.6% / −1.0% |

Year by year, lgb_nosize had IC 0.17 / 0.03 / 0.07 / 0.08 / 0.10 / −0.01 / 0.11 / 0.05 (2009 to 2016).
Once size is removed, the trees beat ridge regression by a wide margin (0.076 vs 0.040). The extra signal is in
*interactions*, mainly market state × stock features.

## 4. What the model uses (`results/E_importance_lgb_nosize.csv`, `E_surrogate_*.txt`)

Permutation importance is the drop in out-of-sample IC when one input is shuffled, over the 2013–2016 folds. Top inputs:
`vix_term` (positive in 4/4 years), `breadth_a200` (4/4), `spy_dd_252`, `breadth_nhnl` (4/4), `breadth_ad_10`,
`ret_252`, `vix`, `vix_chg_5` (4/4), `dd_252` (4/4), `rvol_60` (4/4), `sector_a50` (4/4), `baa10y_chg_20` (4/4).
Volume, candle and structure features (washout volume, accumulation/distribution, reversal candle, failed breakdown,
higher low) all ranked low.

Surrogate trees are depth-3 trees fitted to the model's own predictions; they translate the model into rules.

* **When** (the level of the prediction): highest when breadth is washed out (52-week new highs minus new lows ≤ −4%
  of stocks) **and** VIX is no longer jumping (5-day VIX change ≤ +17.5%). Lowest in a fresh bear market (S&P down
  15–20% from its high, breadth not yet washed out).
* **Which** (the within-day ranking): the most extreme crashes (ret_120 ≤ −53%), and **dips in big winners**
  (price still more than double its 52-week low). Within a washed-out market, the *laggards* (stocks down much more than
  the S&P) are preferred over the resilient ones.

Checking these rules directly (`results/E_rules.csv`; alpha_sd is same-date, same-depth):

| Rule (all are also bottom candidates) | Train alpha_dd 60 (t) | Train alpha_sd 60 (t) | Val alpha_dd 60 (t) | Val alpha_sd 60 (t) |
|---|---|---|---|---|
| R1 washout & VIX calm | +5.0% (1.9) | −0.0% (0.1) | +1.3% (1.2) | −0.2% (−1.4) |
| R1b washout, any VIX | +1.6% (1.4) | 0.0% | −1.4% (0.1) | −0.3% |
| R3 washout & laggard (dd_rel_252 ≤ −18%) | +2.3% (1.6) | +0.7% (1.1) | +0.6% (−0.6) | +0.6% (2.9) |
| R3b washout & resilient | +0.9% (1.7) | −0.4% (−0.7) | +3.5% (3.2) | −0.1% (−0.5) |
| R4 crash, ret_120 ≤ −50% | +8.4% (0.8) | +4.1% (1.4) | +4.0% (0.5) | −0.1% (0.5) |
| R2 winner pullback, rally > 0.8 | +1.2% (1.5) | +2.5% (2.6) | +3.9% (1.0) | +4.2% (1.6) |
| **R2 rally > 1.0 (F2)** | +1.9% (1.7) | +3.3% (2.5) | +4.0% (1.0) | +4.7% (1.7) |
| R2 rally > 1.2 | +2.8% (1.8) | +4.3% (2.5) | +4.9% (1.2) | +5.8% (1.9) |
| R2 rally > 1.5 | +3.3% (1.0) | +5.0% (1.4) | +3.9% (0.6) | +6.3% (1.9) |

What these mean in plain terms:

* The **washout timing rules** (R1) earn their alpha_dd only by being in the market at good moments, inside crash months.
  On the same date, they pick stocks no better than their peers. They are a market-timing call, which earlier studies
  showed does not pay reliably, so I did not keep them.
* **H9 is contradicted in washouts.** Resilient stocks (down less than the market) do *not* lead the recovery on a same-date
  basis; laggards do slightly better. The likely reason is high beta: the most-sold stocks bounce hardest when forced
  selling stops.
* **R2 is monotonic** across the four thresholds and positive in both periods, but see the caveats under F2.

## 5. Finalists (precise definitions; both can be re-run on Test unchanged with `scripts/E_apply.py`)

### F1: `E_top5d_lgb_nosize` (model)

1. **Universe each day:** panel stocks with `dd_60 <= -0.10` or `dd_252 <= -0.15` (bottom candidates).
2. **Features:** the 73 panel features minus `price_raw`, `vix3m` and `log_dvol_20` (70 features, listed in
   `models/E_lgb_nosize.json`).
3. **Model:** the frozen LightGBM in `models/E_lgb_nosize.pkl`. It was fit **once** on candidate rows dated up to 120
   trading days before 2017-01-01, every 5th trading day. Target: alpha_dd at 60 days, clipped at the Train 1st/99th
   percentiles. Settings: 300 trees, 15 leaves, learning rate 0.03, min 1000 rows per leaf, 50% row and 70% column sampling, seed 0.
   It is **never refit.**
4. **Signal:** at each close, predict every candidate and rank the predictions within the day. **BUY NOW** = percentile
   rank > 0.95, only on days with ≥ 20 candidates. Entry is the next open. Standard 20-day de-duplication per stock.
5. To rebuild: `python -m research.buy_timing.scripts.E_data`, then `E_apply.f1_mask()`. Check: Validation 60-day
   n = 1480, alpha_dd +2.57%.

### F2: `E_R2_winner_pullback_rally1.0` (simple rule)

BUY NOW when the stock is a bottom candidate (`dd_60 <= -0.10` or `dd_252 <= -0.15`) **and** `rally_252low > 1.0`
(today's close is more than 2× the lowest close of the last 252 days). Entry is the next open. Standard 20-day de-duplication.
`E_apply.f2_mask()`.
**Caveat:** negative `alpha` against a same-stock random entry. It is a stock-selection signal, not a timing one, and is likely survivor-inflated.

(No third finalist. Nothing else cleared both periods.)

### Train and Validation tables (`results/E_finalists_full.csv`, `E_finalists_stress.csv`)

Costs are included: 0.2% round trip. F1's Train figures are walk-forward out-of-sample (2009–2016).

| | Split | h | n | alpha (t) | **alpha_dd (t)** | alpha_sd (t) | ex SPY | ex sector | hit | MAE | MFE | median days to positive | too early |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | Train | 20 | 2849 | +1.3% (1.4) | +1.0% (1.4) | +0.8% | +1.4% | +1.3% | 61% | −8.1% | +11.7% | 1 | 12% |
| F1 | Train | 60 | 2849 | +3.1% (1.2) | **+2.95% (1.9)** | +2.4% (3.0) | +4.8% | +4.0% | 69% | −11.9% | +23.0% | 1 | 12% |
| F1 | Train | 120 | 2849 | +5.5% (1.1) | +5.0% (1.7) | +4.1% | +9.1% | +7.9% | 73% | −14.3% | +35.5% | 1 | 12% |
| F1 | Val | 20 | 1479 | +1.4% (1.1) | +0.6% (0.6) | +1.1% | +1.9% | +1.8% | 59% | −9.8% | +12.5% | 1 | 18% |
| F1 | Val | 60 | 1479 | +4.2% (1.0) | **+2.57% (0.55)** | +2.35% (2.4) | +5.1% | +5.1% | 68% | −13.6% | +25.4% | 1 | 18% |
| F1 | Val | 120 | 1479 | +4.6% (1.7) | +4.4% (1.4) | +4.2% (2.6) | +9.2% | +9.3% | 70% | −17.0% | +40.2% | 1 | 18% |
| F2 | Train | 20 | 2625 | −0.6% (−1.8) | +1.1% (0.9) | +1.0% | +2.7% | +2.6% | 59% | −10.1% | +15.1% | 1 | 19% |
| F2 | Train | 60 | 2625 | −4.3% (−2.1) | **+1.9% (1.7)** | +3.3% (2.5) | +7.9% | +7.5% | 67% | −14.7% | +29.7% | 1 | 19% |
| F2 | Train | 120 | 2625 | −6.0% (−1.8) | +4.4% (1.7) | +7.1% | +16.8% | +15.9% | 71% | −17.9% | +48.2% | 1 | 19% |
| F2 | Val | 20 | 638 | +0.1% (−0.2) | +0.9% (1.0) | +1.8% | +2.6% | +2.5% | 59% | −9.9% | +15.3% | 1 | 22% |
| F2 | Val | 60 | 638 | −0.6% (−0.9) | **+4.0% (1.0)** | +4.7% (1.7) | +8.8% | +8.3% | 74% | −13.6% | +32.2% | 1 | 22% |
| F2 | Val | 120 | 638 | −1.9% (−1.6) | +9.6% (2.3) | +9.0% (2.3) | +18.1% | +16.3% | 82% | −16.1% | +52.9% | 1 | 22% |

"Too early" is the share of signals that fell more than 10% within 20 days but were up at 60 days. "Days to positive" is
the first close above the entry price. MAE/MFE are the worst and best excursions over the horizon.

Other checks:
* **F1, monthly-equal-weight alpha_dd at 60 days:** Train +2.0%, Validation +0.9%. The busiest 3 months hold 9% (Train)
  and 17% (Validation) of signals.
* **F1, beta-adjusted, monthly:** Train +2.5% (t 3.1), Validation +1.4% (t 1.1).
* **F2, beta-adjusted, monthly:** Train +2.9% (t 2.0), Validation +2.9% (t 0.9).

### Required comparisons (60 days; `results/E_baselines_dd.csv`)

| Signal | Train alpha | Train alpha_dd (t) | Train alpha_sd | Val alpha | Val alpha_dd (t) | Val alpha_sd |
|---|---|---|---|---|---|---|
| Buy every day | +0.0% | −0.0% (0.2) | 0.0% | −0.0% | −0.1% (−0.2) | 0.0% |
| 5% decline from 60-day high | −0.4% | +0.0% (0.3) | +0.1% | −0.7% | −0.2% (0.3) | +0.2% |
| 10% decline | +0.9% | +0.3% (0.6) | +0.2% | +1.2% | −0.5% (−0.1) | −0.1% |
| 15% decline | +2.4% | +0.5% (0.9) | +0.2% | +3.2% | +0.2% (−0.4) | +0.3% |
| Cross above SMA20 / SMA50 | −0.1% / +0.4% | −0.2% / +0.0% | ≈0 | +0.2% / +0.4% | +0.1% / −0.2% | ≈0 |
| Confirmed reversal (dd15 + 10-day high) | +1.6% | −1.2% (−2.3) | −0.5% (−3.9) | +3.7% | −0.5% (−1.5) | −0.3% |
| Champion Buy | −1.1% | +0.3% (0.7) | −0.1% | −1.6% | +0.2% (1.0) | +0.1% |
| All bottom candidates | +2.2% | +0.3% (0.1) | +0.1% | +3.4% | −0.0% (−0.8) | −0.1% |
| **F1** | +3.1% | **+2.95% (1.9)** | **+2.4% (3.0)** | +4.2% | **+2.57% (0.55)** | **+2.35% (2.4)** |
| **F2** | −4.3% | +1.9% (1.7) | +3.3% (2.5) | −0.6% | +4.0% (1.0) | +4.7% (1.7) |

The champion's Buy here is the 57,581 events in `research/team/baseline/buy_horizons/buy_events.csv`, after
de-duplication and purge.

### Regime breakdown, F1 at 60 days (`results/E_finalists_regime.csv`)

| Regime | Train n / alpha_dd (t) | Val n / alpha_dd (t) |
|---|---|---|
| S&P below 200-day | 1134 / +5.4% (2.1) | 412 / +6.9% (2.0) |
| S&P above 200-day | 1715 / +1.3% (0.5) | 1067 / +0.9% (0.2) |
| VIX high (>20.7) | 1561 / +5.1% (2.3) | 697 / +4.6% (1.6) |
| VIX low (<14.9) | 452 / −0.4% | 434 / −1.0% |
| GFC 2008-09 / Covid 2020 | 554 / +6.8% | 497 / +4.4% |

F2 is the reverse: most of its Train value comes in normal markets (+3.8% outside the GFC, −0.9% inside it).

### Portfolio simulation (20 slots, 60-day hold, idle cash in SPY; `results/E_finalists_portfolio.csv`, `E_portfolio_context.csv`)

| Strategy | Train CAGR / max DD / Sharpe | Validation CAGR / max DD / Sharpe |
|---|---|---|
| SPY | 7.0% / −55% / 0.39 | 17.7% / −34% / 0.88 |
| Any stock, random | 14.1% / −51% / 0.67 | 26.9% / −36% / 1.18 |
| All bottom candidates, random | 17.8% / −52% / 0.74 | 29.9% / −29% / 1.23 |
| **F1** (highest prediction first) | 17.9% / −67% / 0.71 | 44.4% / −40% / 1.33 |
| F2 | 21.1% / −72% / 0.75 | 40.4% / −34% / 1.36 |

Notes on the portfolio table:
* Every stock strategy beats SPY here because the universe is made of survivors. The fair yardstick is the random rows.
* F1 had no out-of-sample signals before 2009, so it sat at about 10 positions on average and in SPY before then.
* In Train, F1 did not beat random dip-buying and had a deeper drawdown. In Validation it did (+14.5 points/yr), largely
  in the 2020 rebound.

### Survivorship stress test (60 days, alpha_dd and alpha_sd)

| | Train alpha_dd / alpha_sd (t) | Val alpha_dd (t) / alpha_sd (t) |
|---|---|---|
| F1 all | +2.95% / +2.4% (3.0) | +2.6% (0.6) / +2.35% (2.4) |
| F1 without dd_252 ≤ −50% | +1.4% / +1.2% (2.7) | +2.4% (0.7) / +2.3% (2.6) |
| F1 large/liquid only (top 60% by dollar volume that day) | +2.0% / +1.6% (3.4) | +3.2% (0.6) / +2.7% (2.4) |
| F1 large and without −50% | +1.2% / +1.0% (2.9) | +3.1% (0.8) / +2.6% (2.5) |
| F2 without dd_252 ≤ −50% | +2.9% / +3.2% (2.1) | +6.1% (1.9) / +5.6% (2.3) |
| F2 large/liquid only | −0.75% / +0.6% (1.8) | +4.9% (1.1) / +5.6% (1.8) |
| F2 large and without −50% | +1.1% / +1.2% (1.6) | +7.4% (2.6) / +6.7% (2.6) |

What the stress test shows:
* **F1:** about half of its Train edge sits in the deepest-drawdown names (the most survivor-biased). The Validation edge
  does not depend on them.
* **F2:** in Train, on large stocks, F2 nearly disappears. That is consistent with survivorship momentum.
* **ETFs** (no survivorship bias): F2 fired only 8 times (XLF in 2009), with alpha −5%. F1 needs stock features and
  cannot be applied to ETFs. A side observation: plain ETF bottom candidates (de-duplicated) earned +1–3.5% at 60 days
  against a random entry in the same ETF and year (`results/E_F2_etf.csv`), but each ETF has only 30–115 events.

## 6. What failed, and why

* **Size as a feature (survivorship).** `dvol_rank` had the strongest single-feature IC (−0.084, negative in 15/15
  Train years). Inside today's S&P 500, yesterday's smaller names are the future index joiners. I removed it. Other size
  proxies (`atr_pct`, `rvol`) remain and could carry a little of the same bias; see the large-stock stress rows above.
* **H14, bottom-type clustering.** Clusters built only from the stock's own behaviour had a rank correlation of −0.03 to −1.0
  between 2001-08 and 2009-16, so they did not carry over to new data. Clusters that included market context held their
  order (k = 3–5, rank correlation 0.7–1.0), but their alpha is the market rebound (beta-adjusted ≈ 0; same-date alpha
  ≤ 0.9%). The one robust negative: an idiosyncratic shock (cluster `full_k4_c2`: volume 2.9σ, range 3.9σ, gap −3.7%,
  12% worse than its sector) had alpha_dd −1.4% (Train) and −0.9% (Validation).
* **H18, weekly setup plus daily trigger.** Weekly RSI<30 setups lift mean alpha_dd to +6–8%. The effect is
  concentrated in crash months: the monthly t is between −0.4 and 1.0. A daily `rsi_2<10` trigger helped a little.
  A breakout trigger hurt in all 4 setups (Validation alpha_dd −2% to −4%), which agrees with H17: confirmation costs the edge.
* **H19, analogs.** kNN was much weaker than boosting, because a distance in 15 dimensions weights all features equally.
  The full kNN Validation run was stopped for compute reasons once the walk-forward had shown it was clearly worse.
* **Fixed-threshold model signals** (`thr90`–`thr99`) have huge means (+7% to +70%) but 50–80% of the signals fall in 3 months.
  They are crash-timing bets with t < 1.3, and were rejected.
* **Market-timing rules distilled from the model** (R1) have zero same-date alpha.

## 7. Behavioural explanation and persistence

* **F1:** In forced-selling episodes (washed-out breadth, an inverted VIX term structure), the stocks sold hardest *relative to
  their usual risk* rebound most once VIX stops rising. This is liquidity-provision profit. It plausibly persists because
  in those moments most investors face redemptions or risk limits. Outside stress, the model has nothing to say. This
  matches the idea that bottom-fishing pays when market timing says "get out".
* **F2:** Momentum, meaning investors under-react to good news and later buy into winners. A pullback is a cheaper entry into a
  winner. It is a documented anomaly, but in this universe it is inflated by survivorship and it does **not** pick a
  better day than random within the same stock.

## 8. New hypotheses for the backlog

1. **F1 only in stressed regimes:** F1 restricted to S&P below its 200-day average, or VIX above its Train upper tercile. This was suggested by the
   Validation regime table, so it must be pre-registered and judged on Test only.
2. **Bottom candidates in ETFs:** sector-ETF dips with a breadth/VIX state filter. There is no survivorship there, and the
   early ETF alpha is +1–3.5%.
3. **An "avoid" filter for idiosyncratic high-volume shocks** (H15/H16 link): veto any dip-buy when volume ≥ 2.5σ, range ≥ 3σ
   and the stock is ≥ 8% worse than its sector over 20 days.
4. **A beta-neutral version of the target**, so the model learns stock selection that is not just "high beta in a rebound".
5. **Size-robust universe:** re-run with point-in-time S&P membership, if it can be obtained (DATA_AUDIT). This is
   essential before trusting any cross-sectional finding here.
