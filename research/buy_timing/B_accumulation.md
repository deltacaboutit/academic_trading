# B — Institutional accumulation and buying pressure (H5, H6, H7, H8, H17)

Agent B, buy-timing program, 2026-12-12. Train 2001-10 → 2016 and Validation 2017 → 2021-06 only.
**Test was not touched.** Every number comes from the shared harness (`lib/bt.py`): entry at the next
open, 0.2% round-trip cost, signals from the same stock within 20 days de-duplicated.

Scripts: `scripts/B_common.py` (custom features, logging), `B_eventstudy.py`, `B_rules.py`,
`B_rules2.py`, `B_h17.py`, `B_robust.py`. Outputs: `results/B/`. Variants: 92 harness variants plus
1 ETF check, all logged in `registry.csv` (agent `B`) and `results/B/B_variants.csv`.

---

## 0. Summary in plain English

**The question.** Can daily price and volume show buying pressure improving *before* the price
turns? And does that predict returns better than simply knowing how far the stock has already
fallen?

**Short answer: mostly no. One narrow exception is weak but consistent.**

1. **Selling volume does not dry up before the low. It peaks at the low.** We looked at eventual
   60-day lows inside declines of 20% or more (this uses hindsight, so it is description only).
   Volume on down days rises steadily into the low: from 1.02× normal 40 days before to 1.25× on
   the day itself. Money-flow measures (Chaikin money flow, OBV) and relative strength against the
   sector also get *worse* into the low. They improve only 1–10 days *after* it. On average, the
   textbook "accumulation before the turn" leaves no trace in daily bars.
2. **Most "accumulation" signals add nothing beyond drawdown depth.**
   - Money-flow divergence (H6) adds nothing.
   - Anchored-VWAP reclaim (H7) adds nothing.
   - Rising up-volume while the stock is still below its moving averages (CIO experiment 2) adds nothing.
   - Relative strength turning first (experiment 3) works in Train and reverses in Validation.
   - Calm after a selling climax (experiment 4) adds nothing.

   In Validation, the median `alpha_dd` of these families is −1% to −2% at 60 days.
3. **Waiting for confirmation costs money, consistently.** On the *same* 8,899 drawdown episodes:
   - Confirmed entries (a higher low plus a break of the last swing high) give `alpha_dd` of −1.1%
     at 60 days in Train and −1.7% in Validation.
   - Delayed entries (a cross above the 50-day average, or a 50-day breakout) give −0.9% to −1.1%
     in Train and −2.7% to −2.8% in Validation.
   - Early entries that use volume give +0.4% to +1.1% in both periods. Early entries on price
     alone (oversold) are no better than buying on day one.
   - Structural confirmation and breakouts also capture less of the eventual big winners: 55% of
     the move against 73% for buying on day one.

   Waiting does buy a smaller worst drop along the way (MAE, maximum adverse excursion): −7% vs
   −9.6% over 20 days.

   This "confirmation penalty" is the most robust result here. All 14 confirmation, breakout and
   higher-low variants were negative in both Train and Validation. H8, "a base forming"
   (higher lows plus volatility contraction), is part of the same penalty: −1.5% to −2.3% at 60 days.
4. **The exception is the quiet decline (H5 refined).** A stock that is still falling (at least 8%
   below its 20-day high, below its 50-day average, at least 15% below its 1-year high), *while volume
   on down days has shrunk by a quarter or more versus the previous 20 days*, beat depth-matched
   peers in both periods:
   - Train: `alpha_dd` +1.8% at 60 days (t 1.7), +1.7% at 120 days.
   - Validation: +2.1% at 60 days (t 1.0), +4.0% at 120 days (t 1.4).

   The same price setup on *rising* selling volume earned about zero (+0.1% Train, −0.75% Validation).
   The effect grows steadily as the volume contraction gets stronger. It also shows on the
   survivorship-free ETFs (small sample). **No single result is statistically significant after 92
   variants.** Treat it as a modest, plausible lead for the independent Test, not a discovery.

What the data can and cannot say about "institutions": see §2.

---

## 1. What was tried (92 harness variants + 1 ETF check)

| Family | What it tests | Variants | Train monthly `alpha_dd` 60d (median) | Validation (median) | Positive in both |
|---|---|---|---|---|---|
| REF | the setup itself (≥15% / ≥20% under the 1-year high, under SMA50) | 3 | +0.4% | −1.1% | 0 |
| H5 | down-volume contraction under SMA50 | 26 | +0.7% | −0.3% | 12 (all the "near lows" versions) |
| H6 | A/D, CMF, OBV divergences (incl. A/D higher at a confirmed lower low) | 11 | −0.2% | −1.3% | 0 |
| H7 | anchored-VWAP-from-60-day-low reclaim | 6 | −0.5% | −1.5% | 0 |
| H8 | volatility contraction + higher lows after an extended decline | 8 | −1.6% | −1.9% | 0 |
| EXP2 | up-volume rising while under SMA50 and SMA200 | 5 | −0.3% | −2.3% | 0 |
| EXP3 | relative strength improving before absolute price | 4 | +0.5% | −2.2% | 0 |
| EXP4 | volatility contraction after a selling climax (and buying the climax) | 5 | −1.0% | −1.1% | 0 |
| EXP5 | failed breakdowns vs MA crosses vs breakouts | 6 | −0.9% | −1.8% | 0 |
| COMBO | counts and pairs of clues (experiment 7) | 9 | +0.8% | +0.2% | 5 |
| H17 | early / confirmed / delayed, one entry per episode | 9 | +0.3% | −1.8% | 2 (both early-volume models) |

Glossary:
- **"Monthly `alpha_dd`"** is the average across months of each month's mean `alpha_dd`. This is the
  number the harness t-statistic tests. The plain signal-weighted mean is also shown in the tables.
  It can differ a lot, because crash months contain many signals.
- **`alpha_dd`**: our return minus the average return of all stocks in the same year whose
  drawdown from the 1-year high was in the same depth bucket.
- **`alpha`**: our return minus a random entry in the same stock and year.
- **"Too early"**: the trade was down more than 10% within 20 days but positive at 60 days.

Pre-screen (descriptive, Train, month-end cross-sections inside the setup universe;
`results/B/fm_screen_alpha_dd60_train.csv`): a Fama-MacBeth regression is a separate regression
each month across stocks, with the coefficients then averaged. We regressed 60-day `alpha_dd` on each
of 26 buying-pressure features, with and without controls for short-term reversal, depth and
volatility. **No feature had a positive coefficient with |t| > 2.** The accumulation features
(CMF, A/D change, A/D divergence, up-volume level) leaned *negative*, t ≈ −1.7 to −2.0 with controls.
More buying pressure inside a downtrend meant slightly *worse*, not better. In quintile sorts, the
quietest stocks did best: the lowest down-volume, up-volume and range-ratio quintiles, about +0.7%,
against −0.1% to −0.6% for the loudest.

---

## 2. Observable evidence vs speculation about "institutions"

We have only daily OHLCV for survivors: open, high, low, close and volume. **Nothing here shows who
bought or sold.** Every "accumulation" indicator is a guess built from where the close falls in the
day's range, multiplied by volume:
- CLV is the close-location value (where the close sits between the day's low and high).
- CMF, A/D and OBV are cumulative or averaged versions of that.
- The anchored VWAP is a volume-weighted average of daily typical prices, not a real VWAP.

What we can *observe*:
- The volume of down days relative to up days.
- Where closes land in the range.
- Volatility and range compression.
- Relative performance versus the sector and SPY.
- Price structure: swing lows and highs, failed breakdowns.

What is *speculation*:
- That high-volume up-closes are institutions accumulating.
- That shrinking down-day volume means "supply exhausted" rather than "nobody is paying attention".

Testing the institutional story itself would need 13F holdings (quarterly, delayed 45 days),
FINRA short-sale volume, or intraday trade data. None of these is on disk (DATA_AUDIT.md).

---

## 3. CIO experiments, one by one

**(1) Does downside volume decline before price reversals?** Event study (`results/B/event_study_low60.csv`):
3,954 eventual 60-day closing lows in declines of 20% or more, Train. Hindsight label, description only.

| Days from the low | −40 | −20 | −10 | −5 | −1 | 0 | +1 | +5 | +10 | +20 | All setup days |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Down-day volume, last 10 days ÷ 50-day mean | 1.02 | 1.07 | 1.09 | 1.12 | 1.19 | **1.25** | 1.25 | 1.23 | 0.95 | 0.88 | 1.10 |
| Up-day volume, last 10 days ÷ 50-day mean | 0.99 | 1.02 | 1.01 | 1.02 | 1.04 | 1.03 | 1.14 | 1.18 | 1.12 | 0.97 | 1.02 |
| Volume z-score | 0.11 | 0.13 | 0.16 | 0.30 | 0.59 | **0.87** | 0.74 | −0.02 | −0.09 | −0.21 | 0.15 |
| Chaikin money flow (20d) | −0.02 | −0.04 | −0.06 | −0.08 | −0.12 | **−0.15** | −0.11 | −0.05 | 0.00 | 0.17 | −0.07 |
| 20-day return vs sector | −1% | −3% | −4% | −5% | −7% | **−9%** | −7% | −4% | −1% | +11% | −6% |
| 10d / 60d realized volatility | 0.96 | 1.01 | 1.00 | 1.02 | 1.07 | 1.10 | 1.19 | 1.25 | 1.00 | 0.86 | 1.02 |

**Answer: no.** On average, selling volume *rises* into the low, a climax rather than drying up, and
falls only *after* the low. Every buying-pressure measure is at its worst on the day of the low. The
causal tests agree:
- Simple down-volume-contraction rules inside the setup (`B_h5_dvchg_*`, `dvslope`, `dvrel10`) have
  Train monthly `alpha_dd` between 0% and +0.7% and are negative in Validation.

The exception is §4: contraction *while price is still falling hard*.

**(2) Does upside volume increase while the stock is still below its MAs?** It does happen; up-volume
rises right after lows. But as a signal it does not pay. Monthly `alpha_dd` at 60 days was −0.6% to
+0.2% in Train and −1.2% to −2.7% in Validation, with Validation t as low as −2.0.

**(3) Does relative strength improve before absolute momentum?** In Train, yes: "relative-strength
line at a 20-day high while price is not" gave +1.1% (t 1.1). In Validation it reversed to −3.0% to
−4.1% (t −1.4 to −2.2). Not stable. (Agent C covers relative strength in depth.)

**(4) Does volatility contraction after a selling climax predict returns?** Climax = a down day on at
least 2.5× volume, with a true range of at least 2 ATR (average true range, a measure of a typical
day's move), below SMA20.
- Buying the climax day: −1.0% in Train, +1.8% in Validation.
- Buying 5–30 days later, if the climax low held and volatility fell: −0.8% to −3.2% in Train,
  −2.5% to +0.2% in Validation.

**No.**

**(5) Failed breakdowns vs MA crossovers.** Inside the setup:

| | 60-day failed breakdown | 20-day failed breakdown | Cross above SMA20 | Cross above SMA50 | 50-day breakout | Higher low + swing-high break |
|---|---|---|---|---|---|---|
| Train | +0.9% (t 1.2) | +0.7% | −1.1% | −0.8% | **−2.7% (t −2.9)** | **−2.2% (t −2.3)** |
| Validation | −1.6% | −0.7% | −1.7% | −2.0% | −1.8% | −2.8% |

Failed breakdowns rank above MA crosses, and both rank above breakouts. The ordering is
"the earlier, the better". But no version has positive `alpha_dd` in Validation.

**(7) Do combinations beat single features?** Counting clues does not help. "≥2 of 5 clues" gave
+0.8% / +0.3%; "≥3 of 5" gave +0.9% / +0.2%; "no clues at all" gave +0.4% / −0.6%. The clues were
down-volume shrinking, A/D divergence, beating the sector, up-volume rising, and A/D higher at a lower
low.

Only pairs that *include* the quiet-decline condition do better, for example the quiet decline with
range compression (F2 below). So the volume-contraction condition carries the effect, not the count.

**(8) Are these more predictive when the market is weak?** Yes, for every bottom-type entry. Using
signal-weighted 60-day `alpha_dd`:
- The naive setup gives +3.2% when SPY is below its 200-day average, against −0.3% above it (Train).
- In Validation, +2.9% against −1.5%.
- High-VIX regimes are best throughout; the low-VIX tercile is negative for every model.

F1 holds up in both market regimes in Train (+2.2% / +1.1%) and in Validation (+3.6% / +1.3%).
At 120 days its edge is concentrated in weak markets (§6).

---

## 4. The one finding worth carrying forward: the quiet decline

**Definition.** All four conditions are known at the close of day t:
- the stock closes at least 15% below its 252-day closing high;
- it is below its 50-day SMA;
- it is at least 8% below its 20-day closing high, so it is still falling;
- average volume on its *down* days over the last 20 sessions is at least 26% below the same average
  for the 20 sessions before. In numbers, `downvol_chg_20 < −0.3`, i.e. a log ratio below −0.3.

**Sensitivity (one-dimensional sweeps, monthly `alpha_dd` at 60 days):**

| Down-volume change threshold | > +0.2 (selling *heavier*) | none (all "near lows") | < 0 | < −0.1 | < −0.2 | **< −0.3** | < −0.4 |
|---|---|---|---|---|---|---|---|
| Train | +0.06% | +0.56% | +0.91% | +0.86% | +1.00% | **+1.84% (t 1.7)** | +2.64% (t 1.9) |
| Validation | −0.75% | −0.31% | +0.29% | +0.23% | +1.48% | **+2.10% (t 1.0)** | +1.12% |

| How far below the 20-day high (with < −0.2) | ≤ −5% | ≤ −8% | ≤ −12% | ≤ −15% |
|---|---|---|---|---|
| Train | +0.70% | +1.00% | +1.50% | +2.56% |
| Validation | −0.20% | +1.48% | +0.59% | +1.47% |

The Train results rise steadily along both dimensions. Validation is positive whenever the stock is
truly near its lows (≤ −8%).

**Is it the *selling* volume, or just "quiet"?**
- Total volume low (volume z-score < −0.5): +0.4% Train, −0.6% Validation. Weaker.
- Down-volume shrinking *and* up-volume rising: +0.9% / +1.6%.
- Down-volume shrinking with up-volume also falling: +1.3% / +0.9%.

The down-day component matters most.

**Is it beyond short-term reversal and depth?** Fama-MacBeth inside the near-low universe
(`results/B/fm_downvol_nearlow.csv`). The coefficient is per standard deviation of `downvol_chg_20`;
negative means more contraction gives higher alpha.

| Controls | None | Reversal + depth + volatility (5) | + volume level, ATR%, liquidity, beta (9) |
|---|---|---|---|
| Train | +0.08% (t 0.2) | −0.64% (t −1.5) | −0.29% (t −0.5) |
| Validation | −0.11% (t −0.2) | −1.71% (t −2.1) | −1.07% (t −1.0) |

The relationship is not linear: it lives in the strong-contraction tail, which threshold rules catch
and linear regressions dilute. Part of it overlaps with the stock's overall volume level. This is
supporting but not conclusive evidence.

**Market behaviour that would explain it, and why it might persist.** A decline that continues on
shrinking down-day volume means each further drop is happening with fewer shares changing hands:
- Forced or motivated sellers have mostly finished.
- The price is drifting lower for lack of bids, not under fresh selling.

When attention and buyers return, there is little supply overhead. A decline on *rising* volume
means active, possibly informed, selling that tends to continue. This is the Wyckoff "effort vs
result" idea (sellers' effort falling while the price still slides), and it matches the
volume–return literature (low-volume price moves reverse more than high-volume ones).

It could persist for three reasons:
- It requires buying a stock that is still falling and looks neglected. Career risk and
  "falling knife" aversion keep many investors out.
- Capacity is small.
- The edge is a few percent over 2–6 months, with large interim drawdowns: MAE −15% at 60 days.

---

## 5. H17 — early vs confirmed vs delayed on the same setups

**Episodes.** Each episode starts the first day a stock closes at least 20% below its 1-year high and
below SMA50, with at least 120 days between episode starts. There are 8,899 episodes; 5,982 complete
ones fall in Train or Validation. Each model enters at most once in the 120 days after the start
(definitions in `scripts/B_h17.py`).

**"Big winner"** = the stock rallied at least 50% from the episode's lowest close within the
following 250 days. This applies to 59% of Train episodes and 65% of Validation episodes, which is
itself a survivorship symptom.

**"Capture"** = (peak − our entry price) ÷ (peak − episode low), averaged over big winners. It counts
0 if the model never entered, or entered after the peak.

| Model (Train) | Fill rate | Median entry day | Entry vs eventual low | Big-winner capture | n | `alpha_dd` 60d (monthly, t) | `alpha_dd` 120d | Hit 60d | MAE 20d | MAE 60d | Too early |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NAIVE: buy day 1 | 100% | 0 | +10.8% | **0.73** | 4,437 | −0.2% (−0.2) | −1.3% | 0.64 | −8.1% | −12.9% | 0.12 |
| EARLY quiet decline | 54% | 32 | +14.9% | 0.43 | 2,363 | **+1.0% (+0.9)** | +0.2% | 0.62 | −9.6% | −15.1% | 0.15 |
| EARLY ≥2 clues | 72% | 17 | +14.3% | 0.51 | 3,152 | +0.9% (+0.8) | +0.6% | 0.62 | −9.6% | −14.9% | 0.12 |
| EARLY oversold (RSI2 < 10) | 96% | 0 | +13.0% | 0.68 | 4,233 | +0.3% (+0.3) | −0.7% | 0.63 | −8.5% | −13.5% | 0.12 |
| EARLY relative-strength line | 44% | 26 | +12.9% | 0.29 | 1,927 | +1.3% (+1.3) | −0.4% | 0.64 | −9.3% | −14.0% | 0.13 |
| CONFIRMED structure | 86% | 45 | +21.3% | 0.55 | 3,736 | −1.1% (−1.2) | −1.4% | 0.60 | −7.5% | −12.4% | 0.09 |
| CONFIRMED-lite failed breakdown | 86% | 4 | +11.9% | 0.58 | 3,773 | +1.3% (+1.3) | +1.9% | 0.63 | −8.8% | −13.6% | 0.12 |
| DELAYED cross above SMA50 | 100% | 19 | +15.8% | 0.70 | 4,394 | −0.9% (−1.0) | −1.9% | 0.61 | −7.6% | −12.8% | 0.09 |
| DELAYED 50-day breakout | 85% | 50 | +22.5% | 0.55 | 3,718 | −1.1% (−1.4) | −1.3% | 0.61 | −7.0% | −11.6% | 0.08 |

| Model (Validation) | Fill | Entry vs low | Capture | n | `alpha_dd` 60d (t) | `alpha_dd` 120d | Hit 60d | MAE 20d | Too early |
|---|---|---|---|---|---|---|---|---|---|
| NAIVE | 100% | +13.7% | 0.74 | 1,545 | −1.8% (−1.2) | −2.2% | 0.69 | −12.2% | 0.23 |
| EARLY quiet decline | 46% | +16.0% | 0.40 | 696 | **+1.1% (+0.5)** | **+1.7%** | 0.78 | −7.5% | 0.19 |
| EARLY ≥2 clues | 74% | +15.3% | 0.62 | 1,124 | +0.4% (+0.2) | +1.4% | 0.78 | −13.0% | 0.34 |
| EARLY oversold | 97% | +13.5% | 0.73 | 1,495 | −1.7% (−1.2) | −1.6% | 0.70 | −12.0% | 0.22 |
| EARLY relative-strength line | 44% | +14.1% | 0.34 | 668 | −4.5% (−2.1) | −3.4% | 0.78 | −10.7% | 0.29 |
| CONFIRMED structure | 88% | +25.8% | 0.57 | 1,354 | −1.7% (−1.0) | −0.9% | 0.67 | −7.1% | 0.14 |
| CONFIRMED-lite failed breakdown | 90% | +12.4% | 0.66 | 1,376 | −2.9% (−1.5) | −4.1% | 0.72 | −11.7% | 0.24 |
| DELAYED cross above SMA50 | 100% | +19.1% | 0.72 | 1,551 | −2.8% (−2.0) | −0.1% | 0.71 | −7.6% | 0.15 |
| DELAYED 50-day breakout | 91% | +27.6% | 0.58 | 1,431 | −2.7% (−1.4) | −1.6% | 0.65 | −6.9% | 0.08 |

**What H17 shows.**
- The trade-off is real and measurable:
  - Structural confirmation and breakouts enter 21–28% above the eventual low, against 11–16% for
    early entries.
  - Confirmed and delayed entries lose about 1–3% of 60-day `alpha_dd` against volume-based early
    entries.
  - Structural confirmation and breakouts capture 15–20 points less of the big winners. The SMA50
    cross, which fires early in the bounce, captures only about 3 points less.
  - In return, the worst drop along the way is about 2 points smaller (MAE 20d −7% vs −9.6%), and
    too-early outcomes are rarer (0.08–0.09 vs 0.12–0.15).
- "Early" alone is not enough. Early on *price only* (oversold) is no better than buying on day one.
  The two early models that use *volume* (quiet decline, ≥2 clues) are the only H17 models positive
  in both periods.
- The trade-off for early models is fill rate. The quiet-decline model fires in only about half of
  the episodes, so its *overall* capture of big winners (0.43) is low. When it does fire, it captures
  0.71 in Train and 0.77 in Validation, as much as buying on day one.
- Market weakness (`results/B/h17_regimes.csv`): every model does better when SPY is below its
  200-day average. The quiet-decline model is the only one positive in both SPY regimes in both
  periods: Train +1.3% / +1.4%, Validation +3.1% / +0.8%, signal-weighted.

---

## 6. Finalists (at most 3; all are versions of one idea, so treat them as ONE family in the Reality Check)

All conditions use panel features at the close of day t. Entry at the open of t+1. Harness defaults:
20-day de-duplication, 0.2% cost.

- **B_F1_quiet_decline (primary)**:
  `dd_252 <= -0.15 AND dist_sma50_atr < 0 AND dd_20 <= -0.08 AND downvol_chg_20 < -0.3`
  (registry id `B_h5_dvchg-0.3_nearlow`).
- **B_F2_quiet_decline_tight**:
  `dd_252 <= -0.15 AND dist_sma50_atr < 0 AND dd_20 <= -0.08 AND downvol_chg_20 < -0.2 AND tr_ratio_10_60 < 0.9`,
  where `tr_ratio_10_60` = 10-day mean true range ÷ 60-day mean true range
  (true range = max(H−L, |H−C₋₁|, |L−C₋₁|), from `scripts/B_common.py::_custom_one`; registry id
  `B_combo_dvchg_quiet_tr`). Caution: its Validation edge is concentrated in a few months. The
  signal-weighted 60-day `alpha_dd` is only +0.6% against a monthly +3.8%; 2020 alone gives +8%.
- **B_F3_quiet_decline_broad** (moderate drawdowns included, which matters for survivorship):
  `dd_252 <= -0.10 AND dist_sma50_atr < 0 AND dd_20 <= -0.08 AND downvol_chg_20 < -0.2`
  (registry id `B_h5_dvchg-0.2_nearlow_dd252le-0.1`).

Rerun: `python -m research.buy_timing.scripts.B_robust` builds the exact masks in
`finalist_masks()`. `B_custom.parquet` is built by `python -m research.buy_timing.scripts.B_common`.

### 6a. Train and Validation tables

Notes for both tables:
- `alpha_dd` is shown as "signal-weighted mean / monthly mean (Newey-West t on the monthly series)".
- Excess vs SPY and vs the sector is net of cost for the stock but not for the ETF.
- MAE and MFE are the average worst and best excursion within the horizon (maximum adverse and
  maximum favourable excursion).
- The median time-to-positive is 1 day for every signal, so it is not informative (the entry day's
  own close counts).

**Train (2001-10 → 2016)**

| Signal | h | n | `alpha` (t) | `alpha_dd` | vs SPY | vs sector | Hit | MAE | MFE | Too early |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 quiet decline | 20 | 3,470 | +1.98% (4.0) | +0.50% / +1.31% (2.1) | +1.13% | +1.17% | 0.57 | −9.7% | 12.2% | 0.15 |
| F1 | 60 | 3,470 | +5.30% (4.1) | +1.76% / +1.84% (1.7) | +4.76% | +4.62% | 0.63 | −15.2% | 22.8% | |
| F1 | 120 | 3,470 | +10.96% (3.1) | +3.37% / +1.67% (0.8) | +9.93% | +9.57% | 0.68 | −18.7% | 35.7% | |
| F2 tight | 20 | 3,203 | +2.31% (3.7) | +0.67% / +1.42% (1.8) | +1.47% | +1.55% | 0.57 | −9.8% | 12.5% | 0.16 |
| F2 | 60 | 3,203 | +5.81% (3.7) | +1.77% / +1.57% (1.2) | +5.21% | +5.08% | 0.63 | −15.6% | 23.6% | |
| F2 | 120 | 3,203 | +12.15% (3.0) | +3.38% / +2.04% (0.8) | +10.75% | +10.27% | 0.70 | −18.9% | 37.2% | |
| F3 broad | 20 | 5,872 | +1.62% (4.3) | +0.53% / +0.92% (2.1) | +0.86% | +0.89% | 0.57 | −8.9% | 11.2% | 0.13 |
| F3 | 60 | 5,872 | +4.10% (3.6) | +1.49% / +1.10% (1.2) | +3.77% | +3.61% | 0.63 | −14.1% | 20.6% | |
| F3 | 120 | 5,872 | +8.56% (2.7) | +2.79% / +0.49% (0.3) | +8.07% | +7.67% | 0.68 | −17.5% | 32.1% | |
| Same setup, no volume condition | 60 | 15,362 | +4.58% (4.3) | +1.24% / +0.56% (0.7) | +3.43% | +3.17% | 0.62 | −14.1% | 20.1% | 0.13 |
| Same setup, selling volume rising | 60 | 8,222 | +4.88% (4.3) | +1.36% / +0.06% (0.1) | +3.45% | +3.06% | 0.62 | −14.3% | 19.8% | 0.13 |
| Champion Buy | 60 | 21,568 | −1.14% (−2.2) | +0.26% / +0.40% (0.7) | +1.17% | +1.26% | 0.62 | −9.4% | 12.2% | 0.05 |
| Buy every day | 60 | 76,965 | +0.03% (0.2) | −0.00% / +0.12% (0.2) | +1.92% | +1.78% | 0.62 | −10.1% | 13.4% | 0.07 |
| 15% decline from 60-day high | 60 | 10,540 | +2.36% (2.7) | +0.46% / +0.75% (0.9) | +2.57% | +2.35% | 0.62 | −13.6% | 18.1% | 0.12 |
| Cross above SMA50 | 60 | 28,298 | +0.36% (0.4) | +0.04% / −0.06% (−0.1) | +1.90% | +1.70% | 0.63 | −9.9% | 13.2% | 0.06 |
| Confirmed reversal (baseline) | 60 | 12,114 | +1.55% (0.9) | −1.18% / −1.89% (−2.3) | +2.40% | +2.41% | 0.61 | −12.7% | 17.6% | 0.10 |

**Validation (2017 → 2021-06)**

| Signal | h | n | `alpha` (t) | `alpha_dd` | vs SPY | vs sector | Hit | MAE | MFE | Too early |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 quiet decline | 20 | 926 | +5.24% (2.2) | +2.59% / +1.73% (1.2) | +3.15% | +2.96% | 0.69 | −7.6% | 13.7% | 0.18 |
| F1 | 60 | 926 | +8.21% (2.8) | +2.24% / +2.10% (1.0) | +4.81% | +4.97% | 0.77 | −10.2% | 25.8% | |
| F1 | 120 | 926 | +11.47% (3.1) | +3.74% / +3.97% (1.4) | +10.15% | +9.64% | 0.79 | −12.8% | 40.5% | |
| F2 tight | 20 | 780 | +6.05% (3.0) | +2.68% / +1.93% (1.8) | +3.19% | +3.02% | 0.73 | −6.6% | 14.6% | 0.15 |
| F2 | 60 | 780 | +7.79% (3.5) | +0.61% / +3.83% (1.7) | +4.33% | +4.71% | 0.77 | −9.4% | 26.9% | |
| F2 | 120 | 780 | +11.15% (5.2) | +2.32% / +9.71% (2.7) | +11.17% | +10.79% | 0.81 | −12.7% | 42.9% | |
| F3 broad | 20 | 1,593 | +3.84% (1.5) | +1.82% / +0.69% (0.6) | +2.13% | +1.97% | 0.66 | −7.3% | 12.6% | 0.15 |
| F3 | 60 | 1,593 | +7.00% (2.3) | +2.28% / +1.08% (0.7) | +3.94% | +4.09% | 0.75 | −10.0% | 23.5% | |
| F3 | 120 | 1,593 | +9.29% (3.6) | +3.26% / +3.02% (1.8) | +8.01% | +7.61% | 0.77 | −12.9% | 36.8% | |
| Same setup, no volume condition | 60 | 4,754 | +5.85% (2.3) | +1.01% / −0.31% (−0.2) | +2.52% | +2.77% | 0.69 | −12.6% | 21.4% | 0.16 |
| Same setup, selling volume rising | 60 | 2,814 | +5.62% (2.5) | +0.97% / −0.75% (−0.5) | +1.99% | +2.36% | 0.69 | −13.9% | 21.0% | 0.18 |
| Champion Buy | 60 | 7,634 | −1.59% (−0.9) | +0.24% / +1.09% (1.0) | +0.69% | +0.86% | 0.63 | −10.2% | 13.0% | 0.07 |
| Buy every day | 60 | 24,378 | −0.02% (−0.1) | −0.12% / −0.21% (−0.2) | +0.88% | +1.03% | 0.64 | −9.7% | 13.9% | 0.06 |
| 15% decline from 60-day high | 60 | 3,166 | +3.22% (1.4) | +0.24% / −0.70% (−0.4) | +1.41% | +1.89% | 0.67 | −13.4% | 18.0% | 0.16 |
| Cross above SMA50 | 60 | 8,878 | +0.43% (−0.3) | −0.18% / −0.97% (−0.8) | +0.47% | +0.76% | 0.64 | −9.5% | 13.6% | 0.07 |
| Confirmed reversal (baseline) | 60 | 3,867 | +3.69% (0.7) | −0.51% / −2.32% (−1.5) | +1.07% | +1.34% | 0.68 | −10.5% | 18.3% | 0.12 |

Full 20/60/120 tables for every comparison: `results/B/final_tables.csv` and `final_summary.csv`.
SMA20 cross and the 5% and 10% declines are there too.

### 6b. Year by year (F1, monthly `alpha_dd` at 60 days; `results/B/finalists_by_year.csv`)

| Year | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | +12.5 | +7.3 | +1.6 | +1.2 | −2.4 | +1.4 | −1.7 | +5.1 | −1.7 | −0.9 | +3.0 | +8.6 | −0.2 | 0.0 | +1.0 | +5.5 | +1.6 | +2.2 | −1.6 |
| Setup, no volume condition | +7.0 | +3.2 | −0.6 | +0.3 | −1.3 | +0.6 | −0.4 | +3.4 | −0.1 | −2.6 | −0.2 | +2.2 | +0.5 | +0.3 | +0.6 | +0.4 | −1.0 | 0.0 | −1.8 |

All values in %. F1 is positive in 12 of 19 years and beats its own setup without the volume
condition in 14 of 19. It is weak in falling markets (2008, 2010–11) and best in early recoveries
(2002–03, 2009, 2013).

### 6c. Regimes (`results/B/finalists_regimes.csv`, signal-weighted `alpha_dd`)

| F1 | SPY > 200d | SPY < 200d | VIX low | VIX mid | VIX high |
|---|---|---|---|---|---|
| Train 60d | +1.1% | +2.2% (t 2.0) | −0.1% | −0.4% | +2.9% (t 1.9) |
| Validation 60d | +1.3% | +3.6% | −1.2% | +2.4% | +3.2% (t 1.8) |
| Train 120d | −0.2% | +5.9% (t 1.5) | −0.4% | −1.0% | +5.6% |
| Validation 120d | +6.6% | −0.4% | +0.4% | +1.6% | +5.2% (t 2.6) |

The edge sits mainly in high-VIX regimes. When VIX is in its lowest tercile, F1 adds nothing.

### 6d. Survivorship stress test

`results/B/finalists_depth_survivorship.csv` and `etf_check.csv`.

| 60-day `alpha_dd` (signal-weighted; t on the monthly series) | Train | Validation | 120d Train / Validation |
|---|---|---|---|
| F1, all | +1.76% | +2.24% | +3.4% / +3.7% |
| **F1 without rows where `dd_252` ≤ −50%** | **+1.53% (t 1.8)** | **+3.20% (t 1.0)** | +3.4% / +3.9% |
| F1, drawdown −15% to −30% | +2.10% (1.3) | +3.59% (1.3) | +4.2% / +4.3% |
| F1, drawdown −30% to −50% | +0.78% (0.8) | +2.90% (1.5) | +2.7% / +3.5% |
| F1, drawdown below −50% | +2.27% (−0.1) | **−6.99%** (n 94) | +2.3% / −0.1% |
| F3 without ≤ −50% | +1.48% (1.5) | +2.91% (0.9) | +2.9% / +3.4% |
| F3, drawdown −10% to −15% | +2.06% (1.7) | +3.50% (1.2) | +2.4% / +4.6% |
| F2 without ≤ −50% | +1.46% (1.1) | +1.85% (1.9) | +3.0% / +2.4% |

Good news: the edge is *not* driven by the deepest, most survivor-biased crashes. It holds in
moderate drawdowns, and it is negative for the deepest ones in Validation.

**ETFs** (SPY, QQQ, IWM and 9 SPDR sectors; no survivorship). An ETF's own 252-day and 20-day
drawdowns are about half a stock's, so the thresholds were also halved: `dd_252 ≤ −7.5%`,
`dd_20 ≤ −4%`. Same-thresholds versions are in the CSV. Samples are small, there are no t-statistics,
and the result is directional only.

| ETF, 60-day `alpha_dd` (120d) | Train n | Train | Validation n | Validation |
|---|---|---|---|---|
| Quiet decline (half-scale) | 114 | +1.40% (+3.4%) | 31 | +2.36% (+2.8%) |
| Same setup, no volume condition | 556 | +0.59% (+0.8%) | 154 | −0.12% (+0.9%) |
| Same setup, selling rising | 296 | +0.44% (−0.3%) | 98 | −0.79% (+2.0%) |

The ordering (quiet > no condition > loud) holds on ETFs at 60 days in both periods.

### 6e. Portfolio simulation

`bt.portfolio_sim`: hold 60 days, 20 slots, idle cash in SPY, 0.1% cost per side. Results are in
`results/B/finalists_portfolio.csv`.

| | Train CAGR | vs SPY | Sharpe | Max drawdown | Validation CAGR | vs SPY | Sharpe | Max drawdown |
|---|---|---|---|---|---|---|---|---|
| F1 quiet decline | 23.4% | +16.3 | 0.86 | −60% | 39.4% | +21.7 | 1.44 | −38% |
| F2 tight | 25.3% | +18.2 | 0.91 | −59% | 35.8% | +18.1 | 1.28 | −32% |
| F3 broad | 22.9% | +15.9 | 0.84 | −65% | 30.2% | +12.4 | 1.15 | −41% |
| Same setup, no volume condition | 20.4% | +13.4 | 0.77 | −69% | 25.7% | +8.0 | 1.03 | −32% |
| 15% decline baseline | 15.7% | +8.7 | 0.67 | −67% | 23.5% | +5.8 | 0.96 | −45% |
| Champion Buy | 14.7% | +7.6 | 0.73 | −53% | 21.1% | +3.4 | 0.98 | −37% |
| SPY | 7.0% | | 0.39 | −55% | 17.7% | | 0.88 | −34% |

**Do not read the absolute numbers as achievable.** Any dip-buying portfolio of *today's* S&P 500
survivors looks spectacular; even the plain setup earns +13%/yr over SPY. The meaningful comparison
is F1 against the same setup without the volume condition: about +3 points a year in Train and
+14 in Validation, at a similar or smaller drawdown. Drawdowns of 60–69% in 2008 make clear that
these are risky entries.

---

## 7. What failed, and why (as carefully as what worked)

- **H5 as originally stated** (selling volume contracts while the stock is under its 50-day average,
  *ahead of* the turn): fails. Selling volume peaks at the low, not before it. Plain contraction rules
  have zero `alpha_dd`. Contraction pays only while the price is still falling hard (§4).
- **H6 money-flow divergence**: fails in all 11 variants. This includes A/D higher at a confirmed
  lower low, which is a direct implementation of the textbook bullish divergence. Validation is
  negative in all but one variant (`B_h6_ll_addiv_gt0.1_fresh`, +1.2%, n = 359, negative in Train).

  Likely reason: CLV-based money flow from daily bars is mostly noise about *where in the day* the
  close fell. It is not a measure of who traded. Divergence also selects stocks whose price fell
  *faster* than their A/D line, and the FM screen shows such stocks do slightly worse.
- **H7 anchored-VWAP reclaim**: fails, −0.5% to −1.6% in Train and up to −3.1% in Validation. By the
  time the price closes above the volume-weighted average since the low, it has usually bounced
  10–15%. The entry is a form of confirmation and pays the confirmation penalty.
- **H8 base forming** (higher lows plus volatility contraction): fails clearly, every variant negative
  in Train (median −1.6%), and the worst family. A visible "orderly base" after a decline is crowded
  and already priced. Depth-matched peers that have not based yet do better. This is the H17 penalty
  again.
- **Experiments 2, 3 and 4**: see §3. The relative-strength turn (experiment 3) is the cautionary
  case: +1.1% in Train, −3% to −4% in Validation.
- **Breakouts and structural confirmation**: Train t of −2.3 to −2.9. This is the strongest *negative*
  result, and it agrees with the CIO's `confirmed_reversal` baseline (−1.9%, t −2.3) and with the
  postmortem's diagnosis of the champion.
- **Statistics**: across 92 variants, the best Train t on `alpha_dd` at 60 days is 1.94. With that
  many tries, the largest |t| expected under pure chance is around 2.5. **Nothing here passes a
  multiple-testing bar.** The quiet decline is carried forward because of its consistency:
  - it rises steadily across the sweeps;
  - it is positive in both periods;
  - it beats its own volume-reversed control;
  - it holds without the deepest drawdowns;
  - it points the same way on ETFs.

  Its size is not proof.

---

## 8. New hypotheses for the backlog

1. **B-N1 Effort vs result.** Volume per unit of price fall on down days (Σ down-volume ÷ |Σ down
   returns|) compared with its value at the start of the drawdown. This tests "sellers' effort
   falling while price slides" more directly than `downvol_chg_20`.
2. **B-N2 Quiet decline × market stress.** F1 only in the high-VIX tercile, or when SPY is below its
   200-day average. Regime results suggest the edge concentrates there (H11 overlap: Agent D).
3. **B-N3 Two-stage entry.** WATCHLIST on a quiet decline, then BUY on the first up day with volume
   above 1.5× normal within 10 days. Tests whether a minimal trigger cuts MAE without paying the full
   confirmation penalty.
4. **B-N4 Remove earnings drift.** Exclude quiet declines within 5 days after a gap of 5% or more
   (proxy) or after EDGAR 8-K Item 2.02 dates once collected. Post-earnings drift may be diluting the
   signal.
5. **B-N5 Real flow data.** FINRA daily short-sale volume (reachable) to test whether quiet declines
   coincide with falling short-selling: the "sellers exhausted" story with actual seller data. 13F
   changes to test "institutions accumulated" literally.
6. **B-N6 Confirmation penalty as a filter.** Use "is NOT yet confirmed" (no higher-low/swing-high
   break, still under SMA50) as a required condition for other teams' bottom signals, given that
   confirmation is consistently negative on `alpha_dd`.

---

## 9. Files

- `scripts/B_common.py`: custom causal features (swing highs, lower-low A/D and OBV divergence,
  up/down volume levels, selling climax, range ratio, breakouts, RS-line highs) and harness wrappers.
  Truncation-tested: rebuilding AAPL, MSFT and NVDA with data cut at 2009-03-09, 2015-08-24 and
  2020-03-23 reproduces every feature exactly. `lab_*` columns are look-ahead labels, used only in
  the event study and the capture measure.
- `scripts/B_eventstudy.py`: §3 (1), FM screen, quintiles.
- `scripts/B_rules.py`, `B_rules2.py`: all rule families.
- `scripts/B_h17.py`: episodes, the 9 entry models, capture.
- `scripts/B_robust.py`: finalists, comparisons, FM controls, year by year, regimes,
  depth/survivorship, ETFs, portfolio.
- `results/B/*.csv`: every table quoted above. `cache/B_custom.parquet`, `cache/B_h17_masks.npz`
  (git-ignored, rebuildable).
