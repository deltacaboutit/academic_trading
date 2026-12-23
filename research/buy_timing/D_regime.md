# D — Market regime: when does bottom-fishing have good odds, and when is it dangerous?

*Agent D (Market Regime researcher), 2026-12-12. Research only. No production file changed, nothing committed.
Test (2021-07 →) was not opened (`test_log.csv` unchanged).*

Scripts (all in `research/buy_timing/scripts/`): `D_build.py` (date-level regime table → `cache/D_dates.parquet`),
`D_common.py` (vehicles, buckets, scorer built on the harness), `D_stock_breakdown.py`, `D_market.py`,
`D_bias_sim.py`, `D_light.py`, `D_final.py`, `D_portfolio.py`. Output tables: `results/D/*.csv`.
Registry: 6 rows `D_*` in `registry.csv`, 157 variants/buckets in all.

---

## 0. Words used

- **Regime**: the kind of market on a given day (calm and rising, falling and scared, ...). Every regime label here
  is **causal**: it uses only data up to the close of that day. No hindsight bear-market dating is used.
- **Bottom candidate / vehicle**: a simple, generic "this stock looks like it might be bottoming" rule. I used
  generic ones on purpose, so the conclusions do not depend on any other agent's exact rule:
  - **V1** — the stock closes 15% or more below its 60-day high (first day it crosses the line).
  - **V2** — RSI(2) < 10 (a very short-term oversold reading) and the stock is more than 10% below its 60-day high.
  - **V3** — the "confirmed reversal" baseline: the stock is ≥ 15% below its 252-day high and closes above its prior 10-day high.
  - **V0** — buy every stock every day (de-duplicated every 20 days). The yardstick for "is it the regime or the signal?".
  - **CH** — the champion engine's Buy signal; plus the CIO baselines (5/10/15% declines, SMA20/50 crosses).
- **alpha**: our return minus a random entry in the same stock and calendar year.
- **alpha_dd** (the bar): our return minus the average of all stocks in the same year with the same 252-day drawdown depth.
- **alpha_fair** (my diagnostic, see §2): alpha_dd with its market part measured against the average day of the whole
  split instead of the same calendar year. It removes an artefact that flatters any signal concentrated in sell-offs.
- **alpha_dd_xspy**: the stock-versus-market part of alpha_dd only (our excess over SPY minus the excess over SPY of
  depth-matched stocks in the same year). ≈ 0 means the regime added nothing *specific to the bottom candidate*.
- **Breadth**: how many stocks take part in a move. `breadth_a50` = share of stocks above their 50-day average;
  `breadth_ad_10` = over the last 10 days, (advancing − declining stocks) ÷ stocks traded. −0.20 means that on average
  20% more stocks fell than rose each day for two weeks: a broad, indiscriminate selling washout.
- **Contango / inverted VIX term structure**: VIX ÷ VIX3M below 1 (normal, calm) / above 1 (stress).
- **Credit spread**: Moody's Baa corporate yield minus the 10-year Treasury (BAA10Y); it widens when lenders get scared.
- **t-statistic**: how many standard errors an average is from zero (Newey-West, monthly averages for stock signals,
  daily with lag = horizon for market series). |t| ≳ 2 is "probably not luck", but with few episodes even that is weak.
- **Episode**: a separate spell of a regime (days more than 20 trading days apart count as different episodes). Market
  regimes have few independent episodes; I report the count everywhere because it matters more than the number of days.

---

## 1. Summary (plain English)

1. **Regime matters a lot for the *result* of bottom-fishing, but almost all of it is market timing, not a better
   bottom.** In every regime bucket, the stock-versus-market part of alpha_dd (alpha_dd_xspy) is close to zero.
   When a washout regime makes V1/V2 look good, buying *any* stock (V0) or SPY looks just as good. The regime tells you
   *when the whole market is cheap*, not *which dipped stock to buy*.
2. **There is a robust GREEN state: broad selling washouts.** When `breadth_ad_10 < −0.20` (and the market is not in an
   entrenched downtrend), forward returns are clearly better than average — survivorship-free:
   SPY +3.2% more than an average day over the next 60 days in Train (t 3.4, 35 separate episodes) and +8.2% in
   Validation (t 2.9, 7 episodes). All nine full-history sector ETFs were better than average in both splits. The
   threshold sweep is monotone (deeper washout → better). For bottom candidates in GREEN: V2 alpha_dd +4.4% (t 2.5)
   Train / +3.3% (t 2.3) Validation at 60 days; V1 +3.9% (t 2.1) / +3.0% (t 2.8).
3. **I could not validate a RED state.** The best Train candidate ("SPY below its 200-day average for more than 60
   trading days" = an entrenched bear) gave V1 alpha_dd −6.4% (t −1.8) and SPY −3.3% (t −0.7) at 60 days, but it rests
   on ~4 episodes (2002-03 and 2008-09), Validation contains **zero** such days, and the day-count sweep is not
   monotone (beyond ~80 days below the average it flips positive: March 2009). One real effect inside RED: bottom
   candidates underperformed *other stocks* (alpha_dd_xspy −4.2%, t −4.7 for V1) — in long bear markets losers keep
   losing. Treat RED as a caution flag until Test (2022) checks it.
4. **H11 is partly confirmed, partly rejected.** Washed-out breadth and high VIX do coincide with better outcomes,
   but (a) the gain is market-wide, not bottom-specific, and (b) the *early* phase of a decline is **not** dangerous:
   the first 60 days after SPY's 252-day high with SPY ≥10% down were among the best entry windows (SPY +3.7% t 2.4 /
   +13.8% t 7.0 at 60 days, few episodes). The danger, if any, is the *entrenched* phase 3–6 months into a bear.
5. **H12 is rejected.** "Stress resolving" filters — credit spread off its 3-month high and narrowing, VIX term
   structure back in contango after an inversion — did not beat "stress still raging" states. Credit and curve
   buckets flip sign between Train and Validation. Waiting for the all-clear gives up the rebound.
6. **A measurement warning for the whole program (important).** alpha and alpha_dd compare a signal with the *same
   calendar year*. If a signal fires after the market has fallen *within* that year, the year's average includes the
   pre-crash days, so the signal looks good **even when the market is a pure random walk**. A shuffle simulation
   (§2) gives a free +1.5% to +4.0% at 60 days to "SPY below its 200-day average" / "SPY ≥ 20% down" states, and
   −1.3% to −2.0% to calm states. Any bottom signal that clusters in sell-offs inherits part of this. I report
   alpha_fair alongside alpha_dd to remove it; the GREEN result survives it.
7. **As a portfolio filter the light does not help.** Restricting V1/V2 to GREEN days leaves too few trades (4–8
   positions on average out of 20) and lowers return; dropping RED days lowered V2's Train return. The practical use
   is as a **capital-deployment / sizing signal** ("GREEN: deploy cash, buy more, into the market or into candidates"),
   not as a gate on individual stock signals.

---

## 2. The same-calendar-year benchmark artefact (read before the tables)

`fwd_base_h` and `fwd_dbase_h` average a stock's (or depth bucket's) forward returns over **every day of the same
calendar year**. Days *before* a crash have bad forward returns, and they sit in the same year as the days *after* the
crash. So a condition that is caused by a past fall (SPY down a lot, SPY below its 200-day average, breadth washed out)
is compared with a year average that is depressed by the very fall that caused it.

Test (`D_bias_sim.py`, `results/D/bias_sim_same_year_benchmark.csv`): shuffle SPY's daily returns 300 times (so the
true edge of any regime is exactly zero), rebuild the regimes and measure 60-day forward return minus (a) the same-year
mean and (b) the all-days mean.

| Regime (shuffled SPY, true edge = 0) | vs same-year mean | vs all-days mean |
|---|---|---|
| SPY above 200d | −1.3% | −0.1% |
| SPY below 200d, 1–20 days | +1.5% | +0.1% |
| SPY below 200d, 21–60 days | +2.5% | +0.1% |
| SPY below 200d, 61–120 days | +3.1% | +0.1% |
| SPY 252d drawdown < −20% | +4.0% | +1.0% |
| SPY 252d drawdown > −5% | −2.0% | −0.2% |

The depth bucket in alpha_dd controls this for the *stock's own* fall but not for the *market's* fall. Hence:

**alpha_fair** = alpha_dd_xspy + (SPY forward return − average SPY forward return over all days of the split).
It keeps the depth-matched stock-vs-market part of alpha_dd and measures the market part against the whole split
(≈ unbiased per the last column). Implemented in `D_common.extras()`/`score()`.

---

## 3. What I tried (variants)

| Block | What | Variants |
|---|---|---|
| H11 breakdown | 16 market-state variables × ~5 fixed buckets (+ sector breadth), 5 vehicles | ~85 buckets (descriptive) |
| H12 breakdown | Baa spread level, 20-day change, distance from 63-day high, credit state, VIX/VIX3M buckets, term state, 10y−2y curve | ~30 buckets |
| Light: GREEN | G01–G10 (breadth, VIX, SPY-trend candidates) + 5-point threshold sweep | 15 + 5 |
| Light: H12 filters | G12–G16 (credit peaked, contango after inversion, combos) | 5 |
| Light: RED | R01–R09 + 6-point day-count sweep | 9 + 6 |
| Market level | Same states on SPY, QQQ, IWM, 9 sector ETFs | (same states, no new selection) |

Bucket edges were fixed in advance at round numbers (e.g. breadth 20/40/60/80%, VIX 15/20/25/35), not fitted.

---

## 4. Regime breakdown (Train → Validation, 60 days, alpha_dd with t in brackets; n = signals)

Full tables: `results/D/stock_breakdown.csv` (all horizons, all metrics incl. alpha_fair, alpha_dd_xspy, market part).

| State | V1 decline 15% | V2 RSI2<10 & dd60<−10% | V3 confirmed reversal | V0 every day |
|---|---|---|---|---|
| All | +0.5 (0.9) → +0.2 (−0.4) | +1.1 (1.3) → +0.0 (−0.3) | −1.2 (−2.3) → −0.5 (−1.5) | −0.0 → −0.1 |
| breadth_a50 < 20% | +2.4 (1.4) → +2.7 (2.4) | +4.2 (2.5) → +4.5 (3.0) | +2.2 (0.6) → +4.4 (4.9) | +9.9 (2.6) → +6.9 (3.9) |
| breadth_a50 > 80% | −1.8 (−1.0) → −8.4 (−1.7) | −1.3 (−0.6) → −5.4 (−1.3) | −3.4 (−4.6) → −4.2 (−1.9) | −0.9 → −2.5 |
| breadth_ad_10 < −0.20 | +3.1 (2.2) → +3.0 (2.8) | +4.1 (2.6) → +3.3 (2.3) | +6.4 (1.9) → n<30 | +6.1 (3.1) → +5.4 (4.1) |
| VIX pct (252d) > 95% | +2.1 (4.2) → +0.4 (1.7) | +3.4 (7.7) → −1.0 (1.3) | +0.4 → +7.9 | +3.9 → +1.7 |
| VIX < 15 | −0.8 (−1.0) → −3.2 (−1.7) | −0.5 → −3.4 (−2.2) | −1.3 (−2.5) → −4.2 (−2.6) | −0.3 → −2.7 |
| SPY below 200d 1–20 days | +5.4 (3.3) → +3.5 (1.0) | +4.9 (3.6) → +4.6 (1.1) | +4.6 (3.1) → +5.2 (2.1) | +4.8 → +6.5 |
| SPY below 200d 61–120 days | −10.2 (−1.9) → none | −7.7 (−1.9) → none | −11.3 (−3.7) → none | −4.2 → none |
| Early decline (SPY ≤ −10%, ≤ 60d since high) | +0.7 → +1.7 (2.4) | +1.6 → +3.3 (3.9) | −2.6 → +1.5 | −3.9 → +10.2 |
| Credit "peaked" (H12) | −2.0 (−0.2) → +0.2 (0.6) | −0.7 → −0.6 | −4.3 (−1.2) → −3.4 (−1.3) | −2.1 → +1.2 |
| VIX term contango after inversion (H12) | −0.2 → +1.4 | +2.6 → +0.1 | −2.1 → +2.5 | +0.2 → +2.0 |
| Sector breadth (sector_a50) < 20% | +2.5 (1.1) → +2.3 (−0.9) | +3.4 (1.9) → +2.6 (−0.1) | −0.1 → +3.6 | +3.9 → +4.5 |

Reading it:
- **V0 moves as much as the bottom vehicles.** E.g. breadth_a50 < 20%: V0 +9.9%/+6.9%, V2 +4.2%/+4.5%. The regime
  effect is a property of the date, not of the bottom setup.
- **alpha_dd_xspy ≈ 0 in the washout states** (e.g. breadth_ad_10 < −0.2: V1 −0.5/−1.5, V2 +0.4/−0.5; GREEN 60d:
  V1 +0.5/−1.5, V2 +1.0/−0.5). Bottom candidates in washouts do about as well as other stocks of the same depth.
- **Calm, narrow-volatility markets look bad on alpha_dd** (breadth > 80%, VIX < 15), but much of that is the §2
  artefact (calm states get −1.3% to −2% for free); on alpha_fair the calm states are near zero in Train.
- **Sample-size warning.** Many Validation stress cells come from 2 episodes (2018-Q4 and 2020) that both rebounded
  fast. Monthly counts (`n_months`) of 4–9 are common in the stress buckets.

## 5. Market level (survivorship-free): is deploying cash better in some regimes?

`results/D/market_conditional.csv` (all states), `results/D/light_market.csv`. Forward return from the next open,
minus the average over all days of the same split, Newey-West t (lag = horizon).

Selected SPY rows, 60 days (Train → Validation), with day and episode counts:

| State | Train diff (t) | Val diff (t) | Train days/episodes | Val days/episodes |
|---|---|---|---|---|
| breadth_ad_10 < −0.20 | +3.0 (2.0) | +8.2 (2.9) | 224 / 40 | 40 / 7 |
| breadth_a50 10-day drop > 30 points | +3.8 (4.1) | +0.7 (0.4) | 195 / 40 | 48 / 11 |
| breadth_a50 < 20% | +0.5 (0.2) | +10.4 (2.5) | 209 / 19 | 54 / 4 |
| VIX 25–35 | +2.6 (1.5) | +6.4 (5.0) | 500 / 18 | 122 / 7 |
| VIX pct > 95% | −0.1 (−0.0) | +5.2 (1.4) | 228 / 18 | 65 / 4 |
| Early decline (≤ 60d since high, SPY ≤ −10%) | +3.7 (2.4) | +13.8 (7.0) | 32 / 3 | 56 / 3 |
| SPY below 200d 61–120 days | −13.2 (−3.1) | — | 149 / 4 | 0 |
| Credit spread low (≤ 3-yr median) | +3.0 (1.8) | −7.4 (−3.2) | 2166 / 6 | 579 / 5 |
| Credit elevated and widening | −2.2 (−0.9) | +6.9 (3.0) | 717 / 20 | 187 / 8 |
| VIX/VIX3M > 1.1 (deep inversion) | −8.1 (−1.9) | +6.9 (2.4) | 68 / 7 | 41 / 5 |

**Sector breadth on sector ETFs** (`market_sector_breadth.csv`, 9 SPDRs pooled): when a sector's own breadth is
below 20%, its ETF beat its average day by +1.3% (t 3.4) / +2.5% (t 2.7) at 20 days and +2.3% (t 2.0) / +10.2% (t 3.6)
at 120 days, Train / Validation. Sectors at 40–80% breadth were below average in both splits.

**The traffic light at market level** (60-day SPY forward return):

| Split | Light | Days (share) | Episodes | Mean 60d | vs all days (t) | Hit rate |
|---|---|---|---|---|---|---|
| Train | GREEN | 166 (4.5%) | 35 | +4.9% | +3.2% (3.4) | 77% |
| Train | YELLOW | 3,019 (82%) | — | +2.5% | — | 72% |
| Train | RED | 317 (8.6%) | 4 | −1.2% | −3.3% (−0.7) | 44% |
| Val | GREEN | 40 (4.0%) | 7 | +11.7% | +8.2% (2.9) | 83% |
| Val | YELLOW | 971 (96%) | — | +3.5% | — | 80% |
| Val | RED | 0 | 0 | — | — | — |

GREEN 60-day versus all days, Train / Validation: QQQ +4.1% / +11.2%, IWM +3.0% / +9.5%, sector-ETF average +3.4% /
+8.1%; every one of XLB XLE XLF XLI XLK XLP XLU XLV XLY positive in both splits (t 1.2–4.4). At 120 days the
Train edge fades (+2.2%, t 1.2) while Validation stays large (+12.9%, t 3.0); at 20 days +1.6% (t 2.5) / +1.7% (t 0.5).

---

## 6. The traffic light (finalist definitions — precise enough to rerun on Test)

All inputs are panel / `D_dates.parquet` columns known at the close of day *t*; act at the next open.

```
spy_days_below_200 = consecutive trading days (up to and including t) on which SPY's close < its 200-day SMA of
                     closes; 0 if SPY closed above it on t. (Built in scripts/D_build.py from price_data/SPY.parquet.)
breadth_ad_10      = panel column: sum over the last 10 days of (advancers − decliners) / sum of stocks with a return.

RED    : spy_days_below_200 > 60
GREEN  : not RED  and  breadth_ad_10 < -0.20
YELLOW : everything else  (n/a while either input is undefined)
```

Code: `scripts/D_final.py::light()`; per-date labels in `results/D/traffic_light_by_date.csv`.

How it was chosen (Train only): among G01–G10 the plain breadth washout (G02, ad_10 < −0.20) was the only candidate
that was positive with t ≈ 2 or better on SPY *and* on all three vehicles in Train; G03 (fast breadth collapse) had
the best SPY t but its vehicles were weaker, and it then failed Validation (I record this, but did not use Validation
to choose). RED: R02 ("61–120 days below") was strongest in Train, but its upper cap is hindsight-shaped (it exists to
exclude the March 2009 rally), so I chose the simpler R01 (> 60 days). The threshold −0.20 was fixed before the sweep;
the sweep (below) shows it is not a knife-edge.

### Finalist results: bottom vehicles by light state (alpha_dd / alpha_fair, t in brackets)

`results/D/light_stock.csv` (also hit, MAE/MFE, time-to-positive, "too early" share, excess vs SPY and sector).

| Vehicle | h | Split | All | GREEN | YELLOW | RED |
|---|---|---|---|---|---|---|
| V1 decline 15% | 20 | Train | +0.2 (2.0) / +0.3 | **+1.5 (2.2)** / +1.6 (2.4) n 1,731 | +1.0 / +1.2 | −3.9 (−0.4) |
| | 20 | Val | −1.0 / −0.7 | −2.4 (0.4) / −2.6 n 703 | −0.7 / −0.2 | — |
| | 60 | Train | +0.5 (0.9) / +0.9 | **+3.9 (2.1)** / +3.9 (2.3) | +1.5 / +2.1 | −6.4 (−1.8) / −6.1 |
| | 60 | Val | +0.2 (−0.4) / +1.7 | **+3.0 (2.8)** / +4.2 (1.8) | −0.5 / +0.9 | — |
| | 120 | Train | +0.2 / +1.1 | +3.1 (2.0) / +3.1 (1.1) | +0.9 / +1.9 | −5.1 (−1.4) |
| | 120 | Val | +1.8 / +4.0 | +2.6 (0.2) / +5.8 (0.5) | +1.5 / +3.5 | — |
| V2 RSI2 & dd60 | 20 | Train | +0.4 (2.8) / +0.5 | **+2.2 (3.3)** / +2.4 (3.4) n 2,939 | +0.7 / +1.0 | −2.4 (−0.3) |
| | 20 | Val | −0.2 / +0.2 | +0.6 (0.6) / +0.2 n 1,081 | −0.4 / +0.2 | — |
| | 60 | Train | +1.1 (1.3) / +1.3 | **+4.4 (2.5)** / +4.6 (2.9) | +1.3 / +1.9 | −2.6 (−0.9) / −4.3 |
| | 60 | Val | +0.0 (−0.3) / +1.4 | **+3.3 (2.3)** / +3.6 (1.3) | −0.7 / +0.9 | — |
| | 120 | Train | +1.0 / +1.9 | +4.0 (4.3) / +4.4 (1.9) | +0.4 / +1.6 | +1.3 (0.2) |
| | 120 | Val | +0.6 / +2.4 | +2.2 (−0.6) / +3.0 (−0.4) | +0.2 / +2.3 | — |
| V3 confirmed reversal | 60 | Train | −1.2 (−2.3) | +6.5 (1.7) n 95 | +0.2 | −6.3 (−2.6) |
| | 60 | Val | −0.5 (−1.5) | n < 30 | −0.6 | — |
| V0 every day | 60 | Train | −0.0 | +2.2 (2.9) / +1.6 (2.7) | +0.1 | −2.7 (−0.7) |
| | 60 | Val | −0.1 | +5.4 (4.1) / +6.5 (2.1) | −0.4 | — |
| Champion Buy | 60 | Train | +0.3 (0.7); alpha −1.1 (−2.2) | +3.5 (2.9) | +0.4 | −6.2 (−1.6) |
| | 60 | Val | +0.2 (1.0); alpha −1.6 | +1.5 (4.5) | +0.1 | — |

Other columns for GREEN V2 at 60 days (Train / Val): hit rate 72% / 70%; mean MAE −9.0% / −13.7%; MFE +17% / +19%;
excess vs SPY +2.2% / +0.9%; vs sector +1.9% / +1.7%; median time-to-positive 1 day; "too early" share (fell >10%
within 20 days but ended positive at 60) 9.8% / 18.4% (the Validation figure is Covid: you buy, it falls another
10–20%, and then it works). GREEN V1 Validation MAE −19.7%.

CIO baselines at 60 days (alpha_dd, Train → Val): 10% decline all +0.3 → −0.5, **GREEN +4.1 (2.3) → +0.3 (2.1)**;
15% decline (= V1) above; SMA50 cross all +0.0 → −0.2, GREEN +4.8 (3.5) → −1.0 (1.1, n 221); SMA20 cross GREEN
+3.8 → +2.9. Every baseline is improved by GREEN in Train; in Validation 4 of the 5 that have GREEN signals are (the SMA50 cross is not).

### Sensitivity (one-dimensional sweeps; `light_sensitivity_*.csv`)

| GREEN threshold on breadth_ad_10 | −0.10 | −0.15 | **−0.20** | −0.25 | −0.30 |
|---|---|---|---|---|---|
| SPY 60d vs all days, Train (t) | +2.3 (2.6) | +3.1 (3.5) | +3.2 (3.4) | +4.3 (4.0) | +5.5 (5.1) |
| SPY 60d vs all days, Val (t) | +4.0 (1.5) | +5.9 (1.9) | +8.2 (2.9) | +8.9 (4.7) | +8.2 (4.3) |
| V2 alpha_dd 60d, Train (t) | +3.4 (3.1) | +3.5 (3.0) | +4.4 (2.5) | +4.5 (3.7) | +3.2 (4.2) |
| V2 alpha_dd 60d, Val (t) | +2.0 (1.2) | +2.9 (1.9) | +3.3 (2.3) | +3.5 (0.9) | +2.5 (1.5) |
| GREEN days in Train | 503 | 295 | 166 | 79 | 36 |

Smooth and broadly monotone — a real gradient, not a lucky cut-off.

| RED: days below the 200d SMA > | 20 | 40 | **60** | 80 | 100 | 120 |
|---|---|---|---|---|---|---|
| SPY 60d vs all days, Train (t) | −2.6 (−0.7) | −3.7 (−0.9) | −3.3 (−0.7) | +0.2 (0.1) | +3.5 (0.8) | +5.7 (1.2) |
| SPY 60d, Val | +10.3 (6.6) | +11.4 (8.8) | no days | — | — | — |
| V2 alpha_dd 60d, Train | +0.6 | −1.3 | −2.6 | −1.0 | +0.8 | +2.2 |

Not monotone, flips sign, and the short-count versions are strongly *positive* in Validation (2018-Q4, 2020).
**RED is not a reliable rule.**

---

## 7. Portfolio simulation (`results/D/portfolio_sim.csv`)

`bt.portfolio_sim`, hold 60 days, 20 slots, idle cash in SPY, 0.1% per side. CAGR (excess over SPY), Sharpe, max DD.

| Vehicle | Filter | Train CAGR (excess) | Train Sharpe / MaxDD | Val CAGR (excess) | Val Sharpe / MaxDD | Avg positions |
|---|---|---|---|---|---|---|
| V1 decline 15% | all | 15.7% (+8.7) | 0.67 / −67% | 23.5% (+5.8) | 0.96 / −45% | 19 |
| | not RED | 16.9% (+9.9) | 0.71 / −62% | 19.9% (+2.2) | 0.81 / −48% | 18 |
| | GREEN only | 9.4% (+2.4) | 0.46 / −50% | 19.3% (+1.6) | 0.84 / −44% | 7 / 4 |
| V2 RSI2 & dd60 | all | 22.3% (+15.2) | 0.90 / −50% | 35.8% (+18.1) | 1.41 / −36% | 19 |
| | not RED | 19.2% (+12.1) | 0.80 / −58% | 34.1% (+16.4) | 1.30 / −39% | 18 |
| | GREEN only | 12.1% (+5.1) | 0.57 / −55% | 19.5% (+1.8) | 0.87 / −39% | 8 / 4 |
| V3 confirmed reversal | all | 13.8% (+6.7) | 0.63 / −53% | 17.5% (−0.2) | 0.77 / −44% | 18 |

SPY: 7.0% Train, 17.7% Validation. The raw portfolio numbers are survivor-inflated (today's S&P 500, every crash
recovered) and should not be read as achievable. The point here is the *comparison*: gating trades by the light makes
the portfolio worse, because GREEN is rare (4–5% of days) and RED removes the cheap entries that recovered in 2009.

---

## 8. Survivorship stress test

1. **Drop rows with dd_252 ≤ −50%** (`universe = ex_dd252_le_-50` in `light_stock.csv`). GREEN barely moves:
   V2 60d alpha_dd +4.4 (2.5) / +3.1 (2.2), V1 +3.9 (2.3) / +2.9 (2.9), V0 +2.1 (2.7) / +4.1 (3.7). RED shrinks a
   little (V1 −5.0, V2 −3.5): part of the RED damage came from the deepest names.
2. **ETFs (no survivorship at all)**: §5. GREEN works on SPY, QQQ, IWM and every sector SPDR in both splits. This is
   the strongest evidence in the report and the reason I trust GREEN more than any stock-level number.
3. **Breadth itself is survivor-biased** (only today's members), so historical washouts are understated, not
   overstated. A real-time breadth series would show *more* washout days; the threshold might need recalibrating on
   exchange breadth.

---

## 9. Why it might work, and why it might persist

- **GREEN (broad washout).** When 20% more stocks fall than rise for two weeks, the selling is indiscriminate: margin
  calls, redemptions, de-risking, volatility-targeting funds cutting exposure. Prices are pushed below what patient
  buyers pay, and the market-wide risk premium is temporarily high. Liquidity providers demand a discount to absorb
  it. This is a compensation for bearing risk when others cannot (the GREEN MAE is large: −9% to −20%), which is why
  it can persist: most investors cannot or will not buy then.
- **Why the regime does not pick better bottoms.** In a washout everything falls together; the selling is not
  stock-specific, so the rebound is not stock-specific either. Dipped stocks rebound roughly with their depth peers.
- **RED (entrenched bear).** In long bear markets fundamentals deteriorate and losers keep losing (momentum). That
  fits the stock-relative underperformance inside RED (V1 alpha_dd_xspy −4.2%, t −4.7), but with 2 independent bear
  markets in Train I cannot separate a mechanism from two histories.
- **H12 rejected.** By the time credit spreads have peaked and VIX term structure is back in contango, most of the
  rebound is already in prices (the best days cluster right at peak stress, consistent with `research/team/07`).

---

## 10. What failed and why

- **H12 "stress resolving" filters (G12–G16)**: credit peaked → V1 alpha_dd −2.0% Train; contango-after-inversion → ≈0.
  Washout + credit not widening (G14) was +4.2% alpha_fair in Train but negative in Validation (7 days). Washout +
  contango (G15) looks great in Train but has 4 Validation days. Not usable.
- **Credit spread and curve levels**: sign flips between splits (low spread +3.0% Train, −7.4% Val for SPY at 60d).
  These are slow variables with 1–3 cycles per split; any "level" rule is fitting a handful of cycles.
- **VIX percentile > 95%**: strong on stock alpha_dd in Train (V2 t 7.7) but zero on SPY in Train — the stock number was
  mostly the §2 artefact; alpha_fair ≈ 0.
- **Fast breadth collapse (a50 down > 30 points in 10 days)**: best Train SPY t (4.1), ~0 in Validation.
- **"Early bear phase is dangerous" (H11 part)**: the opposite in both splits for SPY. Few episodes, but no support.
- **RED rules**: see §6. Validation has no RED days, and the parameter sweep is unstable.
- **V3 (confirmed reversal)** almost never fires in GREEN (95 signals): a breakout above the 10-day high is the
  opposite of a washout. Its Train RED result (−6.3%, t −2.6) is the strongest RED number but also Train-only.

---

## 11. Recommendations for the program

1. **Use GREEN as a deployment/sizing signal, not a gate.** On GREEN days, put idle cash to work (SPY / sector ETFs /
   the day's bottom candidates) and size bottom-fishing positions up; on other days keep the stock-level rules
   unchanged. Do not block YELLOW signals.
2. **Treat RED as information only** ("entrenched bear: dipped stocks have tended to keep lagging their peers") until
   Test shows something. Test contains two RED spells (2022-07/08 and 2022-11, from the label file) — a real
   out-of-sample check for the Alpha Detective.
3. **Report alpha_fair (or an all-days market benchmark) next to alpha_dd for every finalist** whose signals cluster in
   sell-offs. Otherwise part of the "alpha" of every capitulation rule is the same-year artefact in §2.
4. Any stock-level bottom rule should be judged **within** regime (vs V0 in the same regime), because a rule that just
   fires more often in washouts will look good for a reason that has nothing to do with the stock.

## 12. Finalists for the Alpha Detective (Test)

1. **D1 — Market deployment on GREEN.** Signal: GREEN per §6. Measure SPY, QQQ, IWM and the 9 sector SPDRs: forward
   20/60/120-day return (next open → close t+h) minus the all-days mean of the Test period; NW t lag = h. Prediction:
   positive at 60 days.
2. **D2 — Bottom candidates in GREEN.** V2 (`rsi_2 < 10 & dd_60 < −0.10`) and V1 (`dd_60 ≤ −0.15` with previous-day
   `dd_60 > −0.15`), 20-day de-duplication, scored with `bt.evaluate` restricted to GREEN days; report alpha_dd and
   alpha_fair. Prediction: alpha_dd at 60 days > 0 and above the same vehicle on YELLOW days.
3. **D3 — RED as a caution flag.** Same vehicles on RED days (`spy_days_below_200 > 60`). Prediction (weak): alpha_dd and
   alpha_dd_xspy < 0 at 60 days.

## 13. New hypotheses for the backlog

- **H21 — Washout + relative strength.** In GREEN, buy the stocks that fell *least* (low downside capture), not the
  most dipped. The regime supplies the market timing; the stock choice should then come from resilience (links H9).
- **H22 — Washout sizing curve.** Scale exposure continuously with breadth_ad_10 (the sweep in §6 is monotone) instead
  of a binary light; test on ETFs first (no survivorship).
- **H23 — Momentum inside entrenched bears.** In RED, rank stock-level bottom candidates by 6–12-month relative
  strength; RED's stock-relative underperformance suggests the losers-keep-losing effect dominates there.
- **H24 — Sector washouts.** A sector ETF / its stocks when the *sector's* breadth is < 20% and the market's is not
  (an isolated sector flush). The pooled sector result (§5) was positive in both splits.
- **H25 — Benchmark fix.** Re-score all program finalists with an all-days (or rolling 252-day) benchmark for the
  market component, to strip the same-year artefact.

## 14. Limits

- Market regimes have very few independent episodes: Train has 2 bear markets and ~35 washout episodes; Validation is
  dominated by 2018-Q4 and 2020, which both recovered fast. Every regime conclusion is fragile in proportion.
- VIX3M starts 2007-12, so term-structure results cover only part of Train.
- `spy_days_below_200` starts counting in 2002-08 (200-day warm-up), so the 2002 bear's count is understated.
- Breadth is computed from today's survivors (understates historical washouts).
- Stock-level numbers carry survivorship bias; the ETF results do not.
