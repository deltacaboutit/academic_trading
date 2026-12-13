# F — Shocks: overreaction or real bad news? (Agent F, event-driven and behavioural finance)

Date: 2026-12-12. Train 2001-10 → 2016 and Validation 2017 → 2021-06 only. **Test was not touched**
(`test_log.csv` has no Agent F entry). Every number comes from the shared harness `lib/bt.py`
(next-open entry, 0.2% round-trip cost, signals from the same stock within 20 days collapsed into one,
120-day purge at split boundaries), except the ETF check in §7, which uses a small copy of the same rules.

Scripts: `scripts/F_build.py`, `F_lib.py`, `F_s1_events.py` … `F_s6_controls.py`, `F_final.py`, `F_etf.py`,
`F_ctrl_sim.py`, `F_registry.py`. Result files: `results/F_variants.csv` (every variant),
`F_post_shock_ic.csv`, `F_finalists*.csv`, `F_comparisons.csv`, `F_etf_check.csv`, `F_ctrl_portfolio.csv`.

## 0. Plain-English summary

* **What we asked.** After a stock takes a sudden hit, is the hit an over-reaction that will bounce back
  (so BUY), or real bad news that keeps pushing the price down (so WAIT)?
* **We have no earnings dates, earnings surprises, company guidance or analyst data** (see DATA_AUDIT.md).
  So a "shock" here is something we can see in prices: a one-day fall of 5% or more, or a gap-down at the
  open, usually on unusually heavy volume. That is a **proxy** for news, not the news itself.
* **Finding 1. Where the shock comes from matters most.**
  * When the stock falls **alone** (its sector and SPY are flat), the fall **keeps going**. For a gap-down
    on heavy volume, the stock trails similar stocks by about **2% over the next 60–120 trading days**
    (Train t ≈ −2.5; Validation the same size, t ≈ −1.6). This is the pattern researchers call
    *post-event drift*: the market takes a while to fully price bad company news.
  * When the stock falls **with its sector or the market**, the fall tends to **reverse**.
* **Finding 2. The "acceptance" signals do not work.** The CIO's hypothesis H15 says: if a stock does not
  make a new low after the shock (the market "accepts" the gap low), buy it. In our data that does **not**
  separate bounces from further drift. Neither does holding above the shock day's low, recovering half the
  drop, volume fading or relative strength coming back in the first 1–10 days. The correlations are below
  0.03 in Train, and some flip sign in Validation. **So there is no reliable "buy after you see
  acceptance" rule.** For stock-specific gap-downs the only practical rule is to **wait about 20–40
  trading days**. After that the drift is mostly over (§3).
* **Finding 3. Two things do help, but less than they first appear.**
  * **A strong stock hit in a broad sell-off.** The stock is in the top 30% of 12-month performers and
    falls 5% or more on a day when its sector or SPY is also down. It then beat similar stocks by
    **+1.5% at 60 days and +4.3% at 120 days in Train** (t 2.6 and 2.1). In Validation the figures were
    +7.4% and +11.3%, but half of those signals come from Covid 2020.
    * Much of this is simply **momentum**, the tendency of recent winners to keep winning. Buying top-30%
      stocks on *any* day already earns +0.6% / +1.4% on the same measure. Buying them on any 3% down day
      earns +1.0% / +2.5%.
    * So the part that comes from the shock itself is roughly **+0.5 to +1 point at 60 days** in Train.
  * As a portfolio, the simpler control (top-30% stocks bought on any ≥ 5% down day) made more money
    than the finalist: 18.7% vs 13.8% CAGR in Train (§8).
  * **A stock hit on a market-wide "panic day"** (10% or more of all stocks fall 4% or more), bought
    5 days later. It is positive in Validation but weak in Train (t 1.2). It does not pass the
    survivorship-free ETF check. It is a weak finalist.
* **Behavioural ideas that failed:**
  * extreme 5-day losses in normally calm stocks (positive in Train, negative in Validation);
  * a run of consecutive shocks (looked good but is just panic periods again, and fades by 120 days);
  * the stock closing strongly on the shock day.
* **Three finalists** (§9). Two are BUY rules: `F_WINNER_BROAD_SHOCK` (the strongest) and
  `F_PANIC_SHOCK_W5` (weak). One is a WAIT rule: `F_GAP_WAIT`, where we expect alpha_dd below zero.

Jargon used below:
* **alpha_dd** (the bar): our return minus the average return of all stocks in the same year that were
  equally far below their 1-year high.
* **alpha**: our return minus a random entry in the same stock and year.
* **t**: Newey-West t-statistic on monthly averages. About 2 or more is "probably not luck" *for a single
  test*. We ran about 300.
* **MAE**: the worst dip after entry.
* **too_early**: the share of signals that first fell more than 10% but were up at 60 days.

## 1. What a "shock" is (all definitions are known at the close of the signal day)

| Name | Definition on day d |
|---|---|
| S1 one-day drop | close-to-close return `ret_1 ≤ −5%` and volume z-score `vol_z50 ≥ 2` |
| S2 sigma drop | `ret_1 / σ ≤ −3`, where σ = the prior day's 60-day volatility (daily), plus `vol_z50 ≥ 2` and `ret_1 ≤ −3%` |
| S3 gap-down | open-gap `gap ≤ −3%`, `gap/σ ≤ −2.5`, `vol_z50 ≥ 2`, `ret_1 ≤ −3%` (an earnings-like gap) |
| stock-specific ("idio") | sector-ETF 1-day return > −1% **and** SPY 1-day return > −1% **and** stock minus sector ≤ −4% |
| market/sector-driven | sector-ETF 1-day return ≤ −2% (or, for the finalist, sector **or** SPY ≤ −1%: "broad") |
| panic day | ≥ X% of universe stocks (with data that day) have `ret_1 ≤ −4%` (X = 10% for the finalist; 245 Train days, 64 Validation days, concentrated in 2002, 2008–09, 2011, 2020) |
| prior 12-month strength | `rs252_pct` = the stock's cross-sectional percentile of `ret_252` on that day |

Post-shock behaviour, measured at the close of day d+k (k = 1, 3, 5, 10) using only days d … d+k:

| Feature | Meaning |
|---|---|
| held_low | no intraday Low below the shock day's Low (H15 "acceptance") |
| held_close | no close below the shock day's close |
| recov | share of the shock-day loss already won back |
| volfade | average volume since the shock ÷ shock-day volume |
| rv_norm | volatility since the shock ÷ pre-shock 60-day volatility |
| rs_post | stock return minus sector-ETF return since the shock close |
| n_newlow, undercut, above_mid | count of new lows, depth of any undercut, close above the shock day's mid-range |

## 2. Drift or reversal? Immediate entry after the shock (next open)

alpha_dd in %, with t-statistics in brackets. Tr = Train, Va = Validation.

| Shock type | n Tr / Va | 20 d Tr | 20 d Va | 60 d Tr | 60 d Va | 120 d Tr | 120 d Va |
|---|---|---|---|---|---|---|---|
| S1 all drops | 5371 / 1790 | −0.17 | −1.59 | +0.12 (−0.6) | +0.31 | −0.04 | +0.67 |
| S1 stock-specific | 2885 / 963 | −0.41 | −0.65 | −0.54 (−0.9) | −0.88 | −0.80 | −0.56 |
| S1 sector/market | 1659 / 647 | +0.78 (1.9) | −3.25 | +1.84 (0.8) | +2.29 (1.2) | +1.87 | +2.40 |
| S2 stock-specific | 2469 / 970 | −0.53 | −1.66 | −0.99 (−1.5) | −2.33 | −1.42 | −2.44 |
| **S3 gap-down stock-specific** | 1461 / 575 | **−0.71 (−2.0)** | −1.74 | **−2.01 (−2.5)** | **−2.58 (−1.6)** | **−2.31 (−2.4)** | −2.43 (−1.1) |
| S3 gap-down sector/market | 578 / 345 | +1.24 | −5.98 | +2.65 | +3.44 | +1.01 | −1.59 |

The 5- and 10-day figures are in `results/F_variants.csv`. For example, S3 stock-specific at 10 days is
−0.51% (t −2.1).

**Reading.** Stock-specific shocks drift down relative to equally-deep peers for about 120 days. Shocks
shared with the sector or market partly reverse. That is H16 seen from the shock side. The reversal side,
though, is concentrated in a few crash months, so its monthly t-statistics are small.

**Why it might persist.**
* A stock-specific gap on heavy volume usually carries real information (earnings, guidance, a lawsuit).
  Investors under-react to it, and analysts revise slowly. This is the classic post-earnings drift.
* A sector or market fall is mostly flows: redemptions, de-risking, ETF selling. Those do not change the
  company's value, so they partly reverse.

## 3. H15 and the "temporary vs permanent" proxies: which early behaviour separates the two?

**Split test.** Same shocks, entry at the close of day 5. alpha_dd at 60 days:

| Shock | held low Tr | broke low Tr | held low Va | broke low Va |
|---|---|---|---|---|
| S1 all | +0.74 | +0.79 | +1.38 | +2.29 |
| S1 stock-specific | −0.20 | +0.65 | +0.45 | −1.66 |
| S3 gap stock-specific | −1.28 | −0.93 | −1.76 | −2.57 |
| S1 sector/market | +1.43 | +1.83 | +1.66 | +7.50 |

**Event-level rank correlation.** For S1 shocks, k = 5, we correlated each feature with alpha_dd at
60 days. The full grid over 4 shock types, 4 values of k and 3 horizons is in `results/F_post_shock_ic.csv`.

| Feature | ρ Train | ρ Validation | Verdict |
|---|---|---|---|
| held_low (H15) | +0.002 | −0.026 | no information |
| recov (≥ half the drop retraced) | +0.021 | −0.077 | flips sign |
| rs_post (relative strength vs sector recovering) | +0.020 | −0.004 | no information |
| volfade (post volume / shock volume) | **+0.041** | **+0.116** | *higher* post-shock volume is better: the opposite of the "volume fading" idea |
| rv_norm (post volatility / pre volatility) | **+0.046** | **+0.132** | *higher* post-shock volatility is better: the opposite of the "volatility normalising" idea |
| panic_share on the shock day | **+0.067** | **+0.215** | consistent and the strongest |
| prior 12-month percentile | **+0.049** | **+0.089** | consistent |
| shock-day volume z-score | **−0.045** | **−0.122** | extreme volume is worse (more information) |

**Conclusion on H15: rejected.**
* Whether the gap low holds in the first 1–10 days tells us essentially nothing about the next
  20–120 days, for any shock type.
* The CIO's "calm returns" proxies (volatility normalising, volume fading) point the *wrong* way. The
  shocks that keep high volume and volatility afterwards are the ones that happen in market-wide stress,
  and those reverse.
* The things that separate bounce from drift are all **known on the shock day itself**:
  * whether the market or sector fell too;
  * how many other stocks fell;
  * whether the stock was a prior winner;
  * how extreme the volume was.
* Waiting for "evidence" adds nothing beyond that.

**The actionable WAIT horizon.** For stock-specific gap-downs (S3), here is alpha_dd at 60 days by how
long you wait before buying:

| Wait | 0 d | 5 d | 20 d | 40 d |
|---|---|---|---|---|
| Train | −2.01 (t −2.5) | −1.19 | −0.12 | +0.45 |
| Validation | −2.58 | −2.26 | −0.89 | −0.58 |

So the drift is mostly done after about 20–40 trading days. Waiting further has no clear benefit.

## 4. Behavioural hypotheses

### Panic / herding
A shock on a day when many stocks fall together. alpha_dd at 60 days, entry 5 days after the panic day:

| Threshold (share of stocks down ≥ 4%) | 3% | 5% | 10% | 15% | 20% | 30% |
|---|---|---|---|---|---|---|
| Train | +1.83 (2.1) | +2.09 (1.6) | +1.94 (1.2) | +2.11 (1.3) | +2.00 (1.4) | +1.07 (0.2) |
| Validation | +5.21 (1.5) | +6.18 (2.2) | +6.99 (3.0) | +7.57 (2.2) | +7.79 (1.9) | +9.74 (2.1) |

* **Effect of waiting.** At the 10% threshold, alpha_dd at 60 days in Train is +2.07 (wait 0),
  +2.71 (wait 1), +2.00 (wait 3), +1.94 (wait 5), +2.78 (wait 10) and +1.34 (wait 20). The sign is
  stable; the size is noisy.
* **Is it the date or the stock?** Stocks that did *not* shock on the panic day, bought 5 days later,
  earn +0.83 (Train, t 0.9) and +1.53 (Validation). Stocks that held up on the panic day earn +0.93
  and +3.84. So the shocked stock adds about +1 point in Train and +3 to +5 points in Validation.
* **Requiring extreme volume hurts.** With `vol_z50 ≥ 3`, alpha_dd at 60 days in Train is +0.35.
* **Mechanism.** Forced and indiscriminate selling (margin calls, redemptions, risk limits) knocks down
  stocks regardless of their value. The worst-hit stocks rebound most once liquidity returns.
* **Weakness.** Only 74 Train months and 16 Validation months contain signals, so effectively a handful
  of independent episodes. The 120-day Train t-statistic is 0.2.

### Recency bias / over-reaction (failed or not distinct)
* **Two or more S1 shocks within 10 days.** Train +3.87% at 60 days (t 1.7); Validation +9.24%
  (t 1.5), but only +0.76% at 120 days. These are almost all crash periods, so the idea is not distinct
  from panic.
* **Extreme 5-day loss (5-day z ≤ −3) in a low-volatility stock** (bottom third of volatility): Train
  +2.43% (t −1.1; the monthly mean is negative), Validation −2.39%. At z ≤ −4: Train +4.37%,
  Validation −3.51% (t −1.95). **Failed**: there is no reliable over-reaction premium in calm stocks.
* **Shock-day close location** (a gap-down that closes above its open, or close-location value in the
  top half) does not help. Stock-specific gap-downs that close above their open still drift (−1.5% Train,
  −2.9% Validation).

### Prior 12-month strength: a shock in a winner vs a shock in a stock already falling
All S1 shocks, alpha_dd at 60 days:

| Group | Train | Validation |
|---|---|---|
| Top 30% of 12-month performers | +1.18 (t 1.8) | +3.46 (t 1.6) |
| Bottom 30% | −0.32 (t −1.8) | −0.75 |
| Above 200-day average | +0.71 | +0.16 |
| Below 200-day average | −0.17 (t −2.2) | +0.41 |
| Stock-specific, below 200-day | −1.10 (t −2.3) | −1.23 |
| Stock-specific gap-down, below 200-day | **−2.14 (t −3.0)** | **−2.16 (t −1.9)** |

Shocks in winners revert; shocks in losers drift. The combination that works is a winner plus a broad
sell-off. A **winner with a stock-specific** drop is about zero in Train (+0.17%).

**Mechanism.** When the whole sector or market sells off, investors sell what they can: liquid,
crowded winners. That selling has nothing to do with the company, so the price comes back as
momentum resumes. A loser that gaps down on its own news confirms the existing negative story, so
under-reaction makes the drift continue.

## 5. Finalists: full tables (Train / Validation)

All values are in %, except n, t and the median days to first profit.

### F_WINNER_BROAD_SHOCK (BUY NOW)

| Split | h | n | alpha | alpha_dd (t) | vs SPY | vs sector | hit | MAE | MFE | med. days to + | too early |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Train | 20 | 2319 | −0.77 | +0.44 (3.4) | +0.41 | +0.48 | 54.7 | −10.7 | 11.3 | 1 | 15.1 |
| Train | 60 | 2319 | −1.99 | **+1.53 (2.6)** | +2.03 | +2.08 | 56.5 | −16.4 | 19.5 | 1 | 15.1 |
| Train | 120 | 2319 | −1.68 | **+4.33 (2.1)** | +4.36 | +4.26 | 59.5 | −20.8 | 29.0 | 1 | 15.1 |
| Validation | 20 | 838 | +0.38 | +2.48 (3.1) | +1.65 | +1.62 | 64.7 | −10.9 | 11.6 | 1 | 23.3 |
| Validation | 60 | 838 | +2.41 | **+7.36 (2.3)** | +4.43 | +4.63 | 74.7 | −13.0 | 23.6 | 1 | 23.3 |
| Validation | 120 | 838 | +2.69 | **+11.31 (3.0)** | +8.53 | +8.56 | 80.9 | −14.3 | 38.2 | 1 | 23.3 |

At 5 and 10 days, alpha_dd is +0.41% / +0.22% (Train) and −0.11% / −0.85% (Validation). The payoff comes
at 60–120 days.
* **alpha is negative.** These stocks had an excellent year, so a random entry in the same stock and year
  is a high bar. The bar that matters here is alpha_dd.
* **Momentum controls** (same evaluator, alpha_dd at 60 / 120 days):
  * top-30% stocks bought on any day: Train +0.64 / +1.40, Validation +1.79 / +2.46;
  * top-30% stocks bought on any −3% day: Train +0.99 / +2.50, Validation +3.93 / +5.72.
  * **The increment from the shock itself, over the −3% control, is +0.5 / +1.8 points in Train and
    +3.4 / +5.6 points in Validation.**
* **Sensitivity** (1-D sweeps, alpha_dd at 60 days, Train / Validation):
  * size of the drop: −4% → +1.40 / +5.55; −5% → +1.53 / +7.36; −6% → +2.00 / +7.64; −8% → +2.47 / +11.74;
  * strength cut-off: top 40% → +1.57 / +6.71; top 30% → +1.53 / +7.36; top 20% → +2.04 / +8.34;
  * excluding `vol_z50 ≥ 3`: +1.68 (t 3.0) / +7.86.
  * The result is monotone and smooth: bigger drops and stronger stocks do better. It is not a knife-edge.

### F_PANIC_SHOCK_W5 (BUY 5 days after a panic-day shock)

| Split | h | n | alpha | alpha_dd (t) | vs SPY | vs sector | hit | MAE | too early |
|---|---|---|---|---|---|---|---|---|---|
| Train | 20 | 1611 | +0.84 | −1.24 (0.3) | +0.90 | +0.76 | 53.1 | −11.5 | 17.9 |
| Train | 60 | 1611 | +5.04 | +1.94 (1.2) | +3.66 | +3.43 | 62.6 | −16.9 | 17.9 |
| Train | 120 | 1611 | +8.67 | +2.73 (0.2) | +6.75 | +6.06 | 64.5 | −21.1 | 17.9 |
| Validation | 20 | 564 | +4.76 | +2.40 (2.6) | +0.25 | +0.57 | 67.7 | −14.0 | 36.5 |
| Validation | 60 | 564 | +12.79 | +6.99 (3.0) | +5.15 | +5.28 | 76.1 | −15.9 | 36.5 |
| Validation | 120 | 564 | +12.56 | +4.83 (2.8) | +4.83 | +6.32 | 85.6 | −16.3 | 36.5 |

### F_GAP_WAIT (WAIT rule: these are the days *not* to buy)

| Split | h | n | alpha | alpha_dd (t) | vs SPY | hit | MAE |
|---|---|---|---|---|---|---|---|
| Train | 20 | 1461 | +0.57 | −0.71 (−2.0) | +0.38 | 54.1 | −6.5 |
| Train | 60 | 1461 | +0.83 | **−2.01 (−2.5)** | +0.85 | 57.5 | −11.2 |
| Train | 120 | 1461 | +3.11 | **−2.31 (−2.4)** | +3.86 | 63.2 | −14.5 |
| Validation | 20 | 575 | −0.79 | −1.74 (−1.1) | +0.02 | 53.2 | −6.5 |
| Validation | 60 | 575 | −0.02 | **−2.58 (−1.6)** | +0.62 | 57.0 | −11.0 |
| Validation | 120 | 575 | +1.89 | −2.43 (−1.1) | +1.87 | 63.0 | −15.6 |

* **Sensitivity** (alpha_dd at 60 days, Train): gap threshold 2% → −2.01; 3% → −2.01; 5% → −2.06;
  8% → −2.25. Volume z ≥ 1 → −1.96; ≥ 3 → −2.16. Very stable.
* **Used as a veto on plain dip-buying** (the first close 10% or more below the 60-day high), alpha_dd
  at 60 days:

  | | Train | Validation |
  |---|---|---|
  | dip-buy, all signals | +0.28 | −0.51 |
  | dip-buy, dropping dips within 60 days of a stock-specific gap-down | +0.40 | −0.26 |
  | dip-buy, only those dips | −1.18 | −2.74 |

  The veto helps a little, about +0.1 to +0.25 points, because only about 8–12% of dips are affected.

## 6. Regime breakdown (alpha_dd at 60 days, t in brackets)

| Finalist | Regime | Train | Validation |
|---|---|---|---|
| WINNER_BROAD | SPY above 200-day | +2.25 (1.7) | +5.02 (1.2) |
| | SPY below 200-day | +1.03 (2.1) | +10.55 (3.0) |
| | VIX high (> 20.7) / mid / low | +0.90 / +3.39 / +2.02 | +8.30 / +6.56 / +1.05 |
| | GFC 2008-09 | −1.43 (0.4) | — |
| | Covid 2020 | — | +8.67 (n 463 of 838) |
| | all other months | **+3.19 (2.6)** | +5.74 (1.4) |
| PANIC_W5 | SPY below / above 200-day | +2.40 / +0.56 | +11.87 / −1.74 |
| | GFC / other | +0.70 / +2.69 | Covid +8.96 / other +1.38 |
| GAP_WAIT | SPY above / below 200-day | **−2.51 (−2.9)** / +0.48 | −2.64 (−1.8) / −1.57 |
| | VIX low / high | −3.00 (−2.7) / +0.50 | −2.72 / +1.02 |

* WINNER_BROAD works outside crashes (Train "other" +3.2%, t 2.6) but *failed in the GFC*: buying
  winners into a collapse was too early. Its Validation result leans heavily on Covid.
* The GAP_WAIT drift happens in **calm, rising markets**. In stressed markets stock-specific gaps are
  not punished further.

## 7. Survivorship stress test

**(a) Rows with `dd_252 ≤ −50%` removed** (alpha_dd at 60 / 120 days):

| Finalist | Train | Validation |
|---|---|---|
| WINNER_BROAD | +1.56 (2.6) / +4.22 (2.1) | +7.16 (2.5) / +11.06 (3.0) |
| PANIC_W5 | +1.47 (0.5) / +2.55 (0.0) | +5.19 (3.3) / +4.21 (4.6) |
| GAP_WAIT | −1.93 (−2.0) / −2.09 (−1.8) | −2.59 (−1.6) / −2.64 (−1.2) |

* WINNER_BROAD and GAP_WAIT are unaffected, as expected: winners are rarely 50% down.
* PANIC_W5 loses about a quarter of its Train effect. Deep-crash rows (where survivorship bias is
  concentrated) carry part of it.

**(b) ETFs** (SPY, QQQ, IWM and the 11 sector SPDRs, which are free of survivorship bias). The
analogues are:
* WINNER_BROAD: an ETF 1-day drop of 2σ or more while SPY is down 1% or more, with the ETF in the top
  30% of ETFs by 12-month return.
* PANIC_W5: an ETF 2σ drop on a panic day, bought 5 days later.

alpha_dd at 60 / 120 days:

| | Train | Validation |
|---|---|---|
| ETF WINNER_BROAD (n 214 / 70) | **+0.86 (1.7) / +0.76 (2.0)** | +1.44 (1.3) / +3.00 (1.6) |
| control: top-30% ETFs, any day | +0.22 / +0.51 | +1.29 / +1.55 |
| ETF bottom-30% losers, same shock | +0.67 / −0.48 | −4.57 / −2.31 |
| ETF PANIC_W5 (n 364 / 120) | +0.38 (−0.1) / −0.64 (−0.9) | +0.21 / +3.31 |

* The winner-vs-loser asymmetry also appears on ETFs, at a smaller size (ETFs are less volatile).
* The panic idea does **not** survive on ETFs in Train.
* GAP_WAIT has no ETF analogue (ETFs have no stock-specific news).

## 8. Portfolio simulation and required comparisons

**Portfolio simulation.** Hold each position 60 days, 10 or 20 equal slots, idle cash in SPY, 0.1% cost
per side:

| | Train CAGR / SPY / max DD | Validation CAGR / SPY / max DD |
|---|---|---|
| WINNER_BROAD, 20 slots | 13.8% / 7.0% / −57% (SPY −55%) | 28.7% / 17.7% / −40% (SPY −34%) |
| WINNER_BROAD, 10 slots | 13.8% / 7.0% / −60% | 35.5% / 17.7% / −41% |
| PANIC_W5, 20 slots | 12.1% / 7.0% / −56% | 15.8% / 17.7% / −45% |
| GAP_WAIT, 20 slots (buying the "wait" days) | 10.0% / 7.0% / −53% | 21.2% / 17.7% / −36% |

**Momentum control portfolios** (same settings, 20 slots; `results/F_ctrl_portfolio.csv`):

| Control | Train CAGR | Train max DD | Validation CAGR | Validation max DD | Avg positions |
|---|---|---|---|---|---|
| Top-30% stocks on any −3% day | 17.9% | −59% | 24.8% | −40% | 18 |
| Top-30% stocks on any −5% day, with or without a broad sell-off | 18.7% | −54% | 37.7% | −35% | 17 |

WINNER_BROAD does *worse* as a portfolio than both controls. The reasons:
* It fires less often, so about 13 slots are filled on average and the rest of the money sits in SPY.
* At the signal level, the "broad sell-off" condition adds only about +0.1 to +1.3 points of alpha_dd
  over "any ≥ 5% drop in a winner" (§5).

**So, as a portfolio, the useful content is "buy 12-month winners on their big down days". The
broad-market condition is a modest refinement, not the source of the money.**

**Caution.** Every portfolio of today's S&P 500 members beats SPY in this data, partly because of
survivorship. Even buying on the GAP_WAIT days (the "bad" days) beats SPY. So treat excess CAGR versus
SPY as an upper bound, and compare finalists with each other and with controls rather than with SPY.

**Required comparisons.** Same evaluator, alpha_dd at 60 days, Train / Validation (t):

| Signal | Train | Validation |
|---|---|---|
| Champion Buy | +0.26 (0.7) | +0.23 (1.0) (alpha −1.14 / −1.59) |
| Buy every day | −0.00 | −0.12 |
| 5% decline from 60-day high | +0.01 | −0.23 |
| 10% decline | +0.28 | −0.51 |
| 15% decline | +0.46 | +0.24 |
| Cross above SMA20 | −0.18 | +0.05 |
| Cross above SMA50 | +0.04 | −0.18 |
| Confirmed reversal | −1.18 (−2.3) | −0.51 |
| **F_WINNER_BROAD_SHOCK** | **+1.53 (2.6)** | **+7.36 (2.3)** |
| F_PANIC_SHOCK_W5 | +1.94 (1.2) | +6.99 (3.0) |
| F_GAP_WAIT (want < 0) | −2.01 (−2.5) | −2.58 (−1.6) |

* WINNER_BROAD beat SPY on the same dates by +2.0% (Train) and +4.4% (Validation) at 60 days.
* PANIC_W5 beat SPY by +3.7% and +5.2%.

## 9. Finalist definitions (precise enough to rerun on Test)

The code is in `scripts/F_final.py::finalists()` and `F_lib.data()`. All inputs are panel columns or the
raw prices in `cache/F_ohlcv.parquet` (rebuilt by `F_build.py`). Same-day ETF returns use the stock's own
previous trading day. Each mask is evaluated with `bt.evaluate(mask, name)` (dedup 20 days, entry next
open).

1. **F_WINNER_BROAD_SHOCK** (BUY NOW at the next open). On day t, all three must hold:
   * `ret_1 ≤ −0.05`;
   * **and** (sector-ETF close/prev close − 1 ≤ −0.01 **or** SPY close/prev close − 1 ≤ −0.01). The
     sector ETF is the panel's sector ETF, with the XLK/XLF proxy before XLC/XLRE existed;
   * **and** the cross-sectional percentile rank (pandas `rank(pct=True)` over all stocks with data on
     date t) of `ret_252` is ≥ 0.70.
   * No volume condition.
   * **Expected on Test:** alpha_dd at 60 days > 0. The hurdle that matters is beating the control
     `rs252_pct ≥ 0.7 & ret_1 ≤ −0.03`.
2. **F_PANIC_SHOCK_W5** (BUY at the close of the 5th trading row after the shock, entering at the next
   open).
   * Shock day d: `ret_1 ≤ −0.05`, `vol_z50 ≥ 2`, **and** share_d ≥ 0.10, where share_d = (number of
     panel stocks with `ret_1 ≤ −0.04` on date d) ÷ (number of panel rows on date d). NaN counts as not
     down.
   * Signal row: the same stock's row d+5.
   * **Expected on Test:** alpha_dd at 60 days > 0. Low confidence.
3. **F_GAP_WAIT** (WAIT rule: do not buy; expect alpha_dd < 0 for about 60–120 days). On day t, all must
   hold:
   * `gap ≤ −0.03`;
   * `gap / σ ≤ −2.5`, where σ = `rvol_60` of day t−1 ÷ √252;
   * `vol_z50 ≥ 2`;
   * `ret_1 ≤ −0.03`;
   * sector-ETF 1-day return > −0.01 **and** SPY 1-day return > −0.01;
   * `ret_1` − sector-ETF 1-day return ≤ −0.04.
   * **Expected on Test:** alpha_dd at 60 days < 0. Suggested use: block BUY signals for 20–40 trading
     days after it fires.

## 10. What failed, and why

* **H15 "no new low within k days" (k = 1–10): rejected.** It makes no difference for any shock type.
  The market's acceptance of a gap low is not visible in daily bars in a way that predicts anything.
* **Volatility normalising / volume fading as signs of a "temporary" shock: rejected,** and the sign is
  reversed (§3). Calm after a shock means the news has been absorbed and drift follows. Continued
  turbulence usually means market stress, which reverts.
* **Recovering half the drop within 3–5 days:** a small plus for some shock types in some splits, but it
  flips sign at the event level. Not usable.
* **Extreme 5-day losses in low-volatility stocks:** positive in Train, negative in Validation.
* **Consecutive shocks:** this is panic in disguise, and it fades by 120 days.
* **Stock-specific shocks of any kind as a BUY:** alpha_dd is negative at every horizon and every
  waiting time up to 10 days.
* **Shock-day close location** (buyers stepping in on the day): no effect.

## 11. Multiple testing, honesty and caveats

* **296 variants** were scored. Every one is in `results/F_variants.csv` and logged in `registry.csv`
  (agent F). By hypothesis:
  * H15 / post-shock: 156. This was a descriptive diagnostic grid: 13 conditions × 3 values of k ×
    4 shock types. No rule was picked from it, but it **exceeds the "about 30 per hypothesis" guideline**,
    and the Reality Check should count it.
  * H16 / stock-specific vs market: 47.
  * Prior strength: 47.
  * Panic: 31.
  * Recency: 11.
  * Other: 4.
* In the registry the alpha columns hold alpha_dd at 60 days, and `t_val` is the Validation t of alpha_dd.
* **Momentum is a confound.** WINNER_BROAD is partly a momentum strategy, and momentum is inflated by
  survivorship (yesterday's winners that later collapsed and left the index are missing).
* **Validation is crash-heavy.** For PANIC_W5 and WINNER_BROAD, Covid 2020 supplies 55–75% of the
  Validation signals. Monthly t-statistics with only 16–46 months are fragile.
* **Our shocks are not earnings.** With real earnings dates, the drift result (GAP_WAIT) would be cleaner.
* **Feature-only look at the Test period:** we counted panic days per year over the full history (29 in
  2022, 11 in 2025). No Test outcome was computed or seen.

## 12. EDGAR feasibility (not attempted)

* Per DATA_AUDIT §7, `data.sec.gov/submissions/CIK##########.json` lists each company's filings with
  form type, filing date and 8-K item codes (Item 2.02 = results of operations, i.e. an earnings
  release). That is enough to date earnings announcements point-in-time:
  * use the filing date;
  * use the next session if the filing came after the close.
* For 506 companies this is about 506 small JSON requests, plus the "older filings" side files.
  Structured item codes exist from roughly 2004 onward.
* SEC asks for a declared User-Agent and ≤ 10 requests per second.
* **This is feasible in under an hour of compute.** It would turn the gap proxy into true earnings events
  and allow separating earnings gaps from non-earnings gaps (H-F1 below).
* Not downloaded, per instructions.

## 13. New hypotheses for the backlog

* **H-F1 (needs EDGAR dates).** Earnings gap-downs drift (classic post-earnings drift). Non-earnings
  stock-specific gaps (downgrades, rumours, block sales) may *revert*. Our GAP_WAIT mixes the two.
* **H-F2.** A WAIT/veto overlay for every other agent's BUY signals: block for 20–40 days after
  `F_GAP_WAIT`. Measure the gain on each agent's finalists, not just plain dip-buying.
* **H-F3. "Sold for liquidity" score.** On a broad sell-off day, rank the stocks that fell by
  (prior 12-month strength) × (shock size) × (low own volume z). This is the continuous form of
  WINNER_BROAD. The event-level rank correlations already favour all three ingredients.
* **H-F4.** Sector shocks (the sector ETF itself falls 2σ or more) in sectors that were 12-month leaders:
  buy the ETF. This is survivorship-free, and the small ETF sample in §7 points that way.
* **H-F5.** Why GAP_WAIT disappears in high-VIX regimes. One possibility: in stress, investors
  over-react to company news (no drift), but in calm markets they under-react. That could be tested on
  a combined regime × shock grid.
