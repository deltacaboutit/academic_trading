# Agent C: Relative strength and cross-section

Author: Agent C (Relative-Strength & Cross-Sectional researcher). Date: 2026-12-12.
Scope: H9, H10, H16 and CIO approaches 5 and 6. Only Train (2001-10 → 2016) and Validation (2017 → 2021-06) were used.
**I never called `reveal_test=True`, so the Test period is still sealed.**

## 1. Bottom line

**Short answer:** No. Stocks that hold up while the market or their sector falls do **not** lead the recovery
once you allow for how far each stock has already fallen. The rival idea, "the biggest losers rebound most",
also fails that check. Its big raw rebound is mostly the depth effect, and it is the setup most exposed to
survivorship bias (the data only contain stocks that are in today's S&P 500).

1. **H9 and CIO approach 6 (resilient stocks during a correction): rejected.** Compare stocks on the same date and at
   the same drawdown depth. Then the most resilient fifth of stocks during a ≥10% SPY correction does exactly as well as
   everything else: **−0.2% (Train) / 0.0% (Validation) at 60 days**. Measured against everything bought that day,
   ignoring depth, they actually *lag*: −3.5% Train at 60 days (t −3.1). Across the 11 causal SPY −10% episodes, the
   sign of the "resilient minus laggard" spread changes from one episode to the next. The survivorship-free ETF version
   also fails. Buying the 3 most resilient of the 9 sector SPDRs during corrections did worse than buying the 3 weakest:
   **−1.7% at 60 days and −5.5% at 120 days** (Train, 40 dates).
2. **CIO approach 5 (biggest losers rebound most): partly true on raw numbers, not beyond depth.** In corrections the
   biggest losers beat other stocks bought the same day by **+5.7% at 60 days** in Train (t 2.6). Only **+1.0%**
   (t 1.0) is left once depth is matched. In Validation the harness bar (`alpha_dd`) is −1.0%.
3. **H10 (relative strength turning up vs the sector while the stock is still below its 200-day average): rejected.**
   It earns +3.9% `alpha` at 60 days (t 4.9), which is entirely "this stock is down". `alpha_dd` is **+0.3% Train and
   −1.0% Validation**. None of the 11 variants survives.
4. **H16 (falling with the sector beats falling alone): reversed.** Stocks that fell **alone** did better than other stocks
   on the same date at the same depth (+0.9% / +0.8% at 60 days and +1.6% / +2.2% at 120 days, t ≈ 2). Stocks pulled down
   with their sector did worse. However, falling alone **fails the harness bar** (`alpha_dd` −0.3% / −2.2%). Its edge also
   **disappears in large, liquid stocks**, which looks like survivorship.
5. **The relative-strength-bottom model (LightGBM)** learned **market stress**, not relative strength. Its top features
   are SPY drawdown, VIX and breadth. It beats the bar on `alpha_dd` (+2.7% / +6.3% at 60 days, t ≈ 1.3) but loses to
   same-date, same-depth peers (−0.7% / −1.1%).
6. **A measurement warning for the head of research.** The harness `alpha_dd` matches depth within the same *calendar
   year*, not the same date. Inside a correction year, that systematically flatters "shallow / resilient" stocks bought
   mid-correction and penalises deep losers and calm-market signals (§3.2). It created a +9.9-point gap where the
   date-matched gap is +1.2 points. I report both measures throughout.

I name three finalists (§7) so the Alpha Detective can test the three distinct claims. **None is recommended for
production.** Each has a stated weakness:
- F1 rests on one Validation episode, and its edge vanishes in stocks that were already listed in 2002.
- F2 fails `alpha_dd`.
- F3 is a market-timing model.

## 2. Terms used in this report

- **Drawdown (dd):** how far a price is below its highest close of the last 252 trading days (one year).
- **Correction:** SPY at least 10% below its 252-day high.
- **Episode trigger (causal):** the first close at which SPY's drawdown crosses −10% (or −15% / −20%) after it had
  recovered above −5%. It uses only past prices. The market low is never used for anything predictive.
- **Relative strength (RS) / decline-period RS:** a stock's return since the day SPY made its 252-day high, minus SPY's
  return over the same days (`rel_spy_peak`). The sector version measures from the sector ETF's high (`rel_sec_peak`).
- **Downside capture:** the stock's fall divided by SPY's fall over the same drawdown (`cap_spy_peak`). 0.5 means it fell
  half as much.
- **Quintile (Q1…Q5):** the cross-section on one date split into fifths. Q5 is the "strong / resilient" end.
- **`alpha` (harness):** our return minus a random entry in the same stock in the same calendar year.
- **`alpha_dd` (harness, the bar):** our return minus the average return of all stocks in the same calendar year whose
  1-year drawdown is in the same depth bucket.
- **`xs_alpha` (mine, supplementary):** our return minus the average return of all stocks bought on the **same date**.
  This is the pure cross-sectional effect; market timing cancels out.
- **`xsdd_alpha` (mine, supplementary):** our return minus the average of all stocks on the **same date** in the **same
  drawdown bucket**. It is the date-matched cousin of `alpha_dd`, and answers: "is this stock better than other stocks
  that were equally beaten up on that day?"
- **t:** Newey-West t-statistic on monthly averages, which corrects for overlapping trades. Around 2 is "probably real".
  **Caution:** correction-only signals fall in very few months (Validation has about 10–15), so t-values of 5–20 on
  those rows are unreliable. Read them as "few months, all the same sign", not as strong proof.
- **ex SPY / ex sector:** our net return minus the SPY / sector-ETF return over the same days.
- **MAE / MFE:** worst / best excursion from entry within the horizon.
- **Too early:** share of trades that fell more than 10% within 20 days but were up at 60 days.

## 3. Method

### 3.1 Data and harness
- Shared panel and `research/buy_timing/lib/bt.py`: entry at the next open, 0.2% round-trip cost, signals in the same
  stock de-duplicated within 20 days, uniform 120-day purge before each split boundary.
- My extra point-in-time features are in `scripts/C_features.py` and cached in `cache/C_features.parquet`, row-aligned
  with the panel. They are:
  - return since SPY's / the sector's 252-day high, relative to the index (`rel_spy_peak`, `rel_sec_peak`);
  - downside capture over the drawdown (`cap_spy_peak`);
  - the sector ETF's own drawdown (`sec_dd_252`);
  - the sector ETF's 60-day return, and the share of the stock's 60-day fall explained by its sector (`sec_share_60`);
  - cross-sectional percentile ranks (market-wide and within sector), including ranks 10 days earlier, for detecting
    a turn.

  Each one uses closes up to day *t* only. A sanity check: my SPY drawdown matches the panel's to within 3e-8.

### 3.2 Why I added a date-matched benchmark (and what it shows about `alpha_dd`)
`alpha_dd` compares a signal with same-depth stocks across the **whole calendar year**. Take a correction year such as
2008, 2011 or 2020:
- The year's "shallow drawdown" rows are mostly *before* the crash, so they have poor forward returns.
- The year's "deep drawdown" rows are mostly near the low, so they have strong forward returns.

A resilient (shallow) stock bought mid-correction is therefore compared with a weak benchmark, and a deep loser with a
strong one. The episode study shows the effect plainly. At the SPY −10% triggers in Train, 120 days ahead:

| | resilient Q5 | laggard Q1 | gap |
|---|---|---|---|
| `alpha_dd` (year-matched) | +8.4% | −1.5% | **+9.9 pts** |
| same-date `xs_alpha` | +0.1% | −1.1% | **+1.2 pts** |
| same-date same-depth `xsdd_alpha` | 0.0% | −2.0% | +2.0 pts (positive in only 3 of 6 episodes) |

The reverse happens to signals that fire in calm markets. Their `alpha_dd` is pushed down because the year's deep-bucket
benchmark is full of crash-rebound days.

A reference signal shows how much is plain market timing. "Buy any stock while SPY is ≥10% down" earns `alpha_dd` of
**+1.8% (Train) / +3.0% (Validation) at 60 days**, with `xsdd` of 0.0 by construction. So a correction signal's
`alpha_dd` has to beat about +2–3% before it says anything about *which* stock to buy. I therefore report `alpha_dd`
(the bar) next to `xsdd_alpha` (pure stock selection at equal depth). I treat a result as robust only if it is positive
on both.

### 3.3 What I tried (every variant is in `registry.csv`, agent "C")

| Hypothesis | Variants | Script |
|---|---|---|
| Episode study (H9, CIO 5, CIO 6): 8 rankers × 4 causal episode sets (SPY −10/−15/−20%, sector ETF −15%) | 32 views | `scripts/C_episodes.py` |
| H9 resilient in a correction (row-level) | 11 | `scripts/C_h9.py` |
| CIO 5 biggest losers | 10 | `scripts/C_h9.py` |
| CIO 6 momentum / sector | 10 | `scripts/C_h9.py`, `scripts/C_extra.py` |
| H10 RS turn below the 200-day average | 11 | `scripts/C_h10_h16.py` |
| H16 with the sector vs alone | 15 | `scripts/C_h10_h16.py`, `scripts/C_extra.py` |
| RS-bottom model (LightGBM, ridge, universe, controls) | 5 | `scripts/C_model.py` |
| ETF sector rotation, survivorship-free: 3 rankers × 4 date sets | 12 views | `scripts/C_etf.py` |
| **Total** | **64 logged signal variants + 44 descriptive views** | |

Required comparisons (with `alpha_dd` added) are in `scripts/C_baselines.py`. Finalists are in `scripts/C_finalists.py`
and `scripts/C_freeze.py`. Reference portfolios are in `scripts/C_portfolio_ref.py`. All outputs are in `results/C/`.

## 4. Results by hypothesis

All numbers are 60-day / 120-day, **Train / Validation**, in % (n = signals after de-duplication).
The full tables at 5/10/20/60/120 days are in `results/C/variants.csv`.

### 4.1 Episode study (CIO approaches 5 and 6, H9)
Method:
- On each causal trigger date, rank all stocks on features known at that close.
- Compare the top and bottom fifths.

The Train triggers at −10% are 2002-05, 2008-01, 2010-05, 2011-08, 2011-11, 2015-08 and 2016-01. The Validation triggers
are 2018-02, 2018-12, 2020-02 and 2020-06. There are 40 Train and 15 Validation sector-ETF −15% episodes. Each cell is
the average over episodes of Q5 minus Q1; "k/n" counts the episodes where Q5 > Q1.

| Episode set | Ranker (Q5 = …) | Same-date spread 60d | 120d | Same-depth spread 60d | 120d |
|---|---|---|---|---|---|
| SPY −10% Train | resilient (`rel_spy_peak`) | −3.8 (4/7) | +1.2 (2/7) | +0.5 (4/6) | +1.9 (3/6) |
| SPY −10% Val | resilient | +1.4 (3/4) | +0.2 (2/4) | −0.2 (2/4) | −1.1 (1/4) |
| SPY −15% Train | resilient | −0.8 (2/4) | −5.9 (1/4) | +1.2 (3/3) | −1.5 (1/3) |
| SPY −15% Val | resilient | −11.2 (0/2) | −6.2 (0/2) | −1.5 (0/2) | −1.4 (1/2) |
| SPY −10% Train | least drawn-down (so Q1 = biggest losers) | −6.7 (3/6) | −2.2 (2/6) | +0.2 | +0.1 |
| SPY −10% Train | 12-month momentum | −5.2 (3/6) | +1.6 (4/6) | +0.8 (3/6) | +3.4 (4/6) |
| SPY −10% Val | 12-month momentum | +6.7 (3/4) | +9.3 (4/4) | +4.2 (4/4) | +8.3 (4/4) |
| Sector −15% Train | resilient vs own sector | −0.1 (21/40) | −1.5 (15/40) | +1.1 (16/33) | +0.8 (18/33) |
| Sector −15% Val | resilient vs own sector | −5.0 (4/15) | −2.5 (9/15) | +3.0 (12/15) | +4.1 (10/15) |

What this says:
- Decline-period relative strength does not predict who leads the recovery. The sign flips across episodes. In
  Train, the losers usually bounce harder at first (same-date spread −3.8% at 60 days).
- Once depth is matched, almost nothing is left in either direction.
- The only consistent pattern is **12-month momentum in Validation** (2018–2020: tech leaders kept leading). In Train
  it is weak, and at the 2008-07 −20% trigger it was a disaster: −18.7 points at 60 days on the same-date spread.

### 4.2 Row-level signals during corrections (H9, CIO 5, CIO 6)
Signals fire on every day the condition holds; the harness de-duplicates within 20 days per stock.

| Variant | n T/V | `alpha_dd` 60 | `xsdd` 60 | `alpha_dd` 120 | `xsdd` 120 |
|---|---|---|---|---|---|
| Reference: any stock, SPY ≤ −10% | 16,884 / 3,863 | +1.8 / +3.0 | 0.0 / 0.0 | +2.8 / +3.7 | 0.0 / 0.0 |
| H9: SPY ≤ −10%, resilient Q5 | 4,285 / 960 | +1.3 / +6.5 | −0.2 / 0.0 | +4.4 / +6.9 | +0.2 / −0.1 |
| H9: SPY ≤ −10%, downside capture ≤ 0.5 | 6,694 / 1,048 | +0.9 / +6.9 | −0.3 / +0.3 | +3.1 / +7.2 | 0.0 / −0.1 |
| H9: SPY ≤ −10%, resilient Q5 and SPY 20-day return > 0 ("after the low") | 2,620 / 448 | −0.6 / +9.4 | 0.0 / −0.3 | +3.3 / +7.1 | +0.3 / 0.0 |
| H9: resilient Q5 and still below the 200-day average | 1,454 / 351 | −1.0 / +5.3 | −1.2 / −0.8 | +3.0 / +4.2 | −0.7 / −1.7 |
| CIO 5: SPY ≤ −10%, loser Q1 | 4,121 / 928 | +1.5 / −1.0 | +1.0 / +0.3 | +0.4 / −3.7 | +1.8 / +0.4 |
| CIO 5: SPY ≤ −15%, loser Q1 | 2,689 / 500 | +0.6 / +4.0 | +2.0 / +0.8 | +1.2 / −5.4 | +3.3 / +1.5 |
| CIO 6: SPY ≤ −10%, 12-month momentum Q5 | 4,332 / 897 | +1.3 / +9.2 | 0.0 / +2.4 | +4.1 / +11.7 | +0.4 / +4.6 |
| CIO 6: SPY ≤ −10%, momentum Q1 | 4,058 / 854 | +1.2 / −2.3 | +0.8 / −0.8 | +0.1 / −5.8 | +1.4 / −1.4 |
| CIO 6: sector ≤ −15%, resilient within sector Q5 | 4,294 / 931 | +0.4 / +5.0 | −0.2 / −0.9 | +2.7 / +3.9 | −0.4 / −1.4 |
| Sector-only drawdown (SPY > −5%), resilient Q5 | 1,329 / 586 | +1.9 / +1.2 | +0.8 / −1.5 | +1.6 / −1.1 | +0.8 / −2.9 |

Against all stocks bought the same day (`xs_alpha`), resilient stocks *lag* in Train: −3.5% at 60 days (t −3.1) and
−6.3% at 120 days (t −2.9). The losers lead: +5.7% (t 2.6) and +11.3% (t 2.4).

H9's market logic ("strong holders, so they lead") is not what the data show. In a crash, the high-beta, beaten-down
names bounce hardest. The defensive, resilient names go sideways. Once depth is matched, neither side has a reliable
edge.

The resilient signals' positive `alpha_dd` in Validation (+5 to +9%) is the correction-timing effect plus the
year-bucket bias from §3.2. It is not stock selection: their `xsdd` is about 0.

### 4.3 H10: relative-strength turn while below the 200-day average

| Variant | n T/V | `alpha` 60 | `alpha_dd` 60 | `xsdd` 60 | `alpha_dd` 120 |
|---|---|---|---|---|---|
| Within-sector rank of 20-day relative return moves from the bottom half to the top half within 10 days, below the 200-day average | 12,724 / 4,089 | +3.9 / +3.9 | +0.3 / −1.0 | −0.2 / −0.8 | +0.7 / −1.2 |
| Strict turn: rank < 0.2 → > 0.8 | 2,788 / 893 | +5.0 / +3.8 | −0.2 / −1.7 | −0.1 / 0.0 | +0.1 / +0.1 |
| Turn while the market is weak (SPY ≤ −10%) | 5,319 / 1,069 | +4.5 / +8.1 | +1.1 / +2.6 | −0.2 / −0.7 | +3.1 / +0.1 |
| Control: same turn, above the 200-day average | 26,953 / 9,114 | −1.6 / −1.7 | −0.2 / +0.3 | −0.1 / +0.1 | −0.3 / +0.6 |

The large `alpha` is simply "the stock is below its 200-day average". After matching depth, nothing is left. Eleven
variants were tried (SPY-relative ranks, a zero-cross of relative return, deep-below, sector-weak, absolute-down); none
has a positive `xsdd` in both splits. **Rejected.**

### 4.4 H16: pulled down with the sector vs falling alone
Event: the stock's 60-day drawdown first crosses −15%.
- "With sector": the sector ETF's 60-day return is ≤ −10%.
- "Alone": the sector ETF's 60-day return is ≥ −2%.

| Variant | n T/V | `alpha_dd` 60 | `xsdd` 60 (t) | `alpha_dd` 120 | `xsdd` 120 (t) | ex sector 60 |
|---|---|---|---|---|---|---|
| With sector | 2,676 / 619 | +2.1 / +7.3 | −0.2 / +0.2 | +3.3 / +5.5 | −0.9 / −1.0 | +1.3 / +1.5 |
| Alone | 5,247 / 1,885 | −0.2 / −1.6 | +0.6 (2.2) / +0.7 (0.1) | −1.1 / +0.6 | +1.3 (2.3) / +1.2 (0.7) | +3.2 / +1.8 |
| Alone, calm market (SPY > −5%) | 3,117 / 1,194 | −0.3 / −2.2 | +0.9 (1.8) / +0.8 (1.5) | −0.4 / −0.1 | +1.6 (2.1) / +2.2 (2.2) | +2.7 / +1.9 |
| Sector share of the fall ≥ 0.7 | 3,175 / 775 | +2.1 / +4.7 | +0.3 / −0.5 | +3.0 / +4.2 | −0.3 / −1.5 | |
| Sector share ≤ 0 | 2,853 / 1,113 | −1.1 / −2.2 | −0.1 / −0.4 | −2.5 / −1.3 | 0.0 / −0.8 | |

The 10% and 20% thresholds and a 20-day version show the same pattern.

**H16 is reversed on stock selection.** At equal depth on the same day, a stock that fell alone did better than one
dragged down with its sector. A possible market explanation: a stock that falls alone in a calm market may be
overreacting to company news that is not permanent. A sector selloff in our survivor universe has no such reversal
(sector shocks are often fundamental, for example energy in 2014–15 or banks in 2008).

However, "with sector" wins on `alpha_dd`. That is because sector selloffs coincide with market selloffs, which are good
times to buy anything (the timing effect again).

### 4.5 ETF version (no survivorship bias): rotating among the 9 original sector SPDRs
Setup:
- The 9 funds are XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV and XLY.
- At each date, rank them and compare the top 3 with the bottom 3.
- Entry at the next open, 0.2% round-trip cost.

| Date set | Ranker | top3 − bottom3, 60d | 120d |
|---|---|---|---|
| SPY −10% triggers, Train (7) | decline RS | −1.5 (3/7) | +4.0 (5/7) |
| SPY −10% triggers, Val (4) | decline RS | +1.7 (2/4) | +1.4 (2/4) |
| Every 20 days while SPY ≤ −10%, Train (40) | decline RS | **−1.7 (20/40)** | **−5.5 (17/40), t −1.8** |
| Same | 12-month momentum | −2.1 | −5.5 |
| Same, Val (4) | decline RS / momentum | −1.7 / −1.3 | +3.0 / +4.2 |
| All dates, every 20 days, Train (179) | decline RS | +0.5 | +0.2 |

At the ETF level the resilient sectors are usually the defensives (XLU, XLP, XLV). They did not lead the recoveries;
cyclicals did. The survivorship-free evidence therefore goes **against** H9 and against momentum-in-corrections in
Train.

### 4.6 Predictive model for the relative-strength bottom type (`scripts/C_model.py`)
- **Universe:** the stock is below its 200-day average; SPY or its sector ETF is ≥10% below its high; and the stock
  ranks in the top half of its sector on both 20-day relative return and return since the sector peak. This gives
  82,269 rows (49k in Train).
- **Target:** 60-day `alpha_dd` (used as the target only).
- **Features:** 39 point-in-time features.
- **Honest Train predictions:** for each year 2006–2016, refit on all earlier years with a 120-day purge, then predict
  that year.
- **Validation predictions:** one frozen fit on all of Train.
- **Signal:** prediction ≥ 0.07816, the 80th percentile of the out-of-sample Train predictions.

| | n T/V | `alpha_dd` 60 (t) | `xsdd` 60 | `alpha_dd` 120 | `xsdd` 120 |
|---|---|---|---|---|---|
| Universe, no model | 5,877 / 1,673 | +2.2 / +2.4 | 0.0 / −1.4 | +4.1 / +2.2 | −0.3 / −2.1 |
| LightGBM top 20% | 1,537 / 622 | +2.7 (1.3) / +6.3 (1.2) | −0.7 / −1.1 | +8.4 / +5.7 | −1.1 / −1.6 |
| LightGBM bottom 20% (control) | 1,573 / 523 | +0.1 / +1.9 | +0.1 / −2.5 | +0.2 / −1.4 | +0.5 / −4.0 |
| Ridge top 20% | 1,223 / 250 | +1.2 / +6.8 | −1.3 / −1.1 | +5.4 / +9.2 | −2.0 / −1.1 |

The top LightGBM features are SPY drawdown, liquidity rank, VIX percentile, 60-day volatility and breadth.

The model ranks the bar's measure in the right order (top beats bottom by +2.6 / +4.4 points at 60 days on `alpha_dd`).
But it does so by learning **when** stress is deep (market timing), not **which** relatively strong stock to buy: on
`xsdd` the top group is worse than its peers. In the regime breakdown its edge also turns negative in the deepest part
of crashes (SPY < −20%: −2.2% Train).

## 5. Required comparisons (same evaluator; 60 days, Train / Validation)

| Baseline | `alpha` | `alpha_dd` | `xsdd` | ex SPY |
|---|---|---|---|---|
| Buy every day | 0.0 / 0.0 | 0.0 / −0.1 | 0.0 / 0.0 | +1.9 / +0.9 |
| 10% decline from the 60-day high | +0.9 / +1.2 | +0.3 / −0.5 | +0.2 / −0.1 | +2.1 / +0.9 |
| 15% decline from the 60-day high | +2.4 / +3.2 | +0.5 / +0.2 | +0.2 / +0.3 | +2.6 / +1.4 |
| Cross above the 50-day average | +0.4 / +0.4 | 0.0 / −0.2 | +0.1 / −0.2 | +1.9 / +0.5 |
| Confirmed reversal (dd ≥ 15%, new 10-day high) | +1.6 / +3.7 | −1.2 / −0.5 | −0.5 / −0.3 | +2.4 / +1.1 |
| **Champion Buy** (57,581 events) | **−1.1 / −1.6** | +0.3 / +0.2 | −0.1 / +0.1 | +1.2 / +0.7 |
| SPY ≤ −10%, any stock (my reference) | +3.3 / +5.5 | +1.8 / +3.0 | 0.0 / 0.0 | +2.7 / +1.0 |

"SPY on the same dates" is built into every row as the ex-SPY column.

## 6. Survivorship

Momentum-style results are the most exposed. Stocks that later joined the S&P 500 after strong runs carry those runs
in our history. I used three stress filters:
- (a) remove rows with a 1-year drawdown ≤ −50% (the briefing's test);
- (b) keep only large, liquid stocks (top half of the cross-section by 20-day dollar volume on that date), as a proxy
  for "already an index member then";
- (c) keep only stocks already in the data by 2002.

The ETF version (§4.5) is the survivorship-free check.

| Finalist | Filter | `alpha_dd` 60 T / V | `xsdd` 60 T / V | `xsdd` 120 T / V |
|---|---|---|---|---|
| F1 | none | +1.3 / +9.2 | 0.0 / +2.4 | +0.4 / +4.6 |
| F1 | drop dd ≤ −50% | +1.3 / +9.2 | +0.1 / +2.3 | +0.4 / +4.5 |
| F1 | large, liquid | +0.6 / +11.0 | −0.8 / +3.7 | −1.0 / +6.2 |
| F1 | listed by 2002 | +1.1 / +6.6 | +0.1 / **−0.4** | +0.4 / **−0.3** |
| F2 | none | −0.3 / −2.2 | +0.9 / +0.8 | +1.6 / +2.2 |
| F2 | drop dd ≤ −50% | −0.1 / −1.9 | +0.9 / +1.0 | +1.8 / +2.5 |
| F2 | large, liquid | −1.4 / −2.2 | **−0.3 / +0.3** | **−1.2 / −0.7** |
| F2 | listed by 2002 | −0.5 / −3.5 | +0.7 / −0.5 | +1.3 / −0.6 |
| F3 | none | +2.7 / +6.3 | −0.7 / −1.1 | −1.1 / −1.6 |
| F3 | drop dd ≤ −50% | +2.9 / +6.3 | 0.0 / −1.0 | −0.1 / −1.6 |
| F3 | large, liquid | +2.6 / +7.0 | −1.1 / −1.6 | −1.9 / −2.3 |
| F3 | listed by 2002 | +2.7 / +6.1 | −0.6 / −1.4 | −0.6 / −2.5 |

What this shows:
- **F1's Validation selection edge disappears for stocks that were already listed in 2002.** It comes from younger
  names, which is the inclusion-bias pattern the CIO warned about.
- **F2's edge disappears in large, liquid stocks.**
- Removing the deepest drawdowns changes little for any finalist; they are not deep-crash signals.

## 7. Finalists (chosen on Validation; precise enough to rerun on Test)

The code is `scripts/C_freeze.py:build_masks()`. It builds boolean signals aligned to `bt.load_panel()` rows for every
date, including Test, and evaluates nothing. Score each with `bt.evaluate(mask, name)` using the standard settings
(20-day de-duplication, 0.2% cost). Please also report `xsdd_alpha` via `scripts/C_common.py:xs_eval`. My suggested
pass rule for Test is **`alpha_dd` at 60 days > 0 with t > 2 *and* `xsdd` at 60 days > 0**.

**F1, "correction momentum leaders" (CIO 6).** BUY at the next open when:
- `spy_dd_252 <= -0.10`, and
- the stock's `ret_252` is in the top 20% of all stocks with a value that day: `ret_252.groupby(date).rank(pct=True) >= 0.8`.

Mechanism, if real: in corrections investors sell what they can, and the stocks with the strongest 12-month demand
recover their leadership first. Expected to fail if, as in 2008–09 and at the ETF level, the correction reverses
leadership.

**F2, "fell alone in a calm market" (H16, reversed).** BUY when all of these hold:
- `dd_60 <= -0.15` today and `dd_60 > -0.15` on the stock's previous row (the first cross);
- the sector ETF's 60-day return, `ret_60 - rel_sec_60`, is `>= -0.02`;
- `spy_dd_252 > -0.05`.

Mechanism, if real: a stock-specific drop in a calm market is an overreaction to company news; sector-wide drops carry
persistent fundamental news. It fails the `alpha_dd` bar on Train and Validation. It is included because it is the one
stock-selection effect positive on `xsdd` in both splits.

**F3, "RS-bottom model, top quintile" (separate predictive model).**
- Universe: `dist_sma200_atr < 0` and (`spy_dd_252 <= -0.10` or `sec_dd_252 <= -0.10`) and `rk_sec20 >= 0.5` and
  `rk_rel_sec_peak >= 0.5` (definitions in `scripts/C_features.py`).
- Score: the frozen LightGBM model `results/C/F3_lgb_frozen.txt`, fitted once on Train only. Features are `C_model.FEATS
  + C_model.CFE`, in that order.
- BUY when the score is `>= 0.07815925`.

`build_masks()` reproduces the Train and Validation masks exactly; I checked this.

### 7.1 Train and Validation tables
Values in % except n. Each cell is Train / Validation.

| | h | n | `alpha` (t) | **`alpha_dd` (t)** | `xsdd` (t) | ex SPY | ex sector | hit | MAE | MFE | too early |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 20 | 4,332 / 897 | −0.7 (−0.2) / +2.0 (1.1) | +0.4 (1.0) / +4.0 (2.0) | 0.0 / +0.9 (2.7) | −0.4 / +0.4 | −0.2 / +1.0 | 55 / 70 | −8.1 / −10.0 | 8.5 / 11.0 | 9 / 23 |
| F1 | 60 | | −1.7 (−0.5) / +5.4 (4.8) | +1.3 (0.9) / +9.2 (11.8\*) | 0.0 (0.2) / +2.4 (4.5) | −0.4 / +1.9 | −0.1 / +3.3 | 59 / 80 | −13.2 / −10.8 | 14.9 / 22.4 | |
| F1 | 120 | | −1.2 (−0.2) / +6.8 (4.0) | +4.1 (1.8) / +11.7 (11.3\*) | +0.4 (0.5) / +4.6 (11\*) | +0.4 / +4.3 | +0.6 / +5.6 | 64 / 84 | −17.7 / −11.7 | 22.5 / 35.6 | |
| F2 | 20 | 3,117 / 1,194 | +0.7 (1.9) / −0.1 (−0.2) | 0.0 (0.0) / −1.3 (−1.5) | +0.4 (2.4) / +0.4 (1.2) | +1.0 / +0.7 | +1.0 / +0.6 | 56 / 55 | −7.1 / −7.4 | 9.2 / 8.8 | 8 / 8 |
| F2 | 60 | | +0.6 (1.5) / +0.7 (0.4) | −0.3 (−0.1) / −2.2 (−1.0) | +0.9 (1.8) / +0.8 (1.5) | +2.7 / +2.0 | +2.7 / +1.9 | 60 / 62 | −11.4 / −12.4 | 17.1 / 17.1 | |
| F2 | 120 | | +1.2 (1.1) / +4.0 (2.3) | −0.4 (−0.5) / −0.1 (−0.2) | +1.6 (2.1) / +2.2 (2.2) | +5.9 / +5.8 | +5.7 / +5.4 | 64 / 65 | −14.8 / −17.4 | 27.0 / 29.3 | |
| F3 | 20 | 1,537 / 622 | +2.0 (3.2) / +3.5 (1.1) | +1.8 (2.0) / +2.4 (0.0) | −0.3 / −0.6 | +0.2 / −0.5 | 0.0 / −0.5 | 65 / 68 | −8.0 / −10.2 | 10.5 / 10.5 | 12 / 27 |
| F3 | 60 | | +3.7 (4.0) / +10.1 (4.8) | +2.7 (1.3) / +6.3 (1.2) | −0.7 / −1.1 (−1.7) | +0.9 / +0.4 | −0.6 / +0.3 | 71 / 84 | −11.9 / −11.3 | 17.8 / 21.6 | |
| F3 | 120 | | +10.7 (3.8) / +11.3 (4.6) | +8.4 (0.5) / +5.7 (1.4) | −1.1 / −1.6 | +1.1 / +1.6 | −1.7 / +2.1 | 81 / 87 | −13.3 / −11.8 | 26.6 / 33.2 | |

\* About 10–15 Validation months; the t-statistic is unreliable (see §2).

Notes on the other columns:
- The median time-to-positive is 1–2 trading days for every finalist and baseline. It counts the first close above the
  entry open, so it does not separate them.
- The 5- and 10-day numbers are in `results/C/finalists_tables.csv`. All three finalists are flat at 5–10 days (within
  ±0.4% `alpha_dd` for F1 and F2).

### 7.2 Regime breakdown (60-day `alpha_dd`; `results/C/finalists_regimes.csv`)
- **F1:**
  - Train: GFC 2008–09 −1.0% (n 2,402) vs other years +4.1%; SPY drawdown < −20%: −1.2% vs −20…−10%: +3.1%.
  - Validation: Covid +8.7%, other +10.4%.
  - Momentum fails in the deep part of real bear markets.
  - By year, 60-day `alpha_dd` is negative in 2002, 2008 and 2009, and positive in 2003, 2010–11 and 2015–20.
- **F2:**
  - Almost all signals come in SPY > 200-day, low or middle VIX.
  - `alpha_dd` is −0.5% to −3.3% there.
  - Its `xsdd` is positive in 13 of 18 years.
- **F3:**
  - Train: GFC −2.0% vs other +5.8%; the deepest stress (SPY < −20%) −2.2%.
  - It works in moderate corrections and fails in crashes.

### 7.3 Portfolio simulation
Settings (`bt.portfolio_sim`):
- hold 60 days, 20 slots;
- idle cash in SPY;
- 0.1% cost per side;
- excess CAGR is versus SPY.

| | Train excess CAGR | Validation excess CAGR | Max drawdown T / V (SPY −55 / −34) | Avg positions |
|---|---|---|---|---|
| F1 | −1.0% | +5.6% | −57% / −36% | 5.3 / 4.2 |
| F2 | +8.1% | +11.5% | −57% / −41% | 13.9 / 17.5 |
| F3 | +0.5% | +0.1% | −59% / −36% | 3.5 / 4.6 |
| Reference: random stock every day | +10.5% | +1.5% | −52% / −39% | 19.7 |
| Reference: 15% decline | +8.7% | +5.8% | −67% / −45% | 19.1 |
| Reference: any stock while SPY ≤ −10% (same exposure pattern as F1) | +1.6% | +1.2% | −59% / −33% | 5.3 / 4.2 |

In this survivor universe, random stock-buying beats SPY by 10% a year in Train. That is survivorship, not skill.
Against the right reference:
- F2 loses to random in Train and wins in Validation.
- F1 loses to its own exposure-matched reference in Train and wins in Validation.
- F3 adds nothing.

## 8. What failed and why
- **"Resilience reveals strong holders" (H9):** the data show the opposite market behaviour. Forced selling in a
  correction hits high-beta, liquid names hardest, and the rebound is a beta rebound. Resilient names are mostly
  low-beta defensives that lag the rebound. Matching depth removes the effect in both directions. The ETF test, with
  no survivorship, agrees.
- **H10:** "RS turning up below the 200-day average" is a disguised depth signal. All of its `alpha` is "this stock is
  down".
- **CIO 5 (biggest losers):** the raw rebound is real in this universe but it is depth plus beta. It is the setup most
  inflated by survivorship: every 2008 loser in our data survived. Its `alpha_dd` is +1.5 / −1.0 at 60 days.
- **The RS-bottom model** found that the only predictable thing in this universe is *when* stress peaks, not *who* is
  relatively strong.
- **Using `alpha_dd` alone would have produced false positives.** Every "buy resilient stocks in a correction" variant
  shows +5 to +10% Validation `alpha_dd` with tiny same-date selection value. Without the date-matched check these
  would have looked like discoveries.

## 9. New hypotheses for the backlog
1. **Fix the bar.** Add a date-matched depth benchmark (`xsdd`, in `C_common.add_xs_bench`) to `bt`, alongside the
   year-matched `alpha_dd`. Then decompose every signal into "timing" (`alpha_dd − xsdd`) and "selection" (`xsdd`).
   This affects every team's correction-period results.
2. **Beta-adjusted losers in corrections.** Is CIO 5's raw rebound fully explained by `beta_60`? Test losers within a
   beta bucket on the same date.
3. **Idiosyncratic overreaction (from H16):** stock-specific drops in calm markets, split by the size of the residual
   (stock minus beta × sector) move and by gap vs grind. This overlaps H15 (gaps) and needs earnings dates
   (EDGAR 8-K 2.02).
4. **Momentum in corrections, survivorship-free:** test on a point-in-time membership universe (CRSP or Norgate) before
   believing F1; the "listed by 2002" collapse is a strong warning.
5. **Correction depth × leadership:** leadership reversals happened in the −20%+ bear markets (2002, 2008) but not in
   shallow corrections. A rule such as "momentum only while SPY's drawdown is between −10% and −20%" is tempting but
   would be fitted on about 6 episodes. Hold it until more data exist.

## 10. Files
- Report: `research/buy_timing/C_relative_strength.md`.
- Scripts: `research/buy_timing/scripts/C_*.py` (features, common, baselines, episodes, h9, h10_h16, extra, model, etf,
  finalists, freeze, portfolio_ref).
- Results: `research/buy_timing/results/C/`:
  - `variants.csv`: every variant, all horizons, both splits (keep the last row per name);
  - `episodes_*.csv`, `etf_rotation_*.csv`;
  - `finalists_{tables,regimes,portfolio,survivorship,by_year}.csv`, `portfolio_references.csv`;
  - `model_lgb_importance.csv`, `model_{lgb,ridge}_pred.npy`, `F3_lgb_frozen.txt`.
- Cache: `research/buy_timing/cache/C_features.parquet` (git-ignored; rebuild with
  `python -m research.buy_timing.scripts.C_features`).
- Registry: 64 rows with agent "C" (62 signal variants + 2 aggregate rows for the descriptive episode and ETF views).
