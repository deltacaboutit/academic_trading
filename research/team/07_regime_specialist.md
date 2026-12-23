# 07 — Regime Specialist: how market regimes are detected, and how strategies behave inside them

*Agent 7, 2026-12-11. Research only. No production file was changed.*
*Scripts: `research/team/scripts/a07_regimes.py`, `research/team/scripts/a07_champion.py`.
Tables: `research/team/scripts/a07_out/*.csv`. Team deliverable: `research/team/regime_labels.csv`.*

## 0. Words used in this report

- **Regime**: a label for the kind of market we are in on a given day, for example
  "bull" (rising, calm) or "bear/high-volatility" (falling, frightened). A regime is
  only useful for trading if it can be known *on the day* (causal) and if it tells you
  something about what comes next.
- **Causal / look-ahead**: a value is causal if, on day *t*, it uses only data up to the
  close of day *t*. Look-ahead (hindsight) is using anything later.
- **Drawdown**: how far the price is below the highest price seen so far, e.g. −20% means
  20% below the running peak. "Max drawdown" is the worst such loss over a period.
- **Persistence**: how likely a regime is to still be in force tomorrow (or in a month).
  "P(stay)" = chance the label is the same the next day; "spell" = an unbroken run of days
  with the same label.
- **Risk overlay / risk dial**: a rule that reduces the amount invested (to cash or to a
  smaller position) when risk looks high. A "dial" scales exposure gradually; a "switch"
  goes all-in or all-out.
- **Sharpe**: excess return over cash per unit of volatility (higher is better).
  **Calmar**: annual return ÷ |max drawdown|.

All performance numbers below are from SPY (or the stated stock sample), daily, from
2001-10-29 to 2026-10-23 (the VIX file ends 2026-10-20; labels carry the last VIX value
forward at most 3 days). Signals are decided at the close of day *t* and traded at the
next open (the overnight gap is earned by the old position), every unit traded costs
0.10% (0.2% round trip), and cash earns the 3-month T-bill (FRED DTB3). The engine is
`research/raw_return_timing/engine.py` (`run`, lines 79-114). Splits follow the briefing:
Train 2001-10 → 2016-12, Validation 2017-01 → 2021-06, Test 2021-07 → end, with a
20-trading-day purge at the inner boundaries. Seven fixed strategies were tried (no
parameters were tuned by me), plus two champion position rules.

---

## 1. Summary (plain English)

1. **Regimes predict risk, not return.** In 25 years of SPY data, the VIX on day *t* has a
   0.72 correlation with the realised volatility of the next 20 days, but only 0.07 with the
   next 20 days' return; "SPY above its 200-day average" has a 0.01 correlation with the next
   20 days' return. Average next-20-day return is ≈ +0.8–0.9% in *both* bull and bear trend
   regimes; what differs is the volatility (12.6% vs 26.5% a year).
2. **The best days live inside the worst regimes.** All 20 of SPY's best days and 19 of its
   20 worst days started from a day when SPY was below its 200-day average (a state that
   covers only 20% of days). 94% of the 20 best days followed a top-tercile VIX day. This is
   the mechanical reason every "go to cash when stressed" rule cuts drawdowns but also misses
   rebounds.
3. **Over our 8 named stress episodes, the SMA200 filter saved most of the declines but
   missed almost all of the recoveries**: compounded over the 8 declines it lost 67% vs 93%
   for buy-and-hold, but over the 6 months after each trough it made +43% vs +592%.
4. **No simple long-only regime rule beat buy-and-hold on raw return** in any split. The
   best risk-adjusted ones (12-1 momentum, "half size in bear/high-vol", and an unlevered
   VIX dial) roughly matched or slightly improved Sharpe and clearly cut drawdowns, at a
   cost of 1–3 percentage points of annual return. Consistent with the earlier
   raw-return timing study.
5. **The champion rating is not a regime-aware risk overlay.** On a 40-stock sample it is
   *more* invested during market stress than in calm (the reversal votes buy dips), and
   it trails its own buy-and-hold in nearly every regime.
6. **Audit**: `atrade/regime.py` is causal on the day, but its research history has
   test-set contamination (the 60→20-day switch and the drawdown presets were chosen with
   the test period in view), the "high-stress" threshold was tuned on a 60-day correlation
   but is applied to a 20-day one, and the overlay studies selected their recommended
   settings partly on test results and their code is not in the repo.

---

## 2. Audit of how regimes are detected in the code

### 2.1 `atrade/regime.py` (Phase 3 stress / capitulation, information only)

What it does: on SPY dates it builds a correlation proxy CORR20 = Var(SPY returns) ÷ mean
Var(stock returns) over 20 days (`atrade/regime.py:83-87`), a volatility spike VSPIKE =
VIX ÷ its 50-day mean (`:88`), drawdown from the running peak (`:89`) and extension vs the
200-day average (`:90`). "Major bottom" = VSPIKE > 1.3 and CORR20 > 0.26 and DD < −18%
(`:36-37, 40, 95-96`); "correction bottom" uses DD < −10%; "stress" = VSPIKE > 1.15 and
CORR20 > 0.22 (`:38-39, 100`). It is shown on the Rating tab with no vote (`app.py:66-73,
301-323`).

| # | Finding | Look-ahead? | Severity |
|---|---|---|---|
| A1 | All features are trailing windows or running maxima (`regime.py:83-90`). The reading on day *t* uses data to *t*. | No | — |
| A2 | "Drawdown from the all-time running peak" (`regime.py:9-11, 89`) is the running peak **since the data start, 2001-10-29**, not the true all-time high (SPY's March-2000 peak). In Oct-2002 the code shows −33% when the true drawdown from the 2000 peak was ≈ −49%. Causal, but mislabelled and data-start dependent; the −18% gate behaves differently in 2002 than it would with full history. | No (but mis-specified) | Low |
| A3 | The **stress threshold 0.22 was tuned on the 60-day correlation proxy** (`results/sentiment_tuning/phase3_model_market.json:7` `"corr_win": 60`; `frozen_research/phase3/phase3_regime.py:29, 77`), but `regime.py:100` applies it to **CORR20**. The two have different distributions (CORR20 sd 0.123 vs CORR60 sd 0.104 on our data). In practice the stress share changes only from 9.6% to 10.8% of days, so the effect is small, but the shipped label is not the tested label. | No (spec mismatch) | Low-medium |
| A4 | The "stock panel" is everything in `price_data/` except names starting with `_` and SPY (`regime.py:50-52`), so it includes QQQ, IWM and the sector ETFs, whose variance is lower than single stocks; the frozen panel builder even keeps SPY itself (`frozen_research/phase3/driver.py:52`). This nudges the proxy up. | No | Low |
| A5 | **Survivorship**: the panel is today's S&P 500. In 2002–2009 it holds only firms that survived to 2026 (no Lehman, no WaMu), so the average stock variance is understated and CORR20 overstated in early years — exactly the years used to tune the thresholds. | Universe hindsight | Medium |
| A6 | The reading is dated by the last VIX row because rows without VIX are dropped (`regime.py:91`). VIX on disk ends 2026-10-20 while SPY ends 2026-11-04, so the card can show a reading two weeks older than the chart. The caption does state the "as of" date (`app.py:319`). | No | Low |

### 2.2 The frozen Phase 3 research (`frozen_research/phase3/`)

| # | Finding | Look-ahead? | Severity |
|---|---|---|---|
| B1 | Features causal (`phase3.py:26-53`); ground truth uses a ZigZag swing filter on the full series, clearly marked "for SCORING only" (`phase3.py:60-78`). Fine as a scorer. | Scoring only | — |
| B2 | **Test-set contamination of the bottom rule.** The correlation window was changed from 60 to 20 days *because* the rule missed the 2025-04-08 low, which is in the test period (`PHASE3_FINDINGS.md:38-48`; `phase3_bottom_variants.py:1-6`). The thresholds were re-tuned on pre-2016 data, but the *choice of variant* was triggered by a test failure, so the quoted 80% test recall is no longer a clean out-of-sample number. The write-up is honest about the reason, but not about the consequence. | Selection on test | Medium |
| B3 | The two drawdown presets (−18% "major", −10% "correction") were picked from a sensitivity table computed on **2010→now**, which includes the whole test period (`PHASE3_FINDINGS.md:50-79`). | Selection on test | Medium |
| B4 | Lenient scoring: an alert *cluster* counts as a hit if any true low is within ±25 trading days of either end (`phase3_turns.py:21, 45`); long stress clusters can "catch" lows weeks away, and precision is per cluster not per day. Recall/precision are therefore optimistic. | No | Low-medium |
| B5 | Tuned optima sit on grid edges: stress `vspike > 1.15` is the top of its grid and `corr > 0.22` the bottom (`phase3_regime.py:47`); the bottom rule's `dd < −0.18` is the deepest value tried (`phase3_turns.py:73`). Edge optima suggest the true optimum lies outside what was searched, and invite more searching. | No | Low |
| B6 | The 2016 tune/test split is not the team's calendar split (2017/2021). Results are not directly comparable with the team baseline. | No | Low |

### 2.3 The volatility overlays (`results/sentiment_tuning/REGIME_OVERLAY.md`, `SECTOR_OVERLAY.md`)

| # | Finding | Look-ahead? | Severity |
|---|---|---|---|
| C1 | **The code is not in the repo** ("Code: `scratchpad/regime.py`", `REGIME_OVERLAY.md:3`; "`scratchpad/sector_overlay.py`", `SECTOR_OVERLAY.md:3`). The numbers cannot be reproduced or audited. | Unknown | Medium |
| C2 | The "recommended" settings were chosen as "stable across periods", i.e. using test results (`REGIME_OVERLAY.md:54-61`); the sector overlay's W=100 and "best risk-adjusted overall" were picked on test Calmar 0.70 (`SECTOR_OVERLAY.md:46-50, 80`). This is selection on the test set. The headline (drawdown cut, return halved) is robust; any Calmar claim is not. | Selection on test | Medium |
| C3 | Execution is "read at the prior close, applied to the next day's return" (`REGIME_OVERLAY.md:20`), i.e. close-to-close, not next-open; cash at 0% (`:69`). I re-ran the VIX>20-day-average half of that rule on SPY with both conventions: close-to-close is *not* flattering here (CAGR 1.6% vs 2.0% with next-open, T-bill cash, 0.1%/switch), so I found no execution look-ahead. The rule's real problem is turnover: ~39 position changes a year → ≈ 3.9%/yr in costs. | No | Low |
| C4 | VXV (needed for the term-structure leg) is not on disk; it came from FRED and is undocumented in `price_data/`. | Data provenance | Low |

### 2.4 Trend state in `atrade/trend.py` — the one regime that *does* affect the champion

`trend_state` (`atrade/trend.py:58-83`) labels each day +1/−1/0 from the slope of the last
100 closes and the share of those days above the 50-day average (settings
`atrade/config.py:39-41`). It is causal (sliding windows ending at *t*, `trend.py:75-82`).
It is used as a **regime gate in the rating**: a non-pattern reversal vote against a strong
trend is set to zero (`atrade/rating.py:55-57`), and as an information label on chart
patterns (`atrade/patterns.py:120-122`, `atrade/analysis.py:137, 146`). No look-ahead found.
The trend-signal filters are also causal: a signal is dated on the day the filter is
satisfied, not the cross day (`trend.py:26-54`, signal index `e` at `:97-105`).

Nothing else in the rating engine is regime-conditioned: no volatility scaling, no stress
gate, no drawdown rule (`atrade/rating.py:41-97`).

---

## 3. The causal regime labelling (`research/team/regime_labels.csv`)

One row per SPY trading day, 2001-10-29 → 2026-10-23 (6,287 rows). Every column except
the last two uses only data up to that day's close.

| Column | Definition | Warm-up |
|---|---|---|
| `trend`, `trend_label` | 1/"bull" if SPY close > its 200-day SMA, else 0/"bear" | 200 days |
| `vix_pctile`, `vol_label` | percentile of today's VIX within the trailing 756 trading days (≥ 252); terciles low / mid / high | 252 days |
| `vix_level_label` | absolute VIX < 15, 15–25, > 25 | none |
| `drawdown`, `dd_label` | SPY / running peak since 2001-10-29 − 1; near-high (> −5%), pullback (−5…−10%), correction (−10…−20%), bear (< −20%) | none (note A2) |
| `trend_vol` | trend × (VIX top tercile vs not): bull/normal-vol, bull/high-vol, bear/normal-vol, bear/high-vol | 252 days |
| `corr20`, `corr60`, `vspike`, `p3_stress`, `p3_stress_corr60`, `p3_bottom_major` | the `atrade/regime.py` formulas, same constants; `p3_stress_corr60` is the label as originally tuned | 20–60 days |
| `vix_above_ma20` | VIX > its 20-day mean (half of the REGIME_OVERLAY rule) | 20 days |
| `episode`, `episode_phase` | **HINDSIGHT — reporting only, never a feature.** Named episodes: 2002 bear, 2008-09 GFC, 2011, 2015-16, 2018 Q4, 2020 Covid, 2022 bear, 2025 April. "decline" = SPY peak → trough (located in the data within ±21 calendar days of the textbook dates); "recovery" = the 126 trading days after the trough. | — |

Use the label **at the previous close** when attributing a day's return (that is what the
scripts do), so that the regime is one an investor could have seen before the open.

---

## 4. Results

### 4.1 Headline: simple long-only strategies on SPY

| Strategy | Full CAGR | Full max DD | Full Sharpe | Test CAGR | Test max DD | Test Sharpe | Avg exposure | Turnover/yr |
|---|---|---|---|---|---|---|---|---|
| Buy & hold SPY | **10.1%** | −55.2% | 0.52 | 12.5% | −24.5% | 0.57 | 100% | 0 |
| SMA200 filter | 6.8% | −31.7% | 0.47 | 9.7% | −18.7% | 0.56 | 80% | 6.3 |
| 12-1 momentum (time-series, monthly) | 9.6% | −33.7% | **0.57** | **12.7%** | −18.8% | **0.66** | 84% | 0.7 |
| VIX > 20-day mean → cash | 2.0% | −43.4% | 0.08 | 4.9% | −20.3% | 0.16 | 59% | 39.2 |
| Phase-3 stress → cash | 8.2% | −49.2% | 0.50 | 9.2% | −20.5% | 0.43 | 89% | 12.4 |
| VIX dial: exposure = min(1, 15/VIX), 10% band | 7.5% | −32.6% | 0.54 | 9.0% | **−16.9%** | 0.49 | 81% | 3.1 |
| Half size when bear **and** VIX top tercile | 9.1% | −37.3% | 0.55 | 11.7% | −20.7% | 0.60 | 93% | 2.8 |

(Full = 2001-10-29 → 2026-10-23; Test = 2021-07 → 2026-10 after the purge. Train and
Validation are in `a07_out/headline_by_split.csv`. In Validation (2017–2021, with Covid)
"Phase-3 stress → cash" had Sharpe 1.21 vs 0.85 for buy-and-hold — but it lost in both Train
and Test, so that one window is luck of where Covid fell.)

Only 12-1 momentum matched buy-and-hold on return in the Test split (+0.2 points, well
within noise; it trailed in Full by 0.5 points). No rule beat buy-and-hold on raw return in
Full or Train. Seven variants tried, none tuned; I did not run a Reality Check because no
rule even beats the benchmark on point estimate in Full.

### 4.2 Performance inside each regime (SPY buy-and-hold, label at the previous close, Full period)

| Regime | Share of days | B&H annualised mean return | B&H annualised vol | B&H Sharpe | Next-20-day return (HAC t) | Next-20-day vol |
|---|---|---|---|---|---|---|
| Bull (SPY > SMA200) | 77% | 11.0% | 12.9% | 0.72 | +0.9% (t 4.7) | 12.6% |
| Bear (SPY < SMA200) | 20% | 17.1% | 32.3% | 0.49 | +0.8% (t 1.1) | 26.5% |
| VIX low tercile | 42% | 7.8% | 10.5% | 0.57 | +0.8% (t 4.2) | 11.1% |
| VIX mid tercile | 25% | 14.3% | 14.3% | 0.88 | +0.9% (t 3.0) | 14.1% |
| VIX high tercile | 29% | 17.5% | 28.2% | 0.57 | +0.9% (t 1.7) | 22.7% |
| Phase-3 stress | 11% | 21.2% | 36.5% | 0.54 | +1.0% (t 1.1) | 27.4% |
| Drawdown < −20% | 12% | 26.4% | 35.0% | 0.74 | +1.6% (t 1.8) | 27.4% |
| Correction (−10…−20%) | 14% | 4.3% | 24.0% | 0.11 | +0.4% (t 0.6) | 21.0% |

(Annualised mean = arithmetic daily mean × 252; in high-volatility regimes the compound
return is lower by roughly half the variance, e.g. ≈ 11% for the bear row.)

How the strategies fare inside regimes (annualised arithmetic mean, Full):

| Regime | B&H | SMA200 | 12-1 mom | VIX→cash | P3 stress→cash | VIX dial | Half size |
|---|---|---|---|---|---|---|---|
| bull / normal-vol (63% of days) | 9.6% | 9.5% | 9.0% | 2.1% | 8.6% | 8.5% | 9.7% |
| bull / high-vol (14%) | 17.4% | 15.5% | 15.5% | −0.7% | 10.0% | 8.9% | 16.4% |
| bear / normal-vol (4%) | 20.1% | −2.4% | 18.8% | 8.9% | 23.5% | 17.9% | 19.2% |
| bear / high-vol (15%) | 17.5% | −1.7% | 14.5% | 8.1% | 10.1% | 6.8% | 7.3% |

Test-period version (`a07_out/perf_by_regime.csv`) tells the same story; in Test, SPY earned
+45% annualised during bull/high-vol days and +23% during bear/high-vol days.

### 4.3 Where the extreme days happen (label at the previous close)

| Set of SPY days | Share after a "bear" (below-SMA200) day | Share after a VIX-top-tercile day | Share after a Phase-3 stress day |
|---|---|---|---|
| Base rate (all days) | 20% | 29% | 11% |
| 20 best days | **100%** | 94% | 80% |
| 20 worst days | 95% | 100% | 80% |
| 100 best days | 96% | 91% | 49% |
| 100 worst days | 73% | 90% | 52% |

### 4.4 Named episodes: decline vs recovery (compound return over each window)

| Episode (phase) | B&H | SMA200 | 12-1 | VIX→cash | P3→cash | VIX dial |
|---|---|---|---|---|---|---|
| 2008-09 GFC decline | −54.8% | −13.5% | −12.9% | −35.9% | −43.3% | −31.4% |
| 2008-09 GFC recovery (6 m) | +51.8% | +9.5% | +0.1% | +27.0% | +51.8% | +18.7% |
| 2020 Covid decline | −33.4% | −18.9% | −33.4% | −0.4% | −3.8% | −15.7% |
| 2020 Covid recovery | +47.9% | +9.0% | +38.7% | +25.8% | +22.9% | +14.6% |
| 2022 bear decline | −24.1% | −9.2% | −11.6% | −13.3% | −18.5% | −16.6% |
| 2022 bear recovery | +16.7% | −4.8% | +2.2% | +8.3% | +7.2% | +9.7% |
| **All 8 declines, compounded** | −92.7% | −67.4% | −83.8% | −69.8% | −82.7% | −78.6% |
| **All 8 recoveries, compounded** | +592% | +43% | +270% | +184% | +329% | +206% |
| **All 16 windows** | −42.3% | −53.3% | −40.1% | −14.3% | −25.6% | −34.5% |

Reading: trend filters (SMA200, 12-1) are late *in* and late *out*. They protect well in slow
bears (2008, 2022) but are still out when the rebound starts. The VIX-spike switch did best
across the episode windows (−14% vs −42%) but has the worst full-history return (2.0%/yr),
so its losses are in the *calm* years: whipsaw and ≈ 3.9%/yr of trading costs. The
episode table is hindsight-selected, so it shows the *mechanism*, not an expected result.

### 4.5 Persistence and transitions (daily labels, Full)

| Label / state | P(same tomorrow) | Number of spells | Mean spell | Median spell | Spells ≤ 5 days |
|---|---|---|---|---|---|
| Bull (> SMA200) | 0.984 | 78 | 62 days | 4 days | 59% |
| Bear (< SMA200) | 0.939 | 78 | 16 days | 3.5 days | 59% |
| VIX high tercile | 0.912 | 161 | 11 days | 3 days | 70% |
| Drawdown < −20% | 0.967 | 25 | 30 days | 3 days | 60% |
| Phase-3 stress | 0.772 | 155 | 4.4 days | 2 days | 82% |

21-trading-day-ahead transition matrix for `trend_vol` (rows = today):

| today \ in 21 days | bear/high | bear/normal | bull/high | bull/normal |
|---|---|---|---|---|
| bear/high-vol | 0.67 | 0.10 | 0.11 | 0.12 |
| bear/normal-vol | 0.21 | 0.30 | 0.01 | 0.48 |
| bull/high-vol | 0.14 | 0.01 | 0.48 | 0.38 |
| bull/normal-vol | 0.03 | 0.02 | 0.09 | 0.86 |

Regimes are persistent on average (long spells dominate the day count) but the raw labels
**flicker**: most spells are under a week. Phase-3 stress is the least persistent (median
2 days). Any rule built on these labels needs hysteresis (bands, confirmation days, or
monthly decisions — 12-1 momentum's monthly schedule is why its turnover is 0.7/yr).

### 4.6 Champion rating by regime

40 stocks drawn at random (seed 7) from the 98 rating files Agent 6 had written at the time
(`research/team/baseline/ratings/`, variant "default"); because Agent 6 runs alphabetically
the sample is tickers A–C only (list in `a07_out/champion_sample_tickers.csv`). Equal-weight,
daily rebalanced, same costs and execution. "Strict" = long only while rating = +1
(`research/team/scripts/baseline.py:235-242`); "sticky" = enter on +1, exit on −1.

| | Own B&H CAGR | Strict CAGR (exposure) | Sticky CAGR (exposure) |
|---|---|---|---|
| Full | 17.2% (max DD −51%) | 2.0% (13%), max DD −20% | 11.5% (74%), max DD −44% |
| Test | 9.5% | 3.2% (13%) | 7.8% (68%) |

| Market regime (Full, annualised mean) | Own B&H | Strict (exposure) | Sticky (exposure) |
|---|---|---|---|
| bull / normal-vol | 14.8% | 2.5% (13%) | 9.6% (75%) |
| bull / high-vol | 23.6% | 5.0% (20%) | 20.4% (79%) |
| bear / high-vol | 25.2% | −1.3% (14%) | 16.8% (76%) |
| Phase-3 stress | 20.1% | 3.9% (25%) | 19.2% (81%) |
| no stress | 17.7% | 1.9% (12%) | 11.3% (73%) |

The champion is **more** invested during market stress (strict 25% vs 12%) because its
reversal votes buy oversold stocks. That is the right side of the rebound asymmetry, but it
is not a risk control, and the champion still trails buy-and-hold in every regime. Its low
drawdown in "strict" mode comes from being in cash 87% of the time, not from regime skill.
(Survivorship: all 40 are today's S&P 500 members, which inflates the buy-and-hold column.)

### 4.7 Stock-level check (40 random full-history stocks, `a07_out/stock_sample_40.csv`)

Each stock timed by its own SMA200 or own 12-1 momentum, equal-weight: Full CAGR 8.9%
(SMA200) and 10.0% (12-1) vs 16.2% for the same stocks bought and held; in Test 2.7% and
7.1% vs 9.7%. In bear/high-vol market regimes the stocks' own buy-and-hold earned 25.8%
annualised vs 2.2% for own-SMA200: the same rebound effect, larger at stock level.

---

## 5. What a regime model could legitimately do in a long-only fund

**Legitimate use: a risk dial (position sizing), not a return timer.**

- Volatility *is* forecastable (VIX → next-20-day volatility, correlation 0.72; volatility
  persists for weeks). Return is not (correlation 0.07). So regime information should set
  *how much* risk to take, not *whether* the market will go up.
- A gradual, unlevered dial (e.g. exposure = min(1, 15/VIX) with a 10% band, or half size in
  bear/high-vol) gave the best drawdown control per point of return given up: max DD
  −55% → −33% (dial) or −37% (half size) at a cost of 2.6 or 1.0 points of CAGR, Sharpe
  roughly unchanged (0.54–0.55 vs 0.52). Honest expectation: **lower return, smaller
  crashes, similar Sharpe**. It will lag in every V-shaped rebound.
- **Switches to 100% cash are the worst form**, because the largest up-days come right
  after the scariest days. Prefer partial reductions and slow re-entry rules that do not
  require "calm" to return before buying back.
- Use stress detectors (Phase 3) as **context and as a "do not panic-sell" flag**, not as
  a sell signal: their forward return is, if anything, higher than average (Test: +3.5%
  next 20 days during stress vs +0.7% otherwise).
- Inside the champion, a regime layer could scale the *size* of buy signals by inverse
  volatility (risk parity across stocks and time) instead of changing which signals fire.
  This keeps the rating's contrarian dip-buying while capping position risk.
- What it cannot do: beat buy-and-hold on raw return without leverage. The earlier study
  (`research/raw_return_timing/FINDINGS.md`) found leverage only helped through the leverage
  itself, which is outside a long-only, unlevered mandate.

---

## 6. Top 3 weaknesses of this work

1. **Few independent episodes.** 25 years contain about 8 real stress episodes; every
   regime statistic is dominated by 2008 and 2020. Regime-conditional means have wide
   error bars (most bear-regime HAC t-stats are around 1), and the Test split has only 37
   days in the < −20% drawdown state.
2. **Champion sample is biased and small**: 40 tickers from A–C only (what existed when I
   ran), and all are current S&P 500 members. Re-run `a07_champion.py` once Agent 6
   finishes; the script samples from whatever files exist.
3. **The episode calendar and the choice of label thresholds (200 days, terciles over 3
   years, −5/−10/−20% drawdown bands, 15/VIX) are conventional but chosen by me with
   general knowledge of market history**; they were not tuned, but they are not blind
   either. VXV and the sector-implied-vol series were not used (not on disk), so I did not
   reproduce the term-structure half of the REGIME_OVERLAY rule.

## 7. Testable hypotheses

**H1 — An unlevered volatility dial improves risk-adjusted return across the stock universe
without being tuned on the test set.**
Why: volatility is forecastable and returns are not, so scaling exposure by forecast vol
should lower risk more than return. Test: exposure_t = min(1, target / σ̂_t) with σ̂ =
VIX/100 (market) or the stock's own 20-day realised vol, target fixed at the Train-period
median vol, 10% band; apply to every stock and to the champion's sticky positions; next-open,
0.1%/unit, T-bill cash. Pass: Test-split Sharpe higher than buy-and-hold in ≥ 60% of
stocks, equal-weight portfolio HAC t-test of Sharpe difference (or daily excess return per
unit vol) significant after Holm across ≤ 4 variants, and max DD lower; state the CAGR cost.
Data: have it (price_data, _VIX, DTB3).

**H2 — Partial de-risking with "buy-back on stress" beats all-or-nothing switches on raw
return.**
Why: rebounds start inside stress (100% of the 20 best days followed a bear-trend day).
A rule that halves exposure when SPY < SMA200 but restores full exposure when a Phase-3
capitulation flag fires should keep the drawdown cut and recapture rebounds. Test: compare
SMA200 switch, SMA200 half-size, and SMA200 half-size + capitulation re-entry, thresholds
frozen as shipped in `atrade/regime.py`; SPY + 11 sector ETFs, Train/Val/Test. Pass: Test
CAGR within 1 point of buy-and-hold **and** max DD at least 25% smaller, with White's
Reality Check p < 0.10 on the Sharpe difference across the 3 variants. Data: have it
(note survivorship in the correlation panel).

**H3 — The champion's edge, if any, is regime-dependent: its buy signals add value only
in high-volatility regimes.**
Why: its reversal votes buy dips; dips bought in high-vol regimes are followed by rebounds,
dips in calm regimes are not. Test: across all 529 rating files, average next-open-to-20-day
return after a new +1 rating minus the stock's own unconditional 20-day return, split by the
`trend_vol` label at signal date; HAC errors clustered by date. Pass: excess return > 0 with
t > 2 in bear/high-vol and bull/high-vol in both Train and Test, and ≤ 0 in bull/normal-vol.
If it passes, a challenger could restrict champion buys to high-vol regimes. Data: needs the
complete rating set from Agent 6.

**H4 — Hysteresis removes most whipsaw cost from VIX-based overlays.**
Why: the VIX>20-day-average switch flips 39 times a year and loses ≈ 3.9%/yr to costs;
stress spells have a median of 2 days. Test: require the condition for k ∈ {3, 5} days to
exit and k days of the opposite to re-enter (k chosen on Train only), SPY, next-open, costs.
Pass: Test turnover < 10/yr and Test CAGR improves by ≥ 2 points over the raw rule while
keeping ≥ 70% of its drawdown reduction. (It will still not beat buy-and-hold on return;
the question is whether it becomes a usable risk dial.) Data: have it.

## 8. What I need from other team members

- **Agent 6 (baseline)**: the full rating set (all 529 tickers, both `default` and
  `passed` variants) so H3 and §4.6 can be re-run without the A–C bias; and confirmation
  that `pos_champion` "strict" is the official position convention.
- **Risk / portfolio agents (8, 9)**: use `research/team/regime_labels.csv` (label at
  *t−1*) for all "results by regime" tables so the team reports on the same regime
  definitions; tell me if you need other buckets.
- **Data / integrity agent (4)**: document VXV and other FRED vol indices if they are to be
  added to `price_data/`, and check the VIX file's end date (2026-10-20, two weeks before
  SPY's).
- **Statistics agent**: a shared helper for HAC t-tests of Sharpe differences, so H1/H2
  use the same test as everyone else.
- **Owner / lead**: decide whether to fix the A3 threshold mismatch in `atrade/regime.py`
  (either re-tune 0.22 on CORR20 using pre-2016 data, or compute stress from CORR60 as
  tuned). I did not change it.
