# 02 — Senior Technical Analyst: indicator inventory and judgement

Agent 2, 2026-12-11. Branch `claude/charming-ride-4whsc9` (PR #13 code). No production file was
changed. Everything here can be re-run:

| Script (research only) | What it does | Output |
|---|---|---|
| `research/team/scripts/a02_rule_audit.py` | runs `analyze()` with the shipped `DEFAULTS` on 40 stocks; rule counts, Validation and Final-test results, daily vote series, rating diagnostics | `research/team/a02_data/*.csv`, `vote_series.pkl` |
| `research/team/scripts/a02_redundancy.py` | correlation of the rules' daily votes | `a02_data/vote_corr.csv`, `redundant_pairs.csv` |
| `research/team/scripts/a02_bucket_mix.py` | what makes a BUY / SELL day; how long pattern votes stay live (8 stocks) | `a02_data/bucket_mix.csv`, `pattern_live_days.csv` |
| `research/team/scripts/a02_truncation_check.py` | end-to-end look-ahead check of the rating on real data | printed |
| `research/team/scripts/a02_write_inventory.py` | the inventory table | `research/team/indicator_inventory.csv` (68 rows) |

**Data, periods and costs used for every number below** (unless a line says otherwise):
40 stocks drawn at random (seed 2) from the S&P 500 members whose price history starts in 2001
(AIG, ALGN, APH, AZO, BRO, CHD, CINF, CL, COO, CRL, CTSH, D, DGX, DTE, ED, FE, FFIV, FITB, GL, GPC,
KLAC, L, LLY, MS, MSFT, NKE, NTAP, ODFL, OKE, PHM, PPL, PTC, SPGI, TECH, UNH, UNP, URI, WAT, WMT, WST);
daily adjusted prices 2001-10-15 → 2026-10-20 (≈ 6,294 days, ≈ 1,000 stock-years). The blocks are the
engine's own per-stock 60/20/20 split (`atrade/validation.py:36-39`), which for these stocks gives
Training 2001-10 → 2016-10, **Validation 2016-10-13 → 2021-10-13, Final test 2021-10-14 → 2026-10-20**
(this is not the team's calendar protocol, but the dates are the same for all 40 stocks; there is no
explicit purge, but trades that run into the next block are cut, `atrade/analysis.py:67-77`).
Costs: engine default 0.10% one way (0.05% commission + 0.05% half spread), 0.2% round trip.
Rule tests use the engine's 10-day holding period (`judge_period`). Rating returns are sums of daily
log returns, entry at the next open, cash earns 0. Survivorship bias: these are today's index members,
so every "stock went up" number is flattering.

---

## 1. Words used in this report

- **Indicator**: a number computed from past prices each day (a moving average, RSI…).
- **Rule / signal**: a yes/no event built from indicators ("the 10-day average crossed above the
  50-day average today → buy"). The engine produces `Signal` records (`atrade/signals.py:7-28`).
- **Vote**: a signal that is still "live" and therefore counts in the rating on a given day.
- **Swing point / turning point**: a local high (peak) or low (trough). Here a day is a peak if its
  close is above the closes of the `w` days before **and the `w` days after** it
  (`atrade/turning_points.py:17-47`). So a peak is only *known* `w` days later — the classic way
  technical tools accidentally "see the future".
- **Look-ahead**: using information on day *t* that was not available at the close of day *t*.
  **Repainting**: an indicator whose past values change when new data arrive (common with swing
  points and smoothing).
- **HAC test**: a t-test whose standard error is corrected for overlapping 10-day returns
  (Newey-West). **Holm correction**: when ~30 rules are tested at once, each p-value is scaled up so
  that luck alone rarely produces a "pass". **Validation block**: the 2016-2021 data used to pick
  rules; **Final test**: 2021-2026 data never used for choosing.
- **Buy-and-hold (B&H)**: owning the stock the whole time.

---

## 2. The inventory (summary; full table in `research/team/indicator_inventory.csv`)

The engine has **19 building-block indicators/helpers**, **54 named signal rules** and **6
combination steps**. Of the 54 rules, **41 can vote** in the official rating; the rest are
benchmarks or add-ons.

| Group | Rules (file:line) | Votes? | Weight in its bucket | Signals per stock-year (40 stocks) |
|---|---|---|---|---|
| **Trend state** (+1/0/−1: 100-day regression slope and share of days above the 50-day average) | `trend.py:58` | **Yes, directly**: T = 0.5×state + … (`rating.py:70`) and it gates reversal votes (`rating.py:55`) | half of T | non-zero on 46% of days |
| **Trend rules (8)** | MA crossover 10/50 `trend.py:110`; MACD 12/26/9 `:117`; Momentum 12/9 `:124`; Breakout 20 and 50 `:134`; Price vs SMA 10/50/200 `:142` | Yes | average of live votes = other half of T | 34.6, 32.6, 18.4, 15.1, 12.8, 9.7, 6.4, 5.7 |
| Alexander 5% filter | `trend.py:148` | No (benchmark) | – | 14.5 |
| **Gauges (3)** | RSI 14 (30/70) `gauges.py:67-71`; Bollinger 20/2 `:73-82`; ROC 12 with adaptive levels `:84-90` | Yes | 0.5 each in R | 15.8, 10.6, 12.1 |
| **Zones (2)** | Support bounce / Resistance bounce `zones.py:93` | Yes | 1.0 / 0.5 in R | 2.6 / 2.1 |
| **Chart patterns (22)** | H&S top/inverse `patterns.py:127-173`; triple `:179-221`; double `:224-260`; flags, pennants, wedges `:293-434`; rounding `:483-524`; triangles, rectangle `:553-643`; cup and handle `:648-713`; islands `:718-761` | Yes | **1.0 each in R (one pattern alone fills R)** | rectangle 1.06, rounding 0.92 each, all others ≤ 0.35 |
| **Sentiment (9 voting)** | Squeeze Play I `sentiment.py:30`; II-A `:55`; II-B `:113`; Tsunami `:137`; Fast volatility swing `:152`; wiring `:185-313` | Yes, but only the **two VIX rules** have history: II-B (VIX 50/100) `:282` and Fast volatility swing `:284`. The per-stock options rules need 60-110 days of options data, which exist only from 2026-06 | buy 1.0 / sell 0.5 in S | VIX II-B 3.4, fast swing 29.0; options rules ≈ 0 |
| Squeeze Play II-A tuned (VIX, market P/C) | `sentiment.py:296-311` | No (always muted) | – | 1.4 / 0 |
| [GEX] 3 rules | `gex.py:208-235` | No | – | 2026 only |
| [LMW] 10 kernel-regression patterns | `lmw.py:100-197` | No (only in shadow ratings B, C, `analysis.py:214-218`) | – | 0.2-1.4 |
| Volume weight 1 / 0.5 / 0 | `volume.py:7-27`, applied `rating.py:54` | multiplies every trend and reversal vote | – | zeroes **57%** of trend and **50%** of reversal signals |
| Information-only | confirmation checks `confirm.py`; market-stress card `regime.py:64` | No | – | – |

Combination steps (Framework 7, `atrade/rating.py`): vote lifetime (10 days for indicators and
zones; patterns live until their trade exits, `analysis.py:147-153`); context check (`:55-57`);
group scores (`:69-72`); weighted score 0.35T + 0.40R + 0.25S with ±0.40 cut-offs, 2-of-3 agreement
and a 0.50 veto (`:73-81`); 2-day confirmation (`:82-92`); optional rule selection
(`analysis.py:54-86`, **off by default**: `config.py:104`).

**Correction to the briefing:** the briefing says "only rules that passed on the Validation block
vote". In the shipped settings this is **not** true: `only_passed_rules` is `False`
(`atrade/config.py:104`), so every rule votes. See §4.2 for what happens when it is switched on.

---

## 3. Look-ahead and repainting audit

### 3.1 What I checked and found clean

| Place | Why it could leak | What the code does | Verdict |
|---|---|---|---|
| Swing points used by zones | a peak needs `w` later days | only points with `known ≤ t−1` are used (`zones.py:63-65`) | causal |
| Swing points used by patterns | same | the signal is the first close beyond the line on or after `known` = last point + `w` (`patterns.py:46-62`, `:538`); flags/pennants/wedges add `ok(e)` tests that use only `e` | causal |
| Rounding tops/bottoms | the right rim is "the first later close back at the rim level" | the signal is on that day (`patterns.py:494-517`); the left rim (w = 10) is confirmed before it | causal |
| Cup and handle | right rim is a peak (w = 5) | break must be on/after `pkn[c]` = rim + 5 (`patterns.py:699`) | causal |
| ROC adaptive levels | swing points of ROC | `known ≤ t` and inside the 250-day window (`gauges.py:30-37`) | causal (see 3.2 for a tiny exception) |
| Trend-rule filters | the time filter looks at day t+1 | the signal is dated t+k, the acceptance day (`trend.py:34`) | causal |
| Breakouts | today's close in its own window | window is built on yesterday's closes (`trend.py:131-133`) | causal |
| Sentiment oscillator | – | uses the value of t−1 (`sentiment.py:19-20`); `gate()` counts data known by t (`:209-212`) | causal |
| Volume weight | – | today's volume vs the 50 previous days (`volume.py:7-16`), taken on the signal day (`rating.py:54`) | causal |
| Pattern vote lifetime | `live_until` is set from the trade's exit day, a future event | the vote stays on through the exit day inclusive (`analysis.py:150-153`, `trades.py:32-47`); knowing the exit day in advance changes nothing on earlier days | causal, one-day lag (conservative) |
| GEX | levels need the day's close | previous day's levels (`gex.py:218-221`) | causal |
| LMW | kernel smoothing is two-sided | each 38-day window ends on the detection day (`lmw.py:159-170`) | causal |

**End-to-end check on real data.** The repo's test (`tests/test_core.py:120-156`) compares signal
(rule, day, direction) with and without later data, on synthetic demo prices; it does not compare
the rating itself, where vote lifetimes and volume weights enter. `a02_truncation_check.py` runs
`analyze()` on the full history and on the history cut at days 3,000, 4,500 and 5,800 (2013-09,
2019-08, 2024-10) for MSFT, KLAC and AIG, and compares T, R, S, score, raw and official rating on
every day up to the cut: **zero differences in all 9 cases**. (Prices were cleaned once on the full
history first, to isolate the engine from the cleaning step in 3.2.)

### 3.2 Residual look-ahead (small, mostly already documented)

1. **Cleaning uses the next day** — bad-quote test (`cleaning.py:96-108`) and gap interpolation
   (`cleaning.py:127-130`). Documented in the docstring (`cleaning.py:53-59`); touches very few rows.
   Back-tests run on slightly cleaner data than the live app sees.
2. **ROC levels fill missing ROC values with the whole-history mean** (`gauges.py:21`). After
   cleaning there are no gaps inside the series, and turning points touching the leading gap are
   dropped (`gauges.py:24`), so in practice this has no effect. Still worth a one-line fix (fill
   with NaN-safe trailing values) because it violates the house rule on paper.
3. **Adjusted prices are back-adjusted for later dividends and splits** (briefing §2). Ratio-based
   rules are unaffected; no voting rule uses an absolute dollar level, so I rate this negligible for
   signals (it matters for GEX strike levels, which are converted, `gex.py:184`).
4. **Parameters chosen on the whole history.** The tuned VIX Squeeze Play settings
   (`config.py:90-91`) and the LMW pattern directions (`results/lmw_settings.json`, "training block
   only", but pooled over 507 stocks with per-stock row splits) are not look-ahead inside a run,
   but anything they "pass" later is partly in-sample. Both are non-voting.
5. **Per-stock row splits instead of calendar splits** (`validation.py:36-39`). For a stock listed
   in 2012 the "Final test" starts in a different year than for MSFT, so cross-stock pass counts mix
   eras. Not look-ahead, but it breaks the team protocol.

**Bottom line: I found no look-ahead or repainting that affects the champion's votes.** The swing-
point confirmations are lagged correctly everywhere.

---

## 4. How the rules actually perform (40 stocks)

### 4.1 Validation-block pass test, then Final test

The pass rule (`analysis.py:54-86`, the same HAC + Holm test as `validation.pass_table`): at the
10-day holding period, the rule's average trade return after costs must beat the average 10-day
buy-and-hold return with Holm-adjusted p < 0.05, with at least 5 trades in the block.

| | Count |
|---|---|
| rule × stock tests with ≥ 5 Validation trades | 803 |
| raw p < 0.05 and beats the market (before Holm) | **9 (1.1%)** — fewer than the ~5% luck alone would give |
| pass after Holm | **1** (PTC, "Squeeze Play II-A (VIX, tuned)", a **non-voting** benchmark rule) |
| …of which still beat the market on the Final test | **0** (PTC: −2.1% per 10-day trade vs +0.3% market) |
| voting rules that pass on any stock | **0 of 40 stocks** |
| Final test, same test, all rules (for reference) | 2 passes out of 869 eligible (CL Rounding bottom, n = 5; FFIV tuned VIX II-A, n = 5) |

For comparison, the stale pre-PR #13 summary (`results/summary/pass_rule_counts.csv`, 507 stocks,
judged on the Final test with the old test) had 209 passes out of ~24,000 rule × stock rows, led by
GEX and LMW rules. The fixed test is much stricter, as it should be.

**A long-only reading.** The engine's test treats every SELL signal as a **short trade** and compares
the mixed long/short returns with the *long* market return (`validation.py:52-78`, `:176`). In a
rising market a short almost always loses, so this test punishes sell-heavy rules for something a
long-only investor never does. Re-reading the same results as "buy signals only vs the market"
(column `p_buy`, `validation.py:177`): 871 tests, 34 with raw p < 0.05 (3.9%, again about what luck
gives), 6 pass Holm within their stock (RSI 14, Inverse H&S, tuned VIX II-A, and three LMW shapes),
and **none of the six beats the market on the Final test** (Final p_buy between 0.32 and 0.95).

Median Final-test result per 10-day trade, buy signals only (market median +0.26%): ROC 12 +0.66%
(beat the market on 25/40 stocks), RSI 14 +0.31% (21/40), Support bounce +0.21% (23/40), MACD +0.01%
(13/40), Breakout 20 −0.06% (9/40), Breakout 50 −0.39% (8/40), Price vs SMA 200 −0.46% (10/40).
Mean-reversion buy signals did a little better than trend buy signals in 2021-2026; none is
significant, and 25/40 is not distinguishable from a coin flip (Bernoulli p ≈ 0.08).

### 4.2 Consequence: the "only passed rules" rating is permanently HOLD

With `only_passed_rules = True` no voting rule survives on any of the 40 stocks, so all signals are
removed (`rating.py:64`). The trend state still contributes T = 0.5 × state, so the best possible
score is 0.35 × 0.5 = 0.175, below the 0.40 cut-off (`rating.py:70, 74, 79`). **The rating can never
leave HOLD.** Confirmed in the run: 0 days in the market on all 40 stocks. The option is safe but
meaningless as designed.

### 4.3 The champion rating on the Final test (2021-10-14 → 2026-10-20, 0.2% round trip, cash = 0)

| | Mean total log return (5 years) | Beats own B&H |
|---|---|---|
| Official rating A (long on BUY, short on SELL) | −7.3% (−1.5%/yr) | 6 / 40 |
| Same, long-only (SELL → cash) | +0.5% (+0.1%/yr), in the market 13.7% of days | 8 / 40 |
| Stock buy-and-hold | +40.4% (+8.1%/yr) | – |

Agent 6 owns the full-universe baseline; these 40-stock figures are only to show the order of
magnitude.

### 4.4 Rules that never (or almost never) fire

In ≈ 1,000 stock-years: Squeeze Play II-A and II-B on the stock's put/call ratio — **0 signals**
(they need 110 days of per-stock options data, `sentiment.py:251`); Squeeze Play II-A (market P/C,
tuned) — 0; Symmetrical triangle 2; Falling wedge 2; Rising wedge 6; Squeeze Play II-B (stock IV) 13;
Bear pennant 15; Tsunami 32 and Squeeze Play I 24 (all in 2026); Descending triangle 32; Triple
top/bottom 37/36; Cup and handle 39; Bull pennant 39. With ≤ 5 trades per stock in a block they can
never be tested (they are "Too few signals" in 1,047 of 1,916 Final-test rows). All 22 chart
patterns together are live on only about 20% of days (at least one pattern vote live).

### 4.5 Redundant rules (correlation of the daily live votes, all 40 stocks stacked)

| Pair | Correlation | Agree when both live |
|---|---|---|
| Breakout 20-day vs Breakout 50-day | **0.77** | 99% |
| MACD 12/26/9 vs Momentum 12/9 | 0.52 | 86% |
| ROC 12 vs RSI 14 | 0.51 | 95% |
| MACD vs Price vs SMA 10 | 0.50 | 82% |
| Momentum 12/9 vs Price vs SMA 10 | 0.50 | 78% |
| MA crossover 10/50 vs Price vs SMA 50 | 0.42 | 83% |
| VIX II-A (tuned) vs VIX II-B | 0.41 | 99% |
| Bollinger vs RSI / ROC | 0.32 / 0.30 | 93% |

So the eight trend rules are really about three ideas (short-term momentum: Momentum, MACD, SMA 10;
breakout: 20/50; medium/long trend: MA 10/50, SMA 50, SMA 200), and the three gauges are one idea
(oversold/overbought). Averaging correlated votes inside T does not add information; it just gives
the short-term-momentum idea three votes.

The most *negative* pairs are Breakout 20 vs RSI 14 (−0.46) and Breakout vs ROC (−0.40): when price
breaks out, the gauges call "overbought". The trend and reversal buckets therefore often cancel each
other; the context check (`rating.py:55`) removes 22% of reversal signals for this reason.

---

## 5. Judging the vote combination as a practitioner

What actually produces BUY days (8 stocks, `bucket_mix.csv`): raw BUY on 13.6% of days and raw
SELL on 2.8% (40-stock mean). On BUY days the sentiment bucket is active **90-97% of the time**;
**22-41% of BUY days have no reversal vote at all** (T and S only), and on about 30% of BUY days T
comes only from the trend state (no live trend rule). The 2-of-3 rule blocks a buy on only 0.2% of
days and the veto on 0.1% (`rating_diag.csv`).

1. **The sentiment bucket is a market-wide VIX timer, not stock sentiment.** For 25 years the only
   active sentiment rules are the two VIX rules, identical for every stock. The Fast volatility swing
   (`sentiment.py:152-167`) fires 29 times a year and is live on 76% of days, so S is non-zero on
   85% of days for every stock. Because a buy vote is worth 1.0 (`config.py:103`) and S gets 0.25,
   "uptrend state (T = 0.5) + VIX 5% above its 10-day average (S = 1)" scores 0.175 + 0.25 = 0.425
   and is a BUY with **no technical signal on the stock itself**. This mixes a contrarian idea (buy
   fear) with trend following in one score — the two philosophies want opposite things in a sell-off.
2. **Trend signals are treated as 10-day events instead of states.** A practitioner uses
   "price above the 200-day average" as a standing condition; here the vote disappears 10 days after
   the cross (`live_days_indicator`, `trend.py:99,104`) even though the condition still holds. Only
   the trend state carries the standing trend. Meanwhile the fastest, noisiest rules (Momentum 12/9,
   Price vs SMA 10: 33-35 signals a year, live on 81-87% of days) dominate the trend average.
3. **The volume filter is a near-coin-flip.** RV < 1.0 ("below the 50-day average volume") zeroes
   the vote, and because volume is right-skewed most days are below their average. Result: 57% of
   trend and 50% of reversal signals get weight 0, and those zeros still count in the trend average
   (`rating.py:69-70`), pulling T toward 0. Classic books use volume to confirm *upside breakouts*;
   applying it equally to RSI and MA crosses, and to sells, is not textbook practice.
4. **One chart pattern can decide the reversal bucket on its own and for weeks.** Any pattern
   counts 1.0 and R is capped at ±1 (`rating.py:71`), so a single rectangle or rounding bottom fills
   R. Its vote lasts until the trade exits — median 7-28 days, up to 137 days for a rounding bottom
   and 90 for a cup (`pattern_live_days.csv`). Continuation patterns (flags, pennants, rectangles,
   cup and handle) are scored in the *Reversal* bucket, which is a labelling error with real effect:
   they are exempt from the context check and add to R as if they were reversals.
5. **The safeguards are mostly decorative.** The 2-of-3 agreement and the veto almost never bind
   (0.2% and 0.1% of days); the ±0.40 cut-off does all the work. The 2-day confirmation is sensible
   (it cuts rating changes from 445 to 324 over 25 years, ≈ 13 a year), but at 13 changes a year
   the 0.2% round trip still costs ≈ 1.3% a year.
6. **Symmetric buy/sell design in a long-only tool.** Sell cut-off, sell weights and the pass test
   all assume shorting. For a long-only owner a SELL can only mean "go to cash", and the honest test
   is "buy-signal trades vs holding" plus "time in cash vs holding".
7. **Rule selection is all-or-nothing and too strict to be useful.** Per stock, ~30 rules (including
   non-voting Alexander, GEX and LMW rules, `analysis.py:193-195`) form one Holm family on 5 years of
   data. With realistic edges of a few basis points per trade nothing passes (§4.1), so the option
   either changes nothing (off) or switches the rating off (on).
8. **What is good.** Look-ahead discipline is excellent (§3); swing points, zones and patterns
   follow the books carefully; costs are always included; the context check ("don't fade a strong
   trend with an oscillator") and requiring a close beyond the line for patterns are sound
   practitioner rules; the next-open execution is honest.

---

## 6. Top 3 weaknesses

1. **The sentiment bucket is really a market-wide VIX timing rule** that is active on 85% of days
   and is present on ~93% of BUY days; together with the trend state it can produce a BUY without any
   stock-specific signal (§5.1). It is the same signal for every stock, so cross-stock "evidence"
   from it is not independent.
2. **No rule has an edge that survives an honest test.** 0 of 41 voting rules pass the Validation
   test on any of 40 stocks; the 1 non-voting pass fails out of sample; the buy-only reading gives
   the same picture (§4.1). The engine averages ~41 near-zero-edge, partly duplicated signals and
   the result trails buy-and-hold by ~8%/yr on the Final test (§4.3).
3. **The combination wastes and distorts information**: trend rules as 10-day events, a volume
   filter that zeroes half the votes and dilutes T, one pattern filling R for weeks, continuation
   patterns scored as reversals, and safeguards that never bind (§5.2-5.5).

Limits of this report: 40 stocks (light computation by agreement with Agent 6), one holding period
(10 days), the engine's per-stock row split rather than the team calendar split with purge, cash
earns 0, survivorship-biased universe, and I did not re-test with alternative parameters (to avoid
adding to the data-snooping count).

---

## 7. Testable hypotheses

**H1 — Remove the VIX sentiment bucket; it adds nothing stock-specific.**
- Idea: set w_sentiment = 0 (or drop the two VIX rules) and re-scale the cut-off so the rating trades
  about as often.
- Why it might work: S is a contrarian market-wide timer bolted onto a trend score; earlier studies
  found VIX timing does not beat buy-and-hold (`results/sentiment_tuning/FINDINGS.md`).
- Test: full universe, team calendar split with 20-day purge. Pick the re-scaled cut-off on Training
  only; compare long-only rating with and without S on Validation, then once on Test. Metrics: CAGR,
  Sharpe, max drawdown, exposure; paired HAC test on daily return differences, clustered by date.
- Pass/fail: "without S" is not worse than "with S" on Test (difference in annual return > −0.5%
  and Sharpe difference > −0.05). If it passes, S should not vote. Data: have it.

**H2 — Trend as a state, long-only, few de-duplicated inputs.**
- Idea: replace the 8 event-type trend rules by 3 standing conditions (close > SMA 200; SMA 10 >
  SMA 50; 20-day breakout state), one per idea found in §4.5, long or cash.
- Why it might work: removes whipsaw rules and double counting; matches how practitioners use trend.
- Test: same split and metrics as H1, vs stock B&H, SPY B&H, the champion, and the plain
  price > SMA 200 baseline. Count every variant tried (I propose exactly 2: equal-weight vote ≥ 2 of 3,
  and all 3).
- Pass/fail: beats stock B&H on raw CAGR, or Sharpe +0.10 with a stated CAGR give-up, after Holm /
  Reality Check (`validation.reality_check`) over the variants. Expectation stated honestly: earlier
  SPY work found SMA 200 timing lost ≈ 4%/yr out of sample, so failure is likely; the main value is
  a cleaner, cheaper champion to compare against. Data: have it.

**H3 — The volume weight hurts.**
- Idea: `use_volume_weights = False`, or apply volume only to upside breakouts (Breakout 20/50 and
  pattern breakouts up).
- Why it might work: today it is close to a random filter on half the votes and it biases T to 0.
- Test: champion with (a) current volume weights, (b) none, (c) breakouts-only; choose on Validation,
  report Test once. Paired test of rating returns per stock; Bernoulli test on share of stocks
  improved.
- Pass/fail: the chosen variant improves Test excess return over the current champion on ≥ 60% of
  stocks with Bernoulli p < 0.05, and does not raise turnover by more than 20%. Data: have it.

**H4 — A long-only rule test changes which rules look useful.**
- Idea: re-score every rule as "buy trades vs B&H" and "days in cash after a sell vs B&H", pooled
  across stocks with date-clustered (HAC) errors instead of one stock at a time.
- Why it might work: the current test penalises sells as shorts and has too little data per stock
  (§4.1, §5.7); pooling gives power, clustering by date handles the fact that market-wide signals
  (VIX) fire on the same day for everyone.
- Test: Training to estimate, Validation to select (Holm across rules), Test to confirm.
- Pass/fail: a rule is kept only if its pooled buy-trade excess is > 0 with Holm p < 0.05 on
  Validation **and** has the same sign with p < 0.10 on Test. I expect 0-2 survivors (candidates:
  ROC 12 and RSI 14 buy signals, which beat the market on 21-25 of 40 stocks in 2021-26). Data: have it.

---

## 8. What I need from other team members

- **Agent 6 (baseline):** the full-universe champion numbers on the calendar split, with the
  long-only variant (SELL → cash) and T-bill cash, so H1-H3 have one agreed reference.
- **Statistics / validation colleague:** a pooled, date-clustered version of the rule test (H4),
  and agreement that the "sell = short trade" test should be replaced for a long-only tool.
- **Sentiment colleague:** confirmation that, for history before 2026-06, the only live sentiment
  inputs are the two VIX rules, and whether the Fast volatility swing should exist at all.
- **Risk / portfolio colleague:** whether S (VIX) belongs in a separate risk overlay (as in
  `results/sentiment_tuning/REGIME_OVERLAY.md`) rather than inside the buy/sell score.
- **Engineering (later, not now):** one-line fix of `gauges.py:21`; calendar splits in
  `validation.blocks`; extend `tests/test_core.py::test_no_look_ahead` to the rating itself (my
  `a02_truncation_check.py` shows how).
