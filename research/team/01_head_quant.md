# 01 — Head Quant Researcher: methodology audit, research protocol, power, and where alpha might be

*Agent 1, 2026-12-11. Research only: no production file was changed. Scripts:
`research/team/scripts/01_power_and_dsr.py` and `research/team/scripts/01_survivor_ew_vs_spy.py`
(their console output is saved next to them as `*_output.txt`). Computation was kept light:
SPY, the 9 original SPDR sector ETFs and one fixed random sample of 40 stocks (seed 1), on
at most 2 cores.*

## Short answer

1. **The engine's per-test statistics are now mostly sound** (overlap-robust t-tests, Holm
   across rules, next-open entries, rules chosen before the final test). **The research
   process around them is not.** The project has tried roughly **2,000 strategy settings** across
   about 12 studies. Nearly every study after 2016 used some part of 2016–2026 as its "test".
   So the briefing's Test block (2021-07 → now) has **already been seen**. Results on it are
   less trustworthy than a single clean test would be.
2. **Small edges cannot be proven with this data.** An extra **+1% a year** over buy-and-hold
   needs about **1,900 years** of data on one stock, and about **370 years** on a 500-stock
   average of a timing rule. A **+0.2 Sharpe** gain needs about **100–150 years** for timing
   rules and **40–60 years** for portfolio tilts. With the 24 years we have, the smallest edge
   we can reliably detect is about **+4%/yr** for a diversified tilt or timing average, and
   **+9%/yr** for one stock.
3. **The 500 stocks are not 500 independent tests.** For a timing rule, the stocks' excess
   returns have an average correlation of 0.19. That makes 500 stocks worth about **5
   independent stocks**. The Bernoulli "x of N stocks beat buy-and-hold" test treats them as
   independent, so its p-values are far too small.
4. **Survivorship bias is huge here, not a footnote.** An equal-weight portfolio of today's
   S&P 500 names beat SPY by **+10.0%/yr in 2002–2016**, but by only **+0.8%/yr in
   2021-07 → 2026**. A real (point-in-time) equal-weight index beat SPY by only about 1–2%/yr
   (approximate, from published index history; not on disk). So most of that gap is bias.
   Any cross-sectional result from the early years is mostly bias.
5. **A deflated-Sharpe style hurdle is needed.** Suppose a family has 100 effectively
   independent worthless variants and we look at the 5.4-year Test only. The luckiest variant
   is then expected to show an information ratio of about 1.1 by chance alone. Over the full
   24 years the figure is about 0.5. Few documented long-only effects reach that in large caps.
   So decisions must lean on prior academic evidence, consistency across periods, and a
   forward paper-trading record, not on one p-value.
6. **Most plausible alpha for a long-only fund with this data:** (a) a monthly
   **cross-sectional momentum** tilt (12-1, possibly residual or industry momentum); (b) a
   **low-volatility** tilt, which aims at risk-adjusted return, not raw return; (c) **sector-ETF
   momentum**, the only cross-sectional test free of survivorship bias; (d) using the champion's
   score to **choose stocks** instead of to time them. Post-earnings drift, value, quality and
   anything built on options history **cannot** be tested.

---

## Glossary (read this first)

- **Buy-and-hold (B&H):** buy once and never trade. This is the benchmark to beat.
- **Excess return:** strategy return minus benchmark return, in % per year.
- **Tracking error (TE):** how much the excess return swings from year to year (its standard
  deviation). Large TE means a lot of noise around any true edge.
- **Information ratio (IR):** average excess return ÷ TE. It is the "Sharpe ratio of beating
  the benchmark".
- **Sharpe ratio:** return per unit of risk (average return ÷ volatility, per year).
- **Power:** the chance a test detects an edge that really exists. 80% is the usual target.
- **Minimum detectable effect (MDE):** the smallest true edge the data can find with 80% power.
- **p-value:** how often a result this good would appear by pure luck if there were no edge.
- **Multiple testing / data snooping / "garden of forking paths":** try enough variants and
  one will look good by luck. Each extra try raises the bar.
- **Holm correction, Reality Check (RC), SPA:** ways to raise the bar for the number of rules
  tried. Holm adjusts each p-value. RC and SPA ask whether the best of all the rules tried
  beats the benchmark.
- **Deflated Sharpe Ratio (DSR):** a Sharpe ratio judged against the best Sharpe you would
  expect from the same number of worthless tries (Bailey & López de Prado, 2014).
- **Purge / embargo:** a gap of days left out between training and test, so that trades or
  labels near the cut cannot peek into the other side.
- **HAC / Newey-West:** standard errors that allow for overlapping or autocorrelated returns.
- **Survivorship bias:** studying only companies that exist today, which leaves out the
  failures.
- **Cross-sectional vs timing:** *timing* decides when to hold a stock or the market.
  *Cross-sectional* decides which stocks to hold, comparing them with each other on the same
  day.

---

## 1. Is the methodology sound? (audit with file:line)

### 1a. What is now right

| Item | Where | Verdict |
| --- | --- | --- |
| Overlap-robust test of rule vs B&H (Newey-West, h−1 lags, effective-size degrees of freedom) | `atrade/validation.py:93-154`, used at `:176-180` | Sound. This fixes the ~√h inflation. |
| Holm across all rules on one stock | `atrade/validation.py:194-206`, `:218-223` | Sound within a stock. |
| Next-open entry, overnight gap belongs to the old position | `atrade/validation.py:356-383`, `:386-418`, `:543-573` | Sound. |
| Voting rules chosen on Validation, with prices cut at the Final-test start | `atrade/analysis.py:54-86`, `:200-205` | Sound. The cut at `:68` also acts as a purge, because `rule_trades` drops trades that run past the cut (`validation.py:60`). |
| Weight tuning on calendar blocks common to all stocks | `atrade/research.py:213-233`, `:256-257` | Sound split (still no purge at the end of Training). |
| Forward models: one calendar cut plus a 40-day purge, scored next to a trivial baseline | `atrade/forward_backtest.py:6-9`, `:78-105`; README §2a | Sound. The honest result is "no skill". |
| Costs on every trade (0.1% per unit, 0.2% round trip) | `atrade/config.py:113-114` | Reasonable for S&P 500 names. Taxes are ignored. |

### 1b. What is still weak

1. **Per-stock blocks are fractions of each stock's own history, not calendar dates, and
   have no purge.** `blocks()` (`atrade/validation.py:36-39`, 60/20/20 from
   `config.py:115`) is used by `evaluate_rules` (`:161`), `select_passed_rules`
   (`analysis.py:67`), the per-stock Reality Check (`analysis.py:226-229`) and the LMW
   calibration (`research.py:79, :88`). For a stock listed in 2015, the "Final test" starts
   around 2023. When results are pooled across stocks (the Bernoulli table, the pass counts),
   different calendar periods get mixed. Between Training and Validation, a trade on the last
   Training day still earns h days of Validation returns (`validation.py:168-172`). The
   briefing's protocol (§5) fixes this for the team's own work. The app still uses the old
   split.
2. **Pooled cross-stock tests assume the stocks are independent.** `bernoulli_test`
   (`validation.py:256-264`) and `bernoulli_tables` (`research.py:310-323`) count "stocks
   beating B&H" as independent coin flips. In my 40-stock sample, the monthly excess returns of
   the same timing rule have an average pairwise correlation of **0.19** (SMA200) to **0.20**
   (MA 10/50). The effective number of independent stocks is N ÷ (1 + (N−1)·0.19) ≈
   **5.2 for N = 500**. A z-score computed with N = 500 is therefore about √(500/5.2) ≈ **10×
   too large**. Market-wide signals (VIX, put/call, the Squeeze Play rules) are identical
   across stocks, so for those the effective N is close to 1. The sentiment study already
   said so (`results/sentiment_tuning/FINDINGS.md`, "Risks" item 2).
3. **A long-only fund is graded on long-short trades.** `rule_trades` books a short return
   for direction −1 (`validation.py:73`). The main pass test pools buys and sells
   (`:176`, also `analysis.py:76-81`). The rating head-to-head turns a "sell" rating into a
   short position (`validation.py:556`), and `rule_daily_excess` does the same (`:411`). For
   this fund, a sell should mean *cash*. Rules can pass, or fail, because of short trades the
   fund would never make. (Agent 6 should grade the champion as long/cash.)
4. **"Beats buy-and-hold" is judged per trade, not on total wealth.**
   `validation.py:227` compares the average 10-day trade return with the average 10-day
   market return. A rule that is invested 10% of the time can pass and still end with far less
   money (ACCURACY_REVIEW item 9e, still open). The team protocol below uses CAGR and the full
   daily equity curve instead.
5. **Holm runs within one stock, not across stocks or holding periods.** About 46 rules are
   tested on each of 507 stocks, at 6 holding periods (`config.py:111`). The judging period is
   fixed at 10 days (`config.py:112`), which is good: it was chosen in advance. But a user who
   browses many stocks and acts on the few with a "Passed" rule is picking from about 12,000
   tests. The last full run (2026-10-31, before the PR #13 fixes, so stale) had 209 passes in
   11,911 eligible rule-stock tests, **1.8%**. That is below the 5% that pure luck would
   produce (`results/summary/pass_rule_counts.csv`). The per-stock Reality Check had p < 0.05
   on **1 of 507** stocks (`results/summary/reality_check_by_stock.csv`). Both look like no
   edge.
6. **The Reality Check bootstrap uses short blocks by default.** `reality_check(q=0.1)`
   (`validation.py:436`) gives a mean block length of 10 days. Timing rules switch on regimes
   lasting months. The raw-return study rightly also ran q = 0.02 (50 days). Make the longer
   block the default for timing studies.
7. **Survivorship.** The universe is "manifest tickers with ≥ 750 days"
   (`research.py:39-45`), all of them today's index members. I measured the size of the bias
   (§1d). It is the largest single bias in any cross-stock number.
8. **The weight tuning has a red flag.** The stale `results/tuned_weights.json` set the
   reversal weight to **0.0** (trend 0.6, sentiment 0.4). Training, Validation and Final-test
   excess were all negative: −0.39%, −0.74% and −0.76% per 10-day trade. The best tuning
   choice was to switch off the books' largest component, and the result still lost. The
   framework weights also lost in every block (−0.54%, −0.90%, −0.63%). That is a "no signal"
   signature, not a calibration problem.

### 1c. How many variants has the project tried? (the garden of forking paths)

| Study (file) | Settings tried | Test period used |
| --- | --- | --- |
| Framework 9 rule library (`results/summary/pass_rule_counts.csv`) | 58 rules × 6 holding periods = 348 (about 11,900 rule × stock tests at h = 10) | per-stock last 20% (≈ 2021+ for long histories) |
| Rating weight tuning (`research.py:266-267`; `weight_tuning_grid.csv`) | 66 weight sets × 3 cut-offs = 198 | calendar last 20% |
| LMW bandwidth + directions (`lmw.py:247`, `results/lmw_settings.json`) | 8 bandwidths + 10 directions | — |
| Rating variants A/B/C (`analysis.py:212-235`) | 3 | Final test |
| Squeeze Play II-A (`all_combos_vix.csv`, `all_combos_pc.csv`) | 256 × 2 = 512 | VIX 2019–26; P/C 2015–19 |
| Other volatility indices (`alt_indices_scan.csv`) | 72 × 10 = 720 | various, to 2026 |
| VIX regime overlay (`regime_overlay.csv`) | ~9 | ≥ 2018 |
| Sector overlay + hybrid (`sector_overlay.csv`, `sector_hybrid.csv`) | ~3 + ~6 | ≥ 2018 |
| Phase 3 stress model (`phase3_regime_grid.csv`, bottom variants, presets) | ≥ 25 + ~10, **plus one change made after seeing the test** (correlation window 60 → 20 days after the 2025 miss, `PHASE3_FINDINGS.md`) | ≥ 2016 |
| Raw-return timing (`research/raw_return_timing/`) | 38 + 40 + 20 = 98, plus walk-forward and 11 ETFs | OOS 2017-04 → 2026 |
| Forward models (README §2a) | 3 models × ~29 clues × 2 generations | ≥ 2019-04 |
| This report (`01_power_and_dsr.py`) | 2 timing rules + 3 tilts (used only to measure noise, **not** as evidence) | whole history |
| **Total** | **≈ 2,000 strategy settings, about 12 studies** | |

The variants are highly correlated: most are trend or contrarian timing rules on the same
market path. So the *effective* number of independent tries is much smaller. I estimate
**100–300**. The more serious problem is **sequential reuse of the same recent years**.
Different studies tested on data from 2015, 2016, 2017, 2018, 2019 and 2021 onward, and each
study's design was shaped by the previous one's results. The briefing's Test block
(2021-07 → now) has therefore been "looked at" by the raw-return study (final test from
2022-01), the VIX sentiment test (2019–26), the regime and sector overlays (≥ 2018), Phase 3
(≥ 2016) and the forward models (≥ 2019-04). **No historical period is truly fresh any more.**
The only clean data left is data that does not exist yet: the future.

### 1d. Survivorship bias, measured

`01_survivor_ew_vs_spy.py`: daily-rebalanced equal weight of every current S&P 500 name that
has a price that day, dividend-adjusted, no costs, against SPY total return.

| Period | EW of today's names | SPY | Gap |
| --- | --- | --- | --- |
| 2002 → 2026 | 17.3%/yr | 10.0%/yr | **+7.3%/yr** |
| 2002 → 2016 (Train) | 16.7% | 6.7% | **+10.0%/yr** |
| 2017 → 2021-06 (Validation) | 23.3% | 17.7% | +5.6%/yr |
| 2021-07 → 2026 (Test) | 14.0% | 13.2% | +0.8%/yr |

Part of the gap is the genuine equal-weight and small-size effect, plus a rebalancing bonus.
The real point-in-time equal-weight S&P 500 beat the cap-weighted index by roughly 1–2%/yr
over similar spans (approximate, from published index history; we do not have that series on
disk). **The rest, around 5–8%/yr in the early years, is survivorship and "future index
membership" bias.** A stock added to the index in 2020 after a huge run is in our data back
to 2001, so its pre-inclusion run-up is in the sample. Consequences:

- Never compare a stock-picking strategy with SPY on this universe. Compare it with the
  **equal-weight survivor universe**, which carries the same bias.
- Even that comparison is biased toward whatever trait future index members had early on:
  rising prices (helps **momentum** and **52-week-high**), small size, and high volatility.
  Buying recent losers (**short-term reversal**, per-stock "capitulation") is biased upward
  too, because the losers that died are missing. **Low volatility** is biased *against*,
  so a low-vol result here is conservative.
- The Test block (gap +0.8%/yr) is the least biased period. Weight it most.

### 1e. Is a Deflated-Sharpe style adjustment needed? Yes.

Expected best annual Sharpe (or IR) among N worthless independent variants
(`01_power_and_dsr_output.txt`):

| N variants \ years of test data | 5.4 (Test) | 9.9 (Val + Test) | 15 | 24 (all) |
| --- | --- | --- | --- | --- |
| 10 | 0.68 | 0.50 | 0.41 | 0.32 |
| 100 | 1.09 | 0.80 | 0.65 | 0.52 |
| 1,000 | 1.40 | 1.03 | 0.84 | 0.66 |
| 2,000 | 1.48 | 1.10 | 0.89 | 0.70 |

Take any challenger chosen after looking at 2021–2026 results with IR below ≈ 1 on that
window. It cannot be told apart from the luckiest of the project's ~100+ effective tries.
Over the full history, the bar is IR ≈ 0.5–0.7. Long-only factor tilts in large caps
typically have IR 0.2–0.5 in the academic literature. So **a statistical "proof" is
practically out of reach.** The protocol therefore requires several things together: a
documented academic prior, the same sign in every period, an economically meaningful size,
and a forward paper-trading record.

---

## 2. Research protocol (one page; every challenger follows it)

**P1. Pre-register before computing anything beyond Train.** Write
`research/team/prereg/<id>.md` and do not edit it afterwards; corrections go in a new file. It
must give: the hypothesis in one sentence; why it should work (an academic citation and an
economic reason); the exact rule; **at most 3 free parameters with a grid of at most ~20
points**; the universe; the primary metric; the benchmark; the pass bar (P6); the data used
and its limits. Every grid point counts toward the project variant log (P8), including the
points you drop.

**P2. Fixed calendar splits for everyone.** Train 2001-10-15 → 2016-12-30; Validation
2017-01-03 → 2021-06-30; Test 2021-07-01 → latest. Purge = max(holding period, longest label
look-ahead, 20 trading days) at each boundary. Indicators may warm up on earlier data
(causal), but no trade or return from another block is counted. Walk-forward (expanding,
re-fit each January) inside Train + Validation is encouraged.

**P3. Who touches what, and how often.** Tune on Train only. Validation chooses between at
most 3 finalists, once. **The Test is touched exactly once**, by a frozen script with its git
commit hash recorded, run by the Head Quant or Agent 6, not by the author. The result is
reported whatever it is. A challenger that fails may not be "fixed" and re-run on the Test;
a changed version is a new pre-registration, and the Test result is marked "seen".

**P4. Fresh data is the real final exam.** Each surviving challenger is logged daily as a
paper portfolio from its registration date (frozen code, next-open fills, costs). Changing
production requires at least 12 months of forward record that is not worse than the
benchmark, on top of P6.

**P5. Benchmarks and metrics (always all of them).** (a) SPY B&H. (b) The **equal-weight
survivor universe** for anything that picks stocks (it absorbs part of the survivorship bias).
(c) The stock's own B&H for per-stock timing. (d) The champion graded **long/cash**. (e) SMA200
trend. (f) 12-1 momentum. Cash earns the T-bill rate (`research/raw_return_timing/data/DTB3.csv`).
Report: CAGR, excess CAGR, TE, IR, Sharpe, Sortino, max drawdown, Calmar, turnover, cost drag,
exposure, a per-year excess table, Train/Val/Test side by side, and regimes (bull/bear by SPY
vs its 200-day average, high/low VIX, 2008, 2020, 2022).

**P6. Pass bar** (both statistical *and* economic; per-trade averages never count):
- *Raw-return route:* Test excess CAGR ≥ **+2%/yr** net for a portfolio tilt (≥ +4%/yr for
  per-stock timing); **same sign in Train, Validation and Test**; IR ≥ 0.3 over the full
  history; Reality Check/SPA p < 0.10 over **all** variants in the family (block length
  20 and 60 days); DSR probability > 0.90 using the project's cumulative variant count
  (start at N_eff = 100).
- *Risk route:* Sharpe ≥ benchmark **+0.2** in every block, max drawdown ≥ 25% smaller, CAGR
  given up ≤ 1%/yr. Labelled a "risk dial", never "beats the market".
- Anything else is "research only". Say so plainly.

**P7. Statistics.** HAC (Newey-West) errors on daily or monthly excess. For cross-stock
pooling, use **date-clustered** errors or the effective N = N ÷ (1 + (N−1)ρ̄). Never use a
plain Bernoulli test over stocks. Use a stationary bootstrap with 20–60-day blocks for CAGR
differences. Give confidence intervals, not just p-values.

**P8. Variant log.** Append every setting tried to `research/team/variant_log.csv`
(id, family, parameters, date, blocks seen). The log's count feeds the DSR hurdle in P6.

**P9. Survivorship warning** on every cross-stock number, plus a statement of which way the
bias pushes this particular strategy (see §1d).

**P10. Reproducibility.** Scripts live in `research/team/scripts/`, with seeds, saved
outputs, and the data source and limits of any new data.

### Power calculations behind P6

Method: years needed = ((z₀.₉₅ + z₀.₈₀) × TE ÷ edge)², with z sum = 2.486 (one-sided 5%,
80% power). For Sharpe differences, Var ≈ [2(1−ρ) + ½(SR₁² + SR₂² − 2SR₁SR₂ρ²)] ÷ years
(Jobson-Korkie/Memmel). TE is the long-run (monthly Newey-West) tracking error measured
2002–2026, net of 0.1% per unit traded, next-open execution, cash at 0%.

| Challenger (measured) | TE | Corr. with benchmark | Years for +1%/yr | Years for +2%/yr | Years for +0.2 Sharpe |
| --- | --- | --- | --- | --- | --- |
| SMA200 timing on SPY | 11.2% | 0.62 | 770 | 193 | 152 |
| SMA200 timing on **one stock** (median of 40) | 17.6% | 0.70 | **1,909** | 477 | 100 |
| SMA200 averaged over **500 stocks** (ρ̄ = 0.19) | 7.8% | — | **373** | 93 | — |
| MA 10/50 on one stock / 500 stocks | 18.4% / 8.3% | 0.69 | 2,091 / 421 | 523 / 105 | 104 |
| Sector momentum (top 3 of 9 SPDRs) vs EW | 6.0% | 0.90 | 223 | 56 | **41** |
| Stock momentum (top 10 of 40) vs EW | 8.2% | 0.87 | 413 | 103 | 52 |
| Low vol (lowest 10 of 40) vs EW | 9.2% | 0.85 | 528 | 132 | 62 |

A diversified 500-stock tilt would have TE around 3–5%. At TE 4% it would need about
**100 years for +1%/yr** and **25 years for +2%/yr**.

**Minimum detectable effect with the data we have (80% power):**

| Challenger type | 24 years (all) | 9.9 years (Val + Test) | 5.4 years (Test) |
| --- | --- | --- | --- |
| One stock, timing (TE 17.6%) | 8.9%/yr | 13.9%/yr | 18.8%/yr |
| SPY timing (TE 11.2%) | 5.7%/yr | 8.9%/yr | 12.0%/yr |
| 500-stock average timing (TE 7.8%) | 4.0%/yr | 6.2%/yr | 8.3%/yr |
| Sector-ETF tilt (TE 6%) | 3.0%/yr | 4.7%/yr | 6.4%/yr |
| Diversified 500-stock tilt (TE 4%) | 2.0%/yr | 3.2%/yr | 4.3%/yr |
| Sharpe difference, corr. 0.9 | 0.23 | 0.35 | 0.48 |
| Sharpe difference, corr. 0.6 | 0.45 | 0.71 | 0.96 |

**What this means.**
- Single-stock timing studies are statistically hopeless for any realistic edge. Judge
  ideas on portfolios.
- An edge below ~2%/yr can only be adopted on the strength of outside (academic,
  multi-market) evidence plus "no harm" here, never on our own p-value. That is why P6 asks
  for ≥ +2%/yr and the same sign in every block, not just significance.
- Low-TE designs are the only ones whose results can be read at all: tilts that stay close
  to the equal-weight universe, and sector ETFs.

*Caveat on the numbers above.* The momentum and low-vol rows used a 40-stock sample only to
measure noise (TE and correlation). Their excess returns (−1.5%/yr and −1.6%/yr) are **not**
evidence for or against those effects, because the sample is too small and survivor-biased.
They are logged as 5 variants.

---

## 3. Where is alpha plausible for a long-only fund with this data?

What we have: 25 years of daily OHLCV on today's S&P 500 names (survivor-biased), the VIX,
11 sector ETFs plus SPY/QQQ/IWM, bonds and T-bills, and 6 months of options summaries. What
we do not have: delisted stocks, point-in-time membership, fundamentals, earnings dates,
analyst data, short interest, or intraday history.

The project's own evidence: **timing** (when to hold) has failed in every form tried, on
SPY and on stocks, because missing the rebound days costs more than avoiding crashes saves.
The academic literature agrees that long-only timing rarely beats B&H after costs. The
under-explored direction is **selection**: which stocks to hold while staying fully
invested. That keeps the equity premium and keeps TE low, which is also the only design
whose results we can read statistically (§2).

| Effect | Key references | Testable here? | Prior for long-only large caps after 0.2% round trip | Survivorship direction |
| --- | --- | --- | --- | --- |
| **Cross-sectional momentum** (12-1, monthly) | Jegadeesh & Titman 1993; Asness, Moskowitz & Pedersen 2013; Israel & Moskowitz 2013 | **Yes** | Moderate: +1–3%/yr gross; weaker in large caps since 2000; crashes in rebounds (2009) | Biased **up** |
| **Residual / industry-neutral momentum** | Blitz, Huij & Martens 2011; Moskowitz & Grinblatt 1999 | **Yes** (betas vs SPY or sector ETF) | Moderate; smaller crashes than raw momentum | Biased up, less |
| **Sector-ETF momentum** | Moskowitz & Grinblatt 1999; Faber 2010 | **Yes, without survivorship bias** | Low to moderate; only 9 ETFs (MDE 3%/yr) | None |
| **Low volatility / low beta** | Ang et al. 2006; Blitz & van Vliet 2007; Baker, Bradley & Wurgler 2011; Frazzini & Pedersen 2014 | **Yes** | Good for **Sharpe and drawdown**, not raw CAGR | Biased **against** (conservative) |
| **52-week-high proximity** | George & Hwang 2004 | **Yes** | Moderate; overlaps with momentum | Biased up |
| **Avoid "lottery" stocks** (max daily return, idiosyncratic vol) | Bali, Cakici & Whitelaw 2011; Ang et al. 2006 | **Yes** (as an exclusion screen) | Low to moderate; the effect is mostly in small caps | Mixed |
| **Short-term reversal** (1 week to 1 month) | Jegadeesh 1990; Lehmann 1990 | Yes, but… | **Poor**: weekly turnover ≈ 100 units/yr ≈ 10%/yr in costs | Biased **up** (losers that died are missing) |
| Frog-in-the-pan (smooth momentum) | Da, Gurun & Warachka 2014 | Yes | Low to moderate; a momentum refinement | Up |
| Same-month seasonality | Heston & Sadka 2008 | Yes (25 years is thin) | Low | Small |
| Overnight vs intraday returns | Lou, Polk & Skouras 2019 | Descriptively | Not tradable at our costs | — |
| Volatility-managed exposure | Moreira & Muir 2017 | Done | A risk dial only (raw-return study) | — |
| Time-series momentum / trend timing | Moskowitz, Ooi & Pedersen 2012 | Done | Failed out of sample on SPY | — |
| **Post-earnings drift** | Bernard & Thomas 1989 | **No** (no earnings dates; a volume-spike proxy would be guesswork) | — | — |
| Value, quality, profitability, investment, accruals | Fama-French 1993/2015; Novy-Marx 2013 | **No** (no fundamentals) | — | — |
| Analyst revisions, short interest, insider trades, index-inclusion events | various | **No** (no data or membership history) | — | — |
| Options signals (IV spread, skew, variance risk premium per stock) | Cremers & Weinbaum 2010; Xing, Zhang & Zhao 2010; Bali & Hovakimian 2009 | **No, not yet**: with ~6 monthly cross-sections, detecting a realistic rank correlation of 0.025 (monthly spread 0.10) needs ≈ (2.486 × 0.10 ÷ 0.025)² ≈ **99 months**. Six months only detects an implausible 0.10. Collect forward and study descriptively. | — | — |

---

## Top 3 weaknesses (of the current research methodology)

1. **The test periods are burned, and the variant count is large and untracked.** There are
   about 2,000 settings over about 12 studies, and almost every study reused 2016–2026 as its
   test (with at least one change made after seeing the test, Phase 3's 60 → 20-day window).
   No one deflates for the cumulative count. The briefing's Test block is not a clean holdout.
2. **Cross-stock evidence is overstated twice over.** It treats correlated stocks as
   independent (`validation.py:256-264`, `research.py:310-323`; effective N ≈ 5 for 500
   stocks under a timing rule), and it rests on a survivor universe whose bias (≈ +5–8%/yr in
   2002–2016) is larger than any edge we are looking for.
3. **The engine grades a long-only product on long-short, per-trade terms, with
   per-stock-fraction splits.** Shorts are counted (`validation.py:73, :411, :556`), "beats
   B&H" is a per-trade mean (`:227`), and `blocks()` (`:36-39`) cuts each stock at its own
   60/20/20 with no purge. The app's "Passed" labels and the RC table use these.

(My own analysis has limits too. The power numbers use one 40-stock sample, one sector set and
TE measured over 2002–2026; the TE of a full 500-stock tilt is an assumption of 3–5%. The
"real" equal-weight vs SPY gap is quoted from memory as approximate and should be checked
before anyone relies on it.)

## Hypotheses (testable, each with its pass bar)

**H1 — The champion's score has cross-sectional information even though its timing does not.**
- *Idea:* rank all stocks each month-end by the champion score (`rating["score"]`). Hold the
  top quintile, equal weight, rebalanced monthly. Compare with the EW survivor universe.
- *Why it might work:* the score mixes trend (momentum-like) and sentiment. Momentum-like
  information is better used to *choose* stocks than to time them, because selection keeps
  the equity premium.
- *Test:* monthly Spearman rank correlation (information coefficient, IC) of score vs
  next-month return, with date-clustered t-statistics; plus the quintile portfolio under P5/P6.
  This needs Agent 6's full-universe scores (no extra compute).
- *Pass:* mean IC > 0 in Train, Validation and Test with full-history t > 2; quintile excess
  ≥ +2%/yr net in Test, same sign in all blocks. *Data:* yes.

**H2 — A long-only 12-1 momentum tilt (and a residual-momentum variant) beats the EW universe.**
- *Idea:* top 20% by 12-1 momentum (or by momentum of returns after removing SPY or sector-ETF
  beta), monthly, equal weight; skip the most recent month.
- *Why:* one of the most replicated anomalies (40+ markets). The residual version roughly
  halves crash risk.
- *Test:* P2 splits, P5 metrics, 2 variants × lookback {6, 12} months = 4 grid points;
  Reality Check over the 4.
- *Pass:* P6 raw-return route (Test excess ≥ +2%/yr net, same sign in all blocks). Because
  survivorship biases this upward, it must **also** be positive in the Test block, where the
  bias is smallest. *Data:* yes, survivor-biased.

**H3 — A low-volatility tilt improves risk-adjusted return.**
- *Idea:* the lowest 20–30% by 63-day or 252-day volatility, monthly, equal weight.
- *Why:* the low-volatility anomaly (Ang 2006; Frazzini-Pedersen 2014). Leverage constraints
  push investors toward high-beta stocks.
- *Test:* P6 **risk route**: Sharpe ≥ EW + 0.2 in every block, drawdown ≥ 25% smaller, CAGR
  given up ≤ 1%/yr. 2 lookbacks × 2 cut-offs = 4 variants.
- *Pass/fail* as stated. Survivorship works against it, so a pass is credible.
  *Data:* yes.

**H4 — Sector-ETF momentum beats an equal-weight sector basket (the survivorship-free check).**
- *Idea:* hold the top 3 of the 9 original SPDRs by 12-1 (and 6-1) momentum, monthly.
  Cash-free.
- *Why:* industry momentum explains part of stock momentum, and ETFs have no survivorship
  bias and are directly investable.
- *Test:* P2/P5. A walk-forward re-choice of the lookback {3, 6, 9, 12} each January.
- *Pass:* Test excess ≥ +2%/yr net, same sign in all blocks, Sharpe not worse. The MDE is
  3%/yr over 24 years, so a pass would be suggestive rather than conclusive.
  *Data:* yes (XLC and XLRE start later; use the 9 original ETFs).

## What I need from other team members

- **Agent 6 (champion baseline):** grade the champion **long/cash** (sell = cash, not
  short), on the briefing's calendar splits, with total-return CAGR. Save the per-stock daily
  `score` series so H1 needs no recomputation.
- **Whoever owns data/infrastructure:** create `research/team/variant_log.csv` and the
  `prereg/` folder, and back-fill the log from §1c. If possible, document a source for
  point-in-time S&P 500 membership including delisted names, and a real equal-weight S&P 500
  total-return series (e.g. RSP since 2003). Both would let us size the survivorship bias
  instead of guessing.
- **Anyone proposing a timing challenger:** read §2's power table first. Single-stock timing
  edges below ~9%/yr cannot be detected in 24 years.
- **All agents:** send me your pre-registration *before* touching Validation or Test. I will
  keep the variant count and the DSR hurdle current.
