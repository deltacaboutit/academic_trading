# Research committee report — first assignment

Date: 2026-12-12. Chair: Head of Quant Research. Branch `claude/charming-ride-4whsc9`.
Inputs: ten agent reports in this folder (`01_…` to `10_validator.md`), the shared
`BRIEFING.md`, and the champion baseline in `baseline/BASELINE.md`.
**No production file was changed in this round.** Everything here is research only.

The ten agents were real, separate subagents. Each one worked independently and wrote its own report. Agent 10, the
validator, then re-did the headline numbers with its own code and checked the code claims.

---

## 1. What the system is (audit summary)

**Software.** The engine lives in `atrade/`, with one file per "Framework" (F1–F9), and `app.py` is the Streamlit app.
There are 129 tests and all of them pass. There is no CI (no automatic test run on each change). Library versions are
only given as minimums ("`>=`"). Saved results do not record which code, settings or data produced them
(see `06_quant_engineer.md`).

**Data architecture** (checked on disk, not taken from older notes):

| Source | Coverage | Limitation |
|---|---|---|
| `price_data/*.parquet` | 529 tickers, daily, 2001-10 → 2026-10-20 (about 25 years, not 10) | Today's S&P 500 members only, so there is survivorship bias. Prices are adjusted for splits and dividends. Six files are cut short; SW and AMCR have fake early histories; 29 tickers have a broken last bar |
| `_VIX.parquet`, SPY/QQQ/IWM, 11 sector ETFs | 2001 → 2026-10 | The sector ETFs are the only data in the repo free of survivorship bias |
| `options_data/summary/` | 2026-06-02 → 12-10, 516 tickers, 116 sessions | Too short to back-test. Five days (11-23, 11-30, 12-01, 12-03, 12-07) have option chains that were cut short, and 12-02 has broken implied volatility. These bad days feed the live votes today |
| `research/raw_return_timing/data/` | IEF/TLT/SHY, FRED T-bill rate | Downloaded and documented by the earlier study |
| Not available | — | Delisted stocks, historical index membership, fundamentals, earnings dates, intraday history, per-stock options history |

**Indicators and rules.** `indicator_inventory.csv` lists 68 entries: 19 building-block indicators, 54
named rules, and the steps that combine them. 41 rules can vote: 8 trend rules, 3 gauges, 2 zone bounces,
21 chart patterns and 7 sentiment rules. The trend state also votes directly. In practice the 8 trend rules
amount to about 3 separate ideas, and the 3 gauges to 1. Several patterns almost never fire.

**The champion as shipped.** `only_passed_rules` and `use_tuned_weights` are both False
(`config.py:104-105`). So every rule votes, with the book weights 0.35/0.40/0.25 and a cut-off of ±0.40. Nothing in it is fitted to data.

## 2. Champion baseline (reproduced independently by Agent 10)

Rules for this table: equal-weight portfolio of 503 stocks; signal at the close, trade at the next open;
0.10% cost each way; Test period 2021-07-01 → 2026-11-04; idle cash earns 0.

| Strategy | Yearly growth (CAGR) | Sharpe ratio | Worst fall (max drawdown) |
|---|---|---|---|
| **Champion, long/flat** (owns the stock only while rated Buy; in the market about 13% of days) | **+0.5%** | −0.99 | −5.0% |
| Champion, as coded (a Sell counts as a short sale) | −1.0% | −1.42 | −9.2% |
| Champion, "sticky" (keeps holding until a Sell) | +9.3% | 0.51 | −17.1% |
| Champion, with both "fitted" switches on | never invests | – | – |
| Equal-weight buy-and-hold of the same stocks | +13.8% | 0.65 | −20.3% |
| SPY buy-and-hold | +13.0% | 0.60 | −24.5% |
| Own only while above the 200-day average | +5.7% | 0.28 | −11.4% |
| 12-1 momentum (own if up over the past year, skipping the latest month) | +9.2% | 0.56 | −12.9% |

The champion also loses in Train (+1.2% vs +17.2%) and in Validation (0.0% vs +23.5%). When idle cash earns
the T-bill rate it makes +3.6%. Stock by stock, it beats its own buy-and-hold on 102 of 503 stocks. After allowing for having tested 518 stocks (Holm
correction), no stock is significantly better or worse. Like other filters that move to cash, it limits losses in slow bear markets
(2008: −9% vs −30%) and misses fast rebounds (2020: −9% vs +25%).

## 3. Who audited what

| Agent | Responsibility | Grade from Agent 10 |
|---|---|---|
| 1 Head Quant | Methodology, research protocol, statistical power, how many variants have been tried | Minor issues |
| 2 Technical Analyst | List of indicators and rules, look-ahead check, which rules repeat each other | Minor issues |
| 3 Options Strategist | Options and GEX code, options data quality | Sound |
| 4 Microstructure | Trading costs, how trades are filled, price-data integrity, capacity | Minor issues |
| 5 Data Scientist | Leakage in the forecasting models, cross-stock prediction experiment | Minor issues |
| 6 Quant Engineer | Champion baseline and evaluation tool, engineering audit | Sound |
| 7 Regime Specialist | Regime detection, look-ahead, results by regime | Minor issues |
| 8 Portfolio Manager | Portfolio layer (there is none), simple stock-selection portfolios | Minor issues |
| 9 Chief Risk Officer | Investment risk, ranked list of ways the back-tests could mislead, risk limits and "kill" rules | Sound |
| 10 Validator | Re-did the numbers independently and checked the code claims | — |

## 4. The five most important weaknesses (committee ranking)

1. **The champion has no timing skill.** Long/flat it made +0.5% a year against +13.8% for buy-and-hold in Test, and
   it lost in every period. The structure makes this likely. It is invested only about 13% of the time. Its "sentiment"
   part is really a market-wide VIX timer that says nothing about the individual stock. The volume weight cancels about half of all votes, and
   about 41 near-random, partly repeated votes are averaged together. *(Agents 2, 4, 6, 7, 8; confirmed by 10.)*
2. **The app's reported results come from a different strategy from the one it advises.** The back-test counts a Sell as a
   short sale with no borrowing fee (`validation.py:556`). It ignores the 4% stop, judges each trade on its own rather than total wealth, and sums
   log returns into a "drawdown". The app also shows stale results (`tuned_weights.json` and
   `results/summary/*` date from before PR #13). Its two "fitted" check-boxes silently turn the rating
   off (Hold on every day). *(Agents 1, 6, 8, 9.)*
3. **Survivorship bias is large and lasting.** Every universe is today's S&P 500. Today's names held at equal weight beat SPY by
   7–10 points a year in 2002–2016. The validator thinks the bias probably still adds several points a year in
   Test. It flatters every buy-and-hold benchmark and the momentum result most of all. It cannot be fixed without
   historical index membership and delisted prices. *(Agents 1, 8, 10.)*
4. **The research process has overfitted, and statistical power is low.** About 2,000 earlier variants plus about 70 in this
   round, mostly scored on the same 2016–2026 data. No clean test period is left. With 24 years of data the
   smallest edge we could reliably detect is about +2% a year for a broad tilt and about +9% a year for timing one
   stock. *(Agents 1, 7, 10.)*
5. **Data-quality gaps reach the live tool.** The broken options days change today's options votes
   (Tsunami signals for 149 stocks), and there is no quality gate. The 3,317 bars discarded by the zero-tolerance OHLC check are refilled
   from the next day. Truncated files drop stocks silently. The last bar is stale for 29 tickers. Options rules vote even though they can never be
   validated. The Forward tab compares raw GEX strike prices with adjusted prices. *(Agents 3, 4, 5, 10.)*

Smaller confirmed issues: the similarity panel uses a centred filter that sees 10 future days (no vote); the
`regime.py` threshold was tuned on a 60-day correlation but is applied to a 20-day one; earlier overlay studies chose
settings while looking at the test period.

## 5. The ten highest-priority hypotheses

Each idea is written down before testing, using `01_head_quant.md` §2. Splits: Train → 2016-12, Validation
2017-01 → 2021-06, Test 2021-07 onward, with a purge. Execution, costs and benchmarks come from the shared tool
(`scripts/baseline.py`), with T-bill cash. Every variant tried goes into one shared log.

| # | Hypothesis | Pass bar | Data? |
|---|---|---|---|
| H1 | **Honest reporting.** Scoring the champion long/flat, with T-bill cash and a buy-and-hold benchmark at the same exposure, changes the app's verdict for most stocks compared with the current long/short, per-trade scoring | Verdict flips on ≥ 25% of stocks | Yes |
| H2 | **Options data-quality gate.** Dropping broken options days changes live ratings on ≥ 1% of stock-days | ≥ 1% of stock-days change | Yes |
| H3 | **Sector-ETF momentum** (hold the top 3 of 9 SPDR sectors by 12-1 momentum, monthly). The only test here free of survivorship bias | Beats equal-weight sectors in Validation and Test, Reality Check p < 0.10 | Yes |
| H4 | **Champion score as a ranking.** A monthly top-decile pick by the continuous score beats the equal-weight universe | Validation and Test both positive, Holm p < 0.05; reported only next to an RSP benchmark | Yes (score saved); RSP needed |
| H5 | **Fill idle slots with the universe.** Judge a selective signal by its holdings, with idle money in the equal-weight universe instead of cash, so that pure stock-picking skill is measured | Excess over the universe, Holm p < 0.05 | Yes |
| H6 | **Unlevered volatility dial** as a labelled risk option, not a return claim. Exposure = min(1, target ÷ volatility), with the target fixed on Train | Test Sharpe ≥ buy-and-hold and max drawdown ≥ 25% smaller, with the CAGR cost stated | Yes |
| H7 | **Half size instead of cash** below the 200-day average, back to full size when the capitulation flag fires (SPY plus sector ETFs) | Test CAGR within 1 point of buy-and-hold, drawdown ≥ 25% smaller | Yes |
| H8 | **Remove the market-wide VIX sentiment bucket** and the volume weight from the score (2 variants only) | Long/flat Test result not worse; fewer Buy signals with no stock-specific evidence | Yes |
| H9 | **12-1 stock momentum survives a membership check.** Rerun only on stocks that were S&P 500 members at each date | Still beats an RSP-style benchmark in Test | **Needs historical membership** |
| H10 | **ML volatility forecast** beats an EWMA (an exponentially weighted moving average) for 20-day realised volatility; useful for sizing, not direction | Wins ≥ 14 of 19 years, Diebold-Mariano Holm p < 0.05 | Yes |

The validator judged these likely to be data-mining, so they were dropped: momentum turnover buffers or sector caps, champion buys conditioned on the regime or
"meta-labelled" (predicting which buys will fail), more VIX-overlay or delay tweaks, and a low-volatility tilt (its answer is already known).

## 6. Committee meeting — minutes

**Present:** all ten agents (through their reports); the chair.

1. **The baseline is agreed.** Five agents measured the champion with different samples and periods. Agent 10 lined them up and found
   they agree once the sample, window and measure are matched. Agent 10 also re-ran Agent 6's numbers with its own code and got the same results. **Decision:** `baseline/BASELINE.md` is the official
   champion baseline, and `scripts/baseline.py` is the single evaluation tool.
2. **The champion is not replaced.** No challenger has been tested yet. The champion stays exactly as shipped.
   **Decision:** the long/flat result becomes the reference line every challenger must beat. The app
   should *describe* the champion honestly (weakness 2). That is a reporting fix, not a change to the rule.
3. **What counts as passing.** Agent 1's protocol and Agent 9's gates were merged:
   - Write the idea down before testing.
   - At most about 20 grid points.
   - Validation chooses among at most 3 finalists.
   - One look at Test, run by a frozen script.
   - Holm and Reality Check across the shared log.
   - Max drawdown no worse than the benchmark + 5 points.
   - Must still pass at double the costs.
   - At least 6–12 months of paper trading before any change to production.
4. **Disagreement on the momentum result.** Agent 8 saw top-decile momentum (+28.9% in Test) as the
   baseline to beat. Agent 10 showed the result depends on a few stocks that joined the index during
   Test, and on late-listed names. **Decision:** momentum stays a *reference line*, not a target. No momentum-based stock challenger
   is allowed until H9 can be run on historical membership data.
5. **Disagreement on how clean Test is.** Agent 1 thought survivorship bias was smallest in Test. Agent 10 disagreed, citing
   RSP returns from memory. **Decision:** get an RSP total-return series before reading any stock-selection result.
6. **Production fixes.** Several confirmed defects are bugs, not research questions: the options quality gate, the OHLC
   tolerance, the regime threshold mismatch, GEX `adj_close` in the Forward tab, the stale-results banner, and the warning when the
   switches turn the rating off. **Decision:** list them for the owner as a separate PR, each with a test. None of them changes how
   the champion trades, except the options gate, which removes corrupt inputs.

## 7. Prioritised roadmap

**Phase 0 — infrastructure (first).**
- Freeze a champion snapshot: ratings plus the commit, settings and data hashes.
- Create `variant_log.csv` and a `prereg/` folder for written-down ideas, and fill the log from the history in `01_head_quant.md` §1c.
- Add CI to run `pytest`. Pin library versions.
- Re-download the six cut-short price files. Trim SW and AMCR. Refresh prices through December.

**Phase 1 — reporting and data fixes (owner approval needed; separate PR; no change to trading).**
- An options data-quality gate in the collector and the reader. Quarantine the six bad days (H2).
- A small tolerance in the OHLC consistency check.
- Pass `adj_close` to the Forward-tab GEX, then retrain the forward models.
- Use the 20-day threshold that matches `regime.py`, or document the mismatch.
- App: long/flat back-test with T-bill cash next to the current figures (H1); a "stale results" banner; a warning
  when the two "fitted" switches leave the rating at Hold forever; show CAGR, Sharpe, drawdown with its duration, and exposure.
- A causal similarity filter (information panel only).

**Phase 2 — challengers that need no new data.**
- H3 sector-ETF momentum.
- H6 and H7 risk dials, labelled as risk options.
- H8 a simpler score.
- H5 universe-filled slots.
- H10 volatility forecasting.
Each challenger is run once on Test through the shared tool and logged.

**Phase 3 — needs new, documented data.**
- RSP total-return series and historical S&P 500 membership, then H4 and H9.
- Public long-history market options series (VIX3M, VVIX, SKEW, Cboe put/call archive), downloaded with documented source and terms.
- Keep collecting per-stock options data with the quality gate. About 3 years of data are needed before testing options signals.

**Phase 4 — promotion.**
A challenger that passes every gate runs alongside the champion in paper trading for 6–12 months. It can then be added as a
*labelled option* in the app. It never overwrites the champion.

**Honest expectation.** On the evidence so far, the most likely outcome for a long-only fund is this: buy-and-hold, or
broad equal-weight exposure, is hard to beat on raw return. Risk dials can trade return for smaller
crashes. Any real stock-selection edge is probably small, below about 2% a year, and our data cannot prove it until the survivorship
bias is removed.
