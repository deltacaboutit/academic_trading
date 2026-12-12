# 10 — Independent Validator ("alpha detective"): trying to break the team's findings

Agent 10, 2026-12-12. Research only: no production file and no other agent's file was changed.
My scripts are `research/team/scripts/a10_*.py`. They print their results and write no files.
Every headline number below was recomputed with **my own code**. I did not re-run the other
agents' scripts, except where I say I am comparing against their saved output.

Data for every number: `price_data/*.parquet` (prices adjusted for dividends and splits,
2001-10 → 2026-11-04; most stocks end 2026-10-20). Agent 6's saved ratings are in
`research/team/baseline/ratings/*.parquet`. Unless a line says otherwise: signal at the
close, trade at the next open, 0.10 % cost per unit traded (0.2 % for a round trip), and
cash earns 0.

## 0. Words used in this report

- **Reproduce**: get the same number again from the same data with different, independent code.
  If two independent programs agree, a coding mistake is unlikely.
- **CAGR**: compound annual growth rate, the average yearly growth of the money.
- **Max drawdown (DD)**: the worst fall from a previous peak.
- **Buy-and-hold (B&H)**: buy once and never trade. **EW**: equal weight, the same amount in each stock.
- **Look-ahead**: using information on day *t* that was not known at the close of day *t*.
- **Survivorship bias**: studying only the companies that still exist (here, today's S&P 500).
  The failures are missing, and firms that joined the index after a big rise are present for
  their whole earlier history. Any "buy stocks" result looks better than it really was.
- **Exposure**: the share of days (or of money) that is invested.
- **Holm correction**: an adjustment to p-values when many things are tested at once.
- **CONFIRMED** = I reproduced it or read the code and it is right. **PLAUSIBLE** = consistent with
  what I checked, but not fully reproduced. **REFUTED** = wrong, or wrong as stated.

---

## 1. Bottom line

1. **The team's main numbers are correct.** I re-derived all four headline results with my own
   code: the champion's Test result, Agent 8's momentum result, Agent 9's SPY/SMA200 risk table
   and Agent 1's survivorship table. They match to 0.1 percentage point. I re-ran the rating
   engine on 8 stocks and got Agent 6's saved ratings **bit for bit** (0 differing days). A
   look-ahead test on 4 more stocks, cut at two crash dates, found **no leak in the rating**.
2. **The central verdict stands.** The shipped rating, followed long-only, made **+0.5 %/yr in
   Test**. Holding the same stocks made **+13.8 %/yr**, and SPY made **+13.0 %/yr**. It also loses
   in Train and in Validation, so this is not bad luck in one period.
3. **The code claims I checked are true**, with two small corrections:
   - The "only passed rules → always Hold" claim is slightly overstated. With book weights, 3
     stocks do give a Buy on 10–25 days in 25 years.
   - Agent 4's text says the stale tuned weights were used. They were not (DEFAULTS switches
     them off), so its numbers are in fact the shipped champion.
4. **One interpretation looks wrong, and it matters.** Agent 1 reads the small gap between the EW
   survivor universe and SPY in Test (+0.8 %/yr) as "the least-biased period". But a real
   (point-in-time) equal-weight S&P 500 *lagged* SPY by roughly 10–12 points a year in 2023–2024.
   Our survivor universe instead made +24 % and +20 % in those years. So survivorship bias is
   probably still **large in Test (several points a year)**; it is hidden by the mega-cap rally in
   SPY. The real-index figures are approximate, from public index history, and not on disk.
5. **Momentum (+28.9 %/yr in Test) is reproduced exactly, but it is fragile.**
   - The Test gain is concentrated in 2024–2026.
   - A third of it comes from 10 stocks, several of which joined the S&P 500 during Test.
   - Remove the stocks first listed after 2005 and momentum's Train-period edge disappears
     (17.0 % vs 17.2 % for EW).

   It is a reasonable *reference line*. It is not evidence of an edge, and it is a poor
   *pass/fail hurdle*.

---

## 2. Independent reproductions (numbers side by side)

### 2a. Champion long/flat vs EW buy-and-hold (Agent 6) — CONFIRMED

Script: `a10_champion_repro.py`. My code uses only the `rating` column of the saved files and
takes prices straight from `price_data/`:

- position = 1 on a Buy, otherwise 0;
- the overnight gap is earned by the old position, the intraday move by the new one;
- 0.1 % cost on each change of position;
- the portfolio is an equal-weight average of 503 stocks (ETFs and the VIX excluded).

| Test 2021-07-01 → 2026-11-04 | Agent 6 | Agent 10 |
|---|---|---|
| Champion long/flat, cash 0 | +0.5 %, DD −5.0 % | **+0.5 %, DD −5.0 %** |
| EW buy-and-hold | +13.8 %, DD −20.3 % | **+13.8 %, DD −20.3 %** |
| SPY | +13.0 %, DD −24.5 % | **+13.0 %, DD −24.5 %** |
| Champion, cash earns the T-bill rate | +3.6 % | **+3.6 %** (DD −3.6 %) |
| Champion "sticky" (buy on Buy, sell only on Sell) | +9.3 % | **+9.4 %** |
| Test from 2021-11-01 | +0.4 % vs +13.3 % | **+0.4 % vs +13.3 %** |
| Train / Validation | +1.2 % vs +17.2 % / 0.0 % vs +23.5 % | **+1.2 % vs +17.1 % / −0.0 % vs +23.5 %** |
| Median exposure | 13 % | **13 %** (15 % in Validation) |

**Prices.** Using the raw `price_data` prices instead of the cleaned prices stored in the ratings
files changes nothing at this precision.

**Ratings re-computed from scratch** (`a10_rating_recheck.py`, `atrade.analysis.analyze` with
DEFAULTS, offline):

- Stocks: AAPL, XOM, JPM, ABNB, NVDA, KO, MMM, TSLA.
- Result: **0 differing rating days and a maximum score difference of 0.0.**
- Side fact: a Sell rating appears on only 1.4–4 % of days, and a Buy on 5–17 %. The rating is
  essentially "Hold, with occasional Buys".

**Fairness check (exposure-matched).** Holding buy-and-hold at the champion's 13 % exposure would
earn about 0.13 × 13.8 ≈ 1.8 %/yr with cash at 0, or about 4 % with T-bill cash. The champion
earned 0.5 % and 3.6 %. So even judged against the same exposure, its timing adds nothing; it is
slightly negative. Agent 4 found +1.6 %/yr on its 20-stock sample. Both are within noise of zero.

**Presentation note.** Agent 6's Sharpe ratio of −0.99 is computed with cash earning 0 while
Sharpe subtracts the T-bill rate. Part of the negative sign is therefore mechanical. The T-bill
version is the fairer headline.

### 2b. Momentum top decile and EW universe (Agent 8) — CONFIRMED

Script: `a10_momentum_repro.py`. My own simulator follows Agent 8's description:

- signal at the month-end close, momentum = close 21 days ago ÷ close 252 days ago − 1;
- a stock is eligible after 253 days of history;
- the top 10 % are held at equal weight, bought at the next open;
- weights drift between rebalances, and every weight change costs 0.1 %.

| Period | SPY (A8 / A10) | EW universe (A8 / A10) | Momentum top 10 % (A8 / A10) | Top 20 % (A8 / A10) |
|---|---|---|---|---|
| Train | 9.2 / **9.2** | 17.8 / **17.8** | 19.6 / **19.6** | 16.6 / **16.6** |
| Validation | 17.6 / **17.6** | 21.7 / **21.7** | 27.3 / **27.3** | 25.3 / **25.3** |
| Test | 12.6 / **12.6** | 13.1 / **13.1** | 28.9 / **28.9** | 19.8 / **19.8** |

The yearly excess over EW in 2024–2026 (+37 %, +20 %, +26 %) also matches.

**Stress tests** (`a10_momentum_stress.py`, my additions):

- **Concentration.** The top 5 names produced 19 % of the Test gain and the top 10 produced 32 %:
  SMCI, APP, LITE, CVNA, FIX, PLTR, OKLO, CIEN, WDC, HOOD.
- **Index membership.** From public index history (not on disk; please verify against a
  membership list), at least SMCI, PLTR and VST (2024) and APP and HOOD (2025) were *added* to the
  S&P 500 during the Test period. So momentum held them **before** they were members. That is
  survivorship / future-membership bias in its purest form.
- **Dropping the top contributors** from the universe:

  | Stocks dropped | Momentum Test CAGR | EW Test CAGR |
  |---|---|---|
  | top 5 | 23.2 % | 12.6 % |
  | top 10 | 19.5 % | 12.1 % |
  | top 20 | 14.4 % | 11.3 % |

  Removing winners hurts any strategy, so this measures fragility, not bias.
- **Dropping late listings** (first price after 2005, 130 stocks):

  | | Momentum | EW |
  |---|---|---|
  | Train | 17.0 % | 17.2 % |
  | Test | 21.4 % | 11.6 % |

  The Train-period edge is entirely due to late listings. The Test edge survives, but it comes
  from one market regime (the 2024–26 AI rally).
- **Rebalance day.** Moving the signal 5 or 10 trading days earlier gives 29.2 % and 29.8 %.
  Momentum is not sensitive to the exact rebalance day.

### 2c. SPY vs SMA200 risk table (Agent 9) — CONFIRMED

Script: `a10_spy_sma200.py`. My own code does not use `engine.py`. Period 2002-08-19 → 2026-11-04,
T-bill cash.

| | Agent 9 | Agent 10 |
|---|---|---|
| SPY CAGR / vol / Sharpe | 11.1 % / 18.7 % / 0.57 | **11.1 % / 18.7 % / 0.57** |
| SMA200 CAGR / vol / Sharpe | 7.7 % / 11.5 % / 0.55 | **7.7 % / 11.5 % / 0.55** |
| SPY max DD | −55.2 % (2007-10-09 → 2009-03-09) | **identical** |
| SMA200 max DD | −24.9 % (2010-04 → 2010-09) | **−24.9 % (2010-04-23 → 2010-09-14)** |
| Worst month (SPY / SMA200) | −16.5 % 2008-10 / −12.1 % 2010-05 | **identical** |
| $1 grows to | $12.78 / $5.99 | **$12.78 / $5.99** |

**Why the 2010 drawdown looks odd but is real.** SMA200's worst drawdown falls in 2010, not
2008, and its worst month is worse than SPY's own May 2010. I checked SPY's opens and closes:
there are no bad prints. Over April–September 2010 the filter lost −20 % while SPY lost −1 %:

1. It held through the fall from the April peak until the price crossed below the average.
2. It then whipsawed 12 times in the year, selling after drops and buying back after rebounds.

This is real behaviour, and a good warning: a trend filter's worst period need not be the crash
it was designed for.

### 2d. Survivorship evidence (Agent 1) — numbers CONFIRMED, interpretation partly REFUTED

Script: `a10_survivorship_repro.py`.

| Period | SPY | EW of today's names, daily (A1 / A10) | EW monthly, next-open, costs | EW of the 367 names with full history |
|---|---|---|---|---|
| 2002 → 2026 | 9.9 % | 17.3 / **17.2** | 17.0 % | 15.5 % |
| 2002 → 2016 | 6.7 % | 16.7 / **16.6** | 16.8 % | 15.5 % |
| 2017 → 2021-06 | 17.7 % | 23.3 / **23.2** | 22.1 % | 19.8 % |
| 2021-07 → 2026 | 13.0 % | 14.0 / **13.9** | 13.3 % | 12.1 % |

- **Agent 1's return filter.** It drops daily moves larger than 70 % in log terms. That changes
  nothing (17.2 % vs 17.2 %).
- **Bias even among old stocks.** The 367 stocks that already existed in 2001 still beat SPY by
  about 9 points a year in 2002–2016. Survivorship is not only about late listings: surviving
  25 years is itself a selection.
- **Late listings start strong.** Late-listed stocks beat EW in their first 3 years in our data
  by a mean of **+13.6 %/yr** (median +2.9 %). That is the "joined the index after a big run"
  effect.
- **Why "Test is the least biased" does not follow.** The +0.8 %/yr Test gap compares survivor-EW
  with *cap-weighted* SPY. From public index history (approximate, not on disk), the real
  equal-weight S&P 500 (RSP) made about +14 % in 2023 and +13 % in 2024, while SPY made +26 % and
  +25 %. Our survivor EW made **+24.4 % and +20.3 %** in those same years
  (`a10_momentum_repro.py`, yearly table). So the bias in those two years was probably **~7–10
  points a year**. It did not shrink; SPY's mega-cap rally simply covered it. **Recommendation:**
  download RSP (from 2003) as a point-in-time EW benchmark before trusting any cross-sectional
  number, the Test period included.

---

## 3. Code claims checked by reading the cited lines

| # | Claim (agent) | What I found | Verdict |
|---|---|---|---|
| 1 | `rating_performance` treats −1 as a short (A1, A6, A8, A9) | `validation.py:556`: `pos[1:] = rating[:-1]`, so a −1 rating is a −1 position. No borrowing fee. | **CONFIRMED** |
| 2 | The cleaner's OHLC check has zero tolerance and refills bars from the next day (A4) | `cleaning.py:84-90`: strict `c > h`, `o < l`, etc. `:91-94` sets O/H/L/C to missing. `:126-130` refills them by linear interpolation using the next known price. Cause: `download_prices.py:78-81` builds `High = High_raw × f` but `Close = Adj Close`, so on a day that closed at its high, Close can exceed High by one rounding unit. | **CONFIRMED** |
| 3 | 3,317 such bars (A4) | My own count (`a10_ohlc_count.py`, without calling `clean`): **3,317 bars on 360 files with ≥ 750 bars** (3,318 / 361 counting all files). **99.1 %** are violations smaller than one part in a million. Mostly 2002–2016. The 30 in 2026 are the bad last bar of 2026-10-20 that A4 describes. | **CONFIRMED** (effect on results: tiny, per A4) |
| 4 | The similarity panel uses a centred Savitzky-Golay filter → look-ahead (A5) | `similarity.py:32`: `savgol_filter(close, 21, 3, mode="interp")` is centred, so a historical day uses 10 later days. The query window (the last days) cannot see the future, so matches and query are treated unequally. The z-score also uses the full-series mean and standard deviation (`:77`). Used only by the app panel (`app.py:814`); it has no vote. | **CONFIRMED** (information panel only) |
| 5 | Options summary has truncated days 2026-11-23, 11-30, 12-01, 12-03, 12-07; broken IV on 12-02; 6 days without spot (A3) | My own check (`a10_options_days.py`): on exactly those 5 days the median OI is **2.5–3.0 %** of each stock's normal level and the IV index is **2.9–3.1×** normal. On 12-02 the IV index is **0.15×** normal. Spot is missing for all stocks on 11-11, 11-12, 11-13, 11-19, 11-20 and 12-09 (6 days), and partly on 11-10 and 11-18. | **CONFIRMED** (the "149 of 516 stocks change signals" figure was not re-run: PLAUSIBLE) |
| 6 | `forward.py:105` calls `load_gex` without `adj_close` (A5/ACCURACY_REVIEW) | `forward.py:105`: `gex = D.load_gex(ticker, df.index)`. `data.py:417-424` says that without `adj_close` the levels stay in raw strike dollars. | **CONFIRMED** |
| 7 | `regime.py` threshold tuned on the 60-day correlation but applied to the 20-day one (A7) | `results/sentiment_tuning/phase3_model_market.json` has `"corr_win": 60` and `corr_gt: 0.22`. `regime.py:41` sets `CORR_WIN = 20`, and `:100` applies 0.22 to CORR20. | **CONFIRMED** |
| 8 | With `only_passed_rules` on, no voting rule passes, so the rating is always Hold (A2) | True for A2's 40 stocks. Across the full universe (A6's `ratings_passed/*.allowed.csv`), 11 stocks have an allowed rule, and some are voting rules (Support bounce on CME, IWM and V; MA 10/50 on LITE; Breakout 20 on MRNA). I re-ran `analyze` with `only_passed_rules=True` and **book weights** (`a10_passed_only.py`): **CME, IWM and V give a Buy on 13, 25 and 10 days** in 25 years (maximum score 0.575). With the tuned weights as well, it is Hold everywhere (maximum score 0.30), as A6 says. | **Mostly confirmed; "can never leave Hold" is REFUTED as a general statement.** In practice it is still "almost never". |
| 9 | DEFAULTS = all rules vote, book weights (briefing correction, A6) | `config.py:104-105` both False. `analysis.py:40-43` returns the settings unchanged. | **CONFIRMED** |
| 10 | 507 of 518 stocks have no passing rule; the tuned weights are (0.6, 0.0, 0.4, cut-off 0.5) (A6, A1) | 11 non-empty allowed files → 507 empty. `results/tuned_weights.json` matches, and its excess is negative in all three blocks. | **CONFIRMED** |
| 11 | The rating has no look-ahead (A6 end-to-end check) | My own check (`a10_truncation.py`) on KO, NVDA, MMM and CAT, cut at 2008-10-10 and 2020-03-20 (inside crashes, where a leak would show most): **0 differing days in T, R, S and the rating**. Caveat: the cleaner's next-day refill (#2) is a real, tiny leak that this kind of test cannot catch, because it changes a bar only after the next day exists. | **CONFIRMED**, with the caveat |
| 12 | A4 "ran DEFAULTS with the stale tuned_weights.json" | `a04_breakeven.py:84` calls `analyze(t, dict(DEFAULTS))`. Since `use_tuned_weights=False`, the JSON is **not** applied. The numbers are the true shipped champion; the sentence describing them is wrong. | **Text REFUTED, numbers fine** |
| 13 | SPY's 20 best and 19 of 20 worst days began below the 200-day average (A7) | With the regime at the previous close: 18/20 best and 19/20 worst. The two "misses" are July 2002, before 200 days of data existed. On days that have a valid average, it is 18/18. | **CONFIRMED** |

---

## 4. Inconsistencies between reports, reconciled

**4a. "Champion vs buy-and-hold in Test" is quoted five different ways.** All of them agree once
the sample and the metric are named.

| Source | Sample | Window | Metric | Champion | B&H |
|---|---|---|---|---|---|
| A6 | 503 stocks, EW portfolio | 2021-07-01 → 2026-11-04 | CAGR, cash 0 | +0.5 % | +13.8 % |
| A6 T-bill / A8 "slot" | 503 | Test (A8 with 20-day purge) | CAGR, T-bill cash | +3.6 % / +3.7 % | 13.8 % / 13.0 % |
| A2 | 40 full-history stocks | per-stock last 20 % = 2021-10-14 → 2026-10-20 | mean of summed **log** returns | +0.1 %/yr | +8.1 %/yr |
| A4 | 20 full-history stocks | 2021-07 → | mean per-stock **log** excess | −6.4 %/yr net (−5.4 % gross) | – |
| A7 | 40 stocks, A–C tickers only | Test | CAGR | +3.2 % | +9.5 % |
| A8 "fully invested in Buys" | 503 | Test | CAGR | −8.1 % | 13.0 % (a *different strategy*: 57× turnover a year) |

- **I reproduced A4's −6.4 %/yr exactly** with my own code on its 20 stocks. On the same stocks
  the mean CAGR gap is −7.2 points and the arithmetic gap −10.7 %/yr. The owner may read "−5 %/yr"
  (A4) and "−13 points" (A6) as a disagreement. They are not one: the gap is smaller in A4 because
  it uses log returns and a sample of old, slower-growing survivors.
- **The team should quote one number:** the A6 portfolio CAGR with T-bill cash (+3.6 % vs +13.8 %).

**4b. EW buy-and-hold in Test** is quoted as 13.8 % (A6), 13.1 % (A8), 13.0 % (A8, same 503
stocks), 14.0 % (A1) and 9.5 % (A7). My re-runs reconcile them:

- daily vs monthly rebalancing ≈ 0.6 points (13.9 % vs 13.3 %);
- the 20-day purge at the start of Test ≈ 0.2 points;
- A7's 9.5 % comes from a 40-stock A–C sample (acknowledged by A7).

**4c. SPY in Test:** 13.0 % (A6, A10), 12.6 % (A8, purge), 13.2 % (A1, to "2026-12"). The
differences are the purge and the end date.

**4d. "How much EW survivors beat SPY"** is quoted as 7.3 (A1, from 2002-01), 7.4 (A6, from
2001-10), 5.4 (A8, from 2002-10, close to a market bottom where SPY rebounded hard) and 4.6
points/yr (A9, a random 20-stock basket). The differences are the start date and the sample, not
errors. Use one fixed window.

**4e. Cleaning.** A5's table says "Cleaning causal? **Clean**". That contradicts `cleaning.py`'s
own docstring (`:53-63`, two hindsight steps) and A4's float-rounding finding. The leak is tiny,
but the statement is wrong.

**4f. Look-ahead.** A6 ("no leak in the rating") and A9 ("same-close stop fill is a look-ahead")
do not conflict. A6 tested the rating; A9 refers to the pattern trade plan (`trades.py:36-39`),
which the rating's back-test does not use.

---

## 5. Look-ahead and survivorship in the team's own research scripts

- **No script uses future prices in a signal.** I read `baseline.py` (simulation path),
  `a08_portfolios.py`, `a09_risk_baseline.py`, `01_survivor_ew_vs_spy.py` and `a04_breakeven.py`.
  All decide at close *t* and trade at open *t+1* (or use close-to-close for buy-and-hold only).
- **Universe = today's members everywhere.**
  - `a08_portfolios.py` picks from `info.csv` (EQUITY, today's list). The momentum result is the
    one most inflated by this (§2b).
  - Several samples are drawn only from stocks with **full 25-year histories**:
    - A2: 40 stocks;
    - A4: 20 stocks, `d > 6000` days;
    - A9 part B: 20 stocks;
    - A7: stock sample.

    That conditions on surviving 25 years, which is a stronger bias than the universe itself:
    these stocks beat SPY by ~9 pts/yr in 2002–16 (§2d).
- **Full-history statistics.** None in the trading signals. The z-score in `similarity.py`
  (production, information only) uses full-series moments.
- **Small items.**
  - A8 sets returns to 0 after a stock's last bar (most stocks end 2026-10-20 while SPY runs to
    11-04). Effect ≈ 0.
  - A6 runs the SMA200 and momentum benchmarks fully long during their warm-up. This slightly
    favours them in early Train only.
  - A1's |log return| < 0.7 filter has no measurable effect.
- **Multiple testing inside this team.** The team has now tried roughly 60–80 more variants:
  - A6: 6 position mappings;
  - A7: 7 regime rules plus 2 champion mappings;
  - A8: 11 portfolios;
  - A5: 27 model configurations;
  - A3: several exploratory correlations;
  - A1, A9: a few each.

  All of them were scored on the same Test period. A1's protocol (preregistration and a variant
  log) should start now, and these attempts should be counted in it.

---

## 6. Overclaims and framing problems

1. **"Momentum is the best baseline to beat" (A8 §5; echoed as A1 H2).** The number is right.
   Using it as a hurdle is not, because:
   - it is the strategy most inflated by future index membership;
   - its edge comes from one regime (2024–26);
   - it is not significant after Holm (p = 0.27 in Test);
   - its Train edge disappears without late listings.

   Show it as a reference, not as a hurdle. The **survivorship-free** check is sector-ETF
   momentum (A1 H4).
2. **"Test is the least-biased period" (A1 §1d).** Probably wrong (§2d). It should not drive the
   decision to "weight Test most".
3. **"The rating can never leave HOLD" (A2 §4.2).** True for its 40-stock sample, not universally
   (§3 #8).
4. **A4's description of the champion** mentions tuned weights that were not applied (§3 #12).
5. **The "fully invested in Buys" wrapper (A8 §4.3)** re-weights the whole book to equal weight
   every time one name enters or leaves. Some of the 57×/yr turnover is this design choice, not
   the rating. The conclusion (it loses) holds, because even before costs it trails EW in Train
   and Test.
6. **The champion "protects capital in slow bear markets" (A6 §1.6).** True in 2008 and 2022, but
   it simply comes from 13 % exposure. Any 13 %-exposure strategy would "protect" the same way.
   A7 shows the champion is in fact *more* invested during stress.

---

## 7. Grades

| Report | Grade | Reasons |
|---|---|---|
| 01 Head Quant | **Minor issues** | The survivorship table, power calculations and deflated-Sharpe bar are reproduced or arithmetically right, and the protocol is excellent. But the "Test is least biased" inference is very likely wrong (§2d). The real point-in-time EW figure is quoted from memory. |
| 02 Technical Analyst | **Minor issues** | The inventory and rule audit are solid, and the "Hold" mechanism is explained correctly. But "never leaves HOLD" is overgeneralised; it uses per-stock row-fraction blocks, not the team's calendar split; and its results are in log units on 40 survivors. |
| 03 Options Strategist | **Sound** | The data-quality findings are confirmed exactly, and the report is appropriately humble about 116 days of data. The live-impact count was not re-run. |
| 04 Microstructure | **Minor issues** | The 3,317-bar bug and its cause are confirmed, and the break-even numbers reproduce (−6.4 %/yr). But the text wrongly says tuned weights were used, and "−5 %/yr gross" on 20 survivors in log units understates the portfolio-level gap without saying so. |
| 05 Data Scientist | **Minor issues** | The DTW look-ahead is confirmed, and the ML conclusions are honest and consistent with the README. "Cleaning: clean" is wrong. The IC numbers were not reproduced (PLAUSIBLE). |
| 06 Quant Engineer | **Sound** | Every headline reproduced exactly, the ratings are bit-identical, and the look-ahead check holds on new stocks and dates. Small points: the Sharpe with cash at 0 is partly mechanical; the look-ahead test cannot detect the cleaner leak; the EW benchmark carries survivorship (acknowledged). |
| 07 Regime Specialist | **Minor issues** | The corr60→corr20 mismatch and the best/worst-day facts are confirmed. The champion-by-regime study uses a biased 40-stock A–C sample (acknowledged). "+592 % after troughs" compounds six recoveries together, which reads larger than it is. |
| 08 Portfolio Manager | **Minor issues** | All numbers reproduced exactly, and the portfolio audit is correct. But momentum is framed as the benchmark challengers must beat despite heavy survivorship exposure and concentration (§2b, §6.1). The "fully invested" wrapper inflates turnover by design. |
| 09 Chief Risk Officer | **Sound** | The SPY/SMA200 risk table is reproduced exactly, including the odd 2010 drawdown, which I traced and which is real. The risk register is well ranked. |

No report has a material error that changes its main conclusion. The one interpretation that
could mislead a decision is A1's Test-period survivorship reading.

### Claim scorecard

**CONFIRMED** (reproduced or code verified):

- champion +0.5 % vs EW +13.8 % vs SPY +13.0 % (Test), and the T-bill and sticky variants;
- champion loses in Train and Validation too;
- ratings reproducible and free of look-ahead;
- momentum 28.9 % / EW 13.1 % / SPY 12.6 %;
- SPY 11.1 % / −55.2 % vs SMA200 7.7 % / −24.9 %;
- EW−SPY gaps of +10.0 / +5.6 / +0.8 by period;
- −1 = short in `rating_performance`;
- the zero-tolerance OHLC check plus next-day refill, and 3,317 bars;
- the centred SG filter in DTW;
- the five truncated options days, the broken-IV day and the six no-spot days;
- `forward.py:105` called without `adj_close`;
- the corr60 tuning vs corr20 use;
- 507/518 stocks with no passing rule, and both switches together → Hold everywhere;
- DEFAULTS = book weights, all rules vote;
- the best and worst days fall below the 200-day average.

**PLAUSIBLE** (consistent, not fully re-run):

- A3's 149/516 stocks affected live;
- A5's IC and AUC intervals;
- A1's power numbers (arithmetic checks out);
- A4's era cost estimates;
- A8's Holm p-values;
- A9's gap-risk stop statistics.

**REFUTED / corrected:**

- "Test is the least survivorship-biased period" (A1): likely wrong;
- "only-passed-rules rating can never leave Hold" (A2): as a general rule, wrong; 3 stocks trade
  a few days;
- "A4 used the stale tuned weights": not applied by the code;
- "Cleaning is causal" (A5): wrong, though the effect is tiny.

---

## 8. My independent ranking of the five most important weaknesses

1. **The champion has no timing skill, and the reason is structural.**
   - It is invested about 13 % of the time in a market that rose about 75 % of the time over the
     history.
   - The 2-of-3 rule, the ±0.40 cut-off and the volume weight (which zeroes about half of all
     votes, per A2) rarely let it buy.
   - Even at matched exposure it adds nothing, and the "exit only on Sell" variants lose too
     (A6).

   The engine's own pass test cannot detect this, because it scores per trade and counts sells as
   shorts (`validation.py:227`, `:556`).
2. **Survivorship / future-membership bias is larger and longer-lasting than the team assumes.**
   - It inflates every buy-and-hold benchmark and every stock-picking result.
   - It is probably still several points a year in Test (§2d).
   - Momentum, recent-loser and full-history-sample studies are hit hardest.

   Without RSP or a point-in-time member list, no cross-sectional "edge" can be trusted.
3. **The back-test is not what the user is told to do, and the app shows stale or switched-off
   results without warning.**
   - Sell is scored as a short with no borrowing fee.
   - The 4 % stop is not in the rating back-test.
   - Drawdown is computed on summed log returns.
   - `tuned_weights.json` and `results/summary/*` predate PR #13.
   - The two "fitted" check-boxes silently turn the rating off.
4. **Research-process overfitting with too little data to prove anything.**
   - About 2,000 earlier variants plus ~70 this round, all scored on the same 2016–2026 data.
   - The smallest edge we can detect is about 4 %/yr for a diversified tilt.
   - No variant log exists yet.

   Any "winner" found by searching now is more likely luck than skill.
5. **Data-quality gaps reach the live tool.** In order of urgency:
   1. The truncated and broken options days feed Framework 6 votes *today*, with no gate.
   2. The bad 2026-10-20 last bar silently drops the latest day for 29 tickers.
   3. The `regime.py` threshold does not match how it was tuned.
   4. Small hindsight leaks: the cleaner's float bug, the DTW centring, the same-close stop fill.

   Item 1 is the only one with a live effect. The rest change results by hundredths of a percent.

---

## 9. Which proposed hypotheses to test first, and which look like data-mining

**Test first** (cheap, prior reason to expect an answer, little room for tuning):

1. **A3 H4 — data-quality gate on the options summary.** This is engineering with a known bug, not
   alpha. Do it before anything else, because it affects live ratings now.
2. **A9 H1 / A4 H3 — report the champion as long/flat with the shown stop, T-bill cash and an
   exposure-matched benchmark.** This only makes the reporting honest. Its outcome is predictable
   (worse), but the app should show it.
3. **A1 H4 — sector-ETF momentum vs an EW sector basket.** It is the only cross-sectional test with
   no survivorship bias. It has low power (9 funds, MDE about 3 %/yr), so treat a pass as a hint,
   not proof.
4. **A1 H1 / A8 H1 — the champion score as a cross-sectional rank** (top vs bottom quintile,
   monthly, against EW). It uses the existing ratings, is a single pre-registered test, and is
   cheap. Run it *after* RSP or survivorship controls are available, and report it against EW and
   RSP.
5. **A8 H4 — fill idle slots with the universe.** This is not alpha. It is the measurement frame
   that makes every selective signal comparable, so it is worth building.
6. **A6 H1 — a rating-only fast path.** Pure engineering, with a bit-identical pass bar.

**Likely data-mining or low value** (many free choices, already-seen Test, or known answers):

- **A8 H2 and H3** (momentum turnover buffers, sector caps) and **A1 H2's residual-momentum
  variants.** These tune a survivorship-inflated strategy whose edge sits in the already-seen
  2024–26 window.
- **A6 H3, A7 H3** (the champion only in certain regimes) and **A5 H2** (meta-labelling the
  champion's buys). They condition a signal that shows no skill on extra filters. Each filter is
  a new chance to fit noise.
- **A7 H4** (hysteresis on VIX overlays) and further **volatility-overlay** variants. The answer is
  already known: they cut risk and return together. Worth doing only as a documented risk dial
  against a constant-exposure benchmark (A3 H1 is the right form of that test).
- **A1 H3 / A3 H3** (low-volatility tilt). Expected result: a risk dial, already seen twice by A8
  and A5. Low information value.
- **A9 H3** (ATR stops), **A2 H3** (the volume weight hurts), **A4 H4** (next-open stop exits).
  Legitimate design fixes, but they will not turn the champion into a winner. Test them for
  correctness, not as alpha.

## 10. What I need from others

- **Data / Head Quant:** an RSP (equal-weight S&P 500) total-return series and, if possible,
  historical S&P 500 membership. Without these, §2d and §2b cannot be closed.
- **Agent 6:** add `a10_truncation.py`-style cut dates inside crashes to the permanent look-ahead
  test, and make the T-bill-cash portfolio CAGR the single official headline.
- **All:** log every variant tried this round in A1's proposed registry before running anything
  further on the Test period.
