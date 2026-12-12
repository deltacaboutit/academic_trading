# 04 — Microstructure Analyst: execution realism, trading costs, price-data integrity

Agent 4, 2026-12-11. Research only: no production file was changed. Scripts are in
`research/team/scripts/a04_*.py`; their outputs are in `research/team/scripts/out/a04_*.csv`.

## Words used in this report

- **Bid / ask / spread.** At any moment buyers bid a price and sellers ask a slightly higher one.
  The gap is the *spread*. Buying at the ask and selling at the bid loses one full spread per round
  trip, so each one-way trade costs about **half the spread**.
- **Commission.** The broker's fee. For US stocks it is about zero today; in 2001–2005 it was not.
- **Slippage / market impact.** A large order moves the price against you. The bigger the order
  compared with normal daily volume, the worse the fill.
- **Opening auction.** NYSE and Nasdaq start each day with an auction. All orders sent before the
  open are matched at one price, the official open. A "market-on-open" order gets that price.
  Matching closing auction: "market-on-close" (MOC).
- **Gap.** The jump from yesterday's close to today's open, caused by news overnight.
- **Adjusted prices.** Past prices are scaled down so that splits and dividends do not look like
  price drops. A return computed from adjusted prices is the total return, dividends included.
- **bp (basis point).** 0.01%. The tool's default one-way cost of 0.10% is 10 bp.
- **Turnover.** How much the position changes per year. Going from cash to fully invested counts
  1; a full in-and-out round trip counts 2.
- **Break-even cost.** The one-way cost at which a rule's edge over buy-and-hold is exactly zero.

## 1. Short answer

1. **Costs are not what sinks the champion. It loses to buy-and-hold before any cost.** On SPY plus
   20 random full-history stocks, the champion's rating, followed next-open, trails each stock's
   own buy-and-hold by about **−9%/yr gross (whole history) and −5%/yr gross (test period from
   2021-07)**. No cost level fixes that, so a "break-even cost" does not exist (it is negative).
   The main reason is that the rating is in the market only **13–16% of the time** in a market that
   mostly went up. At 0.10% one way, costs take only about **1.0–1.4%/yr** (turnover about
   10–13 per year).
2. **The 0.10% one-way cost is about right overall, but it is the same for every year when it
   should not be.** It is too low for 2001–2003 (realistic: about 0.15–0.30%) and too high for
   S&P 500 names after about 2010 at small-fund size (realistic: about 0.02–0.06%). Section 3 has
   the estimates by era.
3. **Next-open execution in the main back-tests is realistic.** The two places that fill
   unrealistically are small and on the information side: pattern exits fill at the close of the
   same day that triggered them, and the twins simulator fills stops and targets exactly at the
   level.
4. **The data cleaner has a real bug that leaks future prices.** 3,317 genuine bars are wiped and
   rebuilt from the next day's price. They are mostly days that closed exactly at the high or the
   low. The cause is floating-point rounding (Section 5.1). The effect on results is small, but it
   is look-ahead in the Training years.
5. **Some data problems.** Six S&P 500 files are truncated to 1–16 rows and drop out of the
   universe silently. Two tickers (SW, AMCR) carry years of over-the-counter "ghost" history with
   no trading on most days. Three genuine crash-and-rebound days were deleted as "bad quotes". The
   last bar (2026-10-20) is a partial or inconsistent bar for 29 tickers.
6. **Capacity is not a constraint for a personal or small fund.** In 2025 the median S&P 500 stock
   trades about $300M a day. A 20-position portfolio of about $8M–$20M keeps estimated market impact
   under 10 bp per trade. In 2003 the same limit was about $0.2M–$2M.

## 2. Cost-model audit (code)

**Where costs enter.** `atrade/config.py:113-114`: `cost_one_way` = 0.0005 (commission) plus
`spread_one_way` = 0.0005 (half spread), so 0.10% each way and 0.20% per round trip. The same pair
is used everywhere:

- `validation.py:160` and `:282`: rule trades.
- `analysis.py:71`: rule selection.
- `analysis.py:227-233`: Reality Check and rating variants.
- `research.py:265`: weight tuning.
- `bootstrap.py:356` and `twins.py:191-192`.

The cost is a **flat percentage that does not depend on the year, the stock, its volatility or
the trade size.** That is a reasonable simple choice, but it charges 2002 and 2024 the same,
although spreads fell several-fold in between.

**Execution timing: correct in the main engine.**
- `validation.py:52-77` (`rule_trades`): entry at `open_[t+1]` (line 62). Time exit at
  `close[t+h]` (line 63), which you can do with a pre-placed MOC order. An opposite signal exits at
  the next open (line 68). Cost is charged once per trade (line 74).
- `validation.py:355-370` and `:373-383` (`_overnight_intraday`, `_next_open_strategy`): the old
  position earns the overnight gap and the new position earns only the open-to-close move. Costs
  are charged on |change in position| at the open. This is the right way to model a market-on-open
  order. `rating_performance` (`:543-573`, position at `:556`) and `rule_daily_excess` (`:386-418`)
  both use it when `open_` is passed, and `analysis.py:229,233` passes it.

**Places where fills are better than you could actually get:**

| Where | What happens | How unrealistic |
|---|---|---|
| `trades.py:36-47` (`pattern_trade`) | Target, 4% stop, line stop and time exit are all decided on the close of day *u* and filled **at that same close**. | You cannot know the close and then trade at it. A real trader would use an MOC order sent a few minutes early, or exit at the next open. Measured on 2,517 pattern trades (20-stock sample, whole history): exiting at the next open instead changes the result by **+0.10%** for stops (prices tend to bounce after a stop day), **−0.12%** for targets (the close flatters target exits) and −0.05% for time exits. Net ≈ 0, small. The stop uses the close, not the stop level, so the engine **never assumes a stop filled at its level through a gap.** |
| `twins.py:99, :103, :108, :112` (`simulate`) | A stop or target is filled **exactly at its price level** whenever the day's low or high touches it. Gaps through the level are handled correctly at the open (`:97, :106`). | A touch does not guarantee a fill (queue position for limit orders; slippage for stop orders). This is mildly optimistic for targets and for stops on fast days. Information only. |
| `twins.py:117` | The line stop is filled at the close of the deciding day. | Same issue as `pattern_trade`. |
| `trades.py:76` | The live trade plan shows `approx_stop_price`. If the user places a resting stop order, an overnight gap fills it below that level. | On a day, a stock gaps down more than 4% at the open with probability 0.25–0.6% in calm years and 2.5–3% in 2008 and 2020 (`out/a04_gaps_by_year.csv`). The back-test does not model this; the live user will meet it. |

**Other things the cost model leaves out:**
- **Short sales.** `rating_performance` maps a −1 rating to a **short position**
  (`validation.py:556`; the app says so at `app.py:608`). There is no borrow fee, and short sales
  carry no extra cost. This is inconsistent with a long-only tool. It flatters the "LS" numbers
  slightly, though shorting S&P 500 names is cheap (general collateral, about 0.25–0.5%/yr).
- **Cash earns 0.** When the rating is out of the market (85% of days), nothing is earned. The
  T-bill rate averaged 1.74% over 2001-10 → 2026 and 3.62% over 2021-07 → 2026 (FRED DTB3,
  `research/raw_return_timing/data/DTB3.csv`). That would add about **+1.5%/yr (whole history) and
  +3.1%/yr (test period)** to a long-only rating, which is in cash about 87% of the time. This
  biases results **against** timing rules, but it is far too small to close the −5% to −9% gap.
- **Opening-auction realism.** Filling at the official open with a market-on-open order is
  realistic for S&P 500 names at small size. The auction has no spread, and the auction price
  itself is the cost. One caveat: we cannot check that Yahoo's "Open" is the official auction
  print rather than the first trade. Opens exactly equal to the previous close happen on 4.4% of
  stock-days in 2001–2003 against 1.1–2.5% after 2008 (whole universe, my scan). That fits a few
  vendor-filled opens in the early years, but it also fits low-priced stocks on a one-cent grid.
  It cannot be settled without a second data source.
- **Adjusted Open for next-open fills: fine.** `download_prices.py:78-80` scales Open, High and
  Low by the same daily factor f = AdjClose / Close as the close. So open-to-close returns are
  unchanged, and on an ex-dividend morning the overnight leg includes the dividend. A position held
  overnight into the ex-date earns the dividend; one bought at the ex-date open does not. That is
  correct. Percentage costs are unaffected by the scaling. What is affected is anything stated in
  dollars, and the precision of very small adjusted prices: 38 stocks have adjusted closes below
  $1 for a total of 14,587 days (NVDA 3,670, NFLX 2,072). The engine uses ratios, so this matters
  only for display and for float rounding (Section 5.1).

## 3. How big are real costs? (estimates by era)

**What I measured.** Two published estimators that infer the spread from daily high, low and
close: Corwin–Schultz (2012) and Abdi–Ranaldo (2017). I ran them for every stock and year,
splitting stocks into thirds by dollar volume (`a04_spreads.py`, file
`out/a04_spread_by_year_bucket.csv`). Median estimated **full** spread for stocks:

| Year | CS all | AR all | SPY CS | SPY AR |
|---|---|---|---|---|
| 2002 | 0.77% | 0.65% | 0.49% | 0.36% |
| 2005 | 0.47% | 0.37% | 0.26% | 0.25% |
| 2008 | 1.11% | 0.78% | 0.62% | 0.54% |
| 2013 | 0.41% | 0.33% | 0.20% | 0.21% |
| 2017 | 0.38% | 0.27% | 0.12% | 0.14% |
| 2020 | 0.75% | 0.78% | 0.41% | 0.63% |
| 2024 | 0.47% | 0.38% | 0.22% | 0.29% |

**These numbers measure volatility, not spreads, and should not be used as costs.** Two pieces of
evidence:
- They spike in 2008 and 2020 exactly like volatility.
- They hardly differ between the most-traded and least-traded thirds. A 2.7-times higher dollar
  volume lowers the estimate by only about 3 bp in 2002–2017, and the effect reverses after 2020.
- SPY's real quoted spread is about 0.3 bp, yet the estimators give 12–60 bp. Both estimators are
  known to be biased upward for very liquid stocks in the decimal-price era.

I report them because the brief asked, and as a warning: plugging them in would wildly overstate
costs.

**Realistic one-way cost for S&P 500 names at small-fund size.** These ranges come from the
published market-microstructure literature as I remember it: Hasbrouck 2009; Angel, Harris and
Spatt 2011/2015; Frazzini, Israel and Moskowitz 2018 on real institutional costs. **They are not
measured here.**

| Era | Half spread | Commission | Realistic one-way total | Versus the tool's 0.10% |
|---|---|---|---|---|
| 2001–2003 (just after decimal pricing; wide spreads; high volatility) | 0.07–0.20% | 0.05–0.10% | **0.15–0.30%** | too low |
| 2004–2007 | 0.03–0.08% | 0.02–0.05% | **0.06–0.13%** | about right |
| 2008–2009 crisis | 0.05–0.15% | 0.01–0.03% | **0.08–0.20%** | about right or low |
| 2010–2019 | 0.01–0.04% | 0–0.01% | **0.02–0.06%** | too high |
| 2020–2026 (except March 2020) | 0.01–0.03% | 0 | **0.02–0.05%** | too high |

For a market-on-open order the auction removes the spread, but the auction itself adds a little
noise. Add market impact for large orders (Section 6). Today's least-liquid S&P members cost
roughly double the median.

**Break-even cost: not defined, because the gross edge is negative.** Script `a04_breakeven.py`
ran the shipped champion via `analyze` with DEFAULTS and the stale `tuned_weights.json` on SPY plus
20 random stocks with full history (seed 4). Sample: APA, CCL, COR, DIS, FDS, HIG, ISRG, LHX, MAR,
MDT, MRK, O, ORLY, RVTY, SWKS, TJX, TT, TXN, VRSN, VRTX. Execution is signal at close, trade at the
next open, cash earns 0. Means across the 20 stocks:

| Position rule | Period | Turnover /yr | Time in market | Gross excess vs own buy-and-hold /yr | Net at 0.10% | Pooled break-even, one-way |
|---|---|---|---|---|---|---|
| LS (engine: −1 = short) | whole | 13.1 | 16% | −9.9% | −11.2% | negative (−75 bp) |
| LO (long only when rating = +1) | whole | 10.3 | 13% | −9.2% | −10.2% | negative |
| LOH (long from a buy until a sell) | whole | 1.4 | 74% | −3.6% | −3.7% | negative |
| LS | test 2021-07+ | 13.3 | 18% | −6.2% | −7.6% | negative |
| LO | test | 10.5 | 14% | −5.4% | −6.4% | negative |
| LOH | test | 1.5 | 72% | −2.6% | −2.8% | negative |

Gross excess was positive for 0–20% of stocks over the whole history and 25–35% in the test
period. On SPY, LOH in the test period was +0.14%/yr (turnover 1.1), which is noise.

**A fairer, exposure-matched view.** Compare the strategy with buy-and-hold scaled down to the
same time in market. Long-only LO then earns +0.02%/yr over the whole history, which gives a
break-even of about **0 bp**. In the test period it earns +1.6%/yr, a break-even of about
**16 bp one way**, and 55% of stocks are positive. Over 5 years and 20 stocks that is
indistinguishable from zero. So the timing adds roughly nothing. If it did add something, a cost
of 2–6 bp (realistic after 2010) would leave a test-period edge, while 15–30 bp (realistic in
2001–2003) would remove it. The honest summary: **with realistic costs by era the conclusion does
not change. The champion does not beat buy-and-hold; it is mostly a low-exposure rule.**

## 4. Overnight gaps (why next-open fills matter)

From `out/a04_gaps_by_year.csv`, averaged over stocks:

- **Mean absolute gap:** 0.39–0.60% in calm years, 1.2% in 2008 and 1.25% in 2020.
- **Share of days with a gap above 2%:** 2–5% in calm years, 15–17% in 2008 and 2020.
- **SPY:** the mean gap is about half the stock figure.

Because the engine never earns the close-to-open gap after a signal (`validation.py:373-383`), it
does not get the "free" overnight move that close-to-close back-tests credit. That is correct and
important; the old close-to-close path is still there as a deprecated fallback
(`validation.py:400-405`, `:557-563`).

## 5. Price-data integrity

Scripts: `a04_integrity.py` (raw parquet files, all 528 files) and `a04_cleaning_audit.py` (what
the production `clean()` changes).

### 5.1 Bug: float rounding makes the cleaner wipe 3,317 genuine bars and refill them from the next day

- **Cause.** `download_prices.py:78-80` sets `Close = Adj Close` but `High = High_raw × f` with
  `f = AdjClose / Close_raw`. On a day that closed at its high, `High_raw == Close_raw`, so the two
  differ by about 1e-16 (one rounding unit) and Close comes out "above" High.
- **Effect.** `cleaning.py:84-94` treats `c > h` (or `c < l`, `o > h`, `o < l`) with zero
  tolerance as an inconsistent bar and sets O/H/L/C to missing. `cleaning.py:127-134` then refills
  them by straight-line interpolation using **the next day's price**.
- **Scale.** 3,317 bars on 360 tickers. In 99.1% of them the violation is below one part in a
  million. 64% are days that closed at the high. Those days had a mean true return of +0.24%, but
  the interpolated return is +0.15%.
- **When.** Mostly 2001–2016 (about 150–330 bars a year), so mostly in the **Training** block. Only
  3–10 a year after 2020. File: `out/a04_ohlc_float_flags.csv`.
- **Why it matters.**
  1. It is **look-ahead**: the price used for day *t* contains half of the move from *t* to *t+1*.
  2. It removes exactly the strong-close and weak-close days that breakout and reversal rules care
     about.
  3. The change log calls these bars "inconsistent", which hides the real cause.
- **Measured effect on the champion** (same 20 stocks; the cleaner was patched at runtime in my
  script, nothing on disk changed): the mean change in annual excess return is 0.01–0.04
  percentage points; the largest single stock-period change is 0.5 points/yr. There is **no change
  in the test period**. Small, but it is the kind of leak the house rules forbid.
- **Suggested fix** (for the owner; not applied): add a relative tolerance of about 1e-9 in
  `cleaning.py:84-92`, or build Close as `Close_raw × f` in the downloader.

### 5.2 The bad-quote filter deletes genuine crash days (hindsight, item 9b)

`cleaning.py:96-107` removes 7 bars in the universe. At least two are real market events, not bad
prints:
- **PCG 2018-11-15:** close $17.36, between $25.05 and $23.88. This was the Camp Fire crash and the
  next-day rebound.
- **OKE 2020-03-18:** $10.05, between $14.05 and $13.39. COVID-era energy crash.

ARM 2024-02-12, HIG, BLDR 2008-12-12, GSAT 2008-11-04/12-10 and SBAC 2002-10-10 are plausible
either way. GSAT's +104% followed by −49% looks like a genuine bad print.

So item 9b does more than "slightly clean" the data. It **erases real crash-and-rebound days with
hindsight**: a back-test can never be hurt by them, while a live user would be. The count is tiny,
but the bias always points toward a smoother back-test.

### 5.3 Missing or truncated files and ghost histories

- **Truncated files.** AVB (2 rows), EA (1), EQR (1), SATS (1), WBD (1, open = 0) and PSKY (16
  rows, 41 missing days) are broken. `research.universe()` drops them silently because it requires
  at least 750 days, so the cross-section is about 6 names smaller than the "529" stated. The
  AVB row 2026-08-14 has `Splits = 2.793`, which looks like a Yahoo artefact.
- **Ghost histories / ticker reuse:**
  - **SW** (Smurfit Westrock): the file starts 2008-06-17, with 2,772 zero-volume, flat-price days.
    Zero volume on 91–95% of days in 2008–2010 and still 31% in 2024. This is not a US-listed S&P
    stock history.
  - **AMCR:** starts 2012, 1,371 zero-volume days; 71–94% zero-volume until 2018. Over-the-counter
    or foreign-line history before the 2019 NYSE listing.
  - Both pass the 750-day filter and enter every cross-stock study with mostly stale, untradeable
    prices.
  - **HWM 2016** (83% zero volume): when-issued trading. **OKLO 2021–22:** SPAC shell.
  - **TKO** starts in 2001 with WWE's history; **DOC** carries Healthpeak's. Predecessor histories
    are acceptable, but they should be stated.
- **Zero-volume and stale days elsewhere.** Small counts: ODFL 24, NDAQ 19, CHTR 18, MNST 17,
  TTWO 17 and VRT 12, mostly 2001–2004. The cleaner keeps them (`cleaning.py:134` only fills
  *missing* volume with 0), and the volume weight then sees a zero-volume day.
- **Last bar.** On **2026-10-20, 29 tickers** have Low > Open or similar (AIZ, AMP, BEN, BNY, BR,
  BRO, BXP, CBRE, EFX, ESS, TYL, …). Volumes are non-round, which suggests a mid-session snapshot.
  The cleaner sets the bar to missing and, because the end is never interpolated, **drops the
  latest day**. A live rating for those tickers is one day stale.
- **Calendar.** Against the NYSE calendar: no extra non-trading days, and missing days only in the
  broken files plus FISV 2025-11-12.
- **Splits and dividends.**
  - Splits: no missed split found. Of 95 moves above 40% that sit near a split ratio, all I
    checked are real crisis moves (HIG 2008-10-30 −52%, SBAC 2002-10-04, WMB 2002-07-29 …).
  - Dividends: the implied adjustment step matched the Dividends column on every ex-date, and no
    adjustment-factor jumps appeared on non-dividend days (0 mismatches).
  - 30 dividends above 10% of price (special dividends; TDG ×3, GEN, MO, GNRC …) are correctly in
    the total return.
- **Survivorship.** No delisted stocks; already flagged in the briefing.

## 6. Liquidity and capacity

Script `a04_capacity.py`, file `out/a04_capacity_by_ticker.csv`. ADV = median daily dollar volume
(`Close_raw × Volume`). Impact is estimated with the "square-root law":
impact ≈ σ_daily × √(order / ADV), with constant 1, which is conservative.

| Year | ADV, 10th-pct stock | ADV, median | Order with ≤10 bp impact (10th pct / median) | 20-position fund at ≤10 bp (10th pct / median stock) |
|---|---|---|---|---|
| 2003 | $3.6M | $30M | $8k / $108k | $0.16M / $2.2M |
| 2008 | $15M | $102M | $21k / $150k | $0.41M / $3.0M |
| 2013 | $18M | $91M | $93k / $612k | $1.9M / $12M |
| 2019 | $52M | $144M | $192k / $771k | $3.8M / $15M |
| 2025 | $125M | $302M | $410k / $1.14M | $8.2M / $23M |

A common practitioner rule of thumb, staying under 1% of ADV per trade, gives larger sizes: $1.25M
(10th percentile) and $3M (median) per order in 2025. **For a personal account, impact is
negligible today.** For a back-test that starts in 2001, realistic per-stock size was 10–20 times
smaller. A rule that trades 10–13 times a year in 20 names would have paid noticeable impact
above a few million dollars in 2001–2008.

## 7. Top 3 weaknesses of this analysis

1. **The era cost table comes from the literature, not from our data.** The only estimators the
   daily data allow (Corwin–Schultz, Abdi–Ranaldo) are dominated by volatility for S&P 500 names
   and cannot be used as costs. We have no quotes, trades or auction data.
2. **The break-even analysis uses a 20-stock sample** with one random seed and the shipped
   champion as is. That means the stale `tuned_weights.json` and `analyze`'s own per-stock
   fraction splits for rule selection, not the briefing's calendar splits. The direction (gross
   excess strongly negative) is very clear; the exposure-matched test figure (+16 bp break-even)
   is noise-level.
3. **Capacity uses a generic square-root impact model** with constant 1 and today's index members.
   The true constant varies by about 2 times, and it says nothing about the opening auction's own
   depth.

## 8. Testable hypotheses

**H1 — Era-dependent costs do not change any verdict.**
- *Idea:* replace the flat 0.10% with the table in Section 3 (midpoints: 0.22% for 2001–03,
  0.10% for 2004–07, 0.14% for 2008–09, 0.04% for 2010–19, 0.035% for 2020+).
- *Why:* gross edges are negative, and turnover is 10–13 a year.
- *Test:* rerun the rule pass table and the rating variants on the full universe with calendar
  splits under both cost schedules.
- *Pass/fail:* "changes the verdict" means at least 5% of stocks change their pass/fail status, or
  the champion's pooled test excess changes sign. Expected: fail, so the flat cost is acceptable.
- *Data:* we have it.

**H2 — The float-wipe bug changes which rules pass in Training/Validation.**
- *Test:* run `select_passed_rules` on all stocks with the shipped cleaner and with the
  tolerance-patched cleaner (patched at runtime). Count changed rule sets.
- *Pass:* at least 2% of stocks change, which would justify fixing it before any retuning. Either
  way it should be fixed, since it is look-ahead.
- *Data:* we have it.

**H3 — Paying cash at the T-bill rate and using an exposure-matched benchmark shows whether the
long-only rating has any timing skill.**
- *Test:* LO rating, test period 2021-07+. Compare strategy plus T-bill cash with
  exposure × buy-and-hold plus (1 − exposure) × T-bill. Use era costs, a HAC t-test, and Holm
  across the 3 variants.
- *Pass:* t > 2 after Holm on at least 100 stocks.
- *Expected:* fail (the 20-stock sample gives +1.6%/yr with 55% of stocks positive).
- *Data:* DTB3, which we have.

**H4 — After a pattern stop, exiting at the next open beats exiting at the close.**
- *Idea:* the 20-stock sample shows +0.10% per stop trade, consistent with short-term bounce-back.
- *Test:* on the Train block, measure next-open minus close for stop exits across about 100 stocks;
  check the same sign and size on the Test block. HAC errors by date.
- *Pass:* Test mean > 0 with t > 2, and larger than the 0.02–0.05% realistic modern cost.
- *Data:* we have it.

## 9. What I need from other team members

- **Baseline / statistics agents:** full-universe champion turnover and calendar-split excess, so
  that H1 and H3 run at scale with Holm and the Reality Check.
- **Data / engineering owner:** re-download the six truncated files (AVB, EA, EQR, SATS, WBD,
  PSKY); trim SW before 2024-07 and AMCR before 2019-06 (or exclude them); fix the last-bar
  snapshot. Any second price source (e.g. Stooq or CRSP-like data) would let us check the early
  opens and the bad-quote deletions.
- **Risk agent:** combine the gap-through-stop frequencies (Section 2, `a04_gaps_by_year.csv`) with
  their stop analysis for the live trade plan.
