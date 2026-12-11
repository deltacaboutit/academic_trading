# 03 — Options Strategist: what the options data can and cannot support

*Agent 3, 2026-12-11. Branch `claude/charming-ride-4whsc9`. Research only: no production
file was changed. Scripts: `research/team/scripts/a03_options_audit.py`,
`a03_options_explore.py`, `a03_gex_vol.py`, `a03_broken_day_impact.py`; their tables are in
`research/team/scripts/out_a03/`. Everything ran offline on ≤2 cores in a few minutes.*

## 0. Short answer

- The per-stock options history is **116 collected days (2026-06-02 → 2026-12-10)**. That is
  enough to *describe* the data and to check the plumbing. It is **not enough to test any
  trading idea**: at realistic effect sizes, a credible test needs **roughly 2–5 years**
  (5–10-day horizons) to **5–10 years** (20-day horizon) of clean data.
- The audit found **real data problems that reach the live rating today**: five collection
  days with truncated chains (about 3% of normal open interest) plus one day with broken
  implied volatilities, all since 2026-11-23, and six days with no spot price, so no GEX and
  no IV index. Nothing in the code catches them. They change the Framework 6 "Tsunami" put/call
  signal for **149 of 516 stocks** since 2026-11-23. Stock-level options sentiment votes by default
  (`only_passed_rules: False`, `atrade/config.py:104`). The fix is a data-quality gate.
- Exploratory cross-sectional correlations (not a back-test) show **nothing that survives
  honest error bars except one hint**. Stocks with high 30-day implied volatility did worse
  over the next 5–20 days. That held after sector and past-volatility controls, but it came
  in a falling market and is a well-known low-volatility pattern, not an options edge. The
  GEX and wall "signals" mostly measure the past 20-day return: once that is controlled, they
  vanish. Put/call ratios show nothing.
- The most useful options work we can do **now** is on **public long-history market-wide
  series**: VIX/VIX3M term structure, VVIX, SKEW, the Cboe put/call archive and SqueezeMetrics'
  S&P 500 GEX (2011+). Use them as a **risk dial**, judged against a constant-exposure
  benchmark with T-bill cash. The earlier overlay studies skipped that comparison.

## 1. Jargon, defined once

- **Option**: a contract giving the right to buy (**call**) or sell (**put**) 100 shares at a
  set price (**strike**) until a date (**expiry**). **Open interest (OI)**: the number of
  contracts still open. **Volume**: contracts traded that day.
- **Put/call ratio**: put volume (or put OI) divided by call volume (or call OI). High values
  mean more people are buying protection. Contrarians read that as "fear", a possible bottom.
- **Implied volatility (IV)**: the yearly volatility that makes the option-pricing formula
  (Black-Scholes) match the option's market price. It is the market's price of expected
  movement. **IVX 30-day** (`ivx_30d`): one IV number per stock, a 30-day blend of the IVs
  near the current price (Livevol method, `atrade/options_store.py:101-142`). **VIX**: the
  same idea for the S&P 500 index. **VIX3M (formerly VXV)**: the 3-month version.
  **Term structure**: VIX3M/VIX. Below 1 ("inverted") means near-term fear is above longer-term
  fear. **VVIX**: the volatility of the VIX. **SKEW**: Cboe's index of how expensive far
  out-of-the-money S&P puts are (crash insurance).
- **Realised volatility (RV)**: the actual standard deviation of daily returns, annualised.
  **Variance risk premium (VRP) proxy**: IV minus recent RV. Options usually price more
  movement than then happens.
- **Gamma**: how fast an option's delta (its share-equivalent exposure) changes when the stock
  moves. **GEX (gamma exposure)**: an *estimate* of the dollar amount of shares option
  dealers must buy or sell for each 1% move, if dealers hold the assumed positions. Positive
  GEX means dealers sell rallies and buy dips, which should damp moves. Negative GEX should
  amplify them. **Gamma flip**: the price at which estimated total GEX changes sign. **Call
  wall / put wall**: the strike with the largest call GEX / most negative put GEX. Traders
  treat these as resistance and support.
- **IC (information coefficient)**: the rank correlation, across stocks on one day, between a
  reading and the later return. An IC of 0.02–0.05 is typical of real but small anomalies.

## 2. Code audit (all claims cite file:line)

### 2.1 How GEX is computed (`atrade/gex.py`)

Two methods are in the file. Production uses the second.

1. **Old `levels()`** (`gex.py:44-69`, documented at `gex.py:7-15`). This is plain
   Black-Scholes gamma with no rates. GEX per contract is
   `sign·gamma·OI·100·S²·GEX_SCALE` (`gex.py:55`). It has **no 0.01 factor**, so its units are
   100× the daily method's. The flip is the sign change *nearest to spot* (`gex.py:68`).
   `GEX_SCALE` "is calibrated … see options_store.calibrate_gex" (`gex.py:15,26`), but **no
   `calibrate_gex` exists** anywhere in `atrade/`. That docstring is out of date. `levels()` is
   used only in `tests/test_options_store.py:114`.
2. **Daily method `daily_levels()`** (`gex.py:156-176`, rationale at `gex.py:72-94`). It is
   called by the collector through `options_store.summarize(compute_gex=True)`
   (`options_store.py:267-268`).
   - **Contract filter.** OI ≥ 5, IV > 0, T > 0 (`gex.py:152-153`). The collector already
     keeps only expiries ≤ 90 days with OI ≥ 5 (`collect_chains.py:45-46,130,142`).
   - **Sign convention / dealer assumption.** Calls count +1 and puts −1 (`gex.py:101,141`).
     That is, **dealers are assumed long calls and short puts** (`gex.py:10`): customers sell
     calls and buy puts. This is the SqueezeMetrics convention for *index* options. For single
     stocks it is often wrong: retail buys calls, which leaves dealers short calls. The true
     sign is unknown without signed (buy/sell, open/close) volume, which we do not have.
   - **Units / multiplier.** `gamma·OI·100·S²·0.01` (`gex.py:101,141`) is the dollar change in
     dealer delta for a 1% move. The contract multiplier is 100 shares. Adjusted contracts
     (non-100 deliverables after mergers or special dividends) are not detected.
   - **Rate.** A FRED 3-month T-bill rate for the fine grid and walls (`collect_chains.py:92-111`,
     `rate.json` = 4.38% on 2026-12-09). The coarse grid hard-codes 4.5% (`gex.py:166`). That
     is harmless, because it only sizes the grid. The grid ends use `int()` truncation
     (`gex.py:167`), which is crude for low-priced stocks but also only sizes the grid.
   - **Flip.** The *last stable* sign change on a 200-point price grid from ~0.85× to 1.15×
     spot (`gex.py:112-127,170-172`). It is the highest such crossing, not the one nearest to
     spot. Total GEX is the profile's value at spot (`gex.py:173`). The flip was missing on
     3.5% of stock-days that have GEX.
   - **Walls.** At strikes, from today's spot (`gex.py:130-149`). Watchtower days had their
     walls recomputed at strikes; their flip and total GEX are Watchtower's own
     (`options_store.py:257-266`, `collect_chains.py:287-338`).
   - **Price basis (PR #13).** Walls and flip are in traded dollars. `to_adjusted_basis`
     (`gex.py:184-203`) multiplies them by adjusted/traded close, and `data.load_gex`
     (`data.py:417-438`) does this when given `adj_close`. The rating path does it
     (`analysis.py:186`). `gex_signals` uses the *previous* day's levels (`gex.py:208-235`),
     so it has no look-ahead.
   - **Known leftover, confirmed and sized.** The Forward tab calls `load_gex(ticker, df.index)`
     **without** `adj_close` (`forward.py:105`, `forward_backtest.py:137`). Raw strike dollars
     are then compared with adjusted closes in `forward_features.py:163-172`. For most stocks
     the gap is small: median |1 − factor| = 0.26% over the options window, from dividends
     alone. But **six stocks had splits inside the window**, and for them the levels are off by
     the split ratio before the split date: KLAC 10:1 on 2026-06-12, CRWD 4:1 on 2026-07-02,
     and DD, APH, MNST, CTVA. For KLAC, the 2026-06-02 flip was $1,896 while the adjusted
     close was ~$194, so `below_flip` reads "+1" for the wrong reason. The shipped models give
     `below_flip` a non-zero weight (−0.035 in `results/forward_top.json`, +0.064 in
     `results/forward_bottom.json`). They learned it from a few months of option data in a
     25-year training set, with missing values set to 0 (`forward_model.py:107`). All other
     option-feature weights are 0.

### 2.2 Where the data come from (`source`, `gex_source`)

- **Collector.** `atrade/collect_chains.py` downloads each stock's Yahoo Finance chain after
  the close (`collect_chains.py:116-147`). Spot is Yahoo's unadjusted `Close` for the session
  (`collect_chains.py:122-129`). T runs from the 4 pm close to the 4 pm expiry
  (`collect_chains.py:84-87`). Junk IVs (Yahoo's 0.00001 floor and 5.0 cap) are filled by
  interpolation across strikes (`options_store.py:74-98`). Rows are written with
  `source="yahoo"` and `gex_source="computed"` (`collect_chains.py:226`,
  `options_store.py:268`).
- **Watchtower import** (`atrade/watchtower.py:1-24`). Watchtower is a separate repo that
  collected the same Yahoo chains up to 2026-10-19. Its rows carry `source="watchtower"` and
  `gex_source="watchtower"` (`options_store.py:262`). Its run label was a UTC start date and
  is remapped to the real NYSE session (`watchtower.py:12-17`). **The remapping works:** the
  stored spot equals price_data's traded close on 99.4% of 40,845 overlapping stock-days at
  lag 0. At ±1 day it matches on only ~24% (a >0.5% gap on 76%), so no date shift exists.
- **Legacy snapshot** (`atrade/collect.py`, `data.py:202-248`). This writes
  `data/sentiment/<T>_options.csv` (put/call volume ratio and mean IV across all expiries).
  `data/sentiment/` is **empty** on this machine.
- **Cboe equity put/call import** (`data.py:14,305-312`). The free archive ends 2019-10-04
  and has **not** been imported here (`data/sentiment/` is empty). So `equity_pc` in
  production is only the home-made market ratio from the 6-month summary (`data.py:380`,
  `options_store.py:322-330`).
- **Important consequence of Yahoo.** Yahoo's OI is the OCC figure from the *previous*
  night. Its IVs are computed from its own (sometimes stale, after-hours) quotes. Volume is
  the session's. Nothing is signed: we cannot tell buyer-initiated from seller-initiated
  trades, or opening from closing trades.

### 2.3 How Framework 6 uses options (`atrade/sentiment.py`, `atrade/data.py`)

- The oscillator is `100·(EMA_fast − EMA_slow)/EMA_slow`, lagged one day
  (`sentiment.py:14-21`). That is causal.
- Stock-level systems (`sentiment.py:248-275`). Squeeze Play II-A and II-B on the stock's
  put/call ratio by volume need 110 data days. Tsunami needs 60. II-B on the stock's IV needs
  60. OI-based versions are "substitutes", muted once the volume series is active
  (`sentiment.py:216-227`). The `gate()` check is causal (`sentiment.py:204-212`).
- The **"stock IV" input is `avg_iv`** (`data.py:390`). It is the *unweighted mean IV of every
  contract with volume > 0* (`options_store.py:248-254`): all strikes and expiries, wings
  included. Its median is **1.50× the IVX 30-day** value. It has a **weekday sawtooth**:
  avg_iv/IVX averages 1.43 on Mondays and 1.74 on Wednesdays (`out_a03/daily_cross_section_medians.csv`),
  because the mix of short-dated weekly contracts changes through the week. It is a poor
  sentiment input. `ivx_30d` is the cleaner series and is already stored.
- VIX systems (`sentiment.py:278-285`) and the tuned extended II-A (`sentiment.py:296-311`,
  always muted, back-test only) are as described in `results/sentiment_tuning/FINDINGS.md`.
- **Voting.** `only_passed_rules` defaults to `False` (`config.py:104`), so every active
  sentiment rule votes. With the switch on, `select_passed_rules` (`analysis.py:54-86`) needs
  ≥ 5 validation-block trades. Options data exist only in 2026, inside the final-test block,
  so **no stock-level options rule can ever pass validation**. With the switch off (the
  default), they vote **without any validation**. One of those two settings is wrong for these
  rules. Today they vote unvalidated.
- **Offline activation.** price_data mostly ends 2026-10-20, and options series are aligned
  to price dates (`data.py:356-364`). So offline only ~96 options days are visible: Tsunami
  (60) and IV II-B (60) are active, II-A/II-B on put/call (110) are not. In the live app, with
  fresh Yahoo prices, all 116 days are visible and II-A/II-B on put/call have only just
  switched on.

### 2.4 What is missing

- **No IV surface history.** Only `avg_iv` and `ivx_30d` per stock-day reach the summary.
  The full chain (strike × expiry IV) is on the GitHub Release (`options_store.py:5-13`), so
  skew and term structure *could* be rebuilt for the 116 days, but they are not stored. There
  is no skew history (25-delta put minus call IV), no per-stock term structure, no
  per-stock VRP, and no history before 2026-06.
- **No signed or open/close volume** (needed for the Pan–Poteshman-type put/call signal),
  **no bid/ask quality flags in the summary**, and **no record of adjusted (non-standard)
  contracts**.
- **No data-quality gate.** `collect_chains.save()` (`collect_chains.py:225-231`) and
  `summarize()` (`options_store.py:233-274`) accept any chain: a stock with 10% of its usual
  contracts is stored as a normal day.
- **No long-history market options series on disk.** No VIX3M, VVIX, SKEW, Cboe put/call
  or market GEX. The sentiment-tuning studies downloaded them to a scratch area that was not
  kept.

## 3. The options data on disk: quality audit

*Source: `options_data/summary/2026-06.parquet … 2026-12.parquet`; script `a03_options_audit.py`;
full output `out_a03/audit.json`, `coverage_by_date.csv`, `spot_vs_price_data.csv`.*

| Item | Finding |
|---|---|
| Size | 59,427 rows, 516 tickers, 21 columns |
| Span | 2026-06-02 → 2026-12-10: **116 of 134 NYSE sessions** present |
| Missing sessions (18) | 06-30, 07-23, 07-28, 07-31, 08-06, 08-19, 08-20, 08-21, 08-24, 08-25, 08-27, 08-31, 09-22, 09-23, 09-24, 09-25, 10-14, 10-20 |
| Sources | `watchtower` 06-02 → 10-19 (80 days); `yahoo` (own collector) 10-21 → 12-10 (36 days) |
| Tickers per day | median 512 (min 497). 7 tickers have < 100 days (AVB, EA, EQR 47–49; SATS 55; WBD, PSKY, KVUE 78–88) |
| **Truncated-chain days** | **2026-11-23, 11-30, 12-01, 12-03, 12-07**: median total OI ≈ 3% and contracts ≈ 10% of each stock's normal level, for 92–97% of stocks. IVX ≈ 3× normal (AAPL call OI 1,017 vs ~1.2 million; IVX 289%) |
| **Broken-IV day** | **2026-12-02**: normal OI, but IVX ≈ 0.15× normal for 81% of stocks (XOM IVX 1.9%) |
| **No spot ⇒ no GEX/IVX** | 11-11, 11-12, 11-13, 11-19, 11-20, 12-09 (all stocks); 11-10 (70%), 11-18 (95%). These are 6.6% of all rows: `spot`, `ivx_30d`, `gex_*` all NaN |
| Partial day | 11-27 (half session after Thanksgiving): OI 73% of normal |
| Stale rows | 660 rows identical to the previous day in OI and volume, **388 of them on 12-01** (a copy of the broken 11-30). Otherwise ≤ 10 per day |
| Spot vs price_data close | Same day: median gap 0.0, > 0.5% on 0.6%, > 2% on 0.02% of 40,845 stock-days. **Consistent, no date shift.** Only 33 Yahoo-era stock-days can be checked: price_data ends 2026-10-20 for 509 of 530 files, so 36 options days have no price_data |
| Source switch (10-19 → 10-21) | Yahoo/Watchtower medians: contracts +15%, put/call volume +11%, |GEX| +26%, share of stocks with positive GEX ~72% → ~78%; IVX +0.6%, avg_iv +2%. Part of this is the market, part is method (Watchtower's own flip/total vs ours). **Treat it as a possible level break** in any study that spans 10-20 |
| Outliers | put/call volume > 10 on 674 rows, < 0.02 on 394. 9.4% of rows have call volume < 100 (noisy ratios). IVX > 150% on 804 rows (mostly the broken days). Flip > 30% from spot on 5.0% |
| Walls on the "wrong" side | call wall below spot on 22% of rows, put wall above spot on 23%. That is normal: walls are just the largest-gamma strikes, not necessarily above or below the price |

**Impact on the live engine** (`a03_broken_day_impact.py`, `out_a03/broken_day_impact.json`).
Running the production `tsunami()` on each stock's put/call volume series, with and without
the five truncated days, changes the signals after 2026-11-23 for **149 of 516 stocks** (239
signals with the bad days vs 190 without). The final 21/50 oscillator moves by a median of
**9.2 points**; the trigger is 10. On truncated days the put/call ratio is 1.39× the stock's
normal level, and avg_iv is 1.87× (median). Those are exactly the "fear extreme" readings
these contrarian systems buy on.

## 4. Exploratory study: NOT a back-test, no claim of edge

**Question.** Over 2026-06-02 → 2026-12-10, did a stock's option reading at the close of day
*t* line up, across stocks, with its return from the close of *t+1* to the close of
*t+1+h* (h = 5, 10, 20 trading days)? One day is skipped so the reading could have been acted
on.

**Data and cleaning.** The six broken days above were dropped (detected from the data:
`broken_days()` in `a03_options_explore.py`). SPY/QQQ/IWM/DIA were excluded. Put/call volume
was used only when calls and puts each have ≥ 100 contracts, put/call OI only with ≥ 1,000
each, and IVX only between 5% and 200%. Returns come from price_data's split- and
dividend-adjusted close, chained onto the summary's spot after 2026-10-20. RV20 is the
20-day realised vol. GEX/market-cap uses `info.csv` market caps as of 2026-10-23: a fixed
scaling, harmless for ranks.

**Method.** For each date, the Spearman rank correlation (IC) across ≥ 100 stocks. The daily
ICs are then averaged (Fama-MacBeth style). Treating each date as one observation deals with
cross-sectional dependence; averaging removes the common market move. Two standard errors:
(a) Newey-West with *h* lags, for the overlapping windows; (b) the plain SE of
**non-overlapping** dates (every *h*-th date). With only ~70–97 dates, (a) is unreliable at
h = 20, and (b) has just 4–5 observations at h = 20. Both are shown, and neither should be
trusted much. Three versions were run: raw, sector-neutral, and "controls" (reading residualised
on the past 20-day return and RV20). **102 IC estimates in total** (10 readings + 2 controls ×
3 horizons × up to 3 versions). By chance alone, about 5 would show |t| > 2 if they were
independent. They are not independent, which makes it worse. 23 showed |t_NW| > 2.

**Market backdrop.** SPY fell ≈ 7.4% (log −0.077) over the window. One falling half-year is
one regime.

Mean IC (t from Newey-West / t from non-overlapping dates). From `out_a03/ic_table.csv`:

| Reading | h=5 raw | h=20 raw | h=20 sector-neutral | h=20 with controls | IC with *past* 20d return |
|---|---|---|---|---|---|
| log put/call volume | −0.006 (−0.6/−0.1) | −0.013 (−0.7/+0.3) | −0.005 | −0.025 (−1.1/−0.5) | −0.01 |
| log put/call OI | −0.010 (−0.6/−0.2) | −0.037 (−2.4/−1.2) | −0.033 | −0.025 (−1.6/−0.6) | −0.03 |
| IVX 30-day level | **−0.057 (−2.2/−1.1)** | **−0.074 (−1.6/−2.5)** | **−0.093 (−4.0/−3.1)** | **−0.039 (−3.2/−1.6)** | −0.10 |
| VRP proxy (IVX − RV20) | +0.008 (0.4/0.2) | +0.007 (0.2/0.8) | +0.003 | −0.014 (−1.0/−1.2) | 0.00 |
| 5-day change in log IVX | −0.013 (−0.9/−1.0) | −0.021 (−2.7/−0.2) | −0.026 | −0.015 (−1.5/+1.6) | 0.00 |
| GEX sign (+1/−1) | −0.005 (−0.4/−0.8) | −0.013 (−1.2/−0.2) | −0.011 | +0.011 (0.9/3.2*) | **+0.40** |
| GEX / market cap | −0.036 (−2.7/−2.2) | −0.059 (−2.9/−1.2) | −0.058 | −0.014 (−0.8/−1.4) | **+0.43** |
| (price − flip)/price | −0.011 (−0.8/−1.2) | −0.027 (−2.1/−0.4) | −0.017 | +0.007 (0.6/−3.0*) | **+0.44** |
| distance up to call wall | +0.018 (1.5/2.2) | +0.028 (2.9/1.0) | +0.026 | +0.012 (0.9/6.2*) | **−0.36** |
| distance down to put wall | −0.021 (−1.6/−2.0) | −0.037 (−2.7/−0.9) | −0.037 | −0.003 (−0.2/−0.1) | **+0.33** |
| *control: past 20d return* | −0.026 | −0.043 | −0.059 | — | 1 |
| *control: RV20* | −0.021 | −0.011 | −0.053 | — | −0.04 |

\* A non-overlapping t from 4–5 observations with a tiny spread is meaningless. These are flagged, not believed.

**What it says, honestly**

1. **Put/call ratios: nothing.** No horizon or version is distinguishable from zero. The
   contrarian story ("high put/call ⇒ higher returns") would need a *positive* IC. The point
   estimates are slightly negative.
2. **GEX, flip and walls: they mostly measure recent momentum.** A stock that has rallied
   sits above its flip, near its call wall, far from its put wall, with large positive GEX.
   The rank correlation with the past 20-day return is 0.33–0.44. The raw forward ICs
   (e.g. GEX/cap −0.06 at 20 days) look like ordinary short-term reversal in this sample.
   **Once the past return and RV are controlled for, every GEX/wall IC falls to |IC| ≤ 0.026
   with no consistent sign.** There is no evidence of a support/resistance or flip effect
   beyond price itself.
3. **IVX level: the only reading that is negative in every version** (−0.04 to −0.09).
   High-IV stocks did worse. But (a) in a falling market, high-volatility, high-beta stocks
   fall more; (b) it is the familiar "low-volatility anomaly", which can be tested on 25
   years of *realised* volatility without any options data; (c) one half-year is one draw.
   Treat it as a hypothesis (H3 below), not a finding.
4. **VRP proxy and IV changes: nothing.** The academic IV-minus-RV result (Bali & Hovakimian
   2009) is a *monthly* effect. It would need years of data to see.
5. **What GEX does line up with is future *volatility*, not direction**
   (`a03_gex_vol.py`, `out_a03/gex_future_vol.csv`). Positive-GEX stocks had lower realised vol
   over the next 5 days: IC −0.11, t ≈ −5.8 (NW). Almost all of that is already in past RV
   and IVX. After those controls the IC is −0.026, t ≈ −2.2 (NW) and −2.1 (16 non-overlapping
   dates). The direction is what dealer-hedging theory predicts, but the effect is small and
   mostly redundant.
6. **Market-level put/call vs SPY**: the correlation of the equal-weight put/call ratio with
   SPY's next 5/10/20-day return is between −0.30 and +0.23, on about 19, 9 and 4 independent
   observations. That is pure noise at this sample size.

**How much data would a real test need?** The spread of one non-overlapping period's IC is
≈ 0.10 at every horizon (`out_a03/power.csv`). That is much larger than the 1/√500 ≈ 0.045 that
independent stocks would give, because stocks move together. The number of independent
periods needed for |t| ≥ 2 is (2·0.10/IC)². For |t| ≥ 3, the level needed to survive testing
~10 readings, it is (3·0.10/IC)².

| True IC | h = 5 days | h = 10 days | h = 20 days |
|---|---|---|---|
| 0.05 (strong) | 4 / 10 months | 7 / 16 months | 19 / 42 months |
| 0.03 (typical published) | 12 / 27 months | 20 / 44 months | 52 / 118 months |
| 0.02 (realistic after costs) | 27 / 60 months | 44 / 99 months | 118 / 265 months |

(|t| ≥ 2 / |t| ≥ 3.) These counts exclude the *time split*: a tune-then-test design roughly
doubles them. They also assume the next years look like the last six months; in practice you
want at least one bear and one bull phase. **Rule of thumb: about 3 years before a 5–10-day
options signal can be honestly tested, and 5–10 years for monthly signals.** With 6 months, the
only tests that can pass are ones with a very large effect, and none was seen.

## 5. Long-history market-wide sentiment: what is still worth testing

### 5.1 Review of `results/sentiment_tuning/`

- **Squeeze Play II-A on VIX, put/call and 10 other volatility indices** (`FINDINGS.md`):
  0/256 and 0/72 settings beat buy-and-hold, in and out of sample. The design was sound
  (time split, costs, next-open entry). **The study is closed. Do not re-tune.** One weakness:
  the "% stocks beating B&H" counts treat ~516 stocks as independent tests of a single
  market-wide signal.
- **Volatility regime overlay** (`REGIME_OVERLAY.md`) and **sector-matched overlay**
  (`SECTOR_OVERLAY.md`). These cut drawdowns a lot (e.g. −50% → −26% in 2008) but roughly
  halve CAGR. They are honest about that. **Three things are missing** before anyone can call
  the overlay a good *risk dial*:
  1. **No constant-exposure benchmark.** An overlay invested ~57% of the time should be
     compared with a portfolio that is *always* 57% in stocks and 43% in T-bills. That mix
     also cuts drawdowns (to roughly 57% of B&H's) and gives up return. The overlay is only
     useful if it beats that mix on Sharpe or on drawdown at equal CAGR.
     `research/raw_return_timing/` found that vol-targeting *lost* to that kind of benchmark.
  2. **Cash earned 0%** (`REGIME_OVERLAY.md` caveats, `SECTOR_OVERLAY.md:60`). With T-bills
     at ~4–5% for 2023–2026 this matters, and `research/raw_return_timing/engine.py`
     already has the FRED DTB3 series.
  3. **Overnight/intraday execution.** A risk-off signal at the close is executed at the next
     open, so the overnight gap is still taken. The `raw_return_timing` engine models that.
- **Phase 3 stress detector** (`PHASE3_FINDINGS.md`, `atrade/regime.py`): a coincident bottom
  detector, with no forward-return skill. It is correctly kept as information only.

### 5.2 Public long-history options-derived series (legal, documented; not downloaded)

I checked that each link responds and peeked at the first and last lines only. Nothing was
saved to the repo. **Before use, read each provider's terms. Cboe data are "subject to the
Terms and Conditions of Cboe Websites"** (quoted in the equitypc.csv header). Personal
research use is the normal case, but redistributing the files in a public repo may not be
allowed.

| Series | What it is | Span (verified) | Free source |
|---|---|---|---|
| VIX | S&P 500 30-day IV | 1990 → today (already on disk as `price_data/_VIX.parquet` from 2001) | `https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv`; FRED `VIXCLS` |
| VIX3M (VXV) | 3-month IV ⇒ term structure VIX3M/VIX | Cboe file 2009-09-18 → 2026-12-10; FRED `VXVCLS` from 2007-12 | `…/daily_prices/VIX3M_History.csv`; FRED `VXVCLS` |
| VIX9D | 9-day IV (very short end) | 2011 → (Cboe) | `…/daily_prices/VIX9D_History.csv` |
| VVIX | Vol of VIX | 2006-03-06 → 2026-12-10 | `…/daily_prices/VVIX_History.csv` |
| SKEW | S&P tail-risk price | 1990-01-02 → 2026-12-10 | `…/daily_prices/SKEW_History.csv` |
| Cboe equity / total / index put/call | Exchange-wide volume ratios | equity 2006-11-01 → 2019-10-04 (archive); total from mid-1990s | `https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv`, `totalpc.csv`, `indexpc.csv`. After 2019: Cboe "Daily Market Statistics" web page, one day per page (check terms before scraping) |
| S&P 500 GEX + DIX (SqueezeMetrics) | Market-level dealer gamma estimate, dark-pool index | 2011-05-02 → 2026-12-10 | `https://squeezemetrics.com/monitor/static/DIX.csv` (free download; their own methodology. Check their terms) |
| VXN, VXD, RVX, OVX, GVZ, VXO, VXEEM | Other Cboe vol indices | various (see `FINDINGS.md`) | FRED `VXNCLS`, `VXDCLS`, `RVXCLS`, `OVXCLS`, `GVZCLS`, `VXOCLS` (to 2021), `VXEEMCLS` |
| OCC volume / OI statistics | Industry-wide totals by product | 1990s → | theocc.com market-data pages (free, aggregate only) |

**Per-stock history (the real need) is paid.** OptionMetrics IvyDB (via WRDS, academic,
1996+), ORATS, Cboe DataShop/Livevol (including Open-Close signed volume), and lower-cost
vendors such as ThetaData or historicaloptiondata.com. I have not verified their exact start
dates or prices; check them before buying. Without one of these, per-stock options research
has to wait for our own collector to build history.

## 6. Recommendations (no production change made; for the owner and the code agents)

1. **Add a data-quality gate in the collector and the reader.** Flag a stock-day when contracts
   are < 30% of its 20-day median, or IVX is outside 0.5–2× its 20-day median, or spot is
   missing. Mark the day `quality="bad"` and have `load_sentiment` / `load_gex` treat it as NaN.
   Quarantine the six known bad days now, and re-collect them from the Release chains if
   Yahoo's data are still available.
2. **Stop unvalidated options votes.** Either exclude stock-level options rules from the vote
   until they have enough history to be validated, or make `only_passed_rules` apply to them
   regardless of the global switch. Today they vote with no validation (`config.py:104`).
3. **Use `ivx_30d` rather than `avg_iv`** as the stock IV input (`data.py:390`). avg_iv has a
   weekday artefact and is dominated by the wings.
4. **Fix the Forward leftover**: pass `adj_close` in `forward.py:105` and
   `forward_backtest.py:137`, then retrain and re-commit the forward models (CLAUDE.md
   procedure). Six split stocks are mis-scaled today.
5. **Store more per day while the chains are fresh**: 25-delta put−call skew, 30/60/90-day
   ATM IV (term structure), ATM straddle price, and contract counts. All of this can be rebuilt
   from the chains already on the Release. Even a short history then becomes a usable panel
   in 2–3 years.
6. Remove the stale `calibrate_gex` reference (`gex.py:15,26`), or document `levels()` as
   test-only.

## 7. Top 3 weaknesses of this report

1. **Six months, one falling market, about 5–20 independent periods.** Every exploratory
   number has error bars as wide as the effect. The NW errors at h = 20 rest on too few
   periods to be reliable. I ran 102 IC estimates without a formal multiple-testing correction,
   so the one "consistent" result (IVX) could be chance or plain market beta.
2. **The GEX sign itself is an assumption** (dealers long calls / short puts). I could not test
   that assumption, so a null result for GEX is a null result for *this estimate* of dealer
   positioning, not for dealer hedging in general.
3. **Survivorship and coverage.** The universe is today's S&P 500, and the price-based
   returns after 2026-10-20 come from the collector's own spot. They agree with price_data
   where both exist, but they have no dividend adjustment and some gap days. The public-series
   list was checked for availability only, not for content quality.

## 8. Testable hypotheses

**H1. VIX term structure as a risk dial beats a constant-exposure mix.**
- *Idea:* go to T-bills when VIX3M/VIX < 1 (inverted) or VIX > its 20-day average, as
  in `REGIME_OVERLAY.md`, but judge it fairly.
- *Why it might work:* an inverted term structure marks stress periods, when volatility
  clusters and drawdowns concentrate. Cutting exposure then should improve return per unit
  of risk, not just lower risk.
- *Test:* SPY and an equal-weight universe, 2007-12 → 2026. Train 2007–2016, validation
  2017–2021-06, test 2021-07 → end, with 20-day purges. Signal at close *t*, trade at open
  *t+1*, 0.1% per side, cash at DTB3 (`research/raw_return_timing/engine.py`). Benchmarks:
  B&H, and a **constant mix with the same average stock exposure** as the overlay's training
  period. At most 2 knobs, with every variant counted. White Reality Check via
  `validation.reality_check`.
- *Pass:* Sharpe above the constant mix **and** max drawdown no worse, on the test block,
  Reality Check p < 0.10. Otherwise it is "a dial no better than holding less".
- *Data:* VIX on disk. VIX3M is free (FRED `VXVCLS`), **not on disk**, a trivial download.
  DTB3 is on disk.

**H2. Market GEX (S&P 500) predicts next-week SPY volatility beyond VIX.**
- *Idea:* negative market GEX means dealers amplify moves, so higher realised vol follows.
  Use it as a volatility forecast for position sizing, not as a direction call.
- *Why:* this is the mechanism GEX actually claims. Our per-stock data show the right
  direction (IC −0.026 after controls, §4 point 5), but on only six months.
- *Test:* 2011-05 → 2026 daily. Regress SPY's RV over days *t+1..t+5* on GEX sign and level
  at *t*, controlling for VIX, RV5, RV20 and VIX3M/VIX. HAC (Newey-West, 5 lags). Fit on
  2011–2018, check the coefficient sign and size on 2019 → end. Secondary: a sizing rule vs a
  constant-exposure mix, as in H1.
- *Pass:* negative GEX coefficient with HAC t ≤ −3 in-sample, the same sign out of sample, and
  an out-of-sample R² gain ≥ 1 point over the controls-only model.
- *Data:* SqueezeMetrics DIX.csv, free, **not on disk**. Check their terms.

**H3. The negative IV-level IC is the low-volatility anomaly, so avoiding the top-volatility
quintile helps a long-only book on a risk-adjusted basis.**
- *Idea:* the only reading that held up in §4 was high IVX ⇒ worse next returns. If that is
  the low-vol anomaly, realised volatility (25 years on disk) should show it too.
- *Test (can be run now):* monthly rebalance. Equal-weight all stocks vs all stocks except the
  top 20% by 60-day RV (known at month-end *t*, traded at the next open). 0.1% per side on
  turnover, the briefing's splits, Fama-MacBeth IC of RV vs next-month return with NW errors.
  Report by regime (SPY above/below its 200-day average, 2008, 2020, 2022). Later, when ≥ 36
  months of clean IVX exist, repeat with IVX and test whether IVX adds anything beyond RV.
- *Pass:* Sharpe of the "ex-top-quintile" book > equal-weight Sharpe on the test block, with
  HAC p < 0.05 on the monthly return difference, and CAGR no more than 1%/yr lower. Say plainly
  if it only lowers risk.
- *Data:* price_data (have; survivorship-biased upward, which hurts high-vol losers least, so
  the bias works *against* this test). IVX: 6 months (need ≥ 36).

**H4. A data-quality gate changes live Framework 6 votes materially.**
This is a plumbing check, not an edge claim.
- *Test:* recompute every stock's sentiment votes for 2026-11-23 → 2026-12-10 with and without
  the six broken days set to NaN, through `analysis.analyze` with live prices.
- *Pass (= the gate is needed):* the rating (+1/0/−1) differs on ≥ 1% of stock-days. The
  Tsunami-only check already shows signal changes for 29% of stocks.
- *Data:* have (needs price data through December, i.e. a fresh price download).

## 9. What I need from other team members

- **Data/infrastructure agent:** refresh price_data to 2026-12-10, so the 36 Yahoo-era options
  days can be matched to adjusted prices and H4 can run. Download and document VIX3M (FRED),
  VVIX, SKEW (Cboe) and the Cboe put/call archive into `research/team/data/` with
  source and terms notes.
- **Statistician / validation agent:** a shared helper for Fama-MacBeth ICs with Newey-West
  errors, a small-sample correction (e.g. Hansen-Hodrick or a t-distribution with few
  degrees of freedom), and a Holm/Reality-Check wrapper. Also confirm my power arithmetic.
- **Risk / portfolio agent:** own H1 (risk dial vs constant exposure), reusing
  `research/raw_return_timing/engine.py`, so the overlay question is answered once with the
  same benchmark rules the raw-return study used.
- **Code-quality / engine agent:** take recommendations 1–4 in §6 to the owner as a proposed
  change. They touch production files, which this assignment forbids me to edit.
