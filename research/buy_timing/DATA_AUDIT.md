# Data audit — "Alpha through superior buy timing" (CIO Priority 3)

Date: 2026-12-12. Numbers below come from `scripts/data_audit.py`
(output in `results/data_audit_numbers.txt`) and direct inspection of the files.

## Summary

| Category | On disk | Class |
|---|---|---|
| Equity daily OHLCV + corporate actions | 529 files, 506 usable stocks, 2001-10-15 → 2026-10-20 | **Partially available** (good daily bars; survivor universe; back-adjusted; ~7 weeks stale) |
| Intraday bars | none | **Unavailable** |
| Trading calendar | implicit in the price files; `pandas_market_calendars` (NYSE) installed | **Fully available** |
| Options chains / IV / OI / volume / skew / term structure | per-stock daily summary 2026-06-02 → 2026-12-11 (117 days, 516 tickers); no chains, no skew, no term structure; market P/C 2006-11 → 2019-10 only | **Unavailable for back-testing** (Partially available descriptively) |
| SPY / QQQ / IWM / sector ETFs / VIX (+ VIX3M, credit, curve) | SPY QQQ IWM + 11 SPDRs 2001-10-29 → 2026-11-04 (XLC from 2018-06-19, XLRE from 2015-10-08; no DIA); VIX 2001-10-15 → 2026-10-20; FRED VIX3M from 2007-12, BAA10Y, T10Y2Y | **Fully available** (VIX3M from 2007-12 only; XLC/XLRE proxied before launch) |
| Market breadth / A-D / new highs-lows | none from an exchange; computed from our 506 survivors | **Partially available** (survivor-biased proxy) |
| Earnings dates / surprises / guidance | none on disk; dates reachable free via SEC EDGAR (8-K Item 2.02); surprises/guidance need paid consensus data | **Unavailable** (dates: obtainable) |
| Institutional ownership | none; SEC 13F filings are public (quarterly, 45-day lag) | **Unavailable** (obtainable with work) |
| Short interest | none; FINRA daily short-sale VOLUME files reachable (not short interest) | **Unavailable** |
| Analyst revisions | none; no free long-history source | **Unavailable** |

## 1. Equity daily OHLCV and corporate actions

* **What we have.** `price_data/*.parquet`, 529 files (513 stocks + SPY QQQ IWM + 11 sector SPDRs
  + `_VIX`). Columns Open/High/Low/Close/Volume adjusted for splits **and dividends**,
  `Close_raw` (split-adjusted only), Dividends, Splits. 2001-10-15 → 2026-10-20 for almost all
  stocks (ETFs to 2026-11-04). The data are ~7 weeks behind today (2026-12-12).
* **Usable:** 506 stocks after cleaning. Excluded: AVB, EA, EQR, PSKY, SATS, WBD (truncated
  downloads, 1–16 rows) and Q (247 rows, 2025 spin-off). Fake early histories removed: SW before
  2024-07-08 (2,772 zero-volume rows), AMCR before 2019-06-11, OKLO SPAC shell before 2023-04-05.
  A handful of other stocks have ≤ 35 zero-volume days (HWM, ODFL, NDAQ, CHTR, …) that are dropped.
* **Point-in-time integrity.**
  * Back-adjusted prices: returns are correct (dividends reinvested), but price LEVELS differ from
    what traders saw; rules that use price levels (round numbers, $5 filters) need `Close_raw`,
    which is still split-adjusted.
  * No delisting returns, no ticker-change history, no point-in-time index membership.
  * **Survivorship (the main problem).** The universe is today's S&P 500 members. Stocks with data
    on: 2002 → 365, 2005 → 383, 2008 → 409, 2010 → 418, 2015 → 457, 2020 → 486, 2025 → 505; 123
    stocks start after 2005. The index replaces roughly 20–30 members a year, and the ones removed
    are often the ones that collapsed, so several hundred historical members are missing,
    including the real bankruptcies of 2008–09.
  * **Why this is especially dangerous for buying dips.** Every deep fall in our data was, by
    construction, survived:
    * 442 of 506 stocks had a peak-to-trough fall of ≥ 50% at some point; 226 fell ≥ 70%, 134 ≥ 80%,
      57 ≥ 90%. **406 of the 442 (92%) later regained the pre-fall peak. None went to zero or was
      delisted.** In the real market a meaningful share of stocks that fall 80–90% never recover.
    * 320 stocks fell ≥ 50% during 2008–09 — all of them survived.
    * 2.45% of panel rows (68,654) sit ≥ 50% below the 252-day high; the average 120-day forward
      return from those rows is **+36.3%**, against +8.4% for all rows (rows ≥ 30% down: 10.2% of
      rows, +18.9%). Much of that "bounce" is survivorship, not skill.
  * Consequence: any rule that buys deep drawdowns will look better here than it would have in
    real time. Results for such rules must be discounted, compared against the same-stock
    benchmark (`fwd_base_h`, which carries the same bias), and ideally re-checked on a
    survivorship-free universe (needs point-in-time membership + delisted prices, e.g. CRSP/Norgate —
    not on disk).
* **Class: Partially available.**

## 2. Intraday

None. No minute or hourly bars anywhere in the repo (the engine's own docstrings note Yahoo does
not keep long intraday history). CLV, wicks, gaps and anchored VWAP are computed from daily bars.
Opening-auction / closing-auction prices are not separately available (Open/Close are
consolidated). **Unavailable.**

## 3. Trading calendar

Implicit in the price files (every stock row is a trading day; SPY's dates serve as the master
calendar). `pandas_market_calendars` is installed and the engine uses its NYSE calendar
(`atrade/cleaning.py`). Half-days are not flagged in the data. **Fully available.**

## 4. Options (chains, IV, OI, volume, skew, term structure)

* `options_data/summary/2026-*.parquet`: one row per stock per day, **2026-06-02 → 2026-12-11
  (117 trading days, 516 tickers)**: spot, call/put OI, P/C OI, call/put volume, P/C volume,
  average IV, 30-day IV index, contract count, GEX total/flip, call/put walls.
* No raw chains, no strike-level IV, so no skew; no term structure by expiry; no history before
  June 2026.
* Market-wide: Cboe equity P/C volume ratio downloaded (`data/CBOE_equitypc.csv`) but the free
  archive stops 2019-10-04. VIX and VIX3M give an index-level term structure (from 2007-12).
* Point-in-time: the summary is a collected snapshot (fine), but 6 months cannot be back-tested,
  and none of it overlaps the price files' last date by more than a few weeks.
* **Unavailable for back-testing** (descriptive use only).

## 5. SPY / QQQ / sector ETFs / VIX and other market series

* SPY, QQQ, IWM and XLB XLE XLF XLI XLK XLP XLU XLV XLY: 2001-10-29 → 2026-11-04. XLC from
  2018-06-19 (proxy XLK before), XLRE from 2015-10-08 (proxy XLF before). **DIA is not on disk.**
* `_VIX.parquet` 2001-10-15 → 2026-10-20 (matches FRED VIXCLS on all but 9 of 6,296 days).
* Downloaded from FRED (see `data/SOURCES.md`): VIX3M (VXVCLS, 2007-12 →), Baa−10y credit spread
  (BAA10Y, 1986 →), Aaa−10y, 10y−2y curve (T10Y2Y, 1976 →); all to 2026-12-10. Added to the
  panel as `vix3m`, `vix_term`, `baa10y`, `baa10y_chg_20`, `t10y2y` (rates lagged 1 day). The ICE
  BofA high-yield spread is only served for the last 3 years on FRED now — not usable.
* T-bill: FRED DTB3 in `research/raw_return_timing/data/`.
* Point-in-time: ETF prices are back-adjusted (fine for returns). Sector proxies before XLC/XLRE
  are a documented approximation.
* **Fully available.**

## 6. Market breadth, advance/decline, new highs/lows

No exchange breadth data (NYSE A/D line, new highs/lows, TRIN, % above MA) on disk. The panel
computes breadth from our 506 stocks (`breadth_a50`, `breadth_a200`, `breadth_nhnl`,
`breadth_ad_10`, `sector_a50`). These are **survivor-biased** (only stocks that are in the index
today; 365 names in 2002 rising to 505) and so overstate breadth in historical sell-offs, when the
missing names were the weakest. **Partially available.**

## 7. Earnings dates, surprises, guidance

Nothing on disk. Earnings-release DATES can be rebuilt point-in-time for free from SEC EDGAR
(8-K Item 2.02 filing dates; `data.sec.gov/submissions` was reachable on 2026-12-12 and lists
filings with their 8-K item codes; older filings sit in extra files — how far back the item codes go was not verified). Surprises and guidance need consensus estimates
(I/B/E/S, Zacks, etc. — paid). **Unavailable** (dates obtainable with moderate work; surprises not).

## 8. Institutional ownership

Nothing on disk. 13F filings are public on EDGAR (quarterly, filed up to 45 days after quarter end,
so they must be dated by FILING date to be point-in-time; structured XML from 2013). **Unavailable**
(obtainable with substantial work).

## 9. Short interest

Nothing on disk. FINRA's free daily short-sale VOLUME files (Reg SHO) were reachable, but they are
not short interest (they include market-maker hedging). Exchange/FINRA short interest (twice
monthly) has no free long-history bulk source that we verified. **Unavailable.**

## 10. Analyst revisions

Nothing on disk and no free long-history source. **Unavailable.**

## What this means for the program

* Everything we can test is price/volume/market-level timing on daily bars, for a survivor
  universe. Bottom-fishing results will be biased upward; prefer signals whose edge does not come
  only from the deepest drawdowns, and check alpha after excluding rows with dd_252 ≤ −50%.
* Options-, earnings-, ownership-, short-interest- and revision-based timing ideas cannot be
  back-tested with what we have. The cheapest gap to close is earnings dates (EDGAR 8-K 2.02).
