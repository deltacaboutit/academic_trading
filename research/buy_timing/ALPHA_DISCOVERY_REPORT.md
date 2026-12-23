# Alpha Discovery Report: buy timing (Dec 2026)

This is the final report of the buy-timing research program. It answers the CIO mandate "generate alpha through
superior buy timing" (long-only; BUY NOW / WAIT / WATCHLIST; no shorts, no sell signals, no options strategies).

**Status of every number below.**
- *Train* = 2001-10 → 2016, used to build ideas.
- *Validation* = 2017 → 2021-06, used to choose between ideas.
- *Test* = 2021-07 → 2026, sealed until one preregistered run by an independent reviewer (the "Alpha Detective",
  `G_alpha_detective.md`, preregistration `G_preregistration.md`).
- Every result includes 0.2% round-trip cost and next-day-open entry. No result uses future data.

---

## 1. The answer in plain English

1. **We found one real, modest effect, and it is about *when* to buy the market, not *which* stock to buy.**
   - After a **broad selling washout**, the S&P 500 fund (SPY) and all nine sector funds did better than usual over
     the next three months. A washout is two weeks in which falling stocks outnumbered rising stocks by 20% or more
     of the whole market. We call it the "GREEN" light.
   - SPY's gain over an average 60-trading-day period was about **+3.2%** in Train, **+8.2%** in Validation and
     **+2.2%** in the sealed Test.
   - Funds are not affected by our survivors-only stock list, so this result is the most trustworthy one we have.
   - Its weakness is size. The Test result for SPY alone is not statistically strong (t 1.6); the nine sector funds
     together are (t 3.3).
2. **Every stock-picking idea either failed or could not be separated from survivorship bias.** Our stock list is
   *today's* S&P 500, so it contains only companies that survived and grew. Three ideas passed the sealed Test
   mechanically, but most of their gain came from a handful of 2023–26 high-flyers. Their typical trade earned
   about 0%. We do not trust them until they are rerun on a historical membership list.
3. **Waiting for the price to "confirm" a bottom usually costs return.** Buying after a higher low, a break of
   the last swing high or a cross above the 50-day average did worse than buying earlier. This held in all three
   periods, and the cost was about 1–3% over 60 days. Waiting does make the worst dip after buying smaller.
4. **A stock that falls alone on its own bad news tends to keep falling** for 1–3 months (about −2% against
   similar stocks, the same sign in all three periods). A stock that falls *with* the market tends to recover.
   This supports a "WAIT" note, not a buy rule.
5. **What changed in the app:** one information-only card, "Broad selling washout (market timing)", on the Rating
   tab. It has **no vote** in the rating (§8). Nothing else was wired in.

**Bottom line for the mandate:** superior *market-level* buy timing exists but is modest. Superior *stock-level*
buy timing beyond "how far has it fallen" was not demonstrated with the data we have.

---

## 2. Why the previous system failed (summary of `POSTMORTEM.md`)

- The old champion was built for long/short trading and scored Sells as shorts. On buys alone it trailed a random
  day in the same stock and year by −0.6% to −1.5% over 30–90 days.
- Its Buy signals were mostly "buy after strength" signals, which is the wrong side of short-term reversal.
- It used fixed thresholds, had no idea of different kinds of bottoms, and judged rules against buy-and-hold over
  the whole period rather than against other entry days.
- Its most serious blind spot was the survivors-only universe, which makes every dip look like a buying chance.

---

## 3. How the program worked

| Team | Question | Report |
|---|---|---|
| Infra | Point-in-time panel (2.8M stock-days, 73 features), shared harness, data audit, baselines | `FEATURES.md`, `DATA_AUDIT.md`, `lib/` |
| A | Capitulation / exhaustion bottoms | `A_capitulation.md` |
| B | Accumulation and buying pressure before the price turns; EARLY / CONFIRMED / DELAYED | `B_accumulation.md` |
| C | Relative-strength bottoms | `C_relative_strength.md` |
| D | Market regime | `D_regime.md` |
| E | Machine-learning pattern discovery | `E_discovery.md` |
| F | Shocks and overreaction | `F_shocks.md` |
| G | Independent Alpha Detective: re-scoring, one sealed Test run, multiple-testing correction | `G_alpha_detective.md` |

There were 20 starting hypotheses (`HYPOTHESES.md`). About 984 variants were tried, and every one is logged in
`registry.csv`. Test was opened once; every call is logged in `test_log.csv`.

**Yardsticks.** The program's first yardstick was `alpha_dd`: our return minus the average return of all stocks
in the same calendar year that were equally far below their 1-year high. Teams C, D and E found that it gives free
credit to "buy during a selloff year". The detective therefore split every result into two parts:
- **stock picking (`alpha_sd`):** our stock against stocks equally far down *on the same day*;
- **market timing:** the rest, checked on index and sector funds, which have no survivorship bias.

We recommend this split as the program's standard from now on.

---

## 4. The three bottom types (Addendum Priority 1)

Each type was modelled separately. 60-day results:

| Bottom type | Best version | Train | Validation | Test | What it really is |
|---|---|---|---|---|---|
| **Capitulation / exhaustion** (A) | A_F2: stock 10%+ off its 60-day high, very oversold 3 days ago, no new low for 3 days, during a market washout (fewer than 25% of stocks above their 50-day average) | +5.8% (t 5.4) | +8.0% (t 4.9) | +9.0% (t 4.3) | **Timing.** Stock picking adds only +0.4% (t 1.5) on Test. Works only when SPY is below its 200-day average. |
| **Accumulation / gradual** (B) | "Quiet decline": still falling, but volume on down days has shrunk by a quarter | +1.8% (t 1.7) | +2.1% (t 1.0) | stock picking +0.9% (t 0.8) | A small stock-picking edge, mostly in *calm* markets. Not significant. |
| **Relative strength** (C) | Momentum leaders during a 10%+ market correction | +1.3% | +9.2% | stock picking +1.6% (t 1.9, 3 episodes) | Rejected as a bottom type. The "resilient stocks lead" idea fails at equal depth on the same day. |

The figures are `alpha_dd` unless marked "stock picking".

**Which is best?** Capitulation has the largest and most stable numbers, but almost all of that comes from
*when* it fires (in a market washout), not from *which* stock it picks.

**By regime:**
- Capitulation works only in stressed markets.
- Accumulation picks stocks a little better in calm markets.
- Momentum-type picks work in both, but **every type loses in an entrenched bear market** (SPY below its 200-day
  average for 60+ days in a row).

**Does combining them help?** No. They are different animals: a stress-timing trade, a calm-market stock pick and
a momentum pick that fails in deep bears. Blending them into one "bottom score" mixes things that work at different
times. Adding a stock-picking rank on top of the GREEN light added about 1–2.5%, but it added the same amount
outside GREEN. So there is no special washout interaction, and the survivorship caveat applies.

---

## 5. Buying pressure before price confirmation (Addendum Priority 2)

- **Selling volume does not dry up before the low; it peaks at the low.** This is description only, because it
  looks back from known lows. Down-day volume rises from 1.0× to 1.25× normal into the low. Money flow and relative
  strength improve only 1–10 days *after* the low.
- **CIO experiments 1–8** all failed:
  - money-flow divergence;
  - price reclaiming its average since the low (anchored VWAP);
  - up-volume rising while still below the moving averages;
  - relative strength turning first;
  - calm after a selling climax;
  - failed breakdowns;
  - counting clues.

  None added anything beyond drawdown depth (Validation medians −1% to −2%).
- **EARLY vs CONFIRMED vs DELAYED on the same 8,899 declines** (60-day `alpha_dd`):

  | Entry | Train | Validation | Test |
  |---|---|---|---|
  | Early, using volume | +0.4% to +1.1% | +0.4% to +1.1% | — |
  | Confirmed (higher low and a break of the swing high) | −1.1% | −1.7% | about −0.9% |
  | Delayed (cross above the 50-day average or a breakout) | −0.9% to −1.1% | −2.7% to −2.8% | about −0.9% |

  Confirmation captured 55% of the big winners' move, against 73% for buying on day one. Its benefit is a smaller
  worst dip over 20 days (−7% vs −9.6%).

---

## 6. All finalists after the sealed Test

| Finalist | Verdict | Key reason |
|---|---|---|
| D1 GREEN washout → SPY / sector funds | **Survives (modest)** | Same sign in all 3 periods on survivorship-free funds (56 episodes). Test SPY +2.2% (t 1.6); sector average +2.9% (t 3.3). |
| D2 stock vehicles on GREEN | Timing only | Adds nothing beyond the fund version. |
| D3 RED (entrenched bear) caution | Unproven | Only 2 episodes on Test. |
| A_F1 quiet oversold in a washout | Weak | Lost to plain dipped stocks in a washout on Test. |
| A_F2 stabilised capitulation | Survives *as timing* | Passes the Holm correction on Test (Holm is a method that adjusts for testing many ideas at once), but stock picking ≈ 0. |
| A_F3 | Rejected | Test t 0.1. |
| B quiet decline | Weak | Test stock picking t 0.8. |
| B confirmation penalty | Weakly confirmed | Small negative on Test too. |
| C_F1 / C_F2 / C_F3 | Weak / weak / rejected | — |
| E_F1 ML top 5%, E_F2 winner pullback, F_WINNER_BROAD_SHOCK | Pass mechanically, **not trusted** | Median trade ≈ 0. 30–40% of the gain comes from five 2023–26 high-flyers. ≈ 0 in 2021–22. Test was a momentum era. The edge vanishes for stocks already listed by 2002. |
| F_PANIC_SHOCK_W5 | Rejected | Test t 0.3. |
| F_GAP_WAIT (stock falls alone on a gap down: wait) | Weak but consistent | −2.0 / −2.6 / −2.2% across the three periods, never significant on Test. |

**Multiple testing.** About 984 variants were tried. On Validation, 33% of t-values exceeded 2, against about 5%
expected by chance.
- A bootstrap Reality Check (Romano–Wolf) over the 72 rebuildable variants left **no finalist with an adjusted
  p < 0.05 on Validation**.
- On Test, the Holm correction passes A_F2, E_F2 and F_WINNER, which are judged above.

So the honest conclusion rests on *consistency across three periods and on survivorship-free funds*, not on any
single t-statistic.

---

## 7. Incremental return from timing (the mandate's primary metric)

| Compared with... | Result |
|---|---|
| Buying SPY on an average day | GREEN days: +2 to +8 points over 60 days, depending on the period |
| Buying immediately vs spreading purchases on GREEN | Lump sum about 0.5 points better on average. Spreading over 1–4 weeks is a cheap way to live with the interim drops. Waiting 10 days does not help. |
| Buying after a 5/10/15% decline | Survivor-inflated. At equal depth, about 0 (15%-decline `alpha_dd` +0.5% / +0.2%). |
| SMA20/50 crossovers | About 0. |
| Confirmed reversal | Negative (−1% to −3%). |
| Old champion Buy | `alpha_dd` +0.3% / +0.2%; −1.1% / −1.6% against a random day in the same stock. |

**Caution on GREEN:** after a GREEN day, half the time SPY dipped another 3% or more within three months. One time
in four it dipped 5% or more, and 18% in 2020. GREEN improves the odds; it does not call the low.

---

## 8. What was implemented (Task 6)

**`atrade/regime.py::market_washout()` and a Rating-tab card, "Broad selling washout (market timing) — information only".**

- **Inputs:**
  - `breadth_ad_10` = over the last 10 trading days, (advancers − decliners) ÷ stocks with a price change, from
    the stocks in `price_data/`;
  - SPY's run of consecutive closes below its 200-day average.
- **Light:**
  - GREEN if `breadth_ad_10 < −0.20` and not RED;
  - RED if SPY has been below its 200-day average for more than 60 days in a row;
  - otherwise YELLOW.
- **No vote in the rating.** Same status as the GEX and market-stress cards. The caption states the evidence and
  its caveats.
- **Validation of the implementation:**
  - The app's breadth matches the research panel's (correlation 0.99999, largest difference 0.003).
  - The GREEN / YELLOW / RED labels agree with the research light on every day except 2 borderline days.
  - `tests/test_washout.py` checks the definition and that values never change when future data is added (no
    look-ahead).
  - The full test suite passes (138).
  - The app renders the card headlessly without errors.
- **Not implemented, deliberately:**
  - any stock-level BUY ranking;
  - the capitulation, accumulation and relative-strength scores;
  - the ML model;
  - the RED flag as anything more than a caution note;
  - the GAP_WAIT note, held until a survivorship-free rerun.

---

## 9. Design for the five-state BUY NOW / WAIT / WATCHLIST engine (not built)

The addendum asks for an engine that tells apart five states: simply falling, approaching exhaustion, emerging
accumulation, relative strength ahead of recovery, and confirmed reversal. Below is the design the evidence
supports. It should be built only after the backlog's data items.

| State | Detected by | Evidence today | Suggested action |
|---|---|---|---|
| 1. Simply falling | Stock in a drawdown, market not washed out, or a stock-specific gap-down in the last 20–40 days | Stock-specific shocks drift about −2% (consistent) | **WAIT** (after a stock-specific shock) or **WATCHLIST** |
| 2. Approaching exhaustion | Market GREEN (washout) and the stock deeply oversold | Strong, but it is market timing | **BUY NOW (index or sector fund)**; for stocks, buy half now and half after 3 days without a new low (A_F2 style) |
| 3. Emerging accumulation | Quiet decline: down-day volume contracting while still falling, calm market | Weak (t ≈ 1) | **WATCHLIST** only |
| 4. Relative strength ahead of recovery | Resilient vs market or sector in a correction | Rejected at equal depth | No signal (do not use) |
| 5. Confirmed reversal | Higher low and a break of the swing high, or a cross above the 50-day average | Costs 1–3% vs early entry | **Late, not better**: acceptable for risk-averse users who accept the cost |

Overlay: in RED (an entrenched bear), every bottom type lost in Train. Show a caution and prefer spreading purchases.

**Forward-return distribution.** For each state, the engine should show the historical 20/60/120-day distribution:
median, 25th/75th percentile, chance of a gain, typical worst dip, and the gain over SPY. These must come from
survivorship-free data (funds, or a point-in-time stock universe once available), not from today's S&P 500 members.

---

## 10. Data audit summary (Addendum Priority 3; details in `DATA_AUDIT.md`)

| Data | Status |
|---|---|
| Daily OHLCV, 2001–2026 | Fully available, but **survivor-only** (today's S&P 500) |
| SPY, QQQ, IWM, DIA, sector SPDRs, VIX, FRED credit and curve | Fully available, point-in-time (XLC/XLRE proxied before launch) |
| Cboe equity put/call | Partially available (to 2019-10) |
| Options chains / IV / open interest | Partially available (only 2026-06 onward), so descriptive only |
| Historical S&P 500 membership and delisted prices | **Unavailable**: the single biggest gap |
| Earnings dates and surprises, analyst revisions, insider and 13F filings, short interest | Unavailable (EDGAR is feasible but not attempted) |
| Exchange-wide advance/decline breadth | Unavailable (our breadth is from survivors) |

No missing history was filled with today's values.

---

## 11. Uncertainties

- **Survivorship** affects every stock-level result. Funds are clean but few.
- **Few episodes.** Validation has about 7 washout episodes and Test about 14, dominated by 2018, 2020, 2022 and
  2025-04.
- **Breadth for GREEN uses today's members.** It is a close cousin of exchange-wide breadth, but not identical.
- **A short Test.** The last GREEN episode (2026-09) has no 60-day outcome yet.
- **The size of the search.** About 984 variants were tried, so some Train/Validation "discoveries" were bound to
  be luck. That is why only the three-period, fund-level result is reported as surviving.

---

## 12. Backlog (next research, in priority order)

1. **Point-in-time S&P 500 membership plus delisted prices** (CRSP or Norgate). Rerun E_F1, E_F2, F_WINNER and B
   unchanged on it. This decides whether any stock picking is real.
2. **Exchange-wide breadth** (NYSE advance/decline) to rebuild GREEN without survivorship.
3. **A_F2-style "3 days without a new low" timing on funds**, preregistered.
4. **GAP_WAIT with real earnings dates** (EDGAR 8-K timing), then decide whether to show it.
5. **RED caution** checked on more bear markets (pre-2001 index data).
6. **Forward-return distribution panels per state** (§9), from fund data.
7. **Reporting standard:** retire `alpha_dd` as a single bar. Use stock picking (`alpha_sd`) and fund-level timing.
8. From the teams' own backlogs (H21–H25 from D, plus B, C, E and F §"new hypotheses"): sector-fund dips with a
   state filter; a veto on stock-specific high-volume shocks; a beta-neutral target; and survivor-free breadth.
