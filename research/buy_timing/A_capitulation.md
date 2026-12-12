# Agent A: Capitulation, selling exhaustion and mean reversion

Research only. Nothing in `atrade/`, `app.py`, `tests/`, the config or `results/` was changed. Every number
below comes from the shared harness (`lib/bt.py`: entry at the next open, 0.2% round-trip cost, 20-day
per-stock de-duplication, uniform 120-day purge). Only Train (2001-10 to 2016) and Validation (2017 to
2021-06) were used. **Test was never opened** (`test_log.csv` is untouched).

Scripts: `scripts/A_feats.py` (new features), `A_explore.py`, `A_explore2.py` (exploration),
`A_run.py` (hypothesis variants), `A_model.py` (model), `A_entry_timing.py` (climax against stabilisation),
`A_finalists.py`, `A_port_bench.py`, `A_etf.py`, `A_log.py`, `A_show.py`.
Results: `results/A_*.csv`. Registry: 129 rows with agent = A.

## 0. Plain-English summary

*The question:* when heavy selling is ending, does buying give better 20/60/120-day returns **than the
size of the fall alone would predict**? The yardstick is `alpha_dd`: our return minus the average return
of all stocks, in the same year, that had fallen by a similar amount from their one-year high.

*The answer, in five points:*

1. **Heavy-volume "capitulation" in a single stock is not a buy signal. It is a mild warning.** H1, the
   textbook washout (a big 5-day drop on 2.5 times normal volume, closing off the lows), adds nothing
   beyond drawdown depth: −0.1% at 60 days in Train and −2.7% in Validation. Within a given drop, the
   heavier the volume, the worse the next 60 days were (t ≈ −3 to −4 in Train). Loud selling in one name
   usually means news, and news keeps drifting (the post-event drift effect).
2. **Market-wide selling is the exhaustion that pays.** Almost all of the value beyond depth comes from
   buying while the *whole market* is washed out (fewer than 25% of stocks above their 50-day average).
   On the same day, the chosen stock beats other stocks of similar depth by only 0 to 1.5%.
3. **Within such a market, buy the quiet oversold names.** A stock that is short-term oversold
   (RSI(2) < 5) after a 10% or larger dip, but on *normal* volume, is mostly being sold because everything
   is being sold. These are the best entries we found (finalist **A_F1**): `alpha_dd` +5.3% (t 3.5) in
   Train and +6.2% (t 4.4) in Validation at 60 days.
4. **"Buy the climax" against "wait for stabilisation":** waiting for the stock to hold above its low
   costs 2 to 6% of entry price on the events that do hold. About 70% of events make a new low first, yet
   they still finish higher on average. So waiting is a risk control, not a return booster. A
   stabilisation version (**A_F2**) is a sound alternative with slightly lower drawdowns inside the trade.
5. **Big caveats.**
   - The edge is concentrated in a few crisis episodes: 9 to 10 Validation months, with about 80% of
     Validation signals in 3 months.
   - It relies on a breadth gauge that is survivor-biased.
   - Most of it is *market* timing, not stock picking.
   - The survivor-free version (**A_F3**, VIX in its top 10% instead of breadth) is weaker: +2.4% (t 1.1)
     at 60 days in Validation.

## 1. What I tried (129 logged variants, plus exploration)

| Block | What | Variants |
|---|---|---|
| Exploration (Train only, not scored as variants) | Quintile tables of `alpha_dd` for 46 features inside stocks already in a dip (dd_60 ≤ −10%), then tercile interaction tables for 26 exhaustion features within 3 oversold triggers. Files: `results/A_explore_quintiles.csv`, `results/A_explore_interact.csv` | – |
| H1 volume-confirmed washout | drop / volume / close-location sweeps, low-volume controls, washout split | 16 |
| H2 volatility normalisation vs buying the spike | spike size, decay ratio, days without a new low | 13 |
| H3 failed breakdown vs MA cross | 20/60-day failed breakdowns, dip, volume and washout filters | 9 |
| H4 short-term losers × volume × market washout | 2×2×2 design, 5- and 20-day losers | 12 |
| MR: mean reversion × exhaustion | RSI(2), Bollinger z, ATR distance, 5-day ATR drop, each crossed with close location, gaps, volume, idiosyncratic share, washout, stabilisation | 18 |
| CL: climax day vs k days later (held or broken) | k = 0, 1, 2, 3, 5, 10 | 13 |
| MW: market-washout context | buy every dipped stock in a washout | 4 |
| FQ / FS: one-dimensional sensitivity sweeps of the finalists | breadth cut, RSI cut, volume cut, idio cut, k, VIX gauges | 19 + 18 |
| MODEL: ridge and logistic capitulation models | top 10% / 20% cuts, no-washout subset | 7 |

### New point-in-time features (all from data through the close of t; `scripts/A_feats.py`)

| Feature | Definition |
|---|---|
| `A_dropk_atr` (k = 1, 3, 5, 10) | (C_t / C_{t−k} − 1) / (ATR14_t / C_t), the k-day move in ATR units |
| `A_vrel`, `A_vrel_max5` | V_t / mean(V, last 50 days); its maximum over the last 5 days ("2.5× volume") |
| `A_vz_max5`, `A_vz_mean5` | max / mean of the panel's vol_z50 over the last 5 days |
| `A_dvol5` | volume on down days in the last 5 days / (5 × mean V over 50 days) |
| `A_rng_max5`, `A_gap_min5` | max range z-score; worst open gap over the last 5 days |
| `A_cpos` | (C − L)/(H − L): close location in the day's range |
| `A_cl_age20`, `A_lo_age20`, `A_lo_age60` | bars since the lowest close / lowest low of the last 20 / 60 days ("no new low for k days") |
| `A_clmx` | climax day: down close, vol_z50 ≥ 2, 5-day drop ≤ −2.5 ATR. Also `A_clmx_age`, `A_clmx_hold` (no low below the climax-day low since then), `A_clmx_cpos`, `A_clmx_ret` |
| `A_rv10_rel_max20`, `A_rvspike20`, `A_rvpeak_age` | 10-day vol / its 20-day max; max of rvol10/rvol60 over 20 days; bars since that peak |
| `A_ret5_xs`, `A_ret20_xs` | cross-sectional percentile of the 5- and 20-day return on date t (0 = worst loser) |
| `A_idio5`, `A_idio5_atr` | ret_5 − beta_60 × SPY ret_5 (the idiosyncratic part of the 5-day move); the same in ATR units |

## 2. Exploration: what adds value beyond depth (Train, every dipped stock-day)

All figures are 60-day `alpha_dd`, comparing the top and bottom quintile, with a Newey-West t on the
monthly spread.

- **Market washout dominates.**
  - breadth_a50 bottom quintile: +4.6%; top quintile: −1.3% (t −9.8).
  - VIX term structure inverted: +4.0% vs −0.3% (t 5.4).
  - breadth_ad_10: t −6.6.
- **Short-term oversold helps modestly:** RSI(2) bottom quintile +1.8% vs 0.0% (t −5.3). Bollinger z,
  5-day ATR drop and close at the low show the same pattern (t −4 to −5). The effect fades by 120 days.
- **Stabilisation loses on its own.** Being at the 20-day low *today* gives +1.9%. Being 13 or more days
  past it gives −0.4% (t −3.6).
- **Inside a big 5-day drop (≤ −2.5 ATR), every "loud" exhaustion sign hurts:**

  | Sign | Effect on 60-day `alpha_dd` | t |
  |---|---|---|
  | Higher relative volume | −1.7% | −3.0 |
  | Higher vol_z | −2.7% | −4.4 |
  | Bigger range | −1.6% | −2.9 |
  | Opening gap-down | −2.3% | −3.6 |
  | Reversal candle | −2.1% | −3.2 |
  | Large idiosyncratic share of the drop | −2.2% | −3.1 |
  | Underperforming its sector | −3.3% | −5.6 |

  These are exactly the signs H1 calls bullish.
- **Size / liquidity** (log dollar volume) is strongly negative (small names did better, t −6.4). I
  deliberately did **not** use it, because in a universe of today's S&P 500 members, "small then" mostly
  means "grew into the index later".

## 3. Hypothesis results (60-day `alpha_dd`, NW t, Train | Validation; n = Train/Validation signals)

| Hypothesis / variant | n | 20d | 60d | 120d | Verdict |
|---|---|---|---|---|---|
| **H1** base: 5-day drop ≤ −2.5 ATR, vol ≥ 2.5× (max over 5 days), close in upper half | 3032/1184 | −0.2 (−1.0) \| −3.6 (−1.3) | −0.1 (−1.4) \| −2.7 (−1.3) | −1.0 (−2.5) \| −3.1 (−1.2) | **Rejected** |
| H1, drop ≥ 3.5 ATR | 852/508 | −0.4 \| −6.1 | −1.2 (−3.1) \| −5.8 (−1.6) | −2.2 (−3.7) \| −6.5 | worse with size |
| H1, low-volume control (< 1.5×) | 6294/2341 | +0.0 (+2.8) \| −1.0 | +0.3 \| −1.8 | −0.6 \| −0.9 | ≥ H1 |
| H1 in washout / not in washout | 648/325, 2466/892 | | +5.5 (+2.3) \| −5.6 (+1.8); −1.3 (−2.1) \| −1.6 (−1.5) | | only the market matters |
| H1-reversed: low volume in washout | 1484/508 | +1.9 (+1.9) \| +1.1 (+0.6) | +3.6 (+2.2) \| +1.1 (+2.1) | +2.7 (+1.5) \| +5.9 (+3.3) | supports quiet > loud |
| **H2** buy at the vol spike (rvol10/rvol60 ≥ 1.8, in a dip) | 2406/1098 | −0.8 \| −4.9 | +0.5 (−0.5) \| −1.2 (−0.7) | +0.9 \| −1.5 | no value |
| H2 normalisation (spike, vol back to ≤ 0.75 of peak, no new low for 5 days) | 2244/1008 | −1.0 \| +2.6 | +0.2 (+0.1) \| +2.7 (−0.9) | +2.3 \| +1.6 | slightly better than the spike, not significant |
| H2 normalisation + washout | 1131/523 | −1.3 \| +7.2 | +2.7 (+1.5) \| +6.2 (+3.9) | +7.5 \| +2.6 | value comes from the washout |
| **H3** failed 60-day breakdown | 14493/4176 | +0.3 \| −1.0 | +1.3 (+1.4) \| −0.2 (−1.1) | +1.2 \| +0.2 | weak; still beats the MA crosses (≈0) |
| H3 + washout / no washout | 6183/1397, 10698/3185 | | +4.1 (+2.9) \| +1.3 (+1.3); 0.0 \| −1.2 | +4.5 (+3.3) \| +4.4 (+2.0) | the washout again |
| **H4** 5-day bottom 5% losers | 20589/6634 | +0.1 \| −0.3 | +0.3 \| −0.4 | +0.3 \| −0.3 | nothing on its own |
| H4 losers, high volume, washout | 951/231 | +3.8 \| −2.5 | +7.3 (+2.4) \| +0.9 (+0.9) | +6.6 \| +1.3 | |
| H4 losers, **low** volume, washout | 1195/261 | +2.0 (+3.3) \| +5.3 | +5.2 (+3.3) \| +9.9 (+1.3) | +11.4 (+3.5) \| +9.1 (+3.0) | H4 is **half right**: washout yes, high volume no |
| H4 losers, not in washout (high / low volume) | 5016/1496, 13305/4546 | | −0.4 \| −1.3; 0.0 \| −0.8 | | nothing |
| MR: dip & RSI(2) < 5 (the plain oversold reference) | 16562/4853 | +0.5 (+3.0) \| −0.6 | +1.2 (+1.4) \| −0.2 (−0.2) | +1.0 \| +0.4 | does not clear the bar |
| MR + close at low (< 0.25) vs close high (≥ 0.5) | 13629, 5685 | | +1.7 \| +0.2 vs +1.8 \| −1.6 | | weak closes are no worse |
| MR + gap ≤ −3% vs no gap | 4222, 8162 | | +1.7 \| −2.1 vs +0.6 \| +1.2 | | gaps hurt in Validation |
| MR + idiosyncratic drop small (≥ −1 ATR) vs large (< −2 ATR) | 8752, 5767 | | +2.7 (+1.9) \| +0.6 vs −0.5 \| −1.8 | −1.5 (−1.5) \| −2.2 for large | **systematic > idiosyncratic** |
| MR + high volume (≥ 2.5×) vs low (< 1.5×) | 4174, 9884 | | +0.9 \| −2.0 vs +1.3 \| +1.0 | 0.0 \| −2.6 vs +1.6 \| +1.5 | quiet > loud |
| MR + washout | 6615/1472 | +2.1 (+3.2) \| −0.8 (+1.7) | +4.6 (+3.6) \| +0.5 (+4.6) | +4.6 (+4.9) \| +3.6 (+2.9) | the washout carries it |
| MR stabilised (RSI(2) < 5 three days ago, 20-day low ≥ 3 days old) + washout = **F2** | 2139/399 | +1.3 (+3.8) \| +3.3 (+0.8) | +5.8 (+5.4) \| +8.0 (+4.9) | +6.2 (+3.0) \| +6.9 (+2.4) | finalist |
| CL: climax day (k = 0) | 5147/1974 | −0.2 \| −2.7 | +0.4 (−0.7) \| −2.2 (−1.0) | −1.0 (−2.0) \| −1.5 | no value |
| CL: k days after the climax, held vs broke | | | held is never better than broke (e.g. k = 3: +0.9 \| −3.1 vs −0.2 \| +1.1) | | the "no new low" test adds nothing |
| MW: every dipped stock in a washout | 11873/2338 | +1.6 (+2.7) \| +0.1 (+0.8) | +3.3 (+2.6) \| +1.6 (+1.9) | +4.5 (+4.7) \| +3.9 (+6.9) | the reference the finalists must beat |

Full tables (every horizon, ex-SPY, ex-sector, MAE/MFE, too-early share) are in `results/A_variants.csv`.
`python -m research.buy_timing.scripts.A_show alpha_dd H1` prints any group.

### The capitulation-bottom model (`scripts/A_model.py`)

- **Universe:** dd_60 ≤ −10% and RSI(2) < 10.
- **Features:** 22 standardised exhaustion and market features, plus 4 interactions with the washout
  dummy.
- **Fitted on Train only.** Thresholds were frozen at Train percentiles.

| Model | Target | Train | Validation | Top 20% by score: 60d `alpha_dd` Train \| Validation | 120d |
|---|---|---|---|---|---|
| Ridge | `alpha_dd_60` (winsorised) | rank IC +0.157 | rank IC **+0.189** | +5.0% (t 2.3) \| +3.2% (t 1.9), n 6003/1499 | +6.6% \| +4.0% (t 2.7) |
| Logistic | "good entry" (`alpha_dd_60` > 0 and MAE20 > −5%) | AUC 0.597 | AUC **0.504** | +2.0% \| −2.3% | fails |

The ridge model transfers to Validation, but its weight sits on two things.

- **Drawdown and market washout.** The largest coefficients per standard deviation:
  - dd_60: −0.026 (a deeper 60-day fall within the same one-year depth bucket is better);
  - breadth_a50: −0.012;
  - the washout dummy: +0.009;
  - dd_252: +0.010;
  - the idiosyncratic 5-day move: +0.007 (a systematic drop is better).
- **Not volume.** Volume coefficients are small (+0.001 to +0.003).

It does not beat the simple rule F1, so it is reported, not shortlisted. The logistic "bottom" classifier
has no skill out of sample (AUC 0.50). Predicting "does not sink 5% first" is as hard as the earlier
program's top/bottom models were.

## 4. "Buy at the climax" against "buy after stabilisation" (`results/A_entry_timing.csv`)

The comparison holds the stock and the exit date fixed (the close of day e + 71), so the only difference
is the entry price. "Held through k" means no low below the 5-day event low during the k waiting days.

| Event set (split) | Events | Held after 3 days | Mean return, buy now (all events) | Held events: buy now vs buy at day 3 | Entry-price advantage of buying now (held events) | Broken events: buy now | Broken events ending positive | MAE (20d) buying now: held / broken | Too early (MAE20 < −10%), buying now |
|---|---|---|---|---|---|---|---|---|---|
| Stock climax day, Train | 5144 | 35% | +4.9% | +7.0% vs +4.6% | +2.4% | +3.8% | 64% | −5.1% / −8.3% | 23% |
| Stock climax day, Validation | 1970 | 33% | +5.4% | +5.4% vs +2.7% | +2.7% | +5.3% | 62% | −10.0% / −11.0% | 31% |
| Oversold in washout, Train | 6615 | 28% | +7.5% | +10.6% vs +6.2% | +4.4% | +6.3% | 65% | −6.8% / −11.6% | 38% |
| Oversold in washout, Validation | 1472 | 21% | +11.5% | +11.1% vs +5.5% | +5.7% | +11.6% | 74% | −10.0% / −15.9% | 43% |
| Oversold, no washout, Train | 12581 | 26% | +5.9% | +7.8% vs +4.7% | +3.1% | +5.2% | 62% | −5.4% / −9.1% | 28% |

How to read it:

- **The knife is real.** 38–43% of washout entries are down more than 10% at some point in the first
  month.
- **The stabilisation test catches only a minority of events.** Only 21–35% of events hold for 3 days.
  Those that do have already moved up by 2–6%, which the late buyer pays.
- **The events that "fail" still pay.** The roughly 70% that make a new low return about as much from the
  first entry as the held ones do from the late entry.

So waiting for "no new low" lowers drawdowns inside the trade, but it does not raise the return. The
sensible use is a **scale-in**: buy part on the signal and add after stabilisation. The 1-to-2-day
stabilisation entries (FS_k1, FS_k2) were poor in Validation because the Covid crash kept making new lows.
From k ≥ 3 they were good.

## 5. Finalists (precise enough to rerun on Test)

Common rules:

- The decision is taken at the close of day t, and the entry is the next open.
- All columns come from `cache/panel.parquet`, except `A_vrel_max5` and `A_lo_age20`, which come from
  `scripts/A_feats.py` (formulas in §1).
- Scoring uses `bt.evaluate(mask, name)` with its defaults (20-day de-dup, cost 0.002, uniform purge).
- Code: `scripts/A_finalists.py::masks`.

- **A_F1 "quiet oversold in a washed-out market"**
  `dd_60 <= -0.10 AND rsi_2 < 5 AND A_vrel_max5 < 1.5 AND breadth_a50 < 0.25`
  (A_vrel_max5 = max over the last 5 rows of V_t / mean(V_{t-49..t}).)
- **A_F2 "stabilised oversold in a washed-out market"**
  `dd_60 <= -0.10 AND rsi_2[t-3] < 5 AND A_lo_age20 >= 3 AND breadth_a50 < 0.25`
  (rsi_2[t−3] is the same stock's RSI(2) three rows earlier. A_lo_age20 is the number of bars since the
  lowest Low of the last 20 rows, today included and the latest bar winning ties.)
- **A_F3 "quiet oversold in a VIX panic"** (the regime gauge is free of survivorship)
  `dd_60 <= -0.10 AND rsi_2 < 5 AND A_vrel_max5 < 1.5 AND vix_pct_252 >= 0.90`

**Why it should work, and why it might persist.**

- When the whole market is liquidated (margin calls, redemptions, de-risking by volatility targets), good
  stocks are sold for reasons unrelated to their own news.
- A stock that is deeply oversold *without* abnormal volume of its own is being sold by the tide, not by
  informed holders. Its price recovers when the forced selling ends.
- Stocks dumped on heavy own volume carry news and keep drifting.
- This should persist because the providers of liquidity in a crash are constrained (balance-sheet and
  risk limits, career risk), and because the trade needs nerve exactly when losses are largest.

### 5a. Main table (Train | Validation; excess vs SPY / sector is our net return minus the ETF's gross return)

| Rule | Split | h | n | alpha (t) | **alpha_dd (t)** | ex SPY | ex sector | hit | MAE | MFE | too early |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_F1 | Train | 20 | 3516 | +3.8% (+4.4) | **+2.7% (+3.3)** | +1.1% | +0.9% | 65% | −10.1% | 12.5% | 17% |
| A_F1 | Validation | 20 | 586 | +4.4% (+2.1) | **+3.2% (+2.0)** | +1.5% | +1.2% | 69% | −9.1% | 11.0% | 13% |
| A_F1 | Train | 60 | 3516 | +8.1% (+5.6) | **+5.3% (+3.5)** | +3.6% | +3.3% | 69% | −13.6% | 22.2% | 17% |
| A_F1 | Validation | 60 | 586 | +9.4% (+3.1) | **+6.2% (+4.4)** | +3.9% | +3.5% | 73% | −11.3% | 21.0% | 13% |
| A_F1 | Train | 120 | 3516 | +13.0% (+6.0) | **+6.4% (+3.6)** | +7.2% | +6.4% | 71% | −17.1% | 32.1% | 17% |
| A_F1 | Validation | 120 | 586 | +13.0% (+5.5) | **+8.8% (+11.1)** | +5.0% | +4.0% | 83% | −12.0% | 30.7% | 13% |
| A_F2 | Train | 20 | 2139 | +2.2% (+4.6) | **+1.3% (+3.8)** | +0.8% | +0.6% | 56% | −10.7% | 12.6% | 18% |
| A_F2 | Validation | 20 | 399 | +5.8% (+2.4) | **+3.3% (+0.8)** | +0.7% | +0.9% | 76% | −8.8% | 15.4% | 18% |
| A_F2 | Train | 60 | 2139 | +7.6% (+5.8) | **+5.8% (+5.4)** | +3.9% | +3.6% | 66% | −15.4% | 22.3% | 18% |
| A_F2 | Validation | 60 | 399 | +13.6% (+5.5) | **+8.0% (+4.9)** | +5.8% | +5.5% | 82% | −11.1% | 31.6% | 18% |
| A_F2 | Train | 120 | 2139 | +12.2% (+6.3) | **+6.2% (+3.0)** | +6.9% | +6.1% | 66% | −19.8% | 31.6% | 18% |
| A_F2 | Validation | 120 | 399 | +13.8% (+9.3) | **+6.9% (+2.4)** | +5.0% | +5.4% | 87% | −11.8% | 41.9% | 18% |
| A_F3 | Train | 20 | 2934 | +2.8% (+3.7) | **+2.0% (+2.8)** | +0.6% | +0.6% | 63% | −9.5% | 11.4% | 13% |
| A_F3 | Validation | 20 | 911 | −0.6% (+0.5) | **−1.6% (−0.1)** | +0.2% | +0.2% | 55% | −11.2% | 8.8% | 15% |
| A_F3 | Train | 60 | 2934 | +5.9% (+4.8) | **+4.1% (+2.8)** | +2.2% | +2.4% | 66% | −13.3% | 18.4% | 13% |
| A_F3 | Validation | 60 | 911 | +5.3% (+2.8) | **+2.4% (+1.1)** | +2.5% | +2.4% | 67% | −13.6% | 17.6% | 15% |
| A_F3 | Train | 120 | 2934 | +11.5% (+5.2) | **+7.0% (+3.1)** | +5.5% | +5.4% | 69% | −16.7% | 27.3% | 13% |
| A_F3 | Validation | 120 | 911 | +9.0% (+5.2) | **+5.1% (+2.3)** | +3.4% | +2.9% | 75% | −14.4% | 27.1% | 15% |

Other columns:

- The median time-to-positive is 1–2 days for every rule (the first close above the entry often comes at
  once).
- The 5- and 10-day horizons are secondary. F1 earns +0.7% `alpha_dd` (t 2.8–3.2) in Train and about
  zero in Validation.
- The **signal-weighted** mean and the **monthly-averaged** mean (the one the t-statistic tests) differ a
  lot when one crash month dominates. For example, F1's Validation 60-day monthly mean is +6.8%, against
  +6.2% signal-weighted. For CMP_dip_rsi2<5_washout it is +7.4% against +0.5%, because the Feb–Mar 2020
  entries fell further first.

### 5b. Comparisons (60-day `alpha_dd`, t; Train | Validation)

| Comparator | 20d | 60d | 120d |
|---|---|---|---|
| Champion Buy (57,581 events; alpha is negative: −1.1% (t −2.2) \| −1.6% at 60d) | +0.1 \| −0.1 | +0.3 (+0.7) \| +0.2 (+1.0) | +0.2 \| +1.0 |
| Buy every day | 0.0 \| −0.2 | 0.0 \| −0.1 | −0.1 \| 0.0 |
| 5 / 10 / 15% decline from the 60-day high | ≤ +0.2 \| ≤ −0.6 | 0.0 / +0.3 / +0.5 \| −0.2 / −0.5 / +0.2 | −0.4 / −0.3 / +0.2 \| +0.3 / +0.3 / +1.8 |
| Cross above SMA20 / SMA50 | 0.0 / +0.1 \| +0.3 / +0.1 | −0.2 / 0.0 \| 0.0 / −0.2 | 0.0 \| −0.2 |
| Confirmed reversal (dd ≥ 15%, 10-day high) | −0.5 (−3.1) \| −0.5 | −1.2 (−2.3) \| −0.5 (−1.5) | −0.7 (−2.5) \| −0.2 |
| Dip + RSI(2) < 5 (oversold alone) | +0.5 (+3.0) \| −0.6 | +1.2 (+1.4) \| −0.2 | +1.0 \| +0.4 |
| Every dipped stock in a washout (market timing alone) | +1.6 (+2.7) \| +0.1 | +3.3 (+2.6) \| +1.6 (+1.9) | +4.5 (+4.7) \| +3.9 (+6.9) |
| **A_F1** | +2.7 (+3.3) \| +3.2 (+2.0) | **+5.3 (+3.5) \| +6.2 (+4.4)** | +6.4 (+3.6) \| +8.8 (+11.1) |

Notes:

- **SPY on the same dates.** F1 beats SPY over the same windows by +3.6% \| +3.9% at 60 days. A random
  stock-day beats SPY by +1.9% \| +0.9% (the universe's survivor drift). So the timing excess over SPY is
  roughly +1.7% \| +3.0%.
- **None of the CIO baselines clears the `alpha_dd` bar.** The MA crosses are about 0. The "confirmed
  reversal" is significantly *negative* (buying after the turn is buying too late).

### 5c. Where does the value come from? Timing against selection (`results/A_decomp.csv`)

Split of `alpha_dd`, signal-weighted, 60 days:

- **Timing** = the same-date, same-depth-bucket average minus the same-year, same-depth-bucket average.
- **Selection** = our return minus the same-date, same-depth-bucket average.

| Rule | Train timing / selection | Validation timing / selection | Selection, monthly mean (t), Train \| Validation |
|---|---|---|---|
| A_F1 | +5.2% / +0.1% | +5.1% / +1.1% | +0.3% (0.3) \| +2.6% (2.3) |
| A_F2 | +4.5% / +1.3% | +6.5% / +1.5% | +3.6% (2.6) \| +3.1% (3.8) |
| A_F3 | +3.7% / +0.3% | +1.8% / +0.6% | −0.2% \| +1.2% (1.8) |
| Dip + RSI(2) < 5 | +0.9% / +0.3% | −0.3% / 0.0% | +0.4% (2.4) \| +0.2% |
| Every dipped stock in a washout | +3.2% / 0.0% | +1.6% / 0.0% | 0.0 \| −0.2 |

**Most of the edge is market timing**: buying on the oversold days of a market washout, which are the days
near the market low. The stock-level filters mostly choose the *day*. F2's stabilisation condition adds a
real 1–1.5% of same-day stock selection.

A finer depth benchmark (same year, 2.5-point dd_252 bins) gives the same numbers: F1 60d +4.9% (t 3.4) \|
+7.0% (t 3.8). So the edge is not "the deepest stock within a coarse depth bucket".

### 5d. Regime dependence (60-day `alpha_dd`, t; `results/A_regimes.csv`)

| Regime | A_F1 Train \| Validation | A_F2 Train \| Validation | A_F3 Train \| Validation |
|---|---|---|---|
| SPY below its 200-day average | +6.1 (3.8) \| +8.4 (2.8) | +6.2 (7.2) \| +9.2 (3.0) | +5.2 (3.0) \| +8.0 (3.6) |
| SPY above its 200-day average | −0.8 \| +1.1 | −0.2 \| +1.4 | +0.6 \| −3.1 |
| SPY drawdown −10 to −20% | +6.9 (3.6) \| +10.3 (2.5) | +4.7 (4.2) \| +6.9 | +7.0 (4.7) \| +12.0 (2.7) |
| SPY drawdown worse than −20% | +5.6 (0.3) \| +16.8 (2 months) | +7.9 (2.7) \| +17.5 (2 months) | +3.3 \| +15.0 |
| GFC 2008-09 | +8.5 (2.2), 11 months | +8.7 (7.6) | +8.0 |
| Covid 2020 | +4.9 (3 months) | +8.9 (3 months) | −7.9 |
| Everything else | +3.7 (2.6) \| +6.5 (5.9) | +3.6 (3.8) \| +7.4 (4.3) | +2.8 (2.4) \| +4.5 (1.0) |

- The finalists only work **in corrections and bear markets**. The rare signals with SPY above its 200-day
  average add about nothing.
- F1's 60-day `alpha_dd` is positive in 12 of the 13 Train years that have both signals and a depth benchmark (2003–2016 without 2013; 2002 has no benchmark). The exception is 2010 (−1.7%). So it is not only 2008.
- **Concentration.** Train has 48 signal months. Validation has only 9–15: F1's Validation signals are
  80% from Dec 2018, Oct 2018 and Mar 2018, plus Feb 2020. The Validation t-statistics, e.g. +11.1 at
  120 days, rest on about 9 monthly observations and are **not trustworthy as precision**. Treat them as
  "positive in each of a handful of episodes".
- F3 lost in Covid (bought in late Feb 2020 when VIX first spiked, before breadth had collapsed). That is
  the "early in a bear phase the knives keep falling" risk from H11.

### 5e. Portfolio simulation (`bt.portfolio_sim`, hold 60 days, 20 slots, idle cash in SPY, 0.1% per side)

| Rule | Train CAGR (SPY 7.0%) | Excess | Sharpe (SPY 0.38) | Max DD (SPY −55%) | Validation CAGR (SPY 17.7%) | Excess | Sharpe (SPY 0.88) | Average positions |
|---|---|---|---|---|---|---|---|---|
| A_F1 | 11.8% | **+4.8%** | 0.57 | −55% | 20.5% | **+2.8%** | 0.95 | 6.8 / 3.1 |
| A_F1, hold 120 | 13.6% | +6.6% | 0.63 | −57% | 21.5% | +3.8% | 0.98 | 9.9 / 6.3 |
| A_F2 | 10.8% | +3.7% | 0.53 | −45% | 18.6% | +0.9% | 0.84 | 5.5 / 3.1 |
| A_F3 | 8.0% | +0.9% | 0.41 | −61% | 20.7% | +3.0% | 0.93 | 6.1 / 6.1 |
| Date-matched random stocks (F1 dates, mean of 5 seeds) | | +3.5% | | −53% | | +0.4% | | |
| Date-matched random (F2 / F3 dates) | | +2.3% / +0.4% | | | | +0.3% / −2.6% | | |
| Dipped stocks in washout, random | | +4.5% | 0.54 | −57% | | −2.1% | 0.76 | |
| Random stocks every day (survivor drift) | | +10.4% | 0.81 | −52% | | +1.5% | 0.89 | 19.7 |
| Champion Buy | | +7.6% | 0.73 | −53% | | +3.4% | 0.98 | 19.2 |

- The finalists fire rarely, so the portfolio sits mostly in SPY. That is why the absolute excess is
  modest and drawdowns match SPY's.
- The fair comparison is against **random stocks bought on the same dates**. F1 beats it by about
  +1.3%/yr in Train and +2.4%/yr in Validation. F2 beats it by +1.4% and +0.6%.
- Fully invested rules (random, the champion, plain oversold) look large only because the survivor
  universe beats SPY by about 10%/yr in 2001–2016.

### 5f. Survivorship stress test

**(a) Rows with dd_252 ≤ −50% removed** (where survivorship bias concentrates):

| Rule | 20d Train \| Validation | 60d | 120d |
|---|---|---|---|
| A_F1 | +2.5 (3.6) \| +2.6 (1.4) | **+4.5 (3.0) \| +5.4 (4.5)** | +5.8 (5.1) \| +8.5 (4.9) |
| A_F2 | +0.9 (5.2) \| +3.2 (0.8) | **+4.4 (5.2) \| +6.1 (4.6)** | +5.0 (5.8) \| +7.4 (3.2) |
| A_F3 | +1.9 (3.0) \| −2.0 | **+3.7 (2.9) \| +1.7 (0.6)** | +6.7 (3.7) \| +4.6 (1.4) |

The edge shrinks by about 1 percentage point but survives. Raw `alpha` shrinks more (F1 60d +8.1% → +6.0%
in Train), which shows how much deep-crash survivors flatter plain `alpha`.

**(b) ETFs (no survivorship).** Results from `scripts/A_etf.py`:

- **Instruments:** SPY, QQQ, IWM and the 11 sector SPDRs, with the same rules on their own OHLCV.
- **alpha:** return vs a random entry in the same ETF and year.
- **alpha_dd:** vs all ETF-days of the same year and depth bucket.

| Rule | Split | n (months) | alpha 20 / 60 / 120 (t) | alpha_dd 20 / 60 / 120 (t) | Hit at 60d |
|---|---|---|---|---|---|
| ETF F1 | Train | 89 (27) | +4.7 (3.9) / **+8.9 (5.6)** / +13.7 (9.6) | +2.3 (2.6) / **+4.7 (2.9)** / +5.6 (4.9) | 79% |
| ETF F1 | Validation | 11 (2) | +3.3 / +9.0 / +11.2 | −0.1 / +0.4 / +0.8 | 100% |
| ETF F1 without the volume filter | Train | 199 (38) | +2.3 / +5.6 (4.8) / +8.6 | +1.3 / +2.8 (2.1) / +2.3 | 72% |
| ETF F1 without the volume filter | Validation | 41 (5) | −2.3 / +2.1 / +6.3 | −4.3 / −3.6 (−2.2) / −0.5 | 68% |
| ETF F2 | Train | 50 (15) | +1.8 / +3.9 (2.4) / +7.9 | +1.3 / +3.2 (1.2) / +1.6 | 56% |
| ETF F3 | Train | 51 (16) | +4.6 / +7.2 (4.5) / +14.9 (7.0) | +3.2 / +4.0 (1.1) / +6.9 (5.0) | 76% |
| ETF F3 | Validation | 13 (3) | +1.3 / +8.4 / +10.5 | −1.5 / −0.1 / −0.1 | 100% |
| Dip ≥ 5% + RSI(2) < 5, no gauge | Train | 564 (128) | +1.0 / +2.0 (2.6) / +2.7 | +0.1 / +0.7 / +0.1 | 64% |

- **The timing effect is real without survivorship.** Buying index and sector ETFs on quiet-oversold days
  in a washout beat a random entry in the same ETF and year by about 9% at 60 days in both Train and
  Validation.
- **The volume filter helps on ETFs too.**
- **Caveats.**
  - Validation has only 2–3 episodes.
  - The ETF `alpha_dd` is small in Validation: in 2018 and 2020 every ETF was at a similar depth, so the
    depth benchmark is nearly the same trades.
  - The ETF signals on one day are highly correlated, so the t-statistics overstate precision.

## 6. What failed, and why

- **H1, the volume-confirmed washout:** rejected at every threshold (16 variants). Heavy volume in a
  single stock signals information, not exhaustion. Its 120-day `alpha_dd` is negative in Train (−1.0%,
  t −2.5; −2.2% at 3.5 ATR, t −3.7).
- **The reversal candle and "closing off the lows":** no help, or slight harm. Weak closes were *better*
  in the exploration (short-term reversal).
- **H2, buying the volatility spike:** no value. Normalisation is slightly better than the spike, but it
  is not significant without the washout.
- **H3, the failed breakdown:** weak on its own (+1.3%, t 1.4, at 60d in Train; −0.2% in Validation). It
  still beats the MA-cross baselines (about 0) and the confirmed reversal (negative). With a washout it
  works (+4.1% \| +1.3%), but so does everything.
- **H4, short-term losers:** no edge outside washouts. The "high volume" half of the hypothesis is wrong:
  low-volume losers in a washout did better.
- **Climax-day entries and the "held / broke" split:** no edge. Whether the climax low held tells nothing
  about the 60-day outcome.
- **The logistic "good bottom" classifier:** AUC 0.50 in Validation.
- **The VIX-based washout (F3) and the VIX term structure (FQ/FS vixterm variants):** weaker than breadth
  in Validation (VIX can spike before breadth breaks, as on 2020-02-24 to 27). This matters, because
  breadth is the survivor-biased gauge.
- **Sensitivity of F1/F2.** Values are 60d `alpha_dd`, Train \| Validation. The F1 sweeps were run on the base that also has the idiosyncratic filter (`A_idio5_atr >= -1`); F1 itself is the FQ_i-99 variant.
  - **F1, breadth cut** 0.15 → 0.35: +6.1/+8.4 → +4.6/+5.0. Monotone: the deeper the washout, the better.
  - **F1, RSI(2) cut** 2 → 15: +5.5/+6.4 → +4.6/+6.1. Flat.
  - **F1, volume cut** 1.25× → none: +6.0/+9.2 → +5.2/+1.7. The volume filter is what carries Validation.
  - **F1, the idiosyncratic filter:** adds little, so it was dropped for simplicity.
  - **F2, stabilisation days k:** k = 1 or 2 gives +4.3/+0.3 and +5.4/+0.4; k = 3, 5 and 7 give
    +5.8/+8.0, +5.2/+3.2 and +3.3/+9.5. So k must be at least 3, and it is noisy above that.

## 7. New hypotheses for the backlog

1. **N-A1 "Quiet beats loud" as a universal filter.** For any bottom-fishing signal from Agents B–F,
   prefer setups whose own 5-day maximum relative volume is below 1.5×. Treat high-volume gap-down drops
   as WAIT. Test it as an overlay on the other finalists.
2. **N-A2 systematic against idiosyncratic decline.** This extends H16. The beta-adjusted 5-day move
   (`A_idio5_atr`) separates flow-driven from news-driven drops (MR idio-small +2.7% vs idio-large −0.5%
   at 60d in Train). Combine it with sector co-movement.
3. **N-A3 scale-in policy.** Buy half on the F1 signal and half on F2's 3-day stabilisation. Measure the
   blended return against MAE. §4 suggests it keeps most of the return with a smaller worst case.
4. **N-A4 survivor-free breadth (a data investment).** Rebuild breadth_a50 from historical S&P 500
   membership. F1 and F2 depend on it, and F3, the VIX substitute, is weaker.
5. **N-A5 "do not buy" list (WAIT).** Loud idiosyncratic washouts (H1 base without a market washout: 60d
   `alpha_dd` −1.3%, t −2.1; −2.1% at 120d, t −2.6) are a candidate negative filter for the BUY/WAIT
   decision.
6. **N-A6 the washout episode clock.** Does the first oversold signal in a washout episode differ from
   later ones? This guards against the "early bear phase" knife: F3 lost in Feb 2020.

## 8. Reproduce

```
python -m research.buy_timing.scripts.A_feats        # builds cache/A_feats.parquet (~25 s)
python -m research.buy_timing.scripts.A_run          # all hypothesis groups -> results/A_variants.csv
python -m research.buy_timing.scripts.A_model
python -m research.buy_timing.scripts.A_entry_timing
python -m research.buy_timing.scripts.A_finalists    # eval, regime, decomp, port
python -m research.buy_timing.scripts.A_port_bench
python -m research.buy_timing.scripts.A_etf
```
