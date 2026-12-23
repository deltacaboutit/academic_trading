# Postmortem: why the first research program produced no alpha

Date: 2026-12-12. Author: Head of Quant Research. Sources: `research/team/*.md`,
`research/raw_return_timing/FINDINGS.md`, `research/team/baseline/buy_horizons/FINDINGS.md`.

## 1. What was tested

| Study | What was tried | Result |
|---|---|---|
| Champion rating (F7) | 41 voting rules: trend, gauges, zones, 21 chart patterns, a VIX "sentiment" bucket; ±0.40 cutoff | Long/flat Test: **+0.5%/yr vs +13.8%** equal-weight buy-and-hold |
| Champion Buy signals | 57,581 new Buys vs a random entry in the same stock and year | **−0.6% / −1.1% / −1.5%** at 30/60/90 days; t = −2.6 to −3.7 |
| Market timing on SPY (cash, bonds, leverage) | 100 rules: SMA200, Faber, TSMOM, vol targeting | None beat buy-and-hold out of sample; Reality Check p ≈ 0.8–0.9 |
| Sentiment overlays (VIX, put/call, 10 vol indices) | Squeeze Play II-A sweeps, regime overlays | Cut drawdowns but roughly halved return |
| Forward ML models (top/bottom/continuation) | Logistic models on ~25 features | AUC 0.51–0.53 vs a baseline of 0.51 |
| Cross-sectional ML (Agent 5) | Ridge/boosting on engine features, 60 stocks | Rank IC ≈ 0 over 2008–26, negative in 2021–26 |
| Portfolio tilts (Agent 8) | Momentum, low-vol, 52-week high, top deciles | Momentum strongest but fragile and survivor-inflated |

## 2. What was implemented and what actually improved

- **Improved:** the *measurement*. The PR #13 work brought next-open fills, HAC+Holm testing, calendar splits, purges and an honest forward-model score. PR #14 stopped corrupt options data reaching the live votes.
- **Not improved:** the *decision*. Not one change made the tool buy at better moments. The engine's buy logic was never redesigned. Every study either *scored* the existing rules more honestly or tried to *time the whole market*.

## 3. The assumptions that were wrong

1. **"Sell" was part of the question.** Every study scored long/short or long/flat systems: when to be in, when to be out. Most of their failure was in exits and cash drag (13% exposure, missed rebounds). The business question is narrower and easier: *given that we will own this stock, is today a better day to buy than a random day?* No study measured that directly until the Buy-horizon study, and that study showed the champion is *worse than random*.
2. **The champion's Buy is a trend/breakout signal pretending to be a bottom finder.** It fires after strength (trend votes, breakouts, a VIX bucket that is live 76% of days). Buying after strength in single stocks is the wrong side of the well-documented **short-term reversal** effect (1-week to 1-month losers outperform winners). The Buy-horizon result (Buys underperform random) fits this.
3. **Fixed thresholds, independent indicators.** The 41 rules are each a fixed threshold. The score adds them up linearly, and each rule was tested alone. Interactions were never tested, for example "oversold *and* volume drying up *and* market breadth washed out".
4. **All bottoms were treated as one thing.** A panic gap-down, a slow grind with shrinking volume, and a stock holding up while its sector falls are different situations with different follow-through. The engine has no notion of *bottom type*.
5. **Regime was used only as a market timer (in/out), never as a conditioner of stock entries.** The regime study found that the best days cluster in bad regimes. That is a hint that *bottom-fishing* is most valuable precisely when market timing says "get out", which the old framework could not exploit.
6. **The wrong yardstick.** Results were compared with buy-and-hold on raw return, which hides timing skill inside stock-selection and survivorship effects. The right primary metric is **entry-timing alpha = return of our entry − return of a random entry in the same stock and year**, plus excess vs SPY and vs the sector.
7. **Wrong horizons.** Most rules were judged on 10-day trades. Bottom formation pays off over 20–120 trading days.

## 4. Neglected avenues (all testable with the data we have)

- Short-term reversal / oversold *conditional on* volatility, volume and regime (Approaches 1–2).
- Volume structure before reversals: down-volume contraction, up/down volume, accumulation/distribution divergence, anchored VWAP (Approach 3, Priority 2).
- Relative strength *during* market or sector declines, judged on the recovery (Approach 6).
- Market-wide washouts (breadth, VIX percentile) as the moments to deploy capital into the *strongest* stocks (Approach 5).
- Data-driven discovery of feature interactions with modern tree models, scored by entry-timing alpha rather than AUC (Approach 4).
- Early vs confirmed vs delayed entry, measured as a trade-off rather than assumed.

## 5. Known hazards that this program must manage (not reasons to stop)

- **Survivorship bias is worst for bottom-fishing.** The universe is today's S&P 500. Stocks that fell and then went bankrupt or were dropped are missing, so "buy after a crash" looks better than it was. Mitigations:
  - Use the same-stock random-entry baseline. It removes stock-selection bias but not this bias.
  - Report results separately by drawdown depth. The deepest drawdowns are where the bias concentrates.
  - Require the edge to survive in moderate-drawdown setups.
  - Treat deep-crash results as an upper bound.
- **Burned test periods.** 2021-07 onward has been looked at. In this program it is touched **once**, at the end, by the independent validator, through a logged gate.
- **Multiple testing.** Every variant is logged in `registry.csv`, and the final claims are checked with a Reality Check across all of them.
