# Alpha discovery program: hypothesis register

Primary metric everywhere: **entry-timing alpha** at 20/60/120 trading days. That is the return from the
next open after the signal, minus a random entry in the same stock and year. Each idea is also reported against SPY and
the sector ETF, with MAE/MFE, hit rates and time-to-positive. Ideas are developed on Train (2001–2016) and
chosen on Validation (2017–2021H1). Test (2021H2–) is touched once, at the end, by the independent validator.

"Data" says whether we can test the idea with what is on disk:
- **Full:** fully testable now.
- **Part:** testable with limits.
- **None:** needs data we do not have.

| # | Workstream | Hypothesis | Behavioural / economic reason | Data |
|---|---|---|---|---|
| H1 | A Capitulation | A volume-confirmed washout (a 1–5 day drop of more than 2.5 ATR on volume above 2.5×, closing off the lows) predicts positive 20–60 day alpha | Forced and panic selling exhausts liquidity providers; prices overshoot, then recover | Full |
| H2 | A Capitulation | **Volatility normalisation after a spike** (10-day volatility falling back from its peak while price holds above the spike low) beats buying at the spike itself | The uncertainty premium decays once the panic passes; buying on stabilisation avoids the falling knife | Full |
| H3 | A Capitulation | **Failed breakdown** (an undercut of the 60-day low, then a close back above within 3 days) beats moving-average-cross entries | Stops are run and supply is absorbed; trapped sellers fuel the move back up | Full |
| H4 | A Capitulation | Short-term losers (5–20 day) recover *more* when the loss came on high volume and in a washed-out market (low breadth) | Liquidity-driven, non-informational selling reverses; informed selling does not | Full |
| H5 | B Accumulation | **Down-volume contraction**: volume on down days falls over 20 days while price is still below its 50-day average, and this precedes the reversal | Sellers are running out; supply dries up before demand shows in price | Full |
| H6 | B Accumulation | **Accumulation/distribution divergence**: money flow (closing position in the day's range × volume) improves while price makes a lower low | Buyers absorb on weakness; closes drift into the upper half of each day's range | Full |
| H7 | B Accumulation | **Reclaiming the anchored VWAP from the low**: price moves back above the average price paid by everyone who bought since the 60-day low | That cost basis becomes support; the first holders since the low are in profit and stop selling | Full |
| H8 | B Accumulation | **Volatility contraction plus higher lows** after an extended decline (a base forming) | Agreement on price emerges; a coiled spring before a re-rating | Full |
| H9 | C Relative strength | Stocks with **low downside capture** during a market or sector drawdown lead the recovery (higher 60–120 day alpha after the market low) | Resilience reveals strong holders and demand; when the forced selling stops, they rebound first | Full |
| H10 | C Relative strength | A **relative-strength turn** (20-day performance vs the sector moves from bottom to top half) while absolute price is still below its 200-day average | Relative demand leads absolute price; rotation into the name begins before the chart turns | Full |
| H11 | D Regime | All bottom signals (H1–H10) have higher alpha when market breadth is washed out (under 20% of stocks above their 50-day average) or VIX is in its top 20%, and are dangerous in early bear phases | The best entries come when everyone is forced to sell; early in bear markets the knives keep falling | Full (breadth is survivor-biased) |
| H12 | D Regime | **Credit-spread and term-structure filter**: bottom-fishing works when high-yield spreads have peaked (are falling from a 3-month high) and VIX term structure is back in contango | The macro stress is resolving; dealers and credit lead equities | Part (FRED series if reachable) |
| H13 | E Discovery | A gradient-boosting model of 60-day entry-timing alpha on about 60 point-in-time features beats every hand-built rule out of sample | Non-linear interactions (oversold × volume × regime) that fixed thresholds miss | Full |
| H14 | E Discovery | **Bottom-type clustering**: unsupervised clusters of drawdown episodes (speed, volume path, volatility path, market context) differ reliably in forward alpha | Different bottom mechanics produce different follow-through | Full |
| H15 | F Shock/overreaction | Large **gap-downs on very high volume** (an earnings-like shock), followed by **no further low within 5 days**, outperform. Gap-downs that keep making new lows underperform (post-event drift) | This separates overreaction (temporary) from real information (drift). Holding the gap low tests whether the market sees the news as permanent | Part (no earnings dates; gaps are the proxy) |
| H16 | F Shock/overreaction | Stocks pulled down **with their sector** (the sector explains most of the drop) recover better than stocks falling **alone** (stock-specific bad news) | Sector-wide selling is often flows; idiosyncratic falls carry news | Full |
| H17 | G Timing | **Early vs confirmed vs delayed** entry on the same setups: early entries (before confirmation) give higher 60–120 day alpha but larger MAE; delayed entries (breakout) give up most of the edge | The entry-price advantage versus the falling-knife risk; needs measuring, not assuming | Full |
| H18 | G Multi-timeframe | A weekly-chart setup (a weekly RSI or a 52-week drawdown extreme) plus a daily trigger beats a daily-only signal | Longer-horizon dislocation plus short-term exhaustion | Full |
| H19 | E Discovery | **Historical analogs**: entries whose nearest neighbours in feature space (using only past data) had positive alpha outperform | Repeating crowd behaviour | Full |
| H20 | Volatility/derivatives | Options put/call, implied-volatility and skew extremes mark stock bottoms | Positioning extremes | **None** for backtesting (6 months only) — descriptive study only |

Deliberately excluded:
- **Earnings-surprise, analyst-revision, short-interest and ownership hypotheses:** we have no point-in-time history for these.
- **Intraday execution:** no intraday history.

These are recorded as data investments in `DATA_AUDIT.md`.

## Priority order

1. Testable now: H1, H3, H5, H6, H9, H11, H13, H17 first, for their expected value and the clarity of their mechanism.
2. Then H2, H4, H7, H8, H10, H14, H15, H16, H18, H19.
3. Then H12, if the data is reachable.
4. H20 stays descriptive only.
