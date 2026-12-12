# Buy-timing panel: features and outcomes

File: `research/buy_timing/cache/panel.parquet` (git-ignored; rebuild with
`python -m research.buy_timing.lib.panel`, ~40 s on 4 cores). Code: `lib/panel.py`.

* One row per (date, ticker), **stocks only** (ETFs and the VIX are inputs). 2,802,873 rows,
  506 stocks, 2001-10-15 → 2026-10-20, 108 columns, float32 (ids: `date`, `ticker` category,
  `sector` category, `tix` int32 = row number within the ticker). Sorted by ticker, then date.
* **Features at day t use data through the close of t only** (verified by the truncation test in
  `lib/selfcheck.py`: rebuilding from data cut at 2010-06-30 and 2019-03-29 reproduces all 73
  features exactly for 5 tickers, breadth included).
* **Outcomes are prefixed `fwd_`.** Never build a signal from a `fwd_` column.
  `bt.feature_columns()` / `bt.outcome_columns()` list each group.

Notation: O, H, L, C, V = adjusted Open/High/Low/Close and Volume of the stock on its own clean
trading days; `n`-day windows count the stock's trading rows and include day t unless noted.
ATR = Wilder ATR(14) of the true range. SMA_n = simple moving average of C. Wilder smoothing =
EMA with alpha = 1/n.

## Data preparation

* Rows with zero volume, H ≤ L (flat), non-positive or missing prices are dropped. If a file has
  ≥ 50 such rows (fake early history: SW before 2024-07-08, AMCR before 2019-06-11, the OKLO SPAC
  shell before 2023-04-05) the history starts after the last such row. (HWM's 35 early zero-volume
  rows are just dropped.)
* Files with < 300 clean rows are excluded: AVB, EA, EQR, PSKY, SATS, WBD (truncated downloads)
  and Q (Qnity, a 2025 spin-off with 247 rows). Both rules are applied to the full file before any
  date cut, so they act as fixed data corrections (they do not change with the cut date).
* Sector from `price_data/info.csv`; FISV has no sector there and is set to Technology (its Yahoo
  sector). Sector ETF: Technology→XLK, Healthcare→XLV, Financial Services→XLF, Consumer
  Cyclical→XLY, Consumer Defensive→XLP, Communication Services→XLC, Industrials→XLI, Energy→XLE,
  Utilities→XLU, Real Estate→XLRE, Basic Materials→XLB.
  **XLC starts 2018-06-19: before that Communication Services uses XLK. XLRE starts 2015-10-08:
  before that Real Estate uses XLF.** The proxy is chain-linked (scaled to the young ETF's first
  close), so only returns are spliced; all sector features/outcomes are ratios.
* SPY and the sector ETF are re-indexed onto the stock's own trading days.

## Price / trend features

| Column | Formula |
|---|---|
| `ret_1, ret_5, ret_20, ret_60, ret_120, ret_252` | C_t / C_{t-n} − 1 |
| `dd_20, dd_60, dd_252` | C_t / max(C over last n days) − 1 (close-based, ≤ 0) |
| `rally_252low` | C_t / min(C over last 252 days) − 1 |
| `days_since_252h` | trading days since the highest close of the last 252 days (latest if tied; 0 = new high) |
| `atr_pct` | ATR_t / C_t |
| `dist_sma20_atr, dist_sma50_atr, dist_sma200_atr` | (C_t − SMA_n) / ATR_t |
| `rsi_2, rsi_14` | Wilder RSI: 100 − 100/(1 + W(up moves)/W(down moves)) |
| `bb_z20` | (C_t − SMA20) / std(C, 20) (Bollinger z) |
| `rvol_10, rvol_20, rvol_60` | std of daily log returns over n days × √252 |
| `vol_ratio_10_60` | rvol_10 / rvol_60 |
| `brk_hi10` | 1 if C_t > max(H_{t-10..t-1}) (close above the prior 10-day high), else 0 |

## Volume features

| Column | Formula |
|---|---|
| `vol_z50` | (ln V_t − mean(ln V, 50)) / std(ln V, 50) |
| `updown_vol_10, updown_vol_20` | ln[(Σ V on up days + ε) / (Σ V on down days + ε)] over n days; up/down = C_t vs C_{t−1}; ε = 1% of 50-day mean V |
| `downvol_chg_20` | ln[mean V of down days in the last 20 days / same for days t−39..t−20] (needs ≥ 4 down days per window) |
| `downvol_slope_20` | OLS slope (per day) of V vs time using only the down days of the last 20, ÷ 50-day mean V (≥ 4 down days). Negative = selling volume drying up |
| `clv` | close-location value ((C−L) − (H−C)) / (H−L), in [−1, 1] |
| `cmf_20` | Σ(clv·V, 20) / Σ(V, 20) — 20-day accumulation/distribution normalised (Chaikin money flow) |
| `ad_chg_20` | (AD_t − AD_{t−20}) / (20 × 50-day mean V), AD = cumulative clv·V |
| `ad_div_20` | pct-rank of `ad_chg_20` within its own last 252 days − pct-rank of `ret_20` within its last 252 days. Positive = accumulation stronger than price (bullish divergence) |
| `obv_slope_20` | OLS slope of OBV over 20 days ÷ 50-day mean V; OBV = cumulative sign(ΔC)·V |
| `log_dvol_20` | ln(mean(Close_raw × V, 20)) — liquidity (Close_raw is split-adjusted only) |
| `price_raw` | Close_raw (split-adjusted, not dividend-adjusted) |
| `avwap_low60_atr` | (C_t − AVWAP)/ATR, AVWAP = Σ(TP·V)/ΣV from the bar of the lowest Low of the last 60 days (anchor bar included) to t; TP = (H+L+C)/3 |
| `days_since_60low` | bars since that 60-day-low anchor |
| `avwap_high252_atr` | same, anchored at the highest High of the last 252 days |

## Structure features

| Column | Formula |
|---|---|
| `higher_low` | Swing low = bar whose Low is the lowest of ±5 bars; it is **known only 5 bars later** (confirmation). 1 if the latest confirmed swing low > the previous confirmed swing low, 0 if not, NaN until two exist |
| `dist_swing_low_atr` | (C_t − latest confirmed swing low) / ATR |
| `failed_bd_20, failed_bd_60` | 1 on the first day C closes back above a prior n-day low (min L_{d−n..d−1}) within 5 trading days after day d undercut it (L_d < that low; d = t allowed, i.e. an intraday "spring"). A newer undercut resets the level |
| `gap` | O_t / C_{t−1} − 1 |
| `range_z20` | ((H−L)/C)_t standardised by mean and std of the previous 20 days |
| `reversal_candle` | 1 if lower wick (min(O,C) − L) ≥ 50% of range AND close in the top third ((C−L)/(H−L) ≥ 2/3) AND C_{t−1} < C_{t−6} (down move into the bar) |
| `consec_down` | number of consecutive closes below the prior close ending at t |

## Relative features

| Column | Formula |
|---|---|
| `rel_spy_20, rel_spy_60` | ret_n − SPY ret_n (same days) |
| `rel_sec_20, rel_sec_60` | ret_n − sector ETF ret_n |
| `rs_chg_10` | rel_spy_20_t − rel_spy_20_{t−10} |
| `beta_60` | cov(r, r_SPY) / var(r_SPY), daily simple returns, 60 days |
| `downcap_60` | Σ r on SPY-down days / Σ r_SPY on SPY-down days, 60 days |
| `dd_rel_252` | dd_252 − SPY's dd_252 |
| `sec_ret_20` | sector ETF 20-day return |

## Market features (same value for every stock on a date; SPY trading calendar)

| Column | Formula |
|---|---|
| `spy_dd_252` | SPY C / max(C, 252) − 1 |
| `spy_above_200` | 1 if SPY C > SMA200 |
| `spy_ret_20` | SPY 20-day return |
| `spy_rvol_20` | SPY 20-day realized vol (annualised) |
| `vix` | VIX close (`price_data/_VIX.parquet`, forward-filled ≤ 3 days) |
| `vix_pct_252` | share of the last 252 VIX closes ≤ today |
| `vix_chg_5` | VIX_t / VIX_{t−5} − 1 |
| `vix_rel_50` | VIX / its 50-day mean |
| `vix3m`, `vix_term` | VIX3M close (FRED VXVCLS, from 2007-12-04; NaN before) and VIX / VIX3M (> 1 = inverted, stress) |
| `baa10y`, `baa10y_chg_20` | Moody's Baa − 10y Treasury spread (FRED BAA10Y), **lagged 1 trading day**; and its 20-day change |
| `t10y2y` | 10y − 2y Treasury spread (FRED T10Y2Y), lagged 1 trading day |
| `breadth_a50`, `breadth_a200` | share of universe stocks with C > SMA50 / SMA200 (among stocks with a defined SMA) |
| `breadth_nhnl` | (# stocks at a 252-day closing high − # at a 252-day closing low) / # stocks with 252 days of history |
| `breadth_ad_10` | Σ over 10 days of (advancers − decliners) / Σ over 10 days of stocks with a return |
| `sector_a50` | share of the stock's sector (info.csv) with C > SMA50 (NaN if < 5 stocks) |

**Breadth is survivor-biased:** it is computed from today's S&P 500 members only (365 stocks in
2002 rising to 505). Stocks that were in the index and later failed or were dropped are missing,
so historical breadth is too rosy in bad times, and the number of stocks behind it changes over
time. Market breadth is NaN on days with < 50 stocks.

## Outcomes (decision at the close of t, entry at the OPEN of t+1 = the stock's next row)

For h in 5, 10, 20, 60, 120 trading days (stock's own rows):

| Column | Formula |
|---|---|
| `fwd_ret_h` | C_{t+h} / O_{t+1} − 1 (gross, no costs) |
| `fwd_spy_h` | SPY close on the date of t+h / SPY open on the date of t+1 − 1 |
| `fwd_sector_h` | same window for the sector ETF (with the XLK/XLF proxy before XLC/XLRE) |
| `fwd_mae_h` | min(L_{t+1..t+h}) / O_{t+1} − 1 (maximum adverse excursion, ≤ 0) |
| `fwd_mfe_h` | max(H_{t+1..t+h}) / O_{t+1} − 1 (maximum favourable excursion) |
| `fwd_ttp` | trading days until the first CLOSE above the entry price O_{t+1}; the entry day's own close counts as 1. Capped at 120; NaN if it never happens within 120 days (or the data end first) |
| `fwd_base_h` | **benchmark, not a feature**: mean of fwd_ret_h over all rows of the same stock in the same calendar year = what a random entry in that stock that year earned. It uses the whole year's outcomes by design |

The primary metric in `lib/bt.py` is entry-timing alpha = fwd_ret_h − fwd_base_h. Costs (0.2% round
trip) are applied in `bt.evaluate`, not stored in the panel.

## Known limitations

* Universe = today's S&P 500 members (survivorship; see DATA_AUDIT.md). Very dangerous for
  bottom-fishing signals: stocks that fell and never came back are absent.
* Prices are back-adjusted for dividends: returns are right, but price levels (and `price_raw`'s
  dividend-free cousin) differ from what traders saw; level-based rules (e.g. round numbers) are
  not testable with `Close`.
* No intraday data: CLV, wicks and AVWAP use daily bars only.
