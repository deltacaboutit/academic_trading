# CLAUDE.md — working notes for this repo

Academic Trading is a personal stock-analysis tool built from two technical-analysis
books plus PatternFinder. The engine lives in `atrade/`, one file per "Framework";
`app.py` is the Streamlit browser app. See `README.md` for the full tour.

## Layout

- `atrade/` — engine. cleaning.py (F1), turning_points.py (F2), trend.py (F3),
  zones/patterns/gauges.py (F4), volume.py (F5), **sentiment.py (F6)**,
  rating.py (F7), trades.py (F8), validation.py (F9); gex.py and lmw.py are add-ons.
- `atrade/config.py` — **all tunable settings** live in the `DEFAULTS` dict.
- `price_data/` — ~25 years of daily prices per stock (parquet). `_VIX.parquet` is the VIX.
- `options_data/summary/` — per-stock options sentiment, but only ~5 months so far.
- `results/` — research outputs. `tests/` — formula, look-ahead and data checks.

## Conventions (keep these)

- **No look-ahead.** A value on day *t* uses only prices up to *t*; entries are the
  next day's open. There are tests that enforce this — do not break them.
- **Costs always included.** Round-trip cost = `2*(cost_one_way + spread_one_way)`.
- **Validate by time split**, comparing to buy-and-hold (`atrade/validation.py`).
  Tune on earlier data, test on later data; never tune on the test part.
- The tool is honest by design: both books found most technical rules do not beat
  buy-and-hold after costs. Report results that way — do not oversell.
- **Forward indicators ship pre-trained.** The Forward tab loads fitted models
  from `results/forward_*.json`. They are NOT retrained at runtime, so if you
  change the features in `forward_features.py` / `forward_labels.py` the shipped
  models drift out of sync — retrain and re-commit them:
  `ATRADE_OFFLINE=1 python -m atrade.forward_backtest --save` (prints the
  walk-forward scorecard; `--limit 40` for a quick no-save check). More in README §2a.
- Run the checks with `python -m pytest tests/` (needs numpy, pandas, scipy, pyarrow).

## Research findings

- **Accuracy review + raw-return timing study (Dec 2026) → `research/`.**
  `research/ACCURACY_REVIEW.md` lists the engine's accuracy issues and what was fixed.
  `research/raw_return_timing/FINDINGS.md`: no long-only cash or bond-rotation timing
  rule beat buy-and-hold on raw return out of sample (Reality Check p ≈ 0.8–0.9);
  leverage beat it only through the leverage itself. Nothing there is wired in.
- **Research team first assignment (Dec 2026) → `research/team/COMMITTEE_REPORT.md`.**
  Ten agent audits + independent validation. Shipped champion (all rules vote, book weights;
  `only_passed_rules`/`use_tuned_weights` are False) long/flat made +0.5%/yr vs +13.8% equal-weight
  buy-and-hold in Test 2021-07→2026-11; its back-test scores Sells as shorts (`validation.py:556`).
  Shared evaluator: `research/team/scripts/baseline.py`. Champion unchanged; roadmap in the report.
- **Forward indicators have little real skill.** Scored honestly (only on fresh
  10-day highs/lows, one calendar cut with a purge), top AUC ≈ 0.53 and bottom
  ≈ 0.51 vs a trivial baseline of ≈ 0.51; the old 0.87–0.90 was mostly the label's
  own definition. See README §2a.

- **Framework 6 (sentiment) tuning study → `results/sentiment_tuning/FINDINGS.md`.**
  Tuned the Squeeze Play II-A entry threshold, exit threshold and long/short
  price-trigger days (`sp2a_entry`, `sp2a_exit`, `sp2a_trig_long`, `sp2a_trig_short`
  in config.py) on long-history market-wide sentiment (VIX and the Cboe equity
  put/call ratio). **No setting beat buy-and-hold in or out of sample.** The
  extended system this produced is back-tested only and **never votes**
  (`sp2a_extended_enable` no longer changes that). Full tables are in that folder.
- **Other volatility indices** (`results/sentiment_tuning/alt_indices_scan.csv`,
  summarised in FINDINGS.md): the same sweep on VXN, VXO, VXV, VXD, RVX, VVIX, OVX,
  GVZ, the VXN−VIX spread and the VXV/VIX term structure — none beats buy-and-hold.
- **Volatility regime overlay** (`results/sentiment_tuning/REGIME_OVERLAY.md`): a
  VIX-trend + term-structure signal that moves to cash in high-risk regimes. It
  reliably cuts drawdowns (~−50%→−26% in 2008; ~80% of stocks improve) but roughly
  halves return, so it is a risk dial, not a return booster. Research only, not
  wired into the rating engine.
- **Sector volatility sources** (`results/sentiment_tuning/SECTOR_VOL_SOURCES.md`):
  inventory of per-sector volatility trackers. Dedicated CBOE implied-vol indices
  exist only for a few (VXN→tech/comm, OVX→energy, GVZ→materials, VXD→industrials,
  RVX→small caps); all other sectors must use realized vol from the SPDR ETF
  (XLF/XLV/XLY/XLP/XLU/XLRE…).
- **Sector-matched overlay** (`results/sentiment_tuning/SECTOR_OVERLAY.md`): timing
  each stock by its own sector's volatility (VXN for tech/comm, realized ETF vol
  elsewhere) modestly beats the market-wide VIX overlay on drawdown (market −51%
  B&H → −35% tune / −13% test at W=100) while keeping slightly more return, but
  still roughly halves return vs buy-and-hold. A risk dial, research only.
- **Phase 3: correlation-to-volatility model** (frozen research in
  `frozen_research/phase3/`, findings in
  `results/sentiment_tuning/PHASE3_FINDINGS.md`): a composite of a realized-
  correlation proxy + VIX spike + drawdown + extension (a different indicator from
  Phase 1). Good COINCIDENT detector of major market bottoms/stress (catches
  2018/2020/2022/2025 crashes on the day; uses a 20-day correlation proxy — the
  60-day one missed the fast 2025-04-08 low by 0.01) but CANNOT call tops and does NOT predict
  forward returns (high-stress days are often followed by rebounds). Per-stock
  capitulation flips sign by era (unreliable). The maintained, app-facing version
  is `atrade/regime.py` (the frozen scripts are kept only for the record).
  Surfaced in the app on the Rating tab as an
  **information-only "Market stress / capitulation" card (no vote in the rating**,
  same status as GEX), computed by `atrade/regime.py` from price_data + the VIX.
- **Buy-timing program (Dec 2026) → `research/buy_timing/ALPHA_DISCOVERY_REPORT.md`.** Long-only "when to buy"
  study: six teams (A–F) + an independent Alpha Detective (G) with ONE preregistered sealed Test run
  (`G_preregistration.md`, `test_log.csv`). Only a MARKET-timing effect survived: after a broad selling washout
  (`breadth_ad_10 < -0.20`, "GREEN") SPY/sector ETFs beat an average day over 60 days in all 3 periods (modest;
  Test SPY t 1.6). No stock-picking finalist survived survivorship checks (universe = today's S&P 500); waiting
  for price confirmation cost ~1–3%. Shipped as an information-only Rating-tab card (`regime.market_washout()`,
  no vote). Research yardstick lesson: split results into same-date stock picking (`alpha_sd`) and fund-level timing.
