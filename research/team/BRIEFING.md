# Research team briefing (shared by all ten agents)

Date: 2026-12-11. Branch: `claude/charming-ride-4whsc9` (open PR #13, not merged).
This is the **first assignment**: understand, audit, baseline, hypothesise. **Do not
change the trading algorithm or any production file** (`atrade/`, `app.py`, `config.py`,
`results/forward_*.json`, `results/tuned_weights.json`, tests). Write only inside
`research/team/` (your report, and research-only scripts under `research/team/scripts/`).

## 1. What the application is

A personal, long-only stock-analysis tool built from two technical-analysis books plus
PatternFinder. Engine in `atrade/` (one file per "Framework"); Streamlit app in `app.py`.

| Framework | File | Role |
|---|---|---|
| F1 cleaning | `cleaning.py` | gaps, 3-sigma checks, NYSE calendar |
| F2 turning points | `turning_points.py` | swing highs/lows |
| F3 trend | `trend.py` | trend state, moving averages |
| F4 zones/patterns/gauges | `zones.py`, `patterns.py`, `gauges.py` | support/resistance, chart patterns, oscillators |
| F5 volume | `volume.py` | volume confirmation weight (1, 0.5, 0) |
| F6 sentiment | `sentiment.py` | VIX / put-call / options sentiment (Squeeze Play II-A) |
| F7 rating | `rating.py` | **the champion**: combines the votes |
| F8 trades | `trades.py` | trade plans |
| F9 validation | `validation.py` | time-split tests, HAC t-test + Holm, Reality Check/SPA |
| add-ons | `gex.py`, `lmw.py`, `regime.py`, `forward*.py` | information only, no vote |

All tunable settings live in `atrade/config.py` → `DEFAULTS`.

**Champion model (Framework 7 rating):** score = 0.35×Trend + 0.40×Reversal + 0.25×Sentiment
(weights may be overridden by `results/tuned_weights.json` via `analysis.apply_tuned_weights`
— that file is STALE, made before the PR #13 fixes). Buy if score ≥ +0.40, sell if ≤ −0.40,
a 2-of-3 agreement rule, a veto at 0.5, 2-day confirmation; volume multiplies each vote by
1/0.5/0. **Correction (found by Agents 2, 3, 6):** `only_passed_rules` is False and
`use_tuned_weights` is False by default (`config.py:104-105`), so in the shipped champion
**all rules vote** with the book weights; `select_passed_rules` and `tuned_weights.json` are
used only when those switches are turned on.
Get it per stock with:

```python
from atrade.research import prices; from atrade.analysis import analyze; from atrade.config import DEFAULTS
df = prices("AAPL"); r = analyze("AAPL", dict(DEFAULTS), prices=df[["Open","High","Low","Close","Volume"]])
r["rating"]   # columns T, R, S, score, raw, rating (+1 buy / 0 / -1), indexed by date
```
One stock takes ~10 s; the full 529-stock universe ~25 min on the 4 cores. Run with
`ATRADE_OFFLINE=1` so nothing is downloaded.

## 2. Data actually on disk (verified — not "ten years")

- `price_data/*.parquet`: 529 tickers, daily, **2001-10-15 → ~2026-10/11 (~25 years)**.
  Columns Open/High/Low/Close/Volume (adjusted for splits **and** dividends), `Close_raw`
  (split-adjusted only — not truly raw), Dividends, Splits. Includes SPY, QQQ, IWM, the 11
  SPDR sector ETFs (XLB…XLY; XLC and XLRE start later) and `_VIX.parquet`.
  `price_data/info.csv`: sector/industry per ticker.
- **Survivorship bias:** the universe is today's S&P 500 members. 133 stocks start after 2005.
  Any cross-sectional result is biased upward; say so.
- `options_data/summary/2026-*.parquet`: per-stock options summary (put/call OI and volume,
  IV, 30-day IV index, GEX total/flip, call/put walls), **2026-06-02 → 2026-12-10 only
  (~6 months, 516 tickers)**. Far too short to back-test anything; it can only be studied
  descriptively. Do not fabricate history.
- `research/raw_return_timing/data/`: IEF/TLT/SHY (Yahoo, 2002+) and FRED DTB3 T-bill rate,
  downloaded and documented by the earlier study.
- `results/sentiment_tuning/`: long-history market-wide sentiment studies (VIX, Cboe equity
  put/call, other vol indices).
- No intraday history (hourly via Yahoo is ~2 years, live download only), no order book,
  no fundamentals, no delisted stocks.

## 3. House rules (from CLAUDE.md — non-negotiable)

1. **No look-ahead.** A value on day *t* uses data through *t*; entry is the **next day's open**.
2. **Costs always.** Round trip = 2×(cost_one_way + spread_one_way) = 0.2% by default.
3. **Validate by time split** against buy-and-hold. Tune on earlier data, test on later data,
   never tune on the test part. Prefer calendar-date splits common to all stocks, with a purge.
4. **Honest reporting.** Both books found most technical rules do not beat buy-and-hold after costs.
5. **Champion vs challenger.** Never overwrite the champion. Challengers live in `research/`.
6. Document the source and limitation of any data you add. No fabricated data.

## 4. What is already known (do not re-derive; build on it)

- `research/ACCURACY_REVIEW.md` — 9 ranked accuracy issues, most fixed in PR #13
  (HAC+Holm testing, next-open entry, validation-only rule selection, calendar splits,
  forward-label hindsight, GEX price basis). Open leftovers: stale `tuned_weights.json` and
  `results/summary/*`; Mann-Whitney has no overlap correction; forward option features use raw
  GEX levels; weight-tuning Training block has no purge.
- `research/raw_return_timing/FINDINGS.md` — on SPY 2002–2026, **no long-only cash or bond
  rotation timing rule beat buy-and-hold on raw return out of sample** (Reality Check p ≈ 0.8–0.9).
  SMA200 lost ≈ −4%/yr OOS; it missed all 10 best OOS days. Leveraged vol-targeting gained only
  through leverage (it lost to constant leverage at the same average exposure). Walk-forward
  and 11 other ETFs agree. Re-usable engine: `research/raw_return_timing/engine.py`
  (overnight/intraday split, T-bill cash, borrowing cost, `stats`).
- Forward indicators (README §2a): honest AUC top 0.53 / bottom 0.51 vs baseline ≈ 0.51 — no skill.
- Sentiment tuning (`results/sentiment_tuning/FINDINGS.md`): no Squeeze Play II-A setting beat
  buy-and-hold; volatility regime overlays cut drawdowns (~−50%→−26% in 2008) but roughly halve
  return (a risk dial). Phase 3 stress detector (`atrade/regime.py`) is a good coincident bottom
  detector, cannot call tops, does not predict forward returns.

## 5. Evaluation protocol (use for every number you report)

- **Splits:** calendar dates common to all stocks. Default: Train 2001-10 → 2016-12,
  Validation 2017-01 → 2021-06, Test 2021-07 → end, with a 20-trading-day purge at each
  boundary. Walk-forward (expanding window, yearly steps) where feasible.
- **Execution:** signal at close *t*, trade at open *t+1*; overnight leg uses the position
  held before the trade. Cost 0.10% per unit traded (0.2% round trip). Cash earns the T-bill
  rate where available, else 0 (say which).
- **Metrics:** CAGR, Sharpe, Sortino, max drawdown, Calmar, win rate, profit factor,
  turnover, exposure (time in market), and results by regime (bull/bear by SPY vs 200-day,
  high/low VIX, 2008, 2020, 2022).
- **Benchmarks:** (a) SPY buy-and-hold; (b) the stock's own buy-and-hold; (c) the existing
  champion; (d) a simple trend baseline (price > 200-day SMA) and a 12-1 month momentum baseline.
- **Statistics:** overlap-robust (Newey-West/HAC) errors, multiple-testing correction
  (Holm or White Reality Check / Hansen SPA — `validation.reality_check`), and report how many
  variants you tried. A long-only rule must beat buy-and-hold on raw return *or* on
  risk-adjusted return with that trade-off stated plainly.

## 6. Reports

Write your report to `research/team/NN_<role>.md`, in plain English (the owner is not an
expert: define jargon before using it, full sentences). Every claim about the code must cite
`file:line`. Every number must say which data, period and costs produced it. Each report ends
with: (1) your top 3 weaknesses, (2) 2–4 testable hypotheses (each with: the idea, why it might
work, the exact test, the pass/fail bar, the data needed and whether we have it), (3) what you
would need from other team members.
