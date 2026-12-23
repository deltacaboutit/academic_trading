# Can a long-only timing rule beat buy-and-hold on raw return?

*Run 2026-12-11. Code: `engine.py`, `run_study.py`, `robustness.py` (this folder). Research
only; nothing here is wired into the rating. Full console output is in
`run_study_output.txt` and `robustness_output.txt`, and every table is in `results_*.csv`.*

## Short answer

**No, not with cash or bond rotation.** I tested 38 cash-only rules, 40 rotation rules
and 20 leveraged rules on SPY from 2003 to 2026. Parameters were chosen on 2003–2017 and
tested on 2017–2026, with costs included. Every rule chosen on the early data **lost to
buy-and-hold on raw return** in the later data. The best cash rule found *after the fact*
beat buy-and-hold by 2.2% a year, but it lost in both the tuning period and the first test
period. All of its gain came from 2022 and 2025. The Reality Check p-value is about 0.76,
which is what you would expect from luck. **With leverage**, raw return does beat
buy-and-hold (+3.7% a year out of sample), but the leverage does that, not the timing.
Simply holding a constant 1.5× position did better still, and the timing rule's raw-return
edge over buy-and-hold is not statistically significant (Reality Check p ≈ 0.35).

**Recommendation: do not wire any of these rules into the rating.**

---

## 1. The assumption that decides everything: where does money go when it is out?

A rule that holds a single stock index or sits in cash can only beat buy-and-hold by
**avoiding enough losses that compounding catches up**. It earns nothing extra when it is in.
That is the hardest version of the problem. So I tested three "permission tiers" separately,
each with its own Reality Check over every rule tried in it:

| Tier | Out-of-market money goes to… | Notes |
| --- | --- | --- |
| **A — cash** (primary) | 3-month T-bills (FRED `DTB3`) | Also re-run at 0% interest (the strict version the earlier studies used). |
| **B — rotation** | IEF (7–10-year Treasury ETF) | The classic "stocks or bonds" switch, plus dual momentum (SPY vs IEF vs T-bills). |
| **C — leverage** | Exposure up to 1.5× or 2× | Borrowing costs the T-bill rate + 1% a year. Compared with buy-and-hold **and** with constant leverage at the same average exposure. |

## 2. What was tried before, and exactly why the cash overlays lost raw return

| Study | What it did | Result |
| --- | --- | --- |
| `FINDINGS.md` (Framework 6) | Contrarian Squeeze Play II-A on the VIX and the put/call ratio; 256 settings | 0 of 256 beat buy-and-hold, in or out of sample. Losing shorts, and long trades no better than holding. |
| `alt_indices_scan.csv` | The same sweep on 10 other volatility indices | All fail, so the input was not the problem; the trade logic was. |
| `REGIME_OVERLAY.md` | Cash when the VIX is above its average or the VIX term structure inverts | Drawdown roughly halved (−50% → −26%), but **return roughly halved** (+16–17% → +4–10%). Invested only 57–68% of the time. |
| `SECTOR_OVERLAY.md` | The same, timed by each stock's own sector volatility | Slightly better than the VIX overlay, but still about 9% a year vs about 17% for buy-and-hold. |
| `PHASE3_FINDINGS.md` | Correlation + VIX-spike + drawdown "stress" composite | A good **coincident** detector of major bottoms; cannot call tops. High-stress days were **followed by rebounds** after 2016. Per-stock capitulation flipped sign between eras. |

**Why the cash overlays lost.** I measured the mechanism directly on SPY:

1. **Late re-entry forfeits the rebound.** After each major low, the 200-day filter needed
   8–57 days to get back in. In that time it missed this much of SPY's rise from the low:
   2009 **+40%**, 2011 +17%, 2016 +11%, 2018 +17%, 2020 **+36%**, 2022 +14%, 2025 +18%. A
   volatility filter is even slower, because volatility stays high for weeks after a bottom.
2. **The best days come right after the worst days, while the filter is in cash.** Out of
   sample (2017–2026), the 200-day filter was invested on **0 of SPY's 10 best days** but on
   2 of its 10 worst days. It dodged some of the crash and missed all of the rebound.
3. **Those few days carry the whole return.** Buy-and-hold made 15.1% a year out of sample.
   Without its 10 best days it would have made 7.6%, and without the best 20 days, 4.0%.
4. **Time in cash costs the equity premium.** Being out 20–40% of the time in a market that
   rose about 10–15% a year costs several percent a year. Cash earning 0% (the earlier
   studies' assumption) makes this a little worse.
5. **Whipsaw costs.** A daily 200-day filter changed position about 5–7 times a year,
   which cost about 0.5–0.7% a year.

So to beat buy-and-hold on raw return, a rule has to cut losses **and** be back in for the
rebound days. A plain trend filter or a volatility overlay cannot do both.

## 3. Hypotheses, ranked by how directly they attack that mechanism

| Rank | Hypothesis (long-only rule) | Why it might beat raw return | When it fails | Tested? |
| --- | --- | --- | --- | --- |
| 1 | **Trend filter + fast capitulation re-entry.** Out when SPY < SMA200 (or the 10-month Faber rule). Forced back **in** on the day `atrade/regime.py`'s capitulation flag fires (VIX spike > 1.3 × its 50-day average, 20-day correlation proxy > 0.26, drawdown < −10% or −18%). Then hold for 20 days, 60 days, or until the trend filter turns on. | It keeps the crash protection and adds the rebound days the filter misses. | Grinding bears where "capitulation" happens several times on the way down (2008). Flags that fire early in a crash buy the rest of the fall. | Yes (12 variants) |
| 2 | **Volatility targeting with leverage.** Exposure = target vol ÷ 20- or 60-day realised vol, capped at 1.5× or 2×. | Calm uptrends get more exposure, and volatility clusters so crashes get less (Moreira & Muir, 2017). | V-shaped crashes: it cuts exposure at the bottom and re-levers late. The return edge is mostly the leverage itself. | Yes (12 + 8 gated variants) |
| 3 | **Rotation into bonds / dual momentum.** SPY when it beats IEF and T-bills over 6 or 12 months; otherwise IEF. Trend filters that switch to IEF. | Bonds paid well in the 2000s and 2008 crashes, so time out of stocks still earns something. | When stocks and bonds fall together (2022). | Yes (32 + 2 variants) |
| 4 | **Plain trend filters, cash only** (SMA 50–250, ±2% band, 50/200 cross, Faber 6–12 months, time-series momentum 3–12 months). | Avoids long bears. | Every V-shaped crash and whipsaw year. | Yes (19 variants) |
| 5 | **Volatility targeting capped at 1× (cash only).** | Mild drawdown cut with little time out. | It can never hold more than 1×, so it can only win by dodging. | Yes (6 variants) |
| 6 | **Seasonality** (Halloween: hold November–April only). | A well-known calendar effect. | It is out half the time. | Yes |
| — | Breadth, VIX term structure, mixtures of weak signals | — | — | **Not tested.** Breadth needs point-in-time index members (otherwise survivorship bias). The term structure already failed in `alt_indices_scan.csv`. Mixing more signals only adds data snooping. |

## 4. Method (keeps every CLAUDE.md convention)

- **Instrument:** SPY, a total-return series (dividends included), 2003-01-02 to 2026-11-04,
  after a one-year warm-up. The robustness check adds QQQ, IWM and the 9 original sector ETFs.
- **No look-ahead:** each decision uses data up to the close of day t and is traded at the
  open of day t+1. The overnight gap belongs to the **old** position (`engine.run`). The
  engine reproduces buy-and-hold exactly (largest difference 2e-16).
- **Costs:** 0.10% per unit traded (`cost_one_way + spread_one_way` from `config.py`), so a
  round trip costs 0.20%, as the convention requires.
- **Time split:** `atrade.validation.blocks()` (60/20/20). **Training** 2003-01 to 2017-04,
  **Validation** 2017-04 to 2022-01, **Final test** 2022-01 to 2026-11. In each family the
  variant with the best **Training** CAGR was chosen. "OOS" means Validation + Final test,
  about 9.5 years.
- **Data snooping:** `atrade.validation.reality_check()` (White's Reality Check and Hansen's
  SPA) on out-of-sample **daily log excess return over buy-and-hold**, for every variant in a
  tier. A higher mean of that number means a higher CAGR. It was run with mean block lengths
  of 10 and 50 days (q = 0.1 and 0.02); the longer blocks respect slow regimes.
- **Extra checks:** missed best/worst days; year-by-year results; walk-forward re-tuning
  every January from 2008; other ETFs; leverage compared with constant leverage at the same
  average exposure; 0%-cash and no-cost versions.

## 5. Results

### 5a. Main table: SPY, rules chosen on Training (net of costs)

CAGR and drawdown are in % per year; "Excess" is CAGR minus buy-and-hold's CAGR.
"Exposure" is the average weight in SPY (1.0 = always fully in). "Turnover" is units
traded per year, and "Cost" is the yearly cost drag in %.

| Period | Rule | CAGR | Excess | Max DD | Sharpe | Sortino | Exposure | Turnover | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Training 2003–17 | **Buy & hold** | 9.2 | 0.0 | −55.2 | 0.50 | 0.71 | 1.00 | 0 | 0 |
| | **SMA200 (benchmark)** | 5.8 | −3.4 | −24.9 | 0.46 | 0.63 | 0.78 | 7.4 | 0.7 |
| | Faber 8m (chosen, cash) | 9.7 | +0.5 | −18.7 | 0.78 | 1.10 | 0.77 | 1.2 | 0.1 |
| | Faber 8m → IEF (chosen, rotation) | 11.7 | +2.5 | −18.5 | 0.89 | 1.26 | 0.77 | 2.4 | 0.2 |
| | VolTarget cap 1× (chosen, cash) | 9.9 | +0.7 | −40.7 | 0.64 | 0.90 | 0.93 | 0.4 | 0.0 |
| | VolTarget cap 2× (chosen, leverage) | 12.8 | +3.6 | −48.9 | 0.61 | 0.85 | 1.59 | 5.0 | 0.5 |
| **OOS 2017–26** | **Buy & hold** | **15.1** | 0.0 | −33.7 | 0.72 | 1.01 | 1.00 | 0 | 0 |
| | **SMA200 (benchmark)** | 10.8 | **−4.3** | −19.7 | 0.69 | 0.93 | 0.83 | 5.3 | 0.5 |
| | Faber 8m (chosen, cash) | 10.7 | **−4.4** | −24.7 | 0.68 | 0.92 | 0.83 | 1.7 | 0.2 |
| | Faber10 + capitulation re-entry (chosen, cash) | 10.8 | **−4.3** | −38.2 | 0.53 | 0.74 | 0.93 | 1.9 | 0.2 |
| | Faber 8m → IEF (chosen, rotation) | 10.6 | **−4.5** | −31.1 | 0.64 | 0.88 | 0.83 | 3.4 | 0.3 |
| | Dual momentum 6m (chosen, rotation) | 5.1 | **−10.0** | −29.6 | 0.26 | 0.35 | 0.73 | 4.6 | 0.5 |
| | VolTarget cap 1× (chosen, cash) | 13.7 | **−1.3** | −23.8 | 0.75 | 1.04 | 0.97 | 0.6 | 0.1 |
| | VolTarget cap 2× (chosen, leverage) | 18.7 | **+3.7** | −28.9 | 0.77 | 1.06 | 1.58 | 5.2 | 0.5 |
| | Constant 1.5× (reference, not timing) | 19.8 | +4.7 | −47.1 | 0.70 | 0.99 | 1.50 | 0 | 0 |
| | *SMA200 + capitulation re-entry (best OOS, **not** chosen)* | *17.2* | *+2.2* | *−33.7* | *0.86* | *1.23* | *0.94* | *4.6* | *0.5* |

**The gap between tuning and testing:** the chosen cash rule went from +0.5 (Training) to
−4.4 (OOS). The chosen rotation rule went from +2.5 to −4.5. The rules that looked good in
2003–2017 (which contains 2008, the one long, slow bear market) fell apart in the fast
V-shaped crashes of 2018, 2020 and 2025, and bonds fell together with stocks in 2022.

### 5b. Reality Check / SPA (out of sample, every variant in the tier)

| Tier | Rules tried | Best rule OOS | RC p (q = 0.1 / 0.02) | SPA p (q = 0.1 / 0.02) |
| --- | --- | --- | --- | --- |
| A — cash | 38 | SMA200 + capitulation re-entry (dd −10%, until trend) | 0.76 / 0.79 | 0.64 / 0.71 |
| B — rotation | 40 | the same → IEF | 0.92 / 0.96 | 0.87 / 0.90 |
| C — leverage, vs buy-and-hold | 20 | VolTarget lb20 ×1.2 cap 2× | 0.40 / 0.35 | 0.41 / 0.34 |
| C — leverage, vs **constant leverage at the same exposure** | 20 | SMA200+capitulation-gated VolTarget cap 1.5× | 0.70 / 0.76 | 0.71 / 0.76 |
| Only the rules chosen on Training (A / B / C) | 7 / 8 / 3 | — | 0.99 / 1.00 / 0.22 | 1.00 / 1.00 / 0.21 |

None is close to 0.05. The best out-of-sample rule in each tier is what you would expect
**the luckiest of ~40 tries** to look like.

### 5c. The capitulation re-entry idea, up close

It does exactly what it was designed to do. It was invested on **all 10** of SPY's best
out-of-sample days (the 200-day filter: 0 of 10), and its re-entry lag after every major
low since 2009 was **0 days**. But the same flags fire *early* in a crash too. It was also in
on 9 of the 10 worst days, and its worst drawdown equals buy-and-hold's (−33.7%), so the
protection is gone.

Its result by period was: Training **−2.7%/yr**, Validation **−1.1%/yr**, Final test
**+5.4%/yr**. Almost all of the gain is from two episodes. In **2022** it bought three
capitulation dips (February, May, late September) and sold each time the trend filter turned
negative again, which gave about +10% against buy-and-hold's −18%. In **2025** it re-entered
on the tariff-crash low. In **2008** the same logic bought too early and held through the
rest of the fall. This is the regime flip that Phase 3 already found for per-stock
capitulation. Across 11 other ETFs (with rules fixed on SPY) it beat buy-and-hold in only
**4 of 11**, with a median of −0.8%/yr.

### 5d. Walk-forward re-tuning (choose the best variant every January from all earlier data; 2008–2026)

| Tier / family | CAGR | B&H CAGR | Excess | Max DD (B&H −52%) |
| --- | --- | --- | --- | --- |
| A — best of tier, re-chosen yearly | 8.5 | 11.2 | **−2.7** | −39 |
| A — trend + capitulation re-entry | 9.8 | 11.2 | −1.5 | −45 |
| A — vol target cap 1× | 10.6 | 11.2 | −0.7 | −38 |
| B — best of tier, re-chosen yearly | 7.8 | 11.2 | **−3.5** | −34 |
| B — vol target cap 1× → IEF | 11.0 | 11.2 | −0.2 | −34 |
| C — vol target (levered) | 14.3 | 11.2 | **+3.1** | −44 |
| C — trend + capitulation-gated vol target | 13.7 | 11.2 | +2.4 | −22 |

A realistic "keep re-tuning" process loses money in tiers A and B. Only leverage wins on raw
return.

### 5e. Leverage: is it the timing or just the leverage?

For each levered rule, I compared it with **constant leverage at the same average exposure**
over the same period. Out of sample, **19 of 20 rules lost to their constant-leverage twin**,
by 0.3–5.3% a year (median about 2.5%). Only "SMA200 + capitulation-gated VolTarget, cap 1.5×"
was roughly even (+0.3%). In Training (which includes 2008), the higher-target volatility
rules (×1.0 and ×1.2) did beat their twins by about 1–2% a year, but the low-target ones did
not, so the effect depends on the regime.

What volatility targeting reliably buys is a **much smaller drawdown for the same leverage**:
for example −29% vs −49% out of sample, and −49% vs −75% in Training. So it is a risk brake
for a levered position, not a source of extra raw return.

### 5f. Other instruments (rules fixed on SPY's Training block; out of sample)

| Rule | Beat B&H (of 11: QQQ, IWM, 9 sector ETFs) | Median excess %/yr |
| --- | --- | --- |
| SMA200 | 0 / 11 | −5.4 |
| SMA200 → IEF | 0 / 11 | −6.7 |
| Faber 8m | 0 / 11 | −5.0 |
| SMA200 + capitulation re-entry | 4 / 11 | −0.8 |
| VolTarget cap 1× | 1 / 11 | −1.0 |
| VolTarget cap 2× | 5 / 11 | −1.6 |

### 5g. Costs and the cash rate are not the reason

| Rule (OOS excess, %/yr) | Gross, no costs | Net, cash at 0% | Net, cash at T-bill |
| --- | --- | --- | --- |
| SMA200 | −3.7 | −4.7 | −4.3 |
| Faber 8m | −4.2 | −4.9 | −4.4 |
| VolTarget cap 1× | −1.3 | −1.4 | −1.3 |
| VolTarget cap 2× | +4.3 | +3.6 | +3.7 |

Even with zero costs, the cash and rotation rules lose. They lose because of **when** they
are out of the market, not because of costs.

## 6. Verdict

1. **Cash-only (tier A): there is no raw-return edge.** Every rule chosen on Training lost out
   of sample, by 1.3–9.6% a year. The best rule found afterwards (+2.2%/yr) lost in two of
   three periods, depends on two episodes (2022 and 2025), fails on most other ETFs, and has
   Reality Check p ≈ 0.8.
2. **Rotation into bonds (tier B): no edge.** It is worse than cash out of sample, because
   2022 broke the "bonds rise when stocks fall" assumption. Reality Check p ≈ 0.9.
3. **Leverage (tier C): raw return beats buy-and-hold, but the leverage does that, not the
   timing.** Constant leverage did better on raw return, and the timing rule's edge over
   buy-and-hold is not significant (p ≈ 0.35). Timing only improves risk: a levered
   volatility-targeted position had roughly half the drawdown of constant leverage. Leverage
   is a portfolio decision with real ruin risk (constant 1.5× fell −73% in 2008–09). It is not
   a rating signal.
4. **Do not wire anything from this study into the rating.** This agrees with both source
   books and with every earlier study in `results/sentiment_tuning/`. A long-only timing
   signal on a broad index does not reliably beat buy-and-hold on raw return after costs.
   Timing helps with **drawdowns and risk-adjusted return**, not raw return.

If you ever want a risk dial in the app, the most defensible candidate is the **volatility
target capped at 1×**. It stays nearly fully invested (average 0.97), gives up only about
1.3%/yr out of sample, cuts the worst out-of-sample drawdown from −34% to −24%, and has the
best Sharpe of the cash rules. It should be shown as information only, like the capitulation
card.

## 7. Caveats

- One instrument history (SPY 2003–2026) holds only a handful of independent crashes (2008,
  2011, 2015–16, 2018, 2020, 2022, 2025). Every conclusion rests on those few episodes.
- The capitulation flag uses `atrade/regime.py`'s thresholds. They were tuned on pre-2016 data
  (inside this study's Training block), but the switch to a 20-day correlation window was
  prompted by the 2025 miss, so the 2025 result is mildly snooped, and that favours the rule.
  The correlation panel uses today's S&P 500 members (survivorship bias).
- The borrowing rate (T-bill + 1%) is generous for most retail accounts. Higher margin rates
  would shrink the leverage results.
- Taxes are not modelled. Timing rules realise gains often, so in a taxable account they would
  do worse than shown.
- Fractional weights (the volatility-targeting family) are treated as rebalanced daily at no
  extra cost between band trades. This is a small approximation.
- IEF starts in July 2002 and the T-bill series comes from FRED. Both were downloaded on
  2026-12-11 and are in `data/`.

## 8. Files

| File | Contents |
| --- | --- |
| `engine.py` | The backtester (overnight and intraday split, costs, T-bill cash, borrowing) and the rule signals. |
| `run_study.py` | The rule universe, Training choice, per-period stats, and the Reality Check / SPA per tier. |
| `robustness.py` | Re-entry lag, best/worst days, by-year, walk-forward, other ETFs, fair leverage benchmark, 0%-cash and no-cost versions. |
| `results_spy_all_rules.csv` | Every rule × every period (and the Reality Check rows). |
| `results_spy_chosen.csv` | The Training-chosen rule per family, plus buy-and-hold. |
| `results_reentry.csv`, `results_best_worst.csv`, `results_by_year.csv`, `results_walk_forward.csv`, `results_instruments.csv`, `results_leverage_fair.csv`, `results_leverage_fair_rc.csv`, `results_strict_gross.csv` | The robustness tables. |
| `data/` | IEF, TLT and SHY prices (Yahoo Finance) and the 3-month T-bill rate (FRED DTB3). |
