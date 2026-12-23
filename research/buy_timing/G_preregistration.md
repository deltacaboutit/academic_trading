# G: Preregistration of the single Test run (Alpha Detective)

**Written:** 2026-12-13T16:07Z (UTC), **before** any Test outcome was computed or seen.
At the time of writing, `test_log.csv` contains only its header line, so no agent has opened Test.
The only Test-period information used so far is **feature-only signal counts**: how many signals,
months and episodes each rule has after 2021-07-01. No forward return was read for those rows.

**Frozen code and inputs (sha256):**

| File | sha256 |
|---|---|
| `scripts/G_test.py` (pass rules, run once) | `8a3bf02adbe52aadc00c3a2db4d3778e0fdadaa6bca36a9ee535706031d689c1` |
| `scripts/G_common.py` (yardsticks) | `7a38449cfb64452669338555b6491e3a08aed9e46ca4c3bfe0871563767271db` |
| `scripts/G_masks.py` (mask rebuild) | `eb394b3fea3b0c4cbfb1093da6c9e9f895751ceb4a56c90a647932a8a910eee0` |
| `scripts/G_step1.py` (mask loader, stress groups) | `3276feb66da553e2b40a26dd3d9b52638875a462669dd054056e0ee603b60338` |
| `cache/G_masks_A.npz` | `1eb65fd0…f66d` |
| `cache/G_masks_B.npz` | `95161b66…2b4d` |
| `cache/G_masks_C.npz` | `3a61913e…8bc8d3f` |
| `cache/G_masks_D.npz` | `77030da7…c44499` |
| `cache/G_masks_E.npz` | `e9285d91…3eeae` |
| `cache/G_masks_F.npz` | `ec368fb6…3f58b2f` |
| `cache/G_light.parquet` | `93f398ce…43dc8` |

A dry run of `G_test.py` with `G_DRYRUN=1` applies exactly the same rules to **Validation**
(`results/G/test_verdicts_dryrun_validation.csv`). It shows the rules can be passed, and gives a
Validation reference for each verdict.

## Common settings (all finalists)

- Masks are rebuilt by `G_masks.py` from each owning agent's own code, unchanged. No model is refit:
  - E F1 uses the frozen `models/E_lgb_nosize.pkl`. Its predictions-file mask was checked against the pkl: 100% agreement on all 2017+ rows.
  - C F3 uses the frozen `results/C/F3_lgb_frozen.txt` through `C_freeze.build_masks()`.
- The harness is unchanged: decision at the close, entry at the next open, 0.2% round-trip cost,
  20-day per-stock de-duplication, and a uniform 120-day purge.
- **Test** = 2021-07-01 → end of data (prices end 2026-10-20). So the 60-day outcomes end around 2026-07 and
  the 120-day outcomes around 2026-04.
- **Primary horizon is 60 trading days.** 120 days is secondary: the primary metric at 120 days must have the same sign.
- **Yardsticks** (`G_common.py`):
  - `alpha_dd`: return minus the mean of all stocks in the same calendar year and the same 252-day drawdown bucket. This is the program bar.
  - `alpha_sd`: return minus the mean of all stocks on the same **date** in the same drawdown bucket. This is pure stock selection.
  - `timing` = `alpha_dd − alpha_sd`.
  - `ex_spy`: net return minus SPY's return.
  - `spy_fair`: SPY's forward return on the signal date minus SPY's mean forward return over all days of the split. This is the survivorship-free market-timing part.
  - t-statistics are Newey-West on the monthly means, as in `bt`.
- **"Primary passes"** = the signal-weighted mean has the predicted sign **and** the monthly NW t is at least 2 in the predicted direction.
- **Verdicts**, applied mechanically by `G_test.py`:
  - **Survives** = the primary passes, **every** secondary condition holds, **and** there is enough independent evidence.
  - **Weak** = the sign is right, but t < 2, or a secondary condition fails, or the evidence is too thin.
  - **Rejected** = the sign is wrong (mean or t on the wrong side of 0).
  - **Untestable** = no signals.
- **Enough evidence** = at least 6 signal months, **and** either at least 4 separate episodes (signal dates more than 20 trading days apart) or at least 24 signal months. For D1 (ETF), at least 4 GREEN episodes.
- **Multiple-testing tier:** Holm–Bonferroni over the K = 15 primary one-sided p-values (normal approximation to t), at family α = 0.05. It is reported as `holm_pass`. The B family members F2 and F3 are reported but are not separate tests.
- **Survivorship secondaries:**
  - timing rules: `alpha_dd` > 0 after dropping rows with `dd_252 ≤ −0.5`, **and** `spy_fair` > 0;
  - selection rules: `alpha_sd` > 0 among stocks listed by 2002, **and** among the top half by 20-day dollar volume that day;
  - WAIT rule: `alpha_dd` < 0 after dropping rows with `dd_252 ≤ −0.5`.

## The preregistered set (exact definitions; code in parentheses)

| Test | Definition (close of t, buy next open) | Kind | Primary (60d) | Secondary conditions |
|---|---|---|---|---|
| **D1_GREEN_ETF** | GREEN day = not RED and `breadth_ad_10 < −0.20`; RED = `spy_days_below_200 > 60` (`D_final.light`) | timing, ETF (no survivorship) | SPY forward return (next open → close t+60) on GREEN days minus the all-days mean of Test; NW t (lags 60) ≥ 2 | QQQ, IWM and the 9-sector average are also > 0; SPY at 120d > 0; at least 4 episodes |
| **D2_V1_GREEN** | V1 (`dd_60 ≤ −0.15`, previous row `> −0.15`) on GREEN days | timing | `alpha_dd` > 0, t ≥ 2 | 120d > 0; `spy_fair` > 0; ex-dd50 > 0; `alpha_dd` > V1 on YELLOW days |
| **D2_V2_GREEN** | V2 (`rsi_2 < 10` & `dd_60 < −0.10`) on GREEN days | timing | `alpha_dd` > 0, t ≥ 2 | as D2_V1 (vs V2 YELLOW) |
| **D3_RED** | V1 on RED days | caution (expect < 0) | `alpha_dd` < 0, t ≤ −2 | 120d < 0; V2 on RED `alpha_dd` < 0; SPY RED diff at 60d < 0 |
| **A_F1** | `dd_60 ≤ −0.10` & `rsi_2 < 5` & `A_vrel_max5 < 1.5` & `breadth_a50 < 0.25` (`A_finalists.masks`) | timing | `alpha_dd` > 0, t ≥ 2 | 120d; `spy_fair` > 0; ex-dd50 > 0; `alpha_dd` > every dipped stock in a washout (`dd_60 ≤ −0.10` & `breadth_a50 < 0.25`) |
| **A_F2** | `dd_60 ≤ −0.10` & `rsi_2[t−3] < 5` & `A_lo_age20 ≥ 3` & `breadth_a50 < 0.25` | timing (+ selection claim) | `alpha_dd` > 0, t ≥ 2 | 120d; `spy_fair` > 0; ex-dd50 > 0; `alpha_sd` > 0 |
| **A_F3** | `dd_60 ≤ −0.10` & `rsi_2 < 5` & `A_vrel_max5 < 1.5` & `vix_pct_252 ≥ 0.90` | timing | `alpha_dd` > 0, t ≥ 2 | 120d; `spy_fair` > 0; ex-dd50 > 0 |
| **B_F1** (family test) | `dd_252 ≤ −0.15` & `dist_sma50_atr < 0` & `dd_20 ≤ −0.08` & `downvol_chg_20 < −0.3` (`B_robust.finalist_masks`) | selection | `alpha_sd` > 0, t ≥ 2 | 120d; `alpha_dd` > 0; listed-2002 > 0; liquid > 0; `alpha_sd` > the loud-selling control (`downvol_chg_20 > 0.2`) |
| B_F2, B_F3 (reported) | B's tight / broad versions | selection | same rules | not separate tests |
| **B_CONFIRMATION_PENALTY** | B's H17 entry models on the same drawdown episodes (`cache/B_h17_masks.npz`) | claim | the mean (over C_STRUCT, D_SMA50, D_BRK50) of the monthly-mean `alpha_dd`_60 is < 0 | each of the three is below the mean of the two early volume models (E_QUIET, E_CLUES2) |
| **C_F1** | `spy_dd_252 ≤ −0.10` & cross-sectional pct rank of `ret_252` ≥ 0.8 (`C_freeze.build_masks`) | selection | `alpha_sd` > 0, t ≥ 2 | 120d; `alpha_dd` > 0; listed-2002; liquid; `alpha_dd` > "any stock while SPY ≤ −10%" |
| **C_F2** | first close with `dd_60 ≤ −0.15` & sector 60d return ≥ −0.02 & `spy_dd_252 > −0.05` | selection | `alpha_sd` > 0, t ≥ 2 | 120d; `alpha_dd` > 0; listed-2002; liquid |
| **C_F3** | C's RS-bottom universe & frozen LightGBM score ≥ 0.07815925 | timing (C: "a market-timing model") | `alpha_dd` > 0, t ≥ 2 | 120d; `spy_fair` > 0; ex-dd50; `alpha_dd` > "any stock while SPY ≤ −10%" |
| **E_F1** | bottom candidate (`dd_60 ≤ −0.10` or `dd_252 ≤ −0.15`) & frozen `E_lgb_nosize` prediction in the top 5% of that day's candidates (pct rank > 0.95), on days with ≥ 20 candidates | selection | `alpha_sd` > 0, t ≥ 2 | 120d; `alpha_dd` > 0; listed-2002; liquid |
| **E_F2** | bottom candidate & `rally_252low > 1.0` | selection | `alpha_sd` > 0, t ≥ 2 | 120d; `alpha_dd` > 0; listed-2002; liquid |
| **F_WINNER_BROAD** | `ret_1 ≤ −0.05` & (sector ETF 1-day ≤ −1% or SPY 1-day ≤ −1%) & pct rank of `ret_252` ≥ 0.70 (`F_final.finalists`) | selection | `alpha_sd` > 0, t ≥ 2 | 120d; `alpha_dd` > 0; listed-2002; liquid; `alpha_dd` **and** `alpha_sd` > the control `rs252_pct ≥ 0.7 & ret_1 ≤ −0.03` |
| **F_PANIC_W5** | 5 rows after a shock day with `ret_1 ≤ −0.05`, `vol_z50 ≥ 2`, and ≥ 10% of stocks having `ret_1 ≤ −0.04` | timing | `alpha_dd` > 0, t ≥ 2 | 120d; `spy_fair` > 0; ex-dd50 > 0 |
| **F_GAP_WAIT** | idiosyncratic gap-down: `gap ≤ −0.03`, `gap/σ ≤ −2.5`, `vol_z50 ≥ 2`, `ret_1 ≤ −0.03`, sector & SPY 1-day > −1%, stock − sector ≤ −4% | WAIT (expect < 0) | `alpha_dd` < 0, t ≤ −2 | 120d < 0; `alpha_sd` < 0; ex-dd50 < 0 |

The following are reported for context only: buy-every-day equivalents, V1/V2 on all and YELLOW days, the
owners' controls, and "any stock on GREEN days".

**Known in advance from feature-only counts (Test):**
- D1 GREEN: 74 days in 14 episodes, including 2021-09 and 2021-12; 2022-01, -02, -05, -06, -08, -09, -10 and -12; 2023-02, -03 and -08 to -10; 2024-04 and 2024-12; 2025-04; 2026-03; and 2026-09, which has no 60-day outcome.
- RED: 40 days in only 2 episodes (2022-07/08 and 2022-11), so **D3 cannot reach "Survives"** (too few episodes).
- C_F1: 3 episodes, so it is capped at Weak.
- Washout rules (A_F1, A_F2): about 9 episodes each.

## Steps 4–5 plans (fixed now; Train/Validation only, never Test)

- **Multiple testing:**
  1. Bonferroni/Holm and a Šidák "expected maximum t" bound over all logged variants (registry: 596 rows, and the sum of `variants_tried` is about 984).
  2. A block-bootstrap Romano–Wolf StepM / White Reality Check on the Validation monthly `alpha_dd` (and `alpha_sd`) series of every variant I can rebuild exactly: all finalists, their controls, the B H17 models, and the vehicle × light states. Circular blocks of 3 months, 2,000 draws.
  3. The limits of both are stated in the report.
- **Overlooked checks** (pre-stated, Train/Validation only; logged to `registry.csv` as agent G):
  1. **Light + selection:** within GREEN days, do E F1, B F1 or A F2 beat GREEN V1/V2 and "any dipped stock on GREEN days" on `alpha_dd` **and** `alpha_sd`? Does selection add anything beyond the light?
  2. **Bottom types by regime:** `alpha_sd` and `alpha_dd` of A (capitulation: A_F1), B (accumulation: B_F1) and C/E/F (relative strength: C_F1, E_F2, F_WINNER_BROAD), by SPY above/below its 200-day average and by GREEN/YELLOW.
  3. **DCA vs lump sum around GREEN:** SPY bought all at once at the first GREEN day of an episode, against equal tranches over the next 5/10/20 days and against waiting 10 days. 60- and 120-day returns from the first GREEN day, per episode.
  4. **Graded light:** SPY 60-day forward return by `breadth_ad_10` bucket (the monotonicity D claims), with episode counts.
