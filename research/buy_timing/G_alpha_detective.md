# G: Alpha Detective report: what survives the sealed Test?

*Agent G (independent Alpha Detective), 2026-12-13. Research only: no production file was changed and nothing was committed.
I did not build any of the ideas tested here.*

- **Test was run once**, for a preregistered set, at 16:07–16:09 UTC. `test_log.csv` holds 80 logged calls from that one
  run, plus one entry for a post-hoc concentration diagnostic that changed no definition.
- **Preregistration:** `G_preregistration.md`, written at 16:07 UTC before the run, with sha256 hashes of the frozen code.
- **Scripts:** `scripts/G_*.py`. **Tables:** `results/G/*.csv`.

---

## 1. Plain-English summary

**What was asked.** Six teams looked for moments when buying a stock (or the market) gives better returns over the
next 2–6 months than buying at an ordinary moment. Each team proposed up to three "finalists". My job was to re-check
those finalists skeptically and then open the sealed **Test** period (July 2021 → 2026) exactly once. Nobody had looked at
that period before.

**The short answer.**

1. **One idea is solid, but it is a market-timing idea, not a stock-picking idea, and it is modest:**
   *buy the market after a broad selling washout.* The washout is D's "GREEN" light: over the last two weeks, about 20% more
   stocks fell than rose each day.
   - In all three periods the S&P 500 ETF (SPY) did better over the next 60 trading days after GREEN days than after an
     average day: **+3.2 points (Train), +8.2 (Validation), +2.2 (Test)**.
   - The average of the nine sector ETFs did the same: **+3.4 / +8.1 / +2.9**.
   - There were 35, 7 and 14 separate washout episodes.
   - On its own, Test is only borderline for SPY (t 1.6; the sector average gives t 3.3). So by my pre-set rule it is
     "Weak" on Test, but it is the one result that points the same way in every period on survivorship-free ETFs.
   - The A-team finalist **A_F2** ("an oversold stock, three days after its low, during a market washout") passed even the strictest
     multiple-testing bar on Test: +9.0% beyond depth-matched stocks, t 4.3. But almost all of that is the same
     *market* timing. On the same day, it beat equally beaten-down stocks by only +0.4%.
2. **Stock-picking signals passed on paper but are not trustworthy in this data.**
   - E's model (F1), E's "pullback in a big winner" (F2) and F's "winner hit in a broad sell-off" all beat equally deep stocks on the same date in
     Test (+3.5%, +9.7%, +4.9% at 60 days).
   - But the gains come from a handful of 2023–26 high-flyers (CVNA, SMCI, LITE, OKLO, APP, HOOD, MU). The typical (median) trade gained about zero,
     and in 2021–22 the gain was about zero.
   - Our stock list is **today's** S&P 500. Many of those names were *added to the index because of* the very rallies these rules
     bought into. So we cannot tell skill from survivorship (hindsight in who is in the list).
3. **Everything else failed or is weak on Test.** That includes:
   - A_F1 (the volume filter stopped helping);
   - A_F3 (the VIX version);
   - B's quiet decline (+0.9%, t 0.8);
   - all three C finalists (C_F3 rejected);
   - F_PANIC_W5 (t 0.3);
   - D's RED "bear market" caution flag: only 2 episodes in Test, and its sign is mixed.

   Two "avoid" claims kept their direction in all three periods but are small and not significant on Test:
   - F's "don't buy right after a stock-specific gap-down" (−2.2%, t −1.5);
   - B's "waiting for confirmation costs you" (a small negative of about −0.5% to −1%).
4. **Multiple testing.** The teams tried about 984 variants. Once you account for that, **nothing chosen on Validation is
   statistically convincing on Validation alone.**
   - On the parts of the search I could rebuild (72 variants), no finalist's Validation result has a Romano–Wolf
     adjusted p below 0.05.
   - Test is the real check. Under a Holm correction across the 16 preregistered Test questions, three pass:
     A_F2, E_F2 and F_WINNER_BROAD. For the reasons above, I trust only the market-timing part of A_F2.

**Recommendation.** The only thing worth showing in the app is an **information-only "broad washout" market indicator**,
the GREEN state, framed as "historically a better-than-average time to add to *index/sector* holdings; expect further
drops first". It should cast no vote in the rating and make no stock-level claim. Nothing else is strong enough.

### Words used
- **Train / Validation / Test:**
  - Train is 2001-10 → 2016: teams built ideas here.
  - Validation is 2017 → 2021-06: teams picked finalists here.
  - Test is 2021-07 → 2026-10: sealed until this report.
- **alpha** (`alpha`): our return minus a random entry in the same stock in the same calendar year.
- **alpha_dd** (the program bar): our return minus the average return of *all* stocks in the same calendar year whose
  drawdown from their 1-year high was in the same depth bucket. Known flaw: in a year with a crash, any signal that fires
  after the fall gets free credit, because the year's average includes the pre-crash days. That free credit is market timing,
  and some of it is an artefact.
- **alpha_sd** ("same date, same depth"): our return minus the average of all stocks on the **same day** in the same depth
  bucket. It measures pure stock picking, and market timing cannot help it.
- **timing** = alpha_dd − alpha_sd: the part of alpha_dd that comes only from *which day* you bought.
- **spy_fair**: SPY's return over the same window minus SPY's average over all days of the period. This is market timing measured
  on an ETF, so it has no survivorship bias and no calendar-year artefact.
- **Survivorship bias:** the stock list contains only companies that are in the S&P 500 *today*. Firms that collapsed and
  left the index are missing, and firms that soared into it are present. Both make "buy the dip" and "buy the winner" look
  better than they were in real time.
- **t (t-statistic):** how many standard errors an average is from zero. About 2 means "unlikely to be luck *if this were the
  only thing tried*". With few months of data it overstates precision.
- **Episode:** a cluster of signal days. A new episode starts after a gap of more than 20 trading days.
- **Reality Check / Romano–Wolf / Holm:** corrections that raise the bar because many variants were tried.

---

## 2. What I did

1. **Rebuilt every finalist from the owner's own code, unchanged** (`G_masks.py` → `cache/G_masks_*.npz`). No model was refit.
   - E's F1 comes from the frozen model. The predictions file matches `models/E_lgb_nosize.pkl` on 100% of 2017+ rows. Train
     uses E's walk-forward predictions (2009–16).
   - C's F3 comes from its frozen LightGBM.
   - D's light comes from `D_final.light()`.
   - Validation numbers reproduce the owners' reports, e.g. A_F1 +6.2% (t 4.4), F_WINNER +7.36%, D V1-GREEN +3.0/3.2.
2. **One shared yardstick helper**, `scripts/G_common.py`. For any mask it reports alpha, alpha_dd, alpha_sd, timing, ex-SPY and
   spy_fair, plus months, episodes, top-3-month share and the share of positive episodes. Sanity check: buying every stock
   every day gives alpha_dd −0.00 / −0.12%, alpha_sd −0.00 / −0.00% and timing ≈ 0 at 60 days (Train / Validation).
3. **Step 1: re-scored** all finalists on Train and Validation at 20/60/120 days with stress subsets and regime splits
   (`results/G/step1_trainval.csv`, `step1_etf_green.csv`).
4. **Step 2: preregistered** definitions and pass rules (`G_preregistration.md`), and dry-ran the exact Test script on
   Validation (`test_verdicts_dryrun_validation.csv`).
5. **Step 3: ran Test once** (`G_test.py` → `results/G/test_*.csv`).
6. **Step 4: multiple testing** (`G_mt.py` → `results/G/mt_*.csv`).
7. **Step 5: four pre-stated "overlooked" checks**, on Train and Validation only (`G_overlooked.py` → `results/G/over_*.csv`).
8. **Registry:** rows `G_check*`, `G_mt_sweep_recreations` (30 sweep re-creations) and `G_test_prereg_set`.

---

## 3. Step 1: what Train and Validation already said (60 days)

Each cell shows alpha_dd / alpha_sd / timing, in %. The t-statistics are on the monthly series.

| Finalist | Train alpha_dd (t) | Train alpha_sd (t) | Val alpha_dd (t) | Val alpha_sd (t) | Val months / episodes | What the edge really is |
|---|---|---|---|---|---|---|
| D V1 on GREEN | +3.7 (2.2) | −0.3 | +3.2 (3.4) | +0.5 | 9 / 7 | timing only |
| D V2 on GREEN | +4.2 (1.6) | +0.2 | +1.2 (2.0) | −0.0 | 9 / 7 | timing only |
| A_F1 | +5.3 (3.5) | +0.1 (0.3) | +6.2 (4.4) | +1.1 (2.3) | 9 / 5 | timing; 80% of Validation signals in 3 months |
| A_F2 | +5.8 (5.4) | +1.3 (2.6) | +8.0 (4.9) | +1.5 (3.8) | 10 / 5 | timing, plus a little selection |
| A_F3 | +4.1 (2.8) | +0.3 | +2.4 (1.1) | +0.6 | 15 / 6 | timing; weak in Validation |
| B_F1 | +1.8 (1.7) | +1.0 (2.4) | +2.2 (1.0) | +1.0 (2.9) | 49 / – | small selection |
| C_F1 | +1.3 (0.9) | 0.0 | +9.2 (11.8\*) | +2.4 (4.5\*) | 8 / 3 | one Validation episode |
| C_F2 | −0.3 | +0.9 (1.8) | −2.2 | +0.8 (1.5) | 42 / 4 | fails the bar |
| C_F3 | +2.7 (1.3) | −0.7 | +6.3 (1.2) | −1.1 | 17 / 8 | timing; negative selection |
| E_F1 | +2.9 (1.9) | +2.4 (3.0) | +2.6 (0.6) | +2.4 (2.4) | 49 / – | selection |
| E_F2 | +1.9 (1.7) | +3.3 (2.5) | +4.0 (1.0) | +4.7 (1.7) | 49 / – | selection (momentum); alpha −4.3% |
| F_WINNER_BROAD | +1.5 (2.6) | +0.9 (2.7) | +7.4 (2.3) | +4.2 (2.8) | 46 / 12 | selection (momentum) |
| F_PANIC_W5 | +1.9 (1.2) | +0.5 | +7.0 (3.0) | +0.7 | 16 / 9 | timing |
| F_GAP_WAIT (want < 0) | −2.0 (−2.5) | −0.9 (−1.8) | −2.6 (−1.6) | −0.2 | 43 / 3 | small drift |

\* About 8 months; the t-statistic is meaningless as precision.

**Red flags found before Test**:

- **Most "timing" finalists add nothing beyond the day they fire.** alpha_sd is about 0 for D's vehicles, A_F1, A_F3, C_F3
  and F_PANIC. Their alpha_dd is the market rebound plus part of the calendar-year artefact. One example: "every stock on a
  GREEN day" already gets alpha_dd +2.4% (Train) / +2.1% (Validation).
- **Episode concentration.** The washout rules have 5–7 Validation episodes, and 60–80% of the signals sit in 3 months
  (Q4 2018 and March 2020).
- **Survivorship is the big problem for selection rules.** Each result is the alpha_sd at 60 days in the subset shown.
  - **Stocks already listed by 2002** (excludes later IPOs, the likeliest "joined the index after a run" names):
    - Validation selection disappears for E_F1 (+2.4 → 0.0), B_F1 (+1.0 → −1.0), A_F1 (+1.1 → −0.2) and
      C_F1 (+2.4 → −0.4).
    - It shrinks for F_WINNER (+4.2 → +0.9) and E_F2 (+4.7 → +1.4).
  - **Large, liquid stocks only:** the selection edge of B (all versions), C_F2 and E_F2 disappears in Train.
  - **Dropping rows with dd_252 ≤ −50%** changes little for anything.
- **B's quiet decline** passes alpha_sd in both splits (t 2.4 / 2.9). However, it fails the large-stock and listed-by-2002 subsets.

---

## 4. Step 3: the Test results (run once)

### 4a. Verdicts (preregistered rules applied mechanically; `results/G/test_verdicts.csv`)

Primary = 60-day alpha_dd for timing rules, 60-day alpha_sd for selection rules, and the SPY excess for D1.

- **Survives** = t ≥ 2, plus all preregistered secondary conditions, plus enough episodes.
- **Holm** = still passes after correcting for the 16 preregistered Test questions. The preregistration text said K = 15;
  the frozen code counted all 16 primary p-values, which is slightly stricter.

| Test | Primary on Test (t) | Months / episodes | Mechanical verdict | Holm | **My verdict** | Why |
|---|---|---|---|---|---|---|
| **D1 GREEN → SPY/ETFs** | SPY +2.2% vs an average day (t 1.6); 9-sector avg +2.9% (t 3.3); QQQ +1.6; IWM +2.8 | 72 days / 14 ep. | Weak | no | **Survives (modest)** | Same sign in all 3 periods on survivorship-free ETFs; 56 episodes in total; graded (§6). Test t on SPY alone < 2. |
| D2 V1 on GREEN | alpha_dd +5.5% (2.0); alpha_sd +0.6; spy_fair +3.0 | 19 / 13 | Survives | no | **Timing only** | The stock-level version adds nothing beyond D1 (alpha_sd ≈ 0); its larger alpha_dd is partly the calendar-year artefact. |
| D2 V2 on GREEN | alpha_dd +3.8% (2.4); alpha_sd −0.5 | 19 / 13 | Survives | no | **Timing only** | Same as above. |
| D3 RED caution | V1 alpha_dd −2.1% (−0.6); SPY −7.0% (t −2.4); 120d V1 +2.3% | 3 / 2 | Weak | no | **Unproven** | 2 episodes (all 2022). Untestable as a rule. |
| A_F1 | alpha_dd +4.4% (1.98); alpha_sd −0.5 (−2.8) | 14 / 8 | Weak | no | **Weak / rejected as a refinement** | Lost to plain "dipped stock in a washout" (+6.0%), so the volume filter did not help. |
| **A_F2** | alpha_dd +9.0% (4.3); alpha_sd +0.4 (1.5); spy_fair +5.3 | 13 / 8 | Survives | **yes** | **Survives as a timing signal** | Beat "dipped stock in a washout" (+6.0) in all 3 periods. The extra is a better *day* (3 days after the low), not a better stock. 61% of Test signals are in 2022. |
| A_F3 | alpha_dd +3.6% (0.1) | 25 / 11 | Weak | no | **Rejected in practice** | t ≈ 0; the VIX version was weak in Validation too. |
| B_F1 quiet decline | alpha_sd +0.9% (0.8); alpha_dd +1.5 | 60 / – | Weak | no | **Weak** | Right sign, too small. The family (F2 +0.8, F3 +0.3) agrees. |
| B confirmation penalty | confirmed/delayed monthly alpha_dd −0.9% on average vs early −0.2% | – | Survives | – | **Weakly confirmed** | Confirmed and delayed entries were again slightly worse, but early entries were not good either. |
| C_F1 | alpha_sd +1.6% (1.9) | 16 / 3 | Weak | no | **Weak** | 3 correction episodes; the Validation edge was 1 episode. |
| C_F2 | alpha_sd +0.5% (1.8); alpha_dd −1.2 | 49 / 4 | Weak | no | **Weak** | Fails the bar again. |
| C_F3 | alpha_dd +2.6% (t −0.6) | 19 / 8 | Rejected | no | **Rejected** | |
| E_F1 | alpha_sd +3.5% (2.6); alpha_dd +4.0 | 61 / – | Survives | no | **Unreliable (survivorship)** | Median trade −0.2%; 5 tickers give 40% of the gain; ≈ 0 in 2021–22. |
| E_F2 | alpha_sd +9.7% (3.1); 120d +22.5% | 61 / – | Survives | **yes** | **Unreliable (survivorship / momentum era)** | Top 5 tickers (CVNA, OKLO, SMCI, LITE, APP) give 35% of the gain; 2022 −1.1%; a stock-picking rule, not timing (alpha −3.6%). |
| F_WINNER_BROAD | alpha_sd +4.9% (3.0); its control +2.6% (3.2) | 61 / 3 | Survives | **yes** | **Unreliable (survivorship / momentum era)** | Beat its control by +2.3 points. Plain 12-month winners on any day earned alpha_sd +1.5% (t 3.4) in Test, so Test was a momentum era. Median trade +0.9%. |
| F_PANIC_W5 | alpha_dd +3.5% (0.3) | 29 / 16 | Weak | no | **Rejected in practice** | t ≈ 0 with 16 episodes. |
| F_GAP_WAIT (want < 0) | alpha_dd −2.2% (−1.5); 120d −3.4% | 61 / 4 | Weak | no | **Weak but consistent** | Same sign and size in all 3 periods: −2.0 / −2.6 / −2.2. |

### 4b. Test tables, 60 days (`results/G/test_yardsticks.csv`; 20 and 120 days are in the file)

| Rule | n | months | ep. | top-3-mo share | mean ret | alpha | alpha_dd (t) | alpha_sd (t) | timing | ex SPY | spy_fair (t) | hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D V1 GREEN | 1104 | 19 | 13 | 39% | +8.1 | +6.3 | +5.5 (2.0) | +0.6 (−0.1) | +4.9 | +2.0 | +3.0 (1.8) | 70% |
| D V2 GREEN | 3848 | 19 | 13 | 27% | +7.0 | +6.0 | +3.8 (2.4) | −0.5 (−1.0) | +4.3 | +0.6 | +3.3 (1.8) | 66% |
| Any stock on GREEN | 8494 | 17 | 15 | 18% | +5.6 | +3.0 | +2.7 (2.7) | 0.0 | +2.7 | −0.1 | +2.5 (1.3) | 61% |
| D V1 RED | 197 | 3 | 2 | 100% | −0.8 | +0.9 | −2.1 (−0.6) | −1.1 | −1.1 | +1.9 | −5.9 (−4.8) | 50% |
| A_F1 | 1884 | 14 | 8 | 45% | +7.2 | +6.2 | +4.4 (2.0) | −0.5 (−2.8) | +4.9 | +1.6 | +2.5 (1.2) | 68% |
| A_F2 | 740 | 13 | 8 | 59% | +11.7 | +11.1 | +9.0 (4.3) | +0.4 (1.5) | +8.6 | +3.3 | +5.3 (1.1) | 78% |
| A_F3 | 2125 | 25 | 11 | 40% | +6.4 | +5.4 | +3.6 (0.1) | −0.4 (−1.6) | +4.1 | +1.2 | +2.1 (0.8) | 63% |
| Dipped stock in washout (A control) | 4678 | 14 | 8 | 29% | +9.1 | +7.5 | +6.0 (2.7) | +0.2 (1.5) | +5.8 | +1.9 | +4.0 (0.9) | 69% |
| B_F1 | 1765 | 60 | 2 | 23% | +5.8 | +3.7 | +1.5 (0.3) | +0.9 (0.8) | +0.6 | +2.1 | +0.5 (0.5) | 57% |
| C_F1 | 1900 | 16 | 3 | 21% | +3.1 | −0.9 | +2.7 (1.8) | +1.6 (1.9) | +1.1 | +0.3 | −0.4 (−0.3) | 55% |
| C_F2 | 2415 | 49 | 4 | 13% | +4.0 | +0.5 | −1.2 (−0.3) | +0.5 (1.8) | −1.8 | +1.0 | −0.2 | 54% |
| C_F3 | 609 | 19 | 8 | 54% | +4.4 | +3.3 | +2.6 (−0.6) | −0.7 (−2.3) | +3.3 | −1.9 | +3.1 (0.2) | 62% |
| E_F1 | 2194 | 61 | – | 11% | +8.8 | +2.1 | +4.0 (1.6) | +3.5 (2.6) | +0.5 | +4.7 | +1.0 (0.2) | 59% |
| E_F2 | 943 | 61 | – | 14% | +14.2 | −3.6 | +9.3 (2.7) | +9.7 (3.1) | −0.4 | +10.2 | +0.8 (0.5) | 60% |
| F_WINNER_BROAD | 1353 | 61 | 3 | 17% | +9.0 | −1.8 | +5.8 (2.4) | +4.9 (3.0) | +0.9 | +4.2 | +1.6 (0.7) | 59% |
| F control rs≥0.7 & ret_1≤−3% | 4355 | 61 | – | 9% | +5.8 | −2.5 | +2.9 (2.1) | +2.6 (3.2) | +0.3 | +2.2 | +0.5 | 57% |
| F_PANIC_W5 | 673 | 29 | 16 | 42% | +7.6 | +5.4 | +3.5 (0.3) | −0.3 (−1.3) | +3.7 | +0.8 | +3.6 (0.5) | 67% |
| F_GAP_WAIT | 910 | 61 | 4 | 12% | +2.6 | +1.4 | −2.2 (−1.5) | −0.8 (−0.7) | −1.4 | −0.6 | +0.1 | 54% |

**D1 on ETFs (Test, 60 days, return on GREEN days minus the Test all-days mean):**

| | Result |
|---|---|
| SPY | +2.2 (t 1.6) |
| QQQ | +1.6 (0.7) |
| IWM | +2.8 (1.5) |
| 9-sector average | +2.9 (3.3) |
| Sectors at 60 days | all 9 positive: XLV +3.9 (3.0), XLP +2.8 (2.8), XLB +3.8 (2.4), XLU +3.8 (2.2), XLI +3.6 (2.0), XLF +3.2, XLK +2.3, XLE +1.5, XLY +0.9 |
| Sectors at 120 days | XLY −0.6 and XLE −0.1 turn slightly negative |
| SPY at 120 days | +1.7 (0.9) |

**RED on ETFs:** SPY −7.0 (t −2.4), from 40 days in 2 episodes, both in 2022.

### 4c. Same finalist, three periods (primary metric at 60 days, t in brackets)

| Finalist | Train | Validation | Test |
|---|---|---|---|
| D1 SPY on GREEN vs an average day | +3.2 (3.4) | +8.2 (2.9) | +2.2 (1.6) |
| D1 9-sector average | +3.4 (3.6) | +8.1 (2.8) | +2.9 (3.3) |
| A_F2 alpha_dd | +5.8 (5.4) | +8.0 (4.9) | +9.0 (4.3) |
| A_F2 alpha_sd (stock picking) | +1.3 (2.6) | +1.5 (3.8) | +0.4 (1.5) |
| A_F1 alpha_dd | +5.3 (3.5) | +6.2 (4.4) | +4.4 (2.0) |
| B_F1 alpha_sd | +1.0 (2.4) | +1.0 (2.9) | +0.9 (0.8) |
| E_F1 alpha_sd | +2.4 (3.0) | +2.4 (2.4) | +3.5 (2.6) |
| E_F2 alpha_sd | +3.3 (2.5) | +4.7 (1.7) | +9.7 (3.1) |
| F_WINNER alpha_sd | +0.9 (2.7) | +4.2 (2.8) | +4.9 (3.0) |
| F_GAP_WAIT alpha_dd | −2.0 (−2.5) | −2.6 (−1.6) | −2.2 (−1.5) |

### 4d. Post-hoc concentration diagnostic on Test

This is descriptive only; no definition was changed. It looks at alpha_sd at 60 days.

| Rule | Mean | Median | Share of the gain from the top 5 tickers | Mean without them | 2021 / 2022 / 2023 / 2024 / 2025 / 2026 |
|---|---|---|---|---|---|
| E_F2 | +9.7 | +2.5 | 35% (CVNA, OKLO, SMCI, LITE, APP) | +7.3 | +2.6 / −1.1 / +16.9 / +8.0 / +11.7 / +13.3 |
| F_WINNER_BROAD | +4.9 | +0.9 | 30% (LITE, CVNA, MU, MRNA, HOOD) | +3.6 | +0.3 / +1.0 / +7.3 / +3.1 / +7.9 / +8.5 |
| E_F1 | +3.5 | −0.2 | 40% (CVNA, SMCI, OKLO, LITE, MU) | +2.3 | +0.2 / −0.7 / +6.2 / +2.9 / +4.1 / +8.9 |
| A_F2 | +0.4 | −0.2 | >100% (SNDK, COIN, SMCI, …) | −0.2 | most signals in 2022 (454 of 740) |

The selection "wins" on Test are right-tail bets on the 2023–26 momentum boom. Several of the top names entered the
S&P 500 during or after that boom. Because we only have today's members, those stocks are in our list precisely
*because* they went up. That is inclusion (survivorship) bias, and with this data we cannot separate it from skill. The
"listed by 2002" and "large, liquid" subsets did stay positive in Test, so it is not *only* recent IPOs. But a universe
chosen in 2026 still favours whoever rallied in 2023–25.

---

## 5. Step 4: multiple testing

**How many tries.** The registry has 596 rows from A–F, covering about **984 variants** (sum of `variants_tried`), plus many descriptive views.
Of the 587 logged Validation t-values, **33% have |t| ≥ 2 and 11% have t ≥ 3**. Under pure chance the share with |t| ≥ 2 would be
about 5%. The excess partly reflects real market-timing effects that many variants share (all washout rules are the same
few months), and partly overstated t-statistics from few-month samples.

**(a) Bonferroni / small-sample bound across all 984 variants** (`results/G/mt_registry_bounds.csv`).

The one-sided Bonferroni bar is p < 0.05 / 984, i.e. z ≈ 3.9. The expected maximum |t| of 984 independent tries is about 3.7.

| Measure | Finalists that clear the bar |
|---|---|
| Normal p-values | A_F1 (t 4.4), A_F2 (4.9) and C_F1 (4.5) |
| Student-t with degrees of freedom = signal months − 1 (they rest on 8–10 months) | **none**; A_F2 is the best, at p 0.0004 |

Even with a generous effective number of independent tests of 100, only A_F2 passes.

**(b) Romano–Wolf StepM / White Reality Check by circular block bootstrap** (`results/G/mt_stepm.csv`).

- Each variant becomes a calendar-time monthly alpha series: its mean alpha in months with signals, 0 in months without
  (no position, no alpha).
- The universe is 72 variants I could rebuild exactly: all finalists, their controls, the B H17 entry models, the D vehicle × light
  states, and 30 one-dimensional parameter sweeps of the finalists.
- Blocks of 3 months, 2000 draws.

| Finalist | Train alpha_dd p_RW | Train alpha_sd p_RW | **Validation alpha_dd p_RW** | **Validation alpha_sd p_RW** |
|---|---|---|---|---|
| A_F2 | **0.007** | 0.35 | 0.49 | 0.86 |
| A_F1 | 0.09 | 1.0 | 0.34 | 0.63 |
| D V1 GREEN | 0.21 | 1.0 | 0.57 | 0.32 |
| B_F1 | 0.34 | 0.24 | 0.66 | 0.09 |
| C_F1 | 0.54 | 1.0 | 0.17 | 0.21 |
| E_F1 | 0.33 | **0.041** | 0.84 | 0.22 |
| E_F2 | 0.27 | **0.042** | 0.71 | 0.36 |
| F_WINNER_BROAD | 0.09 | 0.12 | 0.17 | 0.11 |
| F_PANIC_W5 | 0.62 | 0.99 | 0.50 | 0.63 |

- **On Validation, no finalist has an adjusted p below 0.05 on either yardstick.** The best variant overall is an F sweep
  (drop ≥ 8%) at p 0.049 on alpha_dd. The Reality Check p-value of the single best variant is about 0.05. That is
  exactly what a search over this many correlated variants can produce by chance.
- In calendar time, the rare washout rules look much weaker (A_F1 Validation t 2.0 instead of the 4.4 per signal-month), because
  they are idle in 40 of 49 months.

**(c) Test as the independent check.** Holm over the 16 preregistered Test questions passes **A_F2** (p < 0.0001), **E_F2**
(p 0.001) and **F_WINNER_BROAD** (p 0.0013). For E_F2 and F_WINNER_BROAD, the survivorship and momentum-era problem in §4d
undercuts what that significance means.

**Limits of these corrections.**
- The bootstrap universe covers only the rebuildable part of the search (72 of about 984 variants). It therefore *understates*
  the correction for the full program.
- Bonferroni over 984 *overstates* it, because the variants are strongly correlated.
- The truth lies between, and neither changes the conclusion.
- None of the methods fixes survivorship. That is a data problem, not a statistics problem.

---

## 6. Step 5: what everyone overlooked (Train and Validation only)

**1. Light + stock selection** (`over_1_light_plus_selection.csv`, 60 days, alpha_dd / alpha_sd).

| Inside GREEN days | Train | Validation |
|---|---|---|
| Any dipped stock (E's candidates) | +3.6 / 0.0 | +1.9 / +0.1 |
| D's V2 vehicle | +4.2 / +0.2 | +1.2 / −0.0 |
| **E_F1 top 5%** | +4.3 / **+1.3 (t 3.1)** | +7.8 / **+2.5 (t 2.9)** |
| B_F1 quiet decline | +7.1 / +1.0 (0.4) | +7.7 / +0.8 (2.9) |
| A_F2 | +3.6 / +0.8 (1.7) | +12.0 / +2.4 (2.9) |

D's own vehicles add nothing to the light, so the light is doing all the work. A selection rank on top adds about 1–2.5% of
same-day stock picking in both periods. But E_F1 adds about the same outside GREEN days (YELLOW: +1.6 / +2.7), so the gain
is additive, not a special washout interaction. It also carries the same survivorship caveat as §4d. **Conclusion:** the
light should be used at the market/ETF level. Stock picking within a washout is not proven beyond survivorship.

**2. Do the three bottom types differ by regime?** (`over_2_types_by_regime.csv`, 60 days)

- **Capitulation (A):** works only when SPY is below its 200-day average. Train alpha_dd: +6.1 below vs −0.8 above.
  Its value is almost all timing.
- **Accumulation (B):** its small stock-picking edge lives in *calm* markets. alpha_sd with SPY above its 200-day average:
  +1.5 Train / +2.1 Validation. With SPY below: +0.6 / −0.5.
- **Relative strength / momentum (E_F2, F_WINNER):** stock picking in both regimes, but **all types lose on alpha_dd in
  entrenched bears (RED)**: A −, B −3.1, C −3.7, E_F2 −5.1, F −3.3 in Train. The exception is the E model (+8.9), which rests on 2
  episodes.

These are different animals:
- capitulation is a stress-timing trade;
- accumulation is a calm-market stock pick;
- momentum is a stock pick that fails in deep bears.

They should not be blended into one "bottom score".

**3. DCA vs lump sum on GREEN** (SPY; `over_3_*.csv`; 35 Train and 7 Validation episodes).

Here "DCA" (dollar-cost averaging) means buying in equal slices over several days instead of all at once (lump sum).

| Change vs buying everything at the next open (60 days) | Train | Validation |
|---|---|---|
| Spread over 5 days | −0.5 points (better in 26% of episodes) | −0.4 |
| Spread over 10 days | −0.6 | −0.35 |
| Spread over 20 days | −0.8 | 0.0 |
| Wait 10 days | −0.7 (better in 40%) | +1.0 |

Lump sum is slightly better on average. Spreading over 1–4 weeks costs only about half a point, so it is a cheap way to
handle the large interim drops (GREEN-day MAE −9% to −20% on stocks). Either is fine; waiting for the "all-clear" is not
better.

**4. Graded light** (SPY 60-day return minus all days, by `breadth_ad_10`).

| breadth_ad_10 | Train (episodes) | Validation (episodes) |
|---|---|---|
| < −0.30 | +4.6 (16) | +8.0 (3) |
| −0.30 … −0.20 | +2.2 (41) | +7.7 (7) |
| −0.20 … −0.10 | +0.2 (55) | +0.9 (14) |
| ≥ −0.10 | ≈ −1 to +1 | ≈ −0.8 to +1.4 |

The effect lives in the tail below −0.20. It is roughly monotone, and only extreme washouts matter.

---

## 7. Per-finalist verdict (one line each)

| Owner | Finalist | Verdict | Reason |
|---|---|---|---|
| D | GREEN washout → SPY / sector ETFs | **Survives (modest)** | Same direction in 3 periods, survivorship-free; Test SPY t 1.6, sectors t 3.3 |
| D | Bottom vehicles on GREEN | Survives only as timing | alpha_sd ≈ 0; nothing beyond the ETF version |
| D | RED caution | Unproven | 2 Test episodes; Validation had none |
| A | A_F1 | Weak | Test t 2.0, but lost to its own control; the volume filter added nothing |
| A | **A_F2** | **Survives as timing** | Holm-significant on Test; the edge is *which day* in a washout, not which stock |
| A | A_F3 | Rejected | Test t ≈ 0 |
| B | Quiet decline (F1–F3) | Weak | Test alpha_sd +0.3 to +0.9, t < 1.1; vanishes in large stocks in Train |
| B | Confirmation penalty | Weakly confirmed | Confirmed and delayed entries are slightly negative in all 3 periods; small |
| C | F1, F2 | Weak | Few episodes / fails the bar |
| C | F3 | Rejected | |
| E | F1 model | Mechanically survives; **not trusted** | Median ≈ 0, right-tail tickers, momentum era, survivor universe |
| E | F2 winner pullback | Mechanically survives (Holm); **not trusted** | Same issues, more extreme |
| F | WINNER_BROAD | Mechanically survives (Holm); **not trusted** | Same; beats its momentum control by +2.3 |
| F | PANIC_W5 | Rejected | Test t 0.3 with 16 episodes |
| F | GAP_WAIT | Weak but consistent | −2.0 / −2.6 / −2.2 across periods; Test t −1.5 |

---

## 8. Recommendation for the app

**Show, as information only (no vote in the rating, same status as GEX and the stress card):**

- **"Broad selling washout" market indicator.** GREEN = `breadth_ad_10 < −0.20` (2-week net decliners ≥ 20% of stocks),
  unless SPY has been below its 200-day average for more than 60 days.
- Suggested wording: *"Broad washout: in 2001–2026, the S&P 500 and sector ETFs returned on average about 2–8 points more
  over the next 3 months than after a typical day (56 episodes). This is a market-level observation, not a pick for this
  stock. Prices often fell another 5–15% first."*
- Show the graded value of `breadth_ad_10`, not only the binary state.
- Caveats to keep next to it:
  - breadth is computed from today's S&P 500 members (survivor-biased);
  - a single Test-period t on SPY is only 1.6;
  - this is the market-timing effect earlier studies found hard to monetise (it moves the odds, not the certainty).

**Optional, lower confidence:** a small caution note after an *idiosyncratic* gap-down on heavy volume (F_GAP_WAIT):
*"stock-specific shocks like this have tended to lag similar stocks by about 2% over the next 3 months"*. It is consistent in all
three periods but not statistically significant on Test. I would hold it back until it is rerun on a survivorship-free universe.

**Do not show:** any stock-level BUY ranking (E_F1, E_F2, F_WINNER_BROAD, B quiet decline, C finalists), A_F1/A_F3,
F_PANIC_W5, or the RED flag. "Nothing beats buy-and-hold on stock selection here" remains the honest message.

---

## 9. Backlog

1. **Point-in-time S&P 500 membership plus delisted prices** (CRSP or Norgate). This is the prerequisite for judging any
   selection result (E_F1, E_F2, F_WINNER, B quiet decline). Rerun those finalists, unchanged, on that universe.
2. **Exchange-wide breadth** (NYSE advance/decline) to recompute GREEN without survivorship. Check whether −0.20 needs
   recalibrating.
3. **A_F2-style "stabilisation" timing at ETF level.** A_F2's edge over plain washout dip-buying is about *which day*. Test it,
   preregistered, on SPY/sector ETFs: GREEN plus 3 days after the ETF's 20-day low.
4. **RED needs more bear markets.** Keep it info-only, and re-check with pre-2001 index data (SPX from 1950s breadth proxies) if available.
5. **GAP_WAIT with real earnings dates** (separating earnings gaps from other news), to see whether the −2% drift sharpens.
6. **Momentum in the survivor universe:** quantify inclusion bias directly by dropping each stock's last N years before
   its index addition date (needs membership history).
7. **Reporting standard for the program:** use alpha_sd (same date, same depth) for stock picking and spy_fair or ETF
   excess for timing. Retire alpha_dd as a single bar: it mixes the two and carries the calendar-year artefact.

---

## 10. Limits and honesty notes

- **Test is short** (5 years) and has few washouts: 2022 dominates (A_F2: 61% of signals) and 2025-04 is the other big one.
  There are 14 GREEN episodes, but many are small.
- **120-day Test outcomes end around 2026-04;** the last GREEN episode (2026-09) has no outcome.
- **Before the run** I looked at Test *signal counts* only (no returns), to set the episode minimums. This is stated in the
  preregistration.
- **Holm count:** the preregistration text said K = 15; the frozen code used K = 16. The frozen code is the binding rule, and it
  is the stricter of the two.
- **"My verdict" differs from the mechanical one in four places:**
  - D1 is upgraded on the strength of three consistent periods;
  - D2 is labelled "timing only";
  - E_F1, E_F2 and F_WINNER are "not trusted".

  The reasons are written above. The mechanical verdicts are unchanged in `results/G/test_verdicts.csv`.
- **Post-hoc analysis on Test:** the concentration diagnostic in §4d (logged in `test_log.csv`) is the only analysis on Test
  that was not preregistered. It changed no definition or verdict.
