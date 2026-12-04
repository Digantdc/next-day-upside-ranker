# VAL M-023 v1 — independent validation of the next-day upside ranker (champion X6)

Validator: LANE_VAL (independent; did not build M-023) · 2026-10-06 18:25–19:40 SGT · tier 2 (personal book) · code `validation/val_*.py` (nothing imported from `code/`), numbers `validation/*.json`.
Units: bp per day; "excess" = book minus the same day's t10 equal-weight mean; [95% CI] = 21-session moving-block bootstrap over dates (1,000 resamples) unless stated; p from the re-centred bootstrap; n = sessions (d) or picks.

## 1 Executive summary
**Purpose.** M-023 ranks US stocks after the day's bar to buy N names in the closing auction and sell them at the next open (overnight leg). Two uses are rated: **Use A** = ranked list for a closing-auction entry and next-open exit; **Use B** = picker of stocks that rise +3–10% tomorrow.

**Work performed.** V1 replication of the developer's out-of-sample predictions (X6, X1, L1, B6, B3) with my own metrics and tie rule; an independent re-implementation of X6 from the raw dataset (my own within-date ranks and XGBoost fits: 9 folds seed 1, seeds 2/3 on 2023–2025, shuffled- and shifted-label refits on 2024 — 17 fits); V2 liquidity/price/ATR/print-type buckets, restricted universes, a 15:40-ET proxy and a lagged-list test; V3 leakage tests incl. a raw-bar audit and an ex-dividend check; V4 deflated Sharpe, CSCV PBO, seeds, turnover; V5 regimes, segments, drawdown, a gate challenger; V6 survivorship; V7 the 2026 acceptance window, touched once (19:19:14–19:29:57 SGT, `cd validation && OMP_NUM_THREADS=6 python3 -u val_v7_acceptance.py --final`; rehearsed only on the 2025 pseudo-window); V8 governance. Nothing scoped down. Peak RAM ≤ 5.8 GB in every run except one 2025 rehearsal (6.2 GB, batched-feed variant, abandoned); acceptance run 4.6 GB.

**Scope limitations.** No intraday, auction-imbalance or fill data: whether the TradingView daily close/open equal fillable MOC/MOO auction prints is **Not measurable** here; the 15:40-ET (production ~15:20-ET delayed scan) information set is approximated by an upper-bound proxy only; delisted names never recovered and their delisting returns are **Not measurable**; the 2026 window is 169 sessions.

**Conclusion.**

| use | rating | one-line reason |
|---|---|---|
| A — closing-auction buy, next-open sell | **NOT FIT** | Walk-forward replicates exactly (top-10 +47.4 bp excess, +27.4 net of 20 bp), but the pre-registered acceptance window fails S1–S4: 2026 top-10 excess +12.2 [−7.5, +29.4], net −7.8 [−27.5, +9.4], X6 − B6 −10.4 bp (p 0.41); the 15:40 proxy removes up to 43% of the excess; the auction-print and cost assumptions are untested. |
| B — "+3–10% tomorrow" picker | **NOT FIT** | S3 fails in every test: top-10 P(y_cc ≥ 3%) 1.31× the ATR-matched rate (1.21× with 20 ATR bins; 1.16× in 2026); the +3–10% band itself is only 1.12×, while P(y_cc ≤ −3%) is 1.37× — a volatility selection, not an upside picker. |

**Reliance statement.** The X6 score may be relied on only as evidence that a small, persistent cross-sectional overnight signal exists among volatile US names (IC vs y_co +0.036 in 2017–2025, NW t 12.0; +0.033 point estimate in 2026, CI including 0). It must not be relied on to choose trades (Use A) or to promise +3–10% next-day moves (Use B). WF_REPORT.md book figures are arithmetically correct but are pre-cost-uncertainty, pre-timing-gap and in-sample to the 2017–2025 regime mix; they must not be quoted as expected returns. Shadow (paper) running is acceptable under §7.

**Findings:** 12 — High 4 · Medium 3 · Low 5 (§6). Conditions for any future reliance are in §7.

## 2 Conceptual soundness
- **Method vs problem.** A daily cross-sectional ranking with gradient-boosted trees on within-date percentile ranks (53 S+A features) and a demeaned, clipped overnight label is a sound, standard design for this decision (equal-weight top-N per session). Hyperparameters were fixed in advance; early stopping uses a purged tail of the training dates. Weakness: the 300-round cap binds as training grows (best iteration ≥ 289 in 4/9 seed-1 folds, ≥ 281 in 7/9 fits on 2023–2025, 299 in all 3 acceptance fits), so capacity is set by the cap, not by validation.
- **The leg argument.** All of the value sits in close(t)→open(t+1): X6 top-10 earns +47.4 overnight, gives back −27.0 [−38.0, −16.1] the next day intraday, so close-to-close excess is +19.5 (net of 20 bp ≈ 0) and a next-open entry earns −1.1 [−16.1, +13.8]. Any use therefore depends on (i) deciding before the close, (ii) filling at the closing auction, (iii) filling at the opening auction. None of the three is evidenced by the walk-forward.
- **Label choice.** y_co_x (excess, clipped ±20% for fitting, raw for evaluation) is appropriate. Labels are price returns: the source panel is split- but not dividend-adjusted (V3e), contrary to SPEC §2's statement; impact negligible. hit3 is evaluated, not modelled, which is correct for a volatility-dominated event.
- **What the model actually trades.** Not the SPEC §0 hypothesis ("reversals of one-day panic drops"): top-10 picks are volatile (97% in the universe's top ATR quartile), low-priced (median close $17.6; 28% < $10), mid-liquidity (median dv20 $34M; 39% in $10–25M) names that **rose** on day t (median r_1d +4.2%; 22% up ≥ 10%), mostly IT and Health Care (44%), with 72% of names new each day. The pattern — overnight continuation then intraday reversal in high-attention names — is a documented overnight effect, not the pre-registered rationale.

## 3 Data and leakage (V3, V6)

| test | n | result | verdict |
|---|---|---|---|
| (a) shuffled label (y_co_x permuted within date), 2024 fold | 252 d | IC −0.0033 [−0.0085, +0.0025]; top-10 +0.4 [−10.8, +11.5]; stops at iteration 2 (true label: IC +0.0351, top-10 +58.0) | Pass: noise floor ≈ 0 |
| (b) label one session later (y_co t+1→t+2), 2-session purge, 2024 | 252 d | IC vs own target +0.0319; same model vs y_co(t) +0.0400; true-label model vs y_co(t+1) +0.0179 | Small drop: signal is persistent, not born on t+1 bar; no leak signature |
| (c) feature-timing audit vs raw bars (bars ≤ t only) | 20 rows × 8 values | r_1d, clv_1d, vol_z_1d, atr_pct14, dist_20dh, r_12_1, y_co, y_cc: 160/160 match (0.2% tol.) | Pass |
| (d) harness read + re-implementation | 9 folds | ranks are within-date over the t2 cross-section (no cross-date pooling); validation = last 10% of train dates, purged; test year never in fit/val; my X6 reproduces every fold's best iteration and the developer's scores (rank rho 1.0000, 2,262 d) | Pass |
| (e) ex-dividend nights (growth panel vs dividend-adjusted Cockpit bars; ratio steps = −D/P) | 22,620 picks (94.5% covered) | 0.03% of X6 top-10 picks hold over an ex-date (universe 0.39%); total-return excess 0.2 bp/day lower than price-return excess | Pass (negligible); SPEC text wrong |
| rows dropped for \|label\| > 100% | 35 t10 rows | outcome-based drop; all are moves above +100% (a loss cannot exceed −100%); negligible | Low |

**Survivorship (V6; X6 top-10, 22,620 picks).** Names delisting within 60 sessions: 14 picks (0.06%; too few for a mean). Within 250 sessions: 125 picks (0.55%), excess +12.8 [−49.4, +79.3]; removing them leaves the book unchanged (paired −0.0 [−0.5, +0.4]). Any later delisting: 1,140 picks (5.0%), +56.8 [+19.4, +94.4]; a survivor-only universe gives +45.8 [+35.5, +58.9] (paired −1.7 [−3.7, +0.2]). By source: Yahoo-recovered (owner-approved exception) 208 picks −30.9 [−84.2, +4.9] vs TradingView-recovered 932 picks +76.3 [+35.1, +117.2]. Last-bar rows (no next bar, dropped from the developer's cache) would have entered 7 of 22,620 top-10 slots: −0.9 bp/day if each lost 30%, −3.1 if 100%. **Not measurable:** names delisted 2016–2025 that neither source recovered (no complete listing/delisting-return source), so the haircut on the ML book is bounded only for the recovered subset.

## 4 Replication and performance (V1, V2, V4, V5)
**4.1 Replication** (pooled 2017–2025, 2,262 d, 3,574,511 t10 rows; tolerance IC ±0.002, books ±2 bp; my tie rule = alphabetical symbol).

| cfg | IC y_co dev → val [CI] | NW t | yrs>0 | IC y_cc val [CI] | top-10 ex co dev → val [CI] | net 20 bp val [CI] | P(y_cc≥3%) / ATR-matched | P(y_co≥3%) ratio | vs B6 paired val [CI] (dev) |
|---|---|---|---|---|---|---|---|---|---|
| X6 | +0.0364 → +0.0364 [+0.0292, +0.0423] | 12.0 | 8/9 | +0.0034 [−0.0020, +0.0080] | +47.4 → +47.4 [+37.6, +59.3] | +27.4 [+17.6, +39.3] | 26.1/19.9 = 1.31 [1.27, 1.35] | 2.19 | +34.4 [+25.9, +44.0] (+34.3) |
| X1 | +0.0351 → +0.0351 [+0.0278, +0.0410] | 11.1 | 8/9 | +0.0042 [−0.0013, +0.0093] | +41.4 → +41.6 [+30.1, +53.7] | +21.6 [+10.1, +33.7] | 25.8/19.6 = 1.32 | 2.24 | +28.6 [+19.0, +38.7] (+28.3) |
| L1 | +0.0377 → +0.0377 [+0.0299, +0.0444] | 10.6 | 9/9 | +0.0008 [−0.0044, +0.0059] | +28.6 → +28.6 [+21.4, +37.1] | +8.6 [+1.4, +17.1] | 20.2/17.4 = 1.17 | 1.66 | +15.6 [+8.7, +23.1] (+15.5) |
| B6 | +0.0179 → +0.0179 [+0.0076, +0.0270] | 3.7 | 8/9 | +0.0007 [−0.0073, +0.0079] | +13.1 → +13.0 [+6.3, +20.3] | −7.0 [−13.7, +0.3] | 24.3/20.6 = 1.18 | 1.45 | — |
| B3 | +0.0275 → +0.0275 [+0.0225, +0.0323] | 11.1 | 9/9 | +0.0110 [+0.0065, +0.0157] | +11.7 → +11.2 [+8.8, +13.7] | −8.8 [−11.2, −6.3] | 9.6/8.7 = 1.11 | 1.23 | −1.8 [−9.4, +5.5] (−1.4) |

All 110 comparisons (5 configs × [2 IC + 4 N × 5 book/hit metrics]; hit-ratio tolerance ±0.02, validator's choice) are within tolerance except four for B3 at N = 3/5 (top-3 ex cc 16.8 → 13.2; hit ratios differ by 0.04–0.05): B3 = −clv_1d ties at clv = 0 on the N-boundary on 1,567/2,262 days (N = 3), so the tie rule picks the book. Ties do not matter for X6 (boundary ties on 5 days; alphabetical, reverse and random keys give identical X6 books) or for L1.

**4.2 X6 top-N** (validator, pooled; n picks = 2,262 × N).

| N | excess co [CI] | net 10 | net 20 [CI] | net 40 [CI] | excess cc [CI] | excess oo (next-open entry) | P(y_cc≥3%) ratio [CI] |
|---|---|---|---|---|---|---|---|
| 3 | +72.5 [+54.7, +93.0] | +62.5 | +52.5 [+34.7, +73.0] | +32.5 [+14.7, +53.0] | +37.8 [+11.9, +65.0] | +2.7 [−21.7, +30.4] | 1.41 [1.35, 1.48] |
| 5 | +59.4 [+46.1, +74.1] | +49.4 | +39.4 [+26.1, +54.1] | +19.4 [+6.1, +34.1] | +28.7 [+11.2, +49.2] | +0.7 [−19.9, +21.3] | 1.37 [1.31, 1.42] |
| 10 | +47.4 [+37.6, +59.3] | +37.4 | +27.4 [+17.6, +39.3] | +7.4 [−2.4, +19.3] | +19.5 [+5.0, +34.2] | −1.1 [−16.1, +13.8] | 1.31 [1.27, 1.35] |
| 20 | +34.7 [+27.0, +43.6] | +24.7 | +14.7 [+7.0, +23.6] | −5.3 [−13.0, +3.6] | +12.9 [+2.2, +23.9] | −0.0 [−10.8, +10.4] | 1.24 [1.21, 1.27] |

**4.3 Bounce vs overnight effect (V2; X6 top-10 picks, 22,620 picks / 2,262 d; pick-weighted excess).**

| bucket | share | excess co [CI] | excess cc | next-day o→c | excess oo |
|---|---|---|---|---|---|
| dv20 $10–25M / $25–100M | 0.39 / 0.36 | +41.5 [+30.9, +53.4] / +43.7 [+31.6, +56.7] | +18.4 / +11.0 | −22.8 / −31.3 | −2.7 / +3.6 |
| dv20 $100–500M / > $500M | 0.18 / 0.06 | +60.4 [+39.3, +80.6] / +69.4 [+31.8, +110.7] | +37.1 / +24.1 | −23.6 / −38.2 | +0.9 / −24.7 |
| close < $10 / $10–30 | 0.28 / 0.41 | +52.3 [+38.3, +67.1] / +47.5 [+34.6, +61.6] | +37.4 / +17.6 | −15.7 / −27.7 | +19.5 / −2.1 |
| close $30–100 / > $100 | 0.21 / 0.10 | +37.5 [+24.6, +51.7] / +54.7 [+33.3, +77.3] | +11.6 / −6.2 | −25.2 / −59.4 | −5.0 / −47.2 |
| ATR pick quartile Q1 (< 6.0%) / Q4 (> 10.9%) | 0.25 / 0.25 | +20.6 [+14.4, +28.0] / +78.6 [+53.0, +107.2] | +0.9 / +24.0 | −19.9 / −51.5 | −10.0 / −3.9 |
| clv ≤ 0.10 / clv > 0.10 | 0.20 / 0.80 | +33.7 [+23.1, +44.1] / +51.0 [+38.8, +64.7] | +13.0 / +21.2 | −21.4 / −28.4 | +4.3 / −2.5 |
| close = low or o→c < −3% / other | 0.25 / 0.75 | +32.3 [+21.4, +43.7] / +52.6 [+40.3, +65.9] | +11.8 / +22.2 | −20.9 / −29.0 | +11.6 / −5.5 |
| r_1d < −3% / r_1d ≥ +10% | 0.20 / 0.22 | +30.9 [+17.2, +44.2] / +92.5 [+63.3, +124.9] | +1.1 / +44.7 | −29.5 / −43.4 | −7.5 / −9.1 |

Restricted universes (top-N re-selected inside; excess vs that universe's mean):

| universe (names/day) | IC y_co [CI] | top-5 net 20 [CI] | top-10 excess co [CI] | top-10 net 20 [CI] | top-10 cc / oo |
|---|---|---|---|---|---|
| dv20 ≥ $50M (821) | +0.0379 [+0.0294, +0.0457] | +25.0 [+12.2, +38.5] | +31.2 [+21.7, +41.1] | +11.2 [+1.7, +21.1] | +17.5 / +4.6 |
| dv20 ≥ $200M (289) | +0.0469 [+0.0370, +0.0560] | +6.9 [−3.4, +18.5] | +19.7 [+12.4, +27.7] | −0.3 [−7.6, +7.7] | +8.0 / −4.5 |
| close ≥ $20 (1,343) | +0.0350 [+0.0275, +0.0414] | +24.0 [+13.0, +36.2] | +32.7 [+24.3, +41.4] | +12.7 [+4.3, +21.4] | +3.0 / −11.3 |
| dv20 ≥ $50M & close ≥ $20 (743) | +0.0366 [+0.0282, +0.0440] | +9.1 [+0.2, +18.4] | +19.8 [+13.3, +26.9] | −0.2 [−6.7, +6.9] | +4.3 / −2.3 |

Decision-time sensitivity (validator X6 = developer X6; proxy = r_1d, clv_1d, oc_1d, range_pct_1d, vol_z_1d taken from t−1, all else unchanged — an upper bound):

| score (2017–2025, 2,262 d) | IC y_co [CI] | NW t | top-3 excess | top-10 excess [CI] | top-10 net 20 [CI] | paired top-10 vs X6 |
|---|---|---|---|---|---|---|
| X6, 16:00 bar | +0.0364 [+0.0293, +0.0425] | 12.0 | +72.5 | +47.4 [+36.9, +59.0] | +27.4 [+16.9, +39.0] | — |
| X6, 15:40 proxy (upper bound) | +0.0234 [+0.0172, +0.0286] | 8.3 | +35.5 | +26.9 [+17.6, +36.9] | +6.9 [−2.4, +16.9] | −20.5 [−28.0, −14.5] |
| previous session's X6 list | +0.0209 [+0.0150, +0.0263] | — | — | +22.1 [+12.9, +30.3] | +2.1 | — |

Proxy losses: IC −36%, top-10 excess −43%, top-3 −51% (paired −37.0 [−51.9, −22.5]); 2026: IC +0.0327 → +0.0227, top-10 +12.2 → +3.7.

**Verdict on the developer's flag (1).** The evidence favours a **persistent overnight effect**, not a closing-print bounce: the excess grows with liquidity (largest above $100M/day), is smaller for picks that closed at/near the low or fell intraday (+32–34 vs +51–53), concentrates in day-t winners (+92.5 for r_1d ≥ +10%), and a model trained one night ahead still reaches IC +0.032 (2024 fold). y_oo ≈ 0 because the next intraday give-back (−27) cancels a second positive night. A real MOC-buy/MOO-sell would capture the measured close→open excess only if the TradingView close/open are the auction prints (untested), minus the decision-time loss (0–43% of the top-10 excess; true value unknown) and real costs (net at 40 bp: +7.4 [−2.4, +19.3] for top-10).

**4.4 Multiple testing and stability (V4).**

| X6 book (net of 20 bp, raw y_co) | mean | SR ann [block CI] | t iid / NW | skew / kurt | DSR M = 6 ML (SR0 ann) | DSR M = 14 (SR0 ann) |
|---|---|---|---|---|---|---|
| top-5 (2,262 d) | +44.5 | 2.22 [1.55, 3.03] | 6.7 / 6.4 | 0.92 / 24.4 | 1.00 (0.49) | 0.53 (2.20) |
| top-10 (2,262 d) | +32.5 | 2.09 [1.31, 2.95] | 6.3 / 5.8 | 0.49 / 21.1 | 1.00 (0.52) | 0.36 (2.21) |

M = 14 is a conservative bound inflated by benchmark dispersion (B0's cost-only SR −0.13/day); on excess-net series it degenerates (SR0 3.3–4.3 ann, DSR ≈ 0) and is not interpretable. CSCV PBO (16 blocks, 12,870 splits): 0.07 across the 6 ML configs, 0.001 across 13 non-random configs. Per-year PBO-style check (§9 fit IC): the in-sample best (X2 in 7/9 years) ranks below the out-of-sample median in 5/9 years (validation-IC selector also 5/9). Seeds (2023–2025, 752 d): rank rho s1~s2 0.974, s1~s3 0.974, s2~s3 0.980; top-10 excess s1 +54.8 [+39.8, +72.6], s2 +49.4, s3 +50.9, 3-seed +52.6 [+37.8, +70.3]; 3-seed − seed 1 = −2.2 [−5.5, +0.7] (p 0.16). Turnover: top-10 overlap with the previous session 0.28; score rank rho vs previous session 0.51.

**4.5 Regimes and segments (V5; X6 top-10 net of 20 bp, excess).**

| segment | d | net 20 [CI] | segment | d | net 20 [CI] |
|---|---|---|---|---|---|
| 2017 | 251 | −5.0 [−12.7, +2.0] | 2022 | 251 | +1.0 [−20.7, +27.7] |
| 2018 | 251 | +1.0 [−7.4, +15.0] | 2023 | 250 | +28.1 [+9.4, +50.5] |
| 2019 | 252 | +3.6 [−7.4, +12.4] | 2024 | 252 | +38.0 [+10.6, +64.7] |
| 2020 | 253 | +82.4 [+36.1, +142.2] | 2025 | 250 | +38.4 [+10.1, +70.6] |
| 2021 | 252 | +59.0 [+13.4, +110.6] | 2026 (acceptance) | 169 | −7.8 [−27.5, +9.4] |
| VIX(t−1) ≤ 14.9 | 756 | +16.3 [+5.3, +30.1] | ew_r_21d ≥ 0 | 1,437 | +35.3 [+23.2, +49.7] |
| VIX 14.9–19.9 | 754 | +16.5 [+4.3, +31.6] | ew_r_21d < 0 | 825 | +13.8 [−2.8, +37.3] |
| VIX > 19.9 | 752 | +49.6 [+23.3, +77.4] | Wed (worst weekday) | 463 | +4.9 [−13.8, +25.0] |

Picks by segment (excess co, pick-weighted): Health Care 22% +26.2 [+17.5, +38.2], Energy 8% +12.9 [−8.0, +30.0], IT 22% +53.8 [+35.7, +72.2]; covered earnings window (f202_1d or exp_days_to_202 ≤ 1) 4.7% +23.7 [−1.0, +49.7] vs no window 37% +50.5 and not 8-K-covered 58% +47.4; delisted-later 5.0% +56.8 vs survivors +47.0. **Drawdown** of the raw net book: −46.0% (2022-04-01 → 2022-10-12), longest losing streak 7 sessions, 43% losing days. **Worst nights:** 2020-03-06 −29.3% (t10 overnight −7.6%; oil-price-war weekend; seven energy picks −24% to −53%), 2020-03-13 −13.6% (market −11.8%), 2020-03-11 −11.8%, 2025-12-10 −10.7% (market −0.1%; RZLT −88.8% single-name event), 2024-08-02 −9.3% (market −4.5%), 2025-10-21 −7.8% (ARCT −57.3%); full list in v5_regimes.json. **Gate challenger** (skip if VIX(t−1) > its expanding 80th pct or ew_r_21d < −5%; 31% of days skipped): raw net +18.3 [+9.8, +27.4] vs +32.5 [+19.2, +45.9] ungated (paired −14.2 [−24.1, −5.7]); max DD −33.9% vs −46.0%. It removes the best days — reported, not adopted.

## 5 Acceptance window (V7; touched once)
Frozen X6, 3 seeds averaged; train t2 rows 2016-01-04..2025-12-30 (fit 4,714,764 rows to 2024-12-26; validation 683,902 rows 2024-12-30..2025-12-30); scored all 2026 t2 rows (t10 ⊂ t2); evaluated 169 sessions 2026-01-02..2026-09-03, 380,851 t10 rows (2,286 rows without a next bar excluded). Universe means: y_co +4.5, y_cc +9.1 bp/day. Seed rank rho 0.983; best iteration 299 for all seeds.

| config | IC y_co [CI] | NW t | months>0 | IC y_cc [CI] | top-10 excess co [CI] | net 10 / 20 [CI] / 40 | excess cc | P(y_cc≥3%) ratio [CI] |
|---|---|---|---|---|---|---|---|---|
| X6 | +0.0327 [−0.0060, +0.0549] | 2.3 | 7/9 | +0.0127 [−0.0021, +0.0263] | +12.2 [−7.5, +29.4] | +2.2 / −7.8 [−27.5, +9.4] / −27.8 | −19.8 [−65.3, +16.6] | 30.4/26.1 = 1.16 [1.06, 1.23] |
| X6, 15:40 proxy | +0.0227 [−0.0129, +0.0445] | 1.6 | 6/9 | +0.0020 | +3.7 [−17.1, +24.5] | −6.3 / −16.3 / −36.3 | −8.9 | 1.15 |
| X6 inside dv20 ≥ $50M & close ≥ $20 | +0.0397 [−0.0047, +0.0676] | 2.5 | 7/9 | +0.0249 [+0.0090, +0.0400] | +15.9 [−6.4, +38.7] | +5.9 / −4.1 / −24.1 | +28.4 | 1.23 |
| B6 compB | +0.0026 [−0.0388, +0.0365] | 0.2 | 5/9 | +0.0123 | +22.7 [−2.2, +43.8] | +12.7 / +2.7 / −17.3 | +26.7 | 1.18 |
| B3 −clv_1d | +0.0205 [−0.0055, +0.0413] | 1.9 | 8/9 | +0.0120 | +19.4 [+10.7, +28.7] | +9.4 / −0.6 / −20.6 | +11.6 | 1.01 |
| B4 r_12_1 | +0.0366 [−0.0040, +0.0630] | 2.2 | 7/9 | +0.0109 | +14.3 [+3.0, +36.7] | +4.3 / −5.7 / −25.7 | +14.7 | 1.13 |

X6 by N (excess co / net 20): top-3 +8.6 [−42.7, +61.9] / −11.4; top-5 +11.5 [−29.9, +47.3] / −8.5; top-20 +10.2 [−12.8, +28.3] / −9.8. P(y_co ≥ 3%) top-10 19.0% vs 11.2% matched (1.70). By month, X6 top-10 excess (IC): Jan +46.8 (+0.075), Feb −12.7 (−0.015), Mar +46.0 (−0.021), Apr +25.2 (+0.028), May +6.7 (+0.049), Jun −35.1 (+0.063), Jul +29.1 (+0.004), Aug −1.0 (+0.073), Sep (3 d) −61.3. Paired top-10: X6 − B6 −10.4 [−33.0, +12.6] p 0.41; X6 − B3 −7.2 [−31.7, +14.9] p 0.55.
**Gates in 2026:** S1 fail (IC +0.033 ≥ 0.02 but CI lower −0.006) · S2 fail (net −7.8) · S3 fail (1.16) · S4 fail (−10.4, p 0.41). The ranking signal held at its walk-forward level; the top-of-list book did not (lowest of 10 periods: 2017–2025 X6 top-10 excess ranged +15 to +102). Picks: `validation/acceptance_picks.csv` (1,690 rows).

## 6 Findings

| ID | sev. | finding | evidence | owner | due |
|---|---|---|---|---|---|
| F-01 | High | Acceptance window fails all pre-registered gates; the 2017–2025 book does not carry into 2026 | §5: top-10 net −7.8 [−27.5, +9.4]; X6 − B6 −10.4 (p 0.41); IC CI includes 0 | developer | 2026-10-20 (owner verdict; no capital) |
| F-02 | High | "+3–10% tomorrow" is a volatility selection; Use B unsupported | WF top-10: ≥3% 1.31× (20 bins 1.21×), 3–10% band 19.3% vs 17.2% = 1.12×, ≤−3% 1.37×, ≥10% 2.51×; 2026 1.16× | developer | 2026-10-20 (remove the claim) |
| F-03 | High | Decision-time gap unmeasured: trained on 16:00 bars, production sees ~15:20–15:40 ET | §4.3 proxy: IC −36%, top-10 −43%, net +27.4 → +6.9 (CI incl. 0); 2026 +3.7 | developer | 2027-01-29 (≥ 60 shadow sessions) |
| F-04 | High | Execution leg untested: close/open treated as fillable MOC/MOO auction prints at 20 bp | no auction/fill data; picks median $17.6, 28% < $10; net 40 bp top-10 +7.4 [−2.4, +19.3]; liquid universes ≈ 0 net | developer | 2027-01-29 (shadow fills) |
| F-05 | Medium | Return is regime-concentrated with deep tail risk | 2017–19 & 2022 net −5.0…+3.6; VIX top tercile +49.6 vs +16; max DD −46%; worst night −29.3%; single names −89% | developer | 2026-11-30 |
| F-06 | Medium | Champion details flatter: 1 seed vs 3; N = 20 fragile to cost; DSR depends on trial count | 3-seed − seed 1 −2.2 [−5.5, +0.7]; N = 20 net 40 bp −5.3; DSR M14 0.36–0.53 vs M6 1.00; IS-best below OOS median 5/9 yrs | developer | 2026-11-30 |
| F-07 | Medium | No monitoring design; retrain cadence unspecified; 300-round cap binds | SPEC: "monthly monitoring" only; best iteration ≥ 289 in 4/9 seed-1 folds and 299 in 3/3 acceptance fits | developer | 2026-11-30 |
| F-08 | Low | SPEC/probe say prices are dividend-adjusted; the M-023 source is split-adjusted only | KO 2016-07-06 $45.27 vs $33.13 dividend-adjusted; 0.03% of picks on ex-dates; −0.2 bp/day | developer | 2026-12-31 |
| F-09 | Low | Survivorship bounded only for recovered names; source heterogeneity | survivor-only −1.7 bp; Yahoo picks −30.9 vs TV +76.3; last-bar rows −0.9…−3.1 bp; unrecovered Not measurable | developer | 2026-12-31 |
| F-10 | Low | Pre-registration not tamper-evident; minor protocol deviations | §3 time self-declared, SPEC modified 18:24, no hash; 1 retro-logged run; dataset rebuilt ~17:29 after the X1 timing run, whose code path computes and logs a 2020 test IC (the change, VIX → vix_lag1, is conservative); X6 1 seed vs 3 pre-registered; two-stage challenger not run; tie-break order only in code | developer | 2026-12-31 |
| F-11 | Low | Earnings exposure unknown for 58% of picks; live earnings filter untested | covered earnings-window picks +23.7 [−1.0, +49.7] vs +50.5 otherwise; 58% uncovered | developer | 2026-12-31 |
| F-12 | Low | Tie rule determines the B3 benchmark book | clv = 0 boundary ties on 69% of days (N = 3); X6 unaffected | developer | 2026-12-31 |

No defects were found in the developer's arithmetic, fold construction or leakage controls: every WF_REPORT §2–§3 figure for X6/X1/L1/B6 replicates within tolerance and the model re-fits identically from the raw dataset.

## 7 Conditions for use
Both uses are NOT FIT; no capital may follow the list. The following conditions govern (i) what is allowed now and (ii) what a re-submission must show.
1. **Allowed now:** shadow (paper) scoring at the production time with the frozen 3-seed X6, recording for every pick the 15:20/15:40-ET inputs, the official closing- and opening-auction prints (or paper MOC/MOO fills) and the published imbalance; no orders.
2. **Re-submission (Use A)** requires a new pre-registration (hash the SPEC section and log it) evaluated on data after 2026-09-04 only — the 2026-01..09 window is spent. Minimum 120 shadow sessions; gates S1, S2 (at the measured cost, not 20 bp), S4 vs B6/B3 on the same days.
3. Train and score on the information actually available at decision time (features from the t−1 close plus the delayed intraday snapshot). The shifted-label refit (IC +0.032 one night ahead) suggests most of the signal survives this; it must be measured, not assumed.
4. Cost assumption 40 bp round trip until auction fills are measured; report N = 5/10 with the liquid-universe (dv20 ≥ $50M) variant alongside.
5. Earnings-tonight and binary-event exclusion (universe.csv earnings dates for all names, not only 8-K-covered ones) tested as a challenger on the same folds; drawdown and single-night loss limits stated against the measured −46% / −29%.
6. A monitoring plan before any live use: monthly rolling IC vs y_co, top-10 net vs the backtest distribution, decision-time vs close feature drift, fill slippage vs auction prints, with numeric triggers for review and retirement.
7. **Use B:** no material may present M-023 as finding stocks that will rise 3–10% tomorrow; any hit-rate statement must quote the ATR-matched rate and the down-move rate together.
