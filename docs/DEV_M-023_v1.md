# DEV M-023 v1 — next-day upside ranker (champion X6): development report

Developer: M-023 build lanes (BUILD, SHADOW) · 2026-10-06 · tier 2 (personal book) · status **validated — NOT FIT (shadow only)** (docs/VAL_M-023_v1.md). **SHADOW — NOT FIT — no orders.**

## 1 Purpose
Rank liquid US stocks before the close by expected overnight (close t → open t+1) excess return. The owner asked for names that rise +3–10% the next session; the probe showed that target is a volatility selection (P(+3%) and P(−3%) rise together with ATR) and that the measurable next-day signal lives in the overnight leg, so SPEC §3 re-specified the label as y_co_x with a closing-auction entry and next-open exit. Two uses were rated: A (closing-auction buy / next-open sell list) and B (+3–10% picker). Both are NOT FIT; only shadow scoring is permitted (VAL §7.1).

## 2 Data
- Training panel: growth-model/data/ohlcv_repaired.parquet (TradingView daily bars; 3,351 US names incl. recovered delistings; split-adjusted, not dividend-adjusted — VAL F-08). Dataset data/dataset_m023.parquet: 7,233,588 rows, 3,348 symbols, 2,684 sessions 2016-01-04..2026-09-04 (code/build_dataset_m023.py, 69 s).
- Universes: t2 = dv20 ≥ $2M, close ≥ $1, ≥ 120 prior sessions, ex-ETF (5.91M rows, training/ranking population); t10 = dv20 ≥ $10M, close ≥ $5 (4.25M rows, evaluation and picks).
- Labels: y_co = open[t+1]/close[t] − 1 (primary), y_cc, y_oc, y_oo; y_co_x = y_co minus its t2 within-date mean (fitted clipped ±0.2); hit3 = 1[y_cc ≥ 3%], hit3_co = 1[y_co ≥ 3%]. 644 rows with |label| > 100% dropped.
- Production (shadow) inputs: sp500-dashboard/data/ohlcv.parquet (last 320 sessions) + the day-t partial bar from TradingView america/scan (~15-min delayed) at 15:35 ET.

## 3 Features (53 = S 28 + A 25; definitions results/feature_dictionary.json)
- S short-horizon: r_1d/2d/3d/5d/10d/21d, gap_1d, oc_1d, clv_1d, clv_mean_5, range_pct_1d/5, vol_z_1d/5, dv_ratio_5_60, dist_20dh/20dl/52wh, dd_63, streak, n_down_5, r_1d/5d vs sector and market, overnight_21, intraday_21, rng52w_pos.
- A price/volume/volatility (M-022 block A): r_63d/126d/252d, r_12_1, px vs SMA20/50/200, sma50_slope, atr_pct14, rvol_21/63, park_vol_21, beta_63, idio_vol_63, skew_63, amihud_21, log_dv20, log_price, days_since_52wh, max/min_ret_21, up_share_21, updown_vol_20, obv_slope_20, hist_days.
- Transform: within-date percentile rank over the t2 population (NaN stays NaN). R (regime) and E (EDGAR 8-K) blocks were tested (X1/X5) and added nothing; X6 uses S + A only.
- Frozen-model gain shares (models/manifest.json): clv_1d 9.8%, atr_pct14 9.6%, vol_z_1d 8.4%, overnight_21 7.5%, oc_1d 6.3%, log_price 5.5%, r_1d 4.4% — S block 63%, A block 37%. Four of the top seven are moved by the last 20 minutes of the session (decision-time risk, §6).

## 4 Protocol
Pre-registered SPEC §3 (2026-10-06 17:00 SGT) before any model run; every configuration logged in experiments.log before it ran. Benchmark ladder B0 random · B1 ATR% · B2 −r_1d · B3 −clv_1d · B4 r_12_1 · B5 compA · B6 compB, ridge L1, XGBoost X1–X6 (hist, depth 4, eta 0.03, min_child_weight 200, subsample/colsample 0.8, max_bin 64, ≤ 300 rounds, patience 30). Expanding walk-forward, test years 2017–2025, 1-session purge, early stopping on the last 10% of training dates (purged). Selection: raw-score top-N per date among t10; champion = most of S1–S4 passed, ties → simpler; N = largest with net (20 bp) CI > 0 → **X6, N = 20**. 21-session moving-block bootstrap CIs, Newey-West (lag 5) t. The 2026-01..09 acceptance window was touched once, by the validator.

## 5 Results (walk-forward 2017–2025, t10, bp/day; copied from results/WF_REPORT.md — rows B0, B3, B4, B6, L1, X1, X6)

**WF_REPORT §2 — headline (top-10 unless stated)**

| cfg | IC y_co [CI] | NW t | yrs>0 | IC y_cc | IC y_oo | IC hit3_co | top-10 excess co | net ex co 20bp | excess cc | excess oo (lagged) | hit3 cc / ATR-match | overlap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | +0.0003 [-0.0006, +0.0013] | +0.6 | 5/9 | +0.0004 | +0.0002 | -0.0007 | +0.4 [-1.4, +2.2] | -19.6 [-21.4, -17.8] | +0.4 [-2.8, +3.1] | -1.0 [-4.1, +1.8] | 0.99 | 0.01 |
| B3 | +0.0275 [+0.0223, +0.0322] | +11.1 | 9/9 | +0.0110 | +0.0027 | +0.0037 | +11.7 [+9.2, +14.4] | -8.3 [-10.8, -5.6] | +8.0 [+3.9, +13.0] | -2.3 [-7.0, +1.5] | 1.11 | 0.02 |
| B4 | +0.0362 [+0.0281, +0.0430] | +8.8 | 9/9 | +0.0169 | +0.0161 | +0.0015 | +14.2 [+8.9, +19.4] | -5.8 [-11.1, -0.6] | +11.0 [-0.1, +21.5] | +11.3 [+0.1, +21.4] | 1.17 | 0.91 |
| B6 | +0.0179 [+0.0075, +0.0264] | +3.7 | 8/9 | +0.0007 | +0.0020 | +0.0580 | +13.1 [+5.9, +20.5] | -6.9 [-14.1, +0.5] | +2.5 [-9.9, +13.5] | +6.2 [-7.0, +18.7] | 1.18 | 0.61 |
| L1 | +0.0377 [+0.0299, +0.0447] | +10.6 | 9/9 | +0.0008 | -0.0031 | +0.0631 | +28.6 [+20.9, +36.9] | +8.6 [+0.9, +16.9] | +11.7 [+2.0, +21.7] | +7.0 [-3.0, +16.6] | 1.17 | 0.19 |
| X1 | +0.0351 [+0.0281, +0.0417] | +11.1 | 8/9 | +0.0042 | -0.0000 | +0.0619 | +41.4 [+29.5, +54.8] | +21.4 [+9.5, +34.8] | +13.3 [-1.5, +29.2] | +1.2 [-15.0, +19.2] | 1.32 | 0.24 |
| X6 | +0.0364 [+0.0293, +0.0422] | +12.0 | 8/9 | +0.0034 | -0.0019 | +0.0567 | +47.4 [+36.8, +59.2] | +27.4 [+16.8, +39.2] | +19.5 [+6.7, +34.0] | -1.1 [-14.4, +12.9] | 1.31 | 0.28 |

**WF_REPORT §3 — top-N books: excess y_co / net excess at 20 bp**

| cfg | N=3: excess co [CI] / net 20bp [lo] | N=5: excess co [CI] / net 20bp [lo] | N=10: excess co [CI] / net 20bp [lo] | N=20: excess co [CI] / net 20bp [lo] |
|---|---|---|---|---|
| B0 | -0.3 [-3.4, +2.4] / net -20.3 [-23.4] | +1.0 [-1.6, +3.3] / net -19.0 [-21.6] | +0.4 [-1.4, +2.2] / net -19.6 [-21.4] | -0.1 [-1.4, +1.2] / net -20.1 [-21.4] |
| B3 | +18.1 [+13.9, +23.0] / net -1.9 [-6.1] | +15.0 [+11.8, +18.6] / net -5.0 [-8.2] | +11.7 [+9.2, +14.4] / net -8.3 [-10.8] | +9.6 [+8.1, +11.4] / net -10.4 [-11.9] |
| B4 | +16.1 [+7.5, +25.1] / net -3.9 [-12.5] | +13.0 [+5.8, +20.1] / net -7.0 [-14.2] | +14.2 [+8.9, +19.4] / net -5.8 [-11.1] | +12.0 [+7.8, +16.2] / net -8.0 [-12.2] |
| B6 | +21.4 [+9.4, +34.5] / net +1.4 [-10.6] | +14.8 [+5.1, +25.0] / net -5.2 [-14.9] | +13.1 [+5.9, +20.5] / net -6.9 [-14.1] | +9.6 [+4.5, +14.9] / net -10.4 [-15.5] |
| L1 | +44.9 [+30.6, +61.4] / net +24.9 [+10.6] | +38.9 [+27.4, +50.9] / net +18.9 [+7.4] | +28.6 [+20.9, +36.9] / net +8.6 [+0.9] | +24.6 [+18.8, +31.6] / net +4.6 [-1.2] |
| X1 | +64.9 [+47.5, +85.3] / net +44.9 [+27.5] | +55.1 [+39.8, +72.1] / net +35.1 [+19.8] | +41.4 [+29.5, +54.8] / net +21.4 [+9.5] | +31.4 [+22.5, +41.3] / net +11.4 [+2.5] |
| X6 | +72.5 [+55.0, +94.5] / net +52.5 [+35.0] | +59.4 [+46.6, +75.6] / net +39.4 [+26.6] | +47.4 [+36.8, +59.2] / net +27.4 [+16.8] | +34.7 [+26.7, +43.7] / net +14.7 [+6.7] |

**WF_REPORT §12 — gates** (S1 IC ≥ 0.02, CI > 0, > 0 in ≥ 7/9 years · S2 top-10 net (20 bp) ≥ +10 bp/day, CI > 0 · S3 top-10 P(y_cc ≥ 3%) ≥ 1.5× ATR-matched · S4 beats B6, paired p < 0.05)

| cfg | S1 | S2 | S3 (ratio) | S4 | S5 (info) | passed |
|---|---|---|---|---|---|---|
| B0 | fail | fail | fail (0.99; co 1.07) | fail | overlap 0.01 | 0 |
| B3 | PASS | fail | fail (1.11; co 1.23) | fail | overlap 0.02 | 1 |
| B4 | PASS | fail | fail (1.17; co 1.29) | fail | overlap 0.91 | 1 |
| B6 | fail | fail | fail (1.18; co 1.45) | n/a | overlap 0.61 | 0 |
| L1 | PASS | fail | fail (1.17; co 1.66) | PASS | overlap 0.19 | 2 |
| X1 | PASS | PASS | fail (1.32; co 2.24) | PASS | overlap 0.24, seed rho 0.938 | 3 |
| X6 | PASS | PASS | fail (1.31; co 2.19) | PASS | overlap 0.28 | 3 |

## 6 Acceptance (VAL §5: 2026-01-02..2026-09-03, 169 sessions, frozen 3-seed X6 trained ≤ 2025-12-30)

| config | IC y_co [CI] | NW t | months>0 | IC y_cc [CI] | top-10 excess co [CI] | net 10 / 20 [CI] / 40 | excess cc | P(y_cc≥3%) ratio [CI] |
|---|---|---|---|---|---|---|---|---|
| X6 | +0.0327 [−0.0060, +0.0549] | 2.3 | 7/9 | +0.0127 [−0.0021, +0.0263] | +12.2 [−7.5, +29.4] | +2.2 / −7.8 [−27.5, +9.4] / −27.8 | −19.8 [−65.3, +16.6] | 30.4/26.1 = 1.16 [1.06, 1.23] |
| X6, 15:40 proxy | +0.0227 [−0.0129, +0.0445] | 1.6 | 6/9 | +0.0020 | +3.7 [−17.1, +24.5] | −6.3 / −16.3 / −36.3 | −8.9 | 1.15 |
| X6 inside dv20 ≥ $50M & close ≥ $20 | +0.0397 [−0.0047, +0.0676] | 2.5 | 7/9 | +0.0249 [+0.0090, +0.0400] | +15.9 [−6.4, +38.7] | +5.9 / −4.1 / −24.1 | +28.4 | 1.23 |
| B6 compB | +0.0026 [−0.0388, +0.0365] | 0.2 | 5/9 | +0.0123 | +22.7 [−2.2, +43.8] | +12.7 / +2.7 / −17.3 | +26.7 | 1.18 |
| B3 −clv_1d | +0.0205 [−0.0055, +0.0413] | 1.9 | 8/9 | +0.0120 | +19.4 [+10.7, +28.7] | +9.4 / −0.6 / −20.6 | +11.6 | 1.01 |
| B4 r_12_1 | +0.0366 [−0.0040, +0.0630] | 2.2 | 7/9 | +0.0109 | +14.3 [+3.0, +36.7] | +4.3 / −5.7 / −25.7 | +14.7 | 1.13 |

**Gates in 2026:** S1 fail (IC +0.033 ≥ 0.02 but CI lower −0.006) · S2 fail (net −7.8) · S3 fail (1.16) · S4 fail (−10.4, p 0.41). The ranking signal held at its walk-forward level; the top-of-list book did not (lowest of 10 periods: 2017–2025 X6 top-10 excess ranged +15 to +102). Picks: `validation/acceptance_picks.csv` (1,690 rows).

## 7 Limitations (VAL §6; full list in MODEL_CARD.json)
- **Decision-time gap (F-03).** Trained on the 16:00 bar; production sees a ~15:20 ET delayed bar. The 15:40 proxy cut IC 36% and the top-10 excess 43% (net 20 bp +27.4 → +6.9 [−2.4, +16.9]). Measured forward by settle_shadow.py (snapshot vs close re-score).
- **Auction fills (F-04).** Official close/open assumed fillable at 20 bp; picks are low-priced and volatile (median $17.6, 28% < $10); 40 bp leaves top-10 +7.4 [−2.4, +19.3]; liquid universes ≈ 0 net. No imbalance data.
- **Regime concentration (F-05).** 2020–21 carry the book; 2017–19 and 2022 ≈ 0; max drawdown −46%; worst night −29.3%.
- **+3–10% claim unsupported (F-02).** Top-10 hit3 1.31× ATR-matched while ≤ −3% is 1.37×; the +3–10% band 1.12×.
- Survivorship bounded only for recovered delistings (F-09); 300-round cap binds (best iterations 298/294/296 in the frozen refit).

## 8 Frozen model and shadow path (VAL §7.1)
- code/finalize_m023.py: X6, seeds 1/2/3, all 5,902,911 labelled t2 rows 2016-01-04..2026-09-03 (fit to 2025-08-08, validation 2025-08-12..2026-09-03, purged 2025-08-11); best iterations 298/294/296; validation IC (t10) +0.043; seed rank rho 0.984 → models/x6_s{1,2,3}.json + manifest.json (+ hist_offset.json: training-panel history length for hist_days).
- code/features_m023.py: the builder's S+A formulas as functions; code/check_features_m023.py proves equivalence (results/shadow/feature_equivalence.json): builder mode bit-exact on 3 random 2025 dates; panels ending at t differ in 12 of 974,118 values, all explained (pandas rolling-skew float noise in the dataset; Wilder ATR start in the 321-session window). Production-source parity on 2026-09-03: X6 rank rho 0.991, top-10 overlap 80%.
- code/score_shadow.py (15:35 ET; one america/scan request) → results/shadow/snap_<d>.parquet, picks_<d>.json, latest_picks.md; code/settle_shadow.py (07:45 SGT) → ledger.parquet, daily.parquet, latest.json; monitoring design docs/MON_M-023_plan.md. launchd com.digant.m023.shadow / .settle.

## 9 Reproduction
```
python3 code/build_dataset_m023.py                       # dataset (69 s, 4.3 GB peak)
python3 code/wf_m023.py                                  # walk-forward + WF_REPORT.md (~50 min; --report-only to re-render)
cd validation && OMP_NUM_THREADS=6 python3 -u val_v7_acceptance.py --dry-run   # validator rehearsal (--final is spent)
OMP_NUM_THREADS=6 python3 code/finalize_m023.py          # frozen 3-seed X6 (8 min, 3.3 GB peak)
python3 code/check_features_m023.py --parity 2026-09-03  # feature equivalence + source parity (~2 min)
python3 code/score_shadow.py --dry-run --asof 2026-09-03 && python3 code/settle_shadow.py --dry-run
python3 -m pytest -q tests/test_m023.py tests/test_shadow.py
```
