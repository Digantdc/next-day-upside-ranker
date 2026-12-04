# M-023 next-day upside ranker: feasibility probe

**Headline:** as framed (names that rise 3-10% tomorrow) the label mostly selects volatile stocks, whose odds of falling 3% rise just as fast; the measurable 1-day edge is small (largest |IC| vs r_cc 0.017) and sits in the overnight leg (+5.2 bp/day overnight vs -0.3 intraday); no simple top-N rule clears a 20 bp daily round trip with confidence. Worth building only as a closing-auction model with a volatility-adjusted target, judged against the Section 5 books. Details in Section 6.

Run 2026-10-06 16:34:47 (203.5 s, peak RAM 3.71 GB) by `probe/probe_base_rates.py`; every table (plus T2 deciles, ex-event by year, all IC by year) is in `probe_results.json`.
Data: 3,700 US symbols, TradingView/IBKR daily bars (split+dividend adjusted). Feature dates t = 2016-04-26..2026-09-30, 2,623 sessions (78 sessions 2016-01-04..2016-04-25 dropped: < 200 T10 names because most symbols' history starts 2016-03-30). T10 = median 20d $ volume >= $10M and close >= $5 (median 1663 names/day); T2 = >= $2M and >= $1 (2373/day).
Dropped as data errors: |r_cc| > 100%: T10 30, T2 69 symbol-days; |r_oc| or |r_co| > 100% (bad open print): T10 5, T2 16; missing/zero OHLC bars: 0.
Stats: rates and means pool symbol-days (sum/count); [CI] = 95% moving-block bootstrap over dates (21 sessions, 1,000 resamples). Returns in bp (1 bp = 0.01%), probabilities in %, n = symbol-days. Event proxy = label day with |overnight gap| > 8% and volume z > 3 (the file has no earnings dates).

## 1. Base rates of the label (next session)

| Universe | leg | n | dates | P(>=3%) | P(3-10%) | P(>10%) | P(<=-3%) | mean bp | median bp |
|---|---|---|---|---|---|---|---|---|---|
| T10 all | r_cc | 4,258,318 | 2623 | 8.51 [7.80, 9.30] | 7.88 [7.27, 8.55] | 0.63 | 8.37 | +4.8 [-0.4, +9.9] | +4.8 |
| T10 all | r_oc | 4,258,318 | 2623 | 6.54 [5.97, 7.17] | 6.19 [5.69, 6.74] | 0.35 | 6.86 | -0.3 [-3.6, +3.2] |  |
| T10 all | r_co | 4,258,318 | 2623 | 2.26 [1.90, 2.73] | 2.11 [1.76, 2.55] | 0.15 | 2.12 | +5.2 [+1.5, +8.6] |  |
| T10 ex_event | r_cc | 4,245,650 | 2623 | 8.39 [7.69, 9.18] | 7.86 [7.25, 8.53] | 0.53 | 8.26 | +4.6 [-0.3, +9.5] | +4.7 |
| T10 event_only | r_cc | 12,668 | 2288 | 48.96 [46.32, 51.54] | 14.11 [13.35, 14.86] | 34.84 | 45.86 | +70.4 [-30.4, +172.7] | +197.0 |
| T2 all | r_cc | 5,955,494 | 2623 | 9.36 [8.68, 10.15] | 8.58 [7.98, 9.22] | 0.78 | 9.17 | +5.5 [+0.1, +10.6] | +3.2 |
| T2 ex_event | r_cc | 5,936,855 | 2623 | 9.23 [8.55, 10.03] | 8.56 [7.97, 9.21] | 0.67 | 9.06 | +5.1 [+0.0, +10.1] | +3.2 |

Event-proxy days are 0.30% of T10 symbol-days and hold 0.5 [0.5, 0.6]% of its 3-10% hits (T2: 0.31% / 0.5 [0.4, 0.6]%). **By within-date ATR(14)% decile, T10** (10 = most volatile; asym = P(>=3%) - P(<=-3%) in pp; r_co/r_oc columns are Section 2):

| Dec | med ATR% | n | P(>=3%) | P(3-10%) | P(>10%) | P(<=-3%) | asym pp | mean r_cc bp | med bp | mean r_co bp | mean r_oc bp | P(3-10%) ex-ev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.6 | 424,672 | 1.58 [1.21, 2.13] | 1.53 | 0.04 | 1.94 | -0.36 [-0.69, -0.08] | +3.0 [+0.1, +6.0] | +6.6 | +2.7 [+0.4, +4.7] | +0.3 [-1.6, +2.5] | 1.52 |
| 2 | 1.9 | 425,958 | 2.59 [2.11, 3.24] | 2.50 | 0.09 | 2.85 | -0.26 [-0.66, 0.07] | +3.4 [-0.1, +6.8] | +6.6 | +2.9 [+0.2, +5.4] | +0.5 [-1.7, +3.1] | 2.49 |
| 3 | 2.2 | 425,698 | 3.59 [3.05, 4.29] | 3.46 | 0.12 | 3.77 | -0.18 [-0.68, 0.25] | +3.2 [-0.7, +7.1] | +5.8 | +3.3 [+0.4, +6.0] | -0.1 [-2.7, +2.7] | 3.45 |
| 4 | 2.4 | 425,961 | 4.78 [4.13, 5.56] | 4.62 | 0.17 | 4.73 | 0.06 [-0.52, 0.57] | +4.0 [-0.1, +8.2] | +5.8 | +3.5 [+0.3, +6.7] | +0.5 [-2.4, +3.5] | 4.60 |
| 5 | 2.7 | 426,210 | 6.12 [5.44, 6.99] | 5.88 | 0.25 | 5.81 | 0.31 [-0.36, 0.90] | +5.0 [+0.2, +9.6] | +5.8 | +4.2 [+0.7, +7.5] | +0.8 [-2.2, +4.1] | 5.85 |
| 6 | 3.0 | 425,435 | 7.69 [6.86, 8.63] | 7.38 | 0.31 | 7.28 | 0.42 [-0.29, 1.10] | +5.1 [-0.0, +10.3] | +5.3 | +4.5 [+0.7, +8.2] | +0.6 [-2.9, +4.3] | 7.36 |
| 7 | 3.4 | 425,709 | 9.62 [8.74, 10.60] | 9.19 | 0.43 | 9.03 | 0.59 [-0.16, 1.30] | +4.9 [-0.5, +10.3] | +4.6 | +4.8 [+0.7, +8.6] | +0.1 [-3.8, +4.2] | 9.17 |
| 8 | 4.0 | 425,950 | 12.08 [11.12, 13.12] | 11.45 | 0.62 | 11.32 | 0.75 [-0.09, 1.57] | +5.5 [-0.5, +11.4] | +3.0 | +5.5 [+1.0, +9.6] | +0.1 [-3.9, +4.6] | 11.44 |
| 9 | 4.8 | 425,704 | 15.49 [14.50, 16.55] | 14.41 | 1.08 | 14.83 | 0.67 [-0.29, 1.59] | +6.2 [-1.2, +13.0] | +0.0 | +7.2 [+2.2, +11.6] | -0.9 [-5.5, +4.3] | 14.42 |
| 10 | 6.9 | 427,021 | 21.53 [20.53, 22.51] | 18.34 | 3.18 | 22.10 | -0.57 [-1.81, 0.63] | +7.7 [-3.0, +18.2] | -8.1 | +12.8 [+6.5, +18.6] | -4.9 [-12.5, +3.0] | 18.40 |

**By year, T10** (year of feature date t; 2026 = Jan-Sep):

| Year | dates | n | P(>=3%) | P(3-10%) | P(>10%) | P(<=-3%) | mean r_cc bp | med bp | mean r_oc bp | event % of hits |
|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 174 | 168,989 | 4.87 [3.72, 6.46] | 4.66 | 0.21 | 4.67 | +6.1 [-2.6, +19.1] | +7.3 | +1.9 [-5.1, +13.1] | 0.7 |
| 2017 | 251 | 313,828 | 3.37 [2.99, 3.62] | 3.22 | 0.15 | 3.05 | +8.2 [+2.4, +12.0] | +7.7 | +1.9 [-2.6, +6.2] | 0.8 |
| 2018 | 251 | 342,081 | 5.18 [4.09, 6.18] | 4.96 | 0.23 | 6.57 | -3.9 [-15.9, +6.0] | +2.6 | -7.6 [-19.1, +2.2] | 0.6 |
| 2019 | 252 | 348,731 | 5.05 [4.22, 5.43] | 4.84 | 0.21 | 4.92 | +10.2 [-2.9, +17.7] | +13.4 | +4.4 [-4.2, +10.6] | 0.6 |
| 2020 | 253 | 374,352 | 14.63 [11.34, 20.24] | 12.91 | 1.72 | 13.50 | +10.6 [-31.6, +42.3] | +8.2 | -1.7 [-14.4, +10.9] | 0.4 |
| 2021 | 252 | 433,757 | 9.30 [7.87, 10.57] | 8.68 | 0.62 | 8.80 | +7.8 [-5.6, +14.5] | +6.4 | -2.7 [-14.9, +1.6] | 0.4 |
| 2022 | 251 | 433,488 | 11.69 [10.51, 13.79] | 10.98 | 0.71 | 12.82 | -7.5 [-23.5, +14.3] | -7.8 | -1.8 [-13.0, +14.9] | 0.4 |
| 2023 | 250 | 425,650 | 7.51 [6.11, 8.42] | 7.11 | 0.39 | 6.75 | +7.4 [-9.7, +18.3] | +5.4 | +4.8 [-9.1, +14.0] | 0.5 |
| 2024 | 252 | 466,341 | 7.07 [6.48, 8.15] | 6.53 | 0.54 | 6.99 | +4.9 [-1.8, +15.0] | +3.5 | -3.9 [-10.5, +3.6] | 0.7 |
| 2025 | 250 | 515,724 | 9.15 [8.36, 10.30] | 8.32 | 0.82 | 8.82 | +6.0 [-8.4, +19.6] | +3.5 | +2.3 [-8.4, +14.3] | 0.7 |
| 2026 | 187 | 435,377 | 11.58 [10.35, 12.94] | 10.69 | 0.89 | 11.09 | +4.8 [-9.4, +16.7] | +0.0 | +0.0 [-8.0, +8.6] | 0.5 |

## 2. Which leg carries the return (T10; per-decile numbers are the r_co / r_oc columns above)
Pooled T10: overnight r_co +5.2 [+1.5, +8.6] bp vs intraday r_oc -0.3 [-3.6, +3.2] bp per symbol-day. Overnight is positive with the CI above zero in 10 of 10 ATR deciles and grows with volatility (+2.7 to +12.8 bp); intraday's CI includes zero in all 10 deciles and its mean slides to -4.9 bp in the most volatile decile.
**Verdict:** a model that scores after the close and buys at the next open captures r_oc, and that leg is not positive at all before costs (about zero for calm names, negative for volatile ones). The return accrues overnight, so only an entry in the closing auction (scores computed minutes before the close) collects it.

## 3. Conditional base rates (T10). ATR-matched = same-day universe rate of each row's ATR decile, averaged over the condition's rows (what volatility alone predicts)

| Condition at close t | n | dates | P(r_cc>=3%) | ATR-matched | uplift pp | P(<=-3%) | mean r_cc bp | ATR-matched bp | mean - matched bp |
|---|---|---|---|---|---|---|---|---|---|
| unconditional (T10) | 4,258,318 | 2623 | 8.51 [7.80, 9.30] | 8.51 | -0.00 [-0.00, -0.00] | 8.37 | +4.8 [-0.4, +9.9] | +4.8 | +0.0 [+0.0, +0.0] |
| r_1d >= +3% | 365,720 | 2623 | 15.92 [14.98, 17.07] | 14.80 | 1.12 [0.84, 1.40] | 16.48 | +0.6 [-19.7, +16.8] | -0.0 | +0.6 [-2.1, +3.6] |
| r_1d <= -3% | 355,573 | 2623 | 17.94 [16.27, 20.13] | 17.39 | 0.55 [0.34, 0.78] | 16.89 | +12.9 [-0.0, +27.5] | +12.7 | +0.2 [-2.6, +2.6] |
| r_2d <= -5% & close > SMA200 | 96,093 | 2426 | 18.64 [17.31, 20.04] | 17.42 | 1.22 [0.70, 1.75] | 17.36 | +13.4 [-0.4, +26.9] | +8.0 | +5.4 [-0.3, +10.1] |
| vol_z_1d > 3 | 166,318 | 2620 | 13.22 [12.17, 14.33] | 9.56 | 3.66 [3.33, 3.99] | 13.20 | +2.6 [-5.7, +11.1] | +3.7 | -1.0 [-3.5, +1.2] |
| clv_1d > 0.8 | 964,667 | 2623 | 7.97 [7.31, 8.65] | 7.87 | 0.10 [-0.00, 0.19] | 8.39 | -0.1 [-9.4, +7.5] | +1.7 | -1.8 [-2.9, -0.8] |
| clv_1d < 0.2 | 925,265 | 2622 | 9.50 [8.62, 10.55] | 9.48 | 0.01 [-0.08, 0.12] | 8.63 | +11.2 [+4.6, +18.2] | +8.9 | +2.3 [+1.4, +3.5] |
| dist_20dh >= -1% (at 20d highs) | 498,054 | 2607 | 4.07 [3.61, 4.53] | 3.87 | 0.20 [0.10, 0.29] | 4.32 | -0.2 [-3.2, +3.0] | +1.5 | -1.7 [-2.9, -0.5] |

## 4. Daily cross-sectional rank IC (T10, Spearman within date, mean over up to 2,623 dates, NW-5 t in brackets; % yrs = share of years with mean IC > 0; year columns = IC x 100 vs r_cc)

| Feature | IC r_cc (t) | %yrs | IC r_oc (t) | %yrs | IC r_co (t) | IC hit>=3% (t) | %yrs | '16 | '17 | '18 | '19 | '20 | '21 | '22 | '23 | '24 | '25 | '26 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -r_1d | +0.012 (+4.1) | 91 | +0.009 (+3.1) | 91 | +0.009 (+2.6) | +0.002 (+1.2) | 55 | +0.5 | +1.6 | +1.2 | +1.4 | -0.1 | +2.5 | +0.0 | +1.8 | +1.3 | +1.4 | +1.1 |
| -r_2d | +0.010 (+3.5) | 100 | +0.007 (+2.4) | 82 | +0.008 (+2.5) | +0.004 (+2.1) | 64 | +0.5 | +0.1 | +1.3 | +1.1 | +0.7 | +1.1 | +0.9 | +1.3 | +1.3 | +1.2 | +1.6 |
| -r_5d | +0.010 (+3.5) | 91 | +0.005 (+1.8) | 82 | +0.009 (+2.6) | +0.009 (+3.7) | 91 | -0.3 | +0.3 | +0.9 | +0.9 | +2.1 | +0.9 | +0.8 | +0.8 | +1.4 | +1.1 | +1.7 |
| -r_21d | +0.006 (+2.0) | 64 | +0.001 (+0.5) | 55 | +0.004 (+1.3) | +0.010 (+3.6) | 73 | +2.3 | +0.5 | -0.1 | +1.8 | -0.4 | -0.2 | -0.0 | +0.3 | +0.7 | +1.3 | +1.0 |
| r_12_1 | +0.017 (+4.4) | 100 | +0.006 (+1.6) | 80 | +0.036 (+9.0) | +0.003 (+1.0) | 60 |  | +1.8 | +1.7 | +1.4 | +2.7 | +0.0 | +2.7 | +0.5 | +2.8 | +2.0 | +1.8 |
| atr_pct14 | -0.009 (-2.0) | 36 | -0.015 (-3.6) | 0 | +0.013 (+2.5) | +0.204 (+84.3) | 100 | +0.6 | -0.1 | +0.1 | +0.5 | -0.6 | -2.7 | -3.3 | -0.5 | -2.4 | -0.9 | +0.0 |
| vol_z_1d | +0.001 (+1.0) | 64 | -0.002 (-1.8) | 36 | +0.009 (+7.4) | +0.045 (+29.3) | 100 | -1.3 | -0.7 | +0.1 | +0.8 | -0.2 | +0.8 | -0.4 | +0.5 | +0.1 | +0.3 | +1.1 |
| clv_1d | -0.010 (-4.7) | 0 | +0.001 (+0.6) | 64 | -0.028 (-11.9) | -0.008 (-5.6) | 0 | -0.5 | -0.6 | -0.6 | -1.6 | -1.1 | -2.2 | -0.0 | -1.4 | -1.1 | -1.0 | -1.0 |
| gap_1d | -0.007 (-2.2) | 0 | -0.008 (-2.7) | 0 | +0.003 (+0.7) | +0.004 (+2.2) | 73 | -0.6 | -0.7 | -0.9 | -0.3 | -0.7 | -0.7 | -0.9 | -0.2 | -0.7 | -0.8 | -0.9 |
| range_pct_1d | -0.007 (-2.1) | 36 | -0.011 (-3.3) | 18 | +0.008 (+1.8) | +0.177 (+87.6) | 100 | +0.4 | -0.3 | +0.0 | +0.3 | -1.0 | -1.6 | -3.0 | -0.2 | -1.9 | -0.7 | +0.5 |
| dist_20dh | -0.001 (-0.2) | 36 | +0.008 (+2.7) | 91 | -0.017 (-4.4) | -0.111 (-55.4) | 0 | -0.9 | -0.3 | -0.3 | -1.5 | +0.3 | +1.6 | +1.2 | -0.5 | +0.5 | -0.4 | -0.9 |
| dd_63 | +0.003 (+0.8) | 64 | +0.008 (+2.4) | 82 | -0.004 (-1.0) | -0.097 (-42.0) | 0 | -1.9 | -0.2 | +0.6 | -1.4 | +0.6 | +1.7 | +1.6 | +0.0 | +1.1 | +0.2 | -0.1 |
| rvol_21 | -0.010 (-2.3) | 18 | -0.014 (-3.7) | 0 | +0.010 (+2.0) | +0.185 (+79.3) | 100 | +0.4 | -0.0 | -0.1 | +0.5 | -1.3 | -2.7 | -3.3 | -0.2 | -2.3 | -0.7 | -0.1 |
| log_dv20 | +0.006 (+3.1) | 82 | +0.004 (+2.0) | 73 | +0.006 (+2.7) | -0.033 (-27.5) | 0 | -1.1 | +0.4 | +0.4 | +0.6 | +0.8 | +0.4 | +0.2 | +1.0 | +1.2 | +1.6 | -0.1 |
| compA=rank(-r_1d,vol_z,-clv) | +0.011 (+4.8) | 91 | +0.003 (+1.1) | 55 | +0.022 (+8.8) | +0.023 (+14.7) | 100 | +0.0 | +0.8 | +0.9 | +1.8 | +0.4 | +2.7 | -0.1 | +1.8 | +1.2 | +1.3 | +1.5 |
| compB=rank(-r_5d,atr) | +0.000 (+0.1) | 64 | -0.008 (-2.2) | 27 | +0.017 (+3.9) | +0.138 (+73.0) | 100 | +0.2 | -0.0 | +0.5 | +1.1 | +1.1 | -1.3 | -2.0 | +0.3 | -0.6 | +0.3 | +1.0 |

**2000-2015 check** (edge-lab panel: 480 large US names that survive to 2026, split-repaired, T10 filter, median 343 names/day, 1,243,286 symbol-days, 3,863 dates); year columns = IC x 100 vs r_cc; last column = the same panel 2016-01-04..2026-07-15 (533 names/day):

| Feature | IC r_cc (t) | IC r_oc (t) | IC r_co (t) | '00 | '01 | '02 | '03 | '04 | '05 | '06 | '07 | '08 | '09 | '10 | '11 | '12 | '13 | '14 | '15 | 2016+ r_cc (t) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -r_1d | +0.019 (+7.3) | +0.007 (+3.0) | +0.038 (+15.9) | +1.9 | +0.3 | +4.5 | +1.6 | +1.1 | +0.4 | +1.4 | +1.0 | +4.1 | +5.2 | +2.1 | +1.9 | +1.3 | -0.1 | +1.7 | +1.1 | +0.016 (+4.5) |
| -r_2d | +0.020 (+7.8) | +0.007 (+2.7) | +0.042 (+17.5) | +5.5 | +2.7 | +3.2 | +2.0 | +1.1 | +1.1 | +2.0 | +0.9 | +4.1 | +3.6 | +1.2 | +1.0 | +1.4 | +0.9 | +1.7 | +1.2 | +0.012 (+3.4) |
| -r_5d | +0.017 (+6.8) | +0.002 (+0.7) | +0.043 (+18.3) | +1.5 | +3.3 | +2.0 | +1.0 | +1.0 | +1.1 | +2.1 | +1.4 | +3.1 | +2.4 | +1.2 | +1.4 | +0.2 | +2.2 | +2.6 | +0.8 | +0.010 (+2.8) |
| atr_pct14 | -0.009 (-2.2) | -0.020 (-5.1) | +0.030 (+8.8) | -5.3 | -1.1 | -2.0 | +2.0 | -0.5 | -0.1 | -1.6 | -1.5 | -1.8 | +0.3 | -0.2 | -3.3 | -0.4 | +0.2 | -0.5 | -1.5 | +0.003 (+0.7) |

## 5. Top-N daily books (T10; buy close t, sell close t+1, equal weight)
Rules: the three single features with the largest |t| vs r_cc, plus two composites. Excess = picks minus the T10 equal-weight mean that day (+5.0 [-0.2, +9.9] bp/day). Net = raw - 20 bp (a full round trip every day); turnover = share of picks not held the day before; picks = days x N.

| Rule | N | picks | raw bp/day | excess bp | vs ATR-matched bp | hit % | ATR-match hit % | net raw bp | net at actual turnover | turnover |
|---|---|---|---|---|---|---|---|---|---|---|
| -(clv_1d) | 3 | 7,869 | +16.0 [+6.3, +25.0] | +11.0 [+4.2, +17.5] | +12.8 [+6.4, +18.9] | 9.6 | 8.4 | -4.0 [-13.7, +5.0] | -3.8 | 99% |
| -(clv_1d) | 5 | 13,115 | +13.3 [+5.3, +21.9] | +8.3 [+3.2, +13.7] | +9.8 [+4.8, +14.9] | 9.4 | 8.5 | -6.7 [-14.7, +1.9] | -6.4 | 99% |
| -(clv_1d) | 10 | 26,230 | +12.1 [+5.0, +18.9] | +7.1 [+3.2, +10.9] | +8.5 [+4.8, +11.9] | 9.5 | 8.7 | -7.9 [-15.0, -1.1] | -7.6 | 98% |
| -(clv_1d) | 20 | 52,460 | +10.0 [+3.2, +16.7] | +5.0 [+1.7, +8.2] | +6.1 [+3.3, +9.1] | 9.5 | 8.9 | -10.0 [-16.8, -3.3] | -9.5 | 98% |
| r_12_1 | 3 | 7,370 | +15.5 [-2.9, +34.0] | +10.6 [-5.8, +26.9] | +8.4 [-6.6, +23.4] | 23.3 | 19.8 | -4.5 [-22.9, +14.0] | +13.6 | 10% |
| r_12_1 | 5 | 12,156 | +11.4 [-3.2, +25.2] | +6.5 [-5.8, +18.0] | +4.7 [-6.0, +15.2] | 22.7 | 19.5 | -8.6 [-23.2, +5.2] | +9.5 | 10% |
| r_12_1 | 10 | 24,115 | +12.5 [+0.7, +24.3] | +7.6 [-2.0, +17.5] | +5.6 [-2.4, +14.5] | 21.9 | 19.1 | -7.5 [-19.3, +4.3] | +10.8 | 9% |
| r_12_1 | 20 | 48,021 | +10.4 [+0.0, +20.4] | +5.4 [-2.6, +13.3] | +3.5 [-3.0, +10.1] | 20.8 | 18.4 | -9.6 [-20.0, +0.4] | +8.9 | 8% |
| -r_1d | 3 | 7,869 | +14.6 [-0.9, +33.5] | +9.6 [-4.7, +26.6] | +8.4 [-5.7, +25.0] | 25.1 | 18.9 | -5.4 [-20.9, +13.5] | -4.7 | 97% |
| -r_1d | 5 | 13,115 | +7.7 [-5.6, +23.0] | +2.7 [-8.9, +15.3] | +1.9 [-9.7, +14.5] | 23.6 | 18.5 | -12.3 [-25.6, +3.0] | -11.5 | 96% |
| -r_1d | 10 | 26,230 | +11.5 [+1.0, +23.1] | +6.5 [-2.0, +15.4] | +5.2 [-3.0, +13.5] | 22.0 | 17.9 | -8.5 [-19.0, +3.1] | -7.5 | 95% |
| -r_1d | 20 | 52,460 | +6.4 [-3.5, +16.2] | +1.4 [-5.7, +8.0] | +0.3 [-5.7, +6.3] | 19.7 | 17.1 | -13.6 [-23.5, -3.8] | -12.3 | 93% |
| compA=rank(-r_1d,vol_z,-clv) | 3 | 7,869 | +13.7 [+1.2, +27.4] | +8.7 [-1.8, +20.9] | +8.4 [-1.2, +19.6] | 16.6 | 13.2 | -6.3 [-18.8, +7.4] | -6.1 | 99% |
| compA=rank(-r_1d,vol_z,-clv) | 5 | 13,115 | +13.9 [+3.3, +26.1] | +8.9 [+0.6, +18.6] | +9.4 [+1.5, +18.7] | 15.8 | 12.7 | -6.1 [-16.7, +6.1] | -5.6 | 98% |
| compA=rank(-r_1d,vol_z,-clv) | 10 | 26,230 | +10.3 [+1.2, +20.2] | +5.3 [-1.3, +12.3] | +6.0 [-0.1, +12.3] | 15.0 | 12.2 | -9.7 [-18.8, +0.2] | -9.0 | 97% |
| compA=rank(-r_1d,vol_z,-clv) | 20 | 52,452 | +10.4 [+2.4, +18.4] | +5.4 [+0.7, +10.3] | +5.2 [+0.7, +9.8] | 14.1 | 11.7 | -9.6 [-17.6, -1.6] | -8.5 | 95% |
| compB=rank(-r_5d,atr) | 3 | 7,869 | +19.1 [+0.8, +40.0] | +14.1 [-3.3, +33.3] | +10.8 [-4.9, +28.4] | 27.3 | 20.9 | -0.9 [-19.2, +20.0] | +10.3 | 44% |
| compB=rank(-r_5d,atr) | 5 | 13,115 | +15.7 [-0.6, +32.8] | +10.7 [-3.0, +25.4] | +7.4 [-4.0, +19.8] | 26.3 | 20.9 | -4.3 [-20.6, +12.8] | +7.2 | 42% |
| compB=rank(-r_5d,atr) | 10 | 26,230 | +13.9 [+0.6, +27.8] | +8.9 [-1.8, +19.7] | +5.6 [-2.3, +14.2] | 24.9 | 20.9 | -6.1 [-19.4, +7.8] | +5.9 | 40% |
| compB=rank(-r_5d,atr) | 20 | 52,460 | +11.6 [+0.0, +23.7] | +6.6 [-1.8, +15.5] | +3.3 [-2.5, +9.4] | 23.3 | 20.9 | -8.4 [-20.0, +3.7] | +4.1 | 37% |

**Other legs for the best composite by top-10 r_cc excess = compB=rank(-r_5d,atr)**: buy next open / sell next close (r_oc; universe -0.1 bp/day) and buy close / sell next open (r_co; universe +5.2 bp/day); both pay the 20 bp round trip every day:

| N | raw r_oc bp | excess r_oc | vs ATR-matched | hit(r_oc>=3%) % | ATR-match % | net r_oc | raw r_co bp | excess r_co | net r_co |
|---|---|---|---|---|---|---|---|---|---|
| 3 | -9.9 [-25.5, +4.3] | -9.8 [-23.8, +3.6] | -5.5 [-18.5, +7.5] | 25.2 | 18.4 | -29.9 | +31.0 [+20.0, +43.6] | +25.9 [+15.8, +37.8] | +11.0 [-0.0, +23.6] |
| 5 | -9.1 [-22.8, +2.9] | -8.9 [-20.5, +1.7] | -4.7 [-15.0, +4.6] | 24.2 | 18.4 | -29.1 | +26.2 [+17.4, +36.9] | +21.1 [+13.2, +30.4] | +6.2 [-2.6, +16.9] |
| 10 | -6.9 [-17.3, +3.1] | -6.8 [-15.4, +1.8] | -2.5 [-8.8, +3.8] | 22.7 | 18.4 | -26.9 | +21.7 [+14.5, +30.1] | +16.5 [+10.7, +23.5] | +1.7 [-5.5, +10.1] |
| 20 | -4.9 [-14.0, +4.3] | -4.7 [-11.6, +2.2] | -0.5 [-5.1, +4.0] | 20.9 | 18.3 | -24.9 | +17.1 [+10.8, +24.1] | +11.9 [+7.5, +17.2] | -2.9 [-9.2, +4.1] |

**By year, best rule by pooled top-10 r_cc excess = compB=rank(-r_5d,atr):**

| Year | days | top-5 excess bp | top-5 net raw | top-5 hit % | top-10 excess bp | top-10 net raw | top-10 net at actual t/o | top-10 hit % | top-10 r_oc excess | top-10 r_co excess |
|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 174 | +8.6 [-16.8, +35.8] | -6.0 | 19.7 | +6.8 [-13.5, +29.9] | -7.8 | +4.1 | 19.0 | -7.6 | +14.9 |
| 2017 | 251 | +18.5 [-11.5, +42.4] | +6.8 | 20.6 | +9.5 [-15.1, +26.2] | -2.3 | +10.1 | 17.4 | -2.7 | +12.8 |
| 2018 | 251 | +9.2 [-19.8, +42.3] | -14.6 | 23.7 | +12.4 [-11.8, +34.5] | -11.4 | +0.9 | 22.5 | +5.7 | +8.5 |
| 2019 | 252 | -5.9 [-34.9, +20.8] | -15.6 | 23.2 | -4.0 [-26.4, +11.9] | -13.8 | -1.1 | 21.4 | -12.7 | +9.5 |
| 2020 | 253 | +49.7 [-19.8, +146.1] | +40.6 | 30.2 | +33.7 [-18.9, +99.3] | +24.6 | +36.2 | 28.9 | -8.6 | +42.3 |
| 2021 | 252 | -1.2 [-51.2, +36.1] | -13.2 | 28.6 | +5.0 [-35.8, +30.8] | -7.0 | +4.6 | 27.9 | -1.7 | +8.2 |
| 2022 | 251 | -1.1 [-31.9, +62.5] | -28.5 | 26.7 | +2.6 [-24.9, +54.6] | -24.8 | -12.9 | 26.8 | -11.9 | +15.5 |
| 2023 | 250 | +18.2 [-23.9, +42.2] | +5.7 | 26.9 | +14.7 [-22.0, +36.4] | +2.2 | +14.4 | 24.8 | +4.0 | +11.2 |
| 2024 | 252 | +29.5 [-11.2, +72.8] | +14.5 | 29.0 | +16.5 [-14.0, +44.3] | +1.5 | +13.9 | 26.3 | -8.3 | +27.2 |
| 2025 | 250 | -42.6 [-96.6, -4.5] | -56.7 | 28.6 | -23.9 [-71.9, +8.0] | -37.9 | -26.1 | 28.2 | -36.4 | +12.9 |
| 2026 | 187 | +41.0 [+3.9, +94.8] | +26.0 | 31.4 | +28.3 [-16.5, +71.0] | +13.3 | +24.2 | 30.2 | +9.1 | +18.7 |

## 6. Verdict
- **(a) The 3-10% label is mostly a volatility selection.** P(r_cc >= 3%) rises from 1.6% in the calmest ATR decile to 21.5% in the most volatile, but P(r_cc <= -3%) rises in lockstep (1.9% to 22.1%): the up-minus-down gap never exceeds 0.8 pp (CI clear of zero in 1 of 10 deciles) and the median next-day return falls from +6.6 to -8.1 bp. ATR alone has IC +0.204 (t 84) with the 3% hit flag but -0.009 with the return. Event-proxy days (0.30% of rows) hold only 0.5% of 3-10% hits (but 16% of >10% moves), so the band is not event-driven. Use it only volatility-adjusted (r_cc / ATR, or hit minus loss) and always judge precision against the ATR-matched hit rate.
- **(b) Target the overnight leg: enter in the closing auction (close-to-close or close-to-open), never at the next open.** Overnight carries the mean (+5.2 vs -0.3 bp/day) and most of the cross-sectional signal (largest |IC| 0.036 vs r_co, 0.015 vs r_oc). compB=rank(-r_5d,atr) top-10: bought at the next open -6.9 bp gross / -26.9 net; close-to-open +21.7 / +1.7; close-to-close +13.9 / -6.1. Close-to-open excess has a CI above zero in 20 of 20 rule x N books (best compB=rank(-r_5d,atr) top-3 +25.9 [+15.8, +37.8]), but no book clears the 20 bp cost with confidence (best net compB=rank(-r_5d,atr) top-3 +11.0 [-0.0, +23.6]); part of a volatile loser's close-to-open gain is likely bid-ask bounce in the closing print, and real closing/opening-auction costs for such names can exceed 20 bp.
- **(c) No 1-day feature reaches |IC| >= 0.02 with t >= 3 against r_cc** (2016-2026). Strongest: compA=rank(-r_1d,vol_z,-clv) +0.011 (t 4.8, positive in 91% of years); -clv_1d +0.010 (t 4.7, positive in 100% of years); r_12_1 +0.017 (t 4.4, positive in 100% of years); -r_1d +0.012 (t 4.1, positive in 91% of years). Persistent but small. Against the overnight leg 3 clear the bar: -clv_1d +0.028 (t 11.9), r_12_1 +0.036 (t 9.0), compA=rank(-r_1d,vol_z,-clv) +0.022 (t 8.8); against r_oc none. On the same 2000-2026 large-cap survivor panel, reversal vs r_cc went from 2000-2015 to 2016+: -r_1d +0.019 (t 7.3) then +0.016 (t 4.5); -r_2d +0.020 (t 7.8) then +0.012 (t 3.4); -r_5d +0.017 (t 6.8) then +0.010 (t 2.8), i.e. 11-42% weaker, not gone.
- **(d) Benchmark for the ML model.** Best simple rule by top-10 excess, compB=rank(-r_5d,atr): top-5 +15.7 bp/day gross, +10.7 [-3.0, +25.4] over the universe, -4.3 net of a 20 bp daily round trip; top-10 +13.9 gross, +8.9 [-1.8, +19.7] excess, -6.1 net. Excess with a CI clear of zero at N = 5/10: -(clv_1d) top-5 +8.3 [+3.2, +13.7]; -(clv_1d) top-10 +7.1 [+3.2, +10.9]; compA=rank(-r_1d,vol_z,-clv) top-5 +8.9 [+0.6, +18.6]. No rule is net-positive with confidence at a full daily round trip. At actual turnover the lowest-churn rule (r_12_1, 9% new names/day) nets +10.8 bp/day, but its excess over the universe (+7.6 [-2.0, +17.5]) is not significant; the rest is the market's own +5.0 bp/day. Bar for M-023: more than ~11 bp/day of excess at top-5/10 with a CI above zero, at a turnover that leaves it positive after costs.
- **(e) Data caveats.** Survivorship: no US symbol's last bar is before 2026-01-01 and only 69 end before 2026-09-01, so names delisted in 2016-2025 are missing (symbols with history grow from 2,310 in 2016 to 3,700); this flatters buying losers and volatile names. Prices are split+dividend back-adjusted (overnight includes dividends; the $5 floor uses adjusted closes). The latest bar (2026-10-05) looks complete (median volume 0.93x its prior-20 mean vs 0.94x on the previous 20 dates) and lies outside the label window. clv = 0 (close at the low) for 0.8% of T10 rows, so the -clv book picks among ties by a fixed pseudo-random key. No earnings dates: the event proxy is a gap/volume heuristic.
