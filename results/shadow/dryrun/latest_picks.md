# M-023 shadow picks — 2026-10-05

**SHADOW — NOT FIT — no orders.** Paper list from a model rated NOT FIT (VAL_M-023_v1); nobody should trade it. DRY RUN (official bar stands in for the snapshot).

- Decision: 2026-10-06T15:37:20-04:00 ET (2026-10-06T19:37:20+00:00 UTC); data as of 2026-10-05T16:00 official close (dry run)
- Universe: t2 3035 names, t10 2293; history 2025-06-26..2026-10-02 (320 sessions); bar source: official ohlcv.parquet bar (dry-run / close re-score)

## X6 top-20 (raw score; would-be MOC entry today, MOO exit next open)

| # | symbol | score | price | ATR% | dv20 $M | bucket | r_1d % | earnings |
|---|---|---|---|---|---|---|---|---|
| 1 | CAPR | +0.00410 | 7.78 | 11.7 | 24 | $5-10 | -13.1 |  |
| 2 | ARCT | +0.00365 | 14.66 | 8.8 | 10 | $10-20 | +12.5 |  |
| 3 | BRUN | +0.00325 | 14.33 | 10.8 | 27 | $10-20 | -13.2 |  |
| 4 | CDNL | +0.00263 | 28.71 | 9.2 | 18 | $20-50 | -6.6 |  |
| 5 | TWST | +0.00242 | 205.00 | 5.9 | 376 | $50+ | +8.7 |  |
| 6 | FDMT | +0.00239 | 12.92 | 7.4 | 14 | $10-20 | -5.5 |  |
| 7 | SATL | +0.00233 | 5.32 | 9.0 | 30 | $5-10 | -7.2 |  |
| 8 | METC | +0.00205 | 8.00 | 8.7 | 18 | $5-10 | -1.4 |  |
| 9 | AESI | +0.00198 | 12.72 | 6.8 | 44 | $10-20 | +5.7 |  |
| 10 | CRML | +0.00190 | 7.51 | 7.0 | 36 | $5-10 | +6.8 |  |
| 11 | QDEL | +0.00182 | 12.14 | 6.5 | 14 | $10-20 | +12.7 |  |
| 12 | ANRO | +0.00179 | 24.01 | 7.9 | 16 | $20-50 | -3.2 |  |
| 13 | ABSI | +0.00171 | 11.53 | 6.6 | 33 | $10-20 | +4.2 |  |
| 14 | FMC | +0.00167 | 9.00 | 6.4 | 36 | $5-10 | +6.6 |  |
| 15 | CRCL | +0.00166 | 83.30 | 7.2 | 1161 | $50+ | +2.5 |  |
| 16 | DLO | +0.00166 | 14.52 | 3.3 | 20 | $10-20 | +5.6 |  |
| 17 | CGEM | +0.00166 | 16.04 | 7.5 | 18 | $10-20 | +3.4 |  |
| 18 | VNET | +0.00164 | 5.45 | 7.4 | 25 | $5-10 | +6.1 |  |
| 19 | NESR | +0.00164 | 24.08 | 6.6 | 58 | $20-50 | -2.4 |  |
| 20 | RCAT | +0.00162 | 6.34 | 6.6 | 47 | $5-10 | -0.9 |  |

## Benchmarks (top-10)

- B3 −clv_1d: SUN, WTM, BRX, BKD, SUNC, DV, LXP, AES, SKY, GNL
- B4 12-1 momentum: SNDK, AXTI, ANRO, SLS, ERAS, CLYM, DMRA, IMMX, PRAX, SYRE
- B6 compB: QURE, NKTR, SWMR, BRUN, NUAI, SATL, FICO, CAPR, IMMX, SHAZ

Settlement (official close t, open t+1) is written by code/settle_shadow.py to results/shadow/ledger.parquet.
