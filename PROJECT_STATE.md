# NEXT-DAY-UPSIDE-RANKER (M-023) PROJECT STATE — RETIRED 2026-12-05 (owner decision D-018; nothing left to do)
**RETIRED 2026-12-05** (owner: "retire M-023"; card + decision log D-018 recorded 2026-12-11). NOT FIT since 10-06; live
shadow 35 nights (10-06 → 12-02): X6 top-10 −32.4 bp/night gross (t −0.63), −52.4 net of 20 bp, 40% up nights, vs a
backtest +47 / +27. Both launchd jobs (shadow + settle) booted out 12-05, plists in the LaunchAgents retired/ folder;
MODEL_CARD.json status retired + retired{}. Undo: move both plists back + launchctl bootstrap; reopen D-018.
Read SPEC.md §0 first. Resume = first unchecked item. Long jobs = nohup + file checkpoints under state/; fresh agents read this file, never transcripts.
Data: sp500-dashboard/data/ohlcv.parquet (TV/IBKR bars, 22 markets; US 3,700 names, 2016→ incl. delisted); edge-lab/data/panel_2000_2026_v2clean.parquet (624 US names 2000→, split-repaired); M-022 feature code in swing-excess-ranker/code/build_dataset_m022.py (block A/E/F/X).

- [x] P0 brief refined → SPEC.md v0.1 (2026-10-06 16:30 SGT); project folders; assessment of M-001/M-022 → docs/ASSESSMENT_M001_M022.md
- [x] P1 lanes DONE 16:50: research/RESEARCH.md (Qlib 1-day RankIC ≤ 0.067; news adds little; EDGAR = train+live source; TV news/GDELT-BQ/Reddit EXCLUDED) · probe/PROBE_RESULTS.md (3–10% = volatility pick; overnight leg carries mean +5.2 bp/day and signal; compB top-5 close→open +6.2 bp net; no 1-day feature ≥ IC 0.02 vs close→close)
- [x] P2 SPEC v0.2 (17:00): label y_co_x (overnight excess), close entry / open exit, pre-close run 03:35 SGT (EDT) / 04:35 (EST) on TV scan, blocks S/A/R/E, XGB ladder, gates S1–S5 corrected to probe scale
- [x] P3+P4 DONE 18:21 (dataset 5.4M rows, 85 cols; WF 50 min; champion by rule X6, N=20; see SPEC §4): LANE_BUILD was (brief state/LANE_BUILD.md): code/build_dataset_m023.py → data/dataset_m023.parquet (marker state/DATASET_DONE) then code/wf_m023.py detached via launchctl submit (com.digant.m023.wf; log state/wf.log; marker state/WF_DONE) → results/walkforward_m023.json + results/WF_REPORT.md
- [x] P5+P6 DONE 19:36 — docs/VAL_M-023_v1.md: Use A NOT FIT, Use B NOT FIT (acceptance 2026 fails S1–S4; decision-time gap −43%; liquid universe ≈ 0 net); 4 High / 3 Medium / 5 Low; replication exact, leakage clean. LANE_VAL was (independent code under validation/; brief state/LANE_VAL.md): replication, bounce/liquidity tests, y_oo, costs 10/20/40, DSR recompute, leakage/noise-floor, survivorship, seed stability, 2026 acceptance window ONCE → docs/VAL_M-023_v1.md with rating for Use A (overnight list) and Use B (3–10% picker)
- [x] P7 SHADOW installed 20:20 (state/LANE_SHADOW.md): launchd com.digant.m023.shadow (Tue–Sat 03:35+04:35 SGT, ET guard) + com.digant.m023.settle (07:45 SGT); models/x6_s1-3.json trained through 2026-09-03; results/shadow/ ledger starts 2026-10-06; MODEL_CARD.json REGISTERED + PUBLISHED 2026-10-06 20:55 on owner's 'publish' (registry entry, engine_models, deploy_public.sh --strict; live = local). LANE_SHADOW was (brief state/LANE_SHADOW.md): finalize 3-seed X6 → models/; code/score_shadow.py (03:35/04:35 SGT, TV america/scan snapshot ≈ 15:35 ET, records inputs + picks + benchmarks, no orders) · code/settle_shadow.py (07:45 SGT: official close/open prints, decision-time gap, ledger, monitor) · launchd com.digant.m023.shadow/settle · MODEL_CARD.json (status NOT FIT — shadow) · docs/DEV_M-023_v1.md · docs/MON_M-023_plan.md. Hub registration = owner step (would publish at 21:00 via the gap job)
- [x] P8 owner report docs/OWNER_REPORT.md (20:25)
- [x] P9 CANCELLED — retired 2026-12-05 (D-018) after 35 shadow nights, all read in the card's live_at_retirement
- [x] P10 FEATURE STUDY DONE 03:05 (SPEC §6): 86 new columns / 8 families audited (results/FEATURE_AUDIT_M023.md) + web evidence (research/FEATURES_RESEARCH.md) + challengers on identical folds (results/WF_V2_REPORT.md): no family beats X6 on IC AND top-10 net; sector/MA-proximity/news ≈ 0 at 1 day; X6 stays champion (NOT FIT, shadow). data/dataset_v2.parquet (3.3 GB) was kept for the shadow-period retrain design; moved to the Trash 2026-10-26 (see Housekeeping) — rebuild with code/build_features_v2.py if the retrain needs it.
## Open questions / owner steps
- Mac wake at 03:35/04:35 SGT (no pmset wake set; missed slot = AMBER) · approvals: Alpaca/Benzinga headlines, FINRA daily short volume · VAL findings F-01..F-12 tracked in docs/VAL_M-023_v1.md §6 (due 2026-10-20 → 2027-01-29)

## Housekeeping
- 2026-10-26 (owner: "if this is not getting used anywhere, delete it"): moved 8 unused files (7.8 GB) from data/ to the
  macOS Trash, folder next-day-upside-ranker-unused-data-2026-10-26: dataset_v2.parquet, dataset_v2_smoke.parquet,
  dataset_m023_smoke.parquet, wf_X_m023.npy, wf_aux_m023.npz, wf_cache_m023.json, wf_v2_cols.f32, wf_v2_cache.json.
  Nothing scheduled read them (shadow + settle read sp500-dashboard ohlcv.parquet, models/ and results/shadow/ only).
  KEPT data/dataset_m023.parquet: sp500-dashboard/pipeline/monitor_psi.py reads it nightly as M-023's PSI reference.
  Since the retirement monitor_psi skips M-023 (retired cards are not monitored), so nothing reads it nightly any more
  (2.1 GB; delete only on the owner's word — check every repo and launchd job first).
  Rebuild if ever needed: code/build_features_v2.py (dataset_v2); code/wf_m023.py and code/wf_v2.py recreate their caches.
