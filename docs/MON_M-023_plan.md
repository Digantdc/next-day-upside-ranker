# MON M-023 — monitoring plan for the shadow run (VAL_M-023_v1 F-07 / §7.6)

**SHADOW — NOT FIT — no orders.** The model is rated NOT FIT for both uses; this plan monitors the paper (shadow) run that
VAL §7.1 permits and collects the evidence a re-submission needs (§7.2: ≥ 120 shadow sessions on data after 2026-09-04).
Owner: Digant (every row). Written 2026-10-06 before the first live session; the trigger block (§2) is hashed into
experiments.log so later edits are visible.

## 1 Data flow
| step | when (SGT) | job | writes |
|---|---|---|---|
| Snapshot + score | 03:35 (US on EDT) / 04:35 (EST), Tue–Sat; guard keeps 15:20–15:52 ET | launchd com.digant.m023.shadow → code/run_shadow.sh → code/score_shadow.py | results/shadow/snap_<t>.parquet, picks_<t>.json, latest_picks.md, state/shadow_last.json, state/shadow.log; one min-priority ntfy push (top-5) |
| Official bars | 06:15–07:25 | Cockpit close job (not ours; read-only) | sp500-dashboard/data/ohlcv.parquet |
| Settle + monitor | 07:45, Tue–Sat | launchd com.digant.m023.settle → code/run_settle.sh → code/settle_shadow.py | ledger.parquet (one row per pick per day), daily.parquet (one row per date), latest.json; state/settle.log; a min-priority push when the verdict changes |
| Monthly report | first settle run of a month (previous month), or by hand | `python3 code/settle_shadow.py --month YYYY-MM` | docs/MON_M-023_<YYYY-MM>.md |

A snapshot of day t settles when bar t+1 exists (the second morning after it); paper fills are MOC = official close t and
MOO = official open t+1 from ohlcv.parquet. No auction-imbalance feed exists on a flat-rate source, so imbalance is not
recorded (VAL §7.1 gap, stated).

## 2 Metrics, thresholds, actions (pre-registered)
| # | metric (definition) | threshold / trigger | frequency | action |
|---|---|---|---|---|
| M1 | History freshness: ohlcv.parquet last US date = previous NYSE session at 15:35 ET | otherwise the run aborts (exit 2, no picks) | every run | check the Cockpit close job (`bin/cockpit status`); no back-fill of a missed snapshot (it cannot be re-created after the close) |
| M2 | Snapshot coverage: names with a day-t scanner bar / names in the previous session | < 80% → abort; no snapshot for the last completed session → **AMBER** | every run / daily | check scanner, Mac awake at 03:35/04:35 SGT, launchd log |
| M3 | Settlement backlog: snapshots unsettled for > 3 sessions; ohlcv.parquet last US bar < last completed session | **AMBER** | daily | check the Cockpit close job; settle re-runs automatically |
| M4 | Decision-time gap: share of the snapshot X6 top-10 also in the top-10 re-scored on the official close bar | < 50% on the latest settled session → **AMBER** | daily; monthly mean | informational for VAL §7.3; persistent AMBER = the snapshot is not the trained information set |
| M5 | Feature drift: rank rho snapshot vs close of r_1d, clv_1d, oc_1d, range_pct_1d, vol_z_1d; mean abs snapshot-vs-close price gap (bp, t10 and top-10) | information (monthly table) | daily / monthly | read with M4; a fall in rho without a price gap points at volume (vol_z_1d) |
| M6 | Discrimination: daily Spearman IC of the snapshot X6 score vs y_co over t10; Newey-West (lag 5) t of the last 60 sessions | **RED** if NW t < 0 after ≥ 60 settled sessions | daily / monthly | owner review within a week → retire or record why it continues |
| M7 | Outcome: X6 top-10 net excess at 40 bp (excess vs t10 equal weight − 40 bp), 60-session rolling mean | **RED** if < −10 bp/day after ≥ 60 settled sessions | daily / monthly | as M6 |
| M8 | Benchmarks on the same days: X6 − B6 (compB) and X6 − B3 (−clv_1d), top-5 and top-10 excess; B4 (12-1) alongside | information; S4 evidence for a re-submission | monthly | none in shadow |
| M9 | Upside claim (Use B): top-10 hit3 (y_cc ≥ 3%) and hit3_co, always quoted with the down-move rate | information | monthly | never quote alone (VAL §7.7) |
| M10 | Seed agreement: rank rho between the 3 seed scores at scoring (picks JSON) | < 0.95 → investigate | every run | model file integrity (manifest md5s) |

Verdict in latest.json: **RED** if M6 or M7 fires; else **AMBER** if M2, M3 or M4 fires; else **GREEN**. GREEN/AMBER/RED
is the shadow run's operational status — the model rating stays NOT FIT whatever the colour. Before 60 settled sessions
RED cannot fire (latest.json says so).

## 3 Retraining
None. The frozen 3-seed X6 (models/manifest.json, trained 2016-01-04..2026-09-03) is scored unchanged until a re-submission
(VAL §7.2–7.3: new hashed pre-registration, decision-time training set, costs at the measured level).

## 4 Kill switch
```
launchctl bootout gui/$(id -u)/com.digant.m023.shadow
launchctl bootout gui/$(id -u)/com.digant.m023.settle
rm ~/Library/LaunchAgents/com.digant.m023.shadow.plist ~/Library/LaunchAgents/com.digant.m023.settle.plist   # permanent
touch "~/Trading View/next-day-upside-ranker/state/NO_NOTIFY"                                   # mute pushes only
```
Re-enable: copy launchd/*.plist back to ~/Library/LaunchAgents/ and `launchctl bootstrap gui/$(id -u) <plist>` (a plist
edit is inert without bootout + bootstrap).

## 5 Poll
`tail -5 state/shadow.log state/settle.log` · `cat results/shadow/latest_picks.md` · `python3 -m json.tool results/shadow/latest.json`.
