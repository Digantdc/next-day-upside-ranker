# M-023 — Next-day upside ranker: findings and decision (2026-10-06, 20:00 SGT)

Units: 1 bp = 0.01%, so +27 bp/day = +0.27% per day. "Excess" = the picks' return minus the equal-weight return of the whole liquid universe that day. "IC" = rank correlation between the model's ordering and what happened next; 0.03 is a real but thin signal, 0.10 would be a leak.

## 1. Verdict
1. **Do not invest off this model yet.** Independent validation rates it NOT FIT for both uses: the 2026 acceptance window (169 sessions it had never seen) fails all four pre-registered gates, and the live timing problem cuts the backtest edge roughly in half.
2. **"Stocks that rise 3–10% tomorrow" is not a target the data supports.** Volatility sets the hit rate; the model's top-10 reach the 3–10% band 1.12× as often as volatility alone predicts, and lose 3% or more 1.37× as often.
3. **There is a real, thin overnight signal** (buy in the closing auction, sell at the next open): walk-forward 2017–2025 rank IC 0.036, top-10 excess +47 bp/night gross, +27 net of a 20 bp round trip, replicated exactly and clean of leakage. It is regime-concentrated (2020–21 and high-VIX periods) and lives in low-priced volatile names.
4. **A shadow job now records the model's live picks every US session at 15:35 ET (03:35 / 04:35 SGT) with paper auction fills, no orders.** After 120 sessions it either earns a re-submission on decision-time data or is retired.
5. If you want something tradeable sooner: the same evidence says the only legs worth money are overnight holds entered at the close, in liquid names, at small size — not a next-day momentum list bought at the open.

## 2. The ask, refined
Original: a model that predicts next-day return and picks 2–10 stocks returning +3–10%, with news features, a daily run time, following the M-001/M-022 process. Refined into a decision: each US session, rank the liquid universe (about 1,650 names with ≥ $10M/day traded, price ≥ $5) by predicted next-session excess return; hold N names for one session; report the +3% hit rate against a volatility-matched base rate instead of using 3–10% as the label. Gates (IC ≥ 0.02; top-10 net ≥ +10 bp/day; hit rate ≥ 1.5× the matched rate; beat the best simple rule) were written before any model ran (SPEC.md §0, §3).

## 3. Does 3–10% work? The base rates
| volatility decile (ATR %) | P(+3% or more tomorrow) | P(−3% or worse) | median next-day return |
|---|---|---|---|
| calmest (1.6%) | 1.6% | 1.9% | +6.6 bp |
| middle (3.0%) | 7.7% | 7.3% | +5.3 bp |
| wildest (6.9%) | 21.5% | 22.1% | −8.1 bp |

Across 4.26M liquid-name days (2016–2026) the up- and down-tail rates rise together; the gap never exceeds 0.8 pp. Picking names likely to move 3–10% means picking volatile names, which lose on median. The label became "excess return rank"; 3% stays as a reported hit rate.

## 4. What the model is
XGBoost (gradient-boosted trees, depth 4, 300 rounds, 3 seeds) on within-day ranks of 50 short-horizon and price/volume features (1–21-day returns, where the close sat in the day's range, volume shocks, gaps, overnight/intraday history, ATR, momentum). Target: overnight excess return. Trained 2016→, tested one year at a time 2017–2025, 2026 held back. Benchmarks on identical days: random, ATR, 1-day reversal, close location, 12-1 momentum, two composites, ridge.

| configuration | IC (overnight) | top-5 net/night (20 bp) | top-10 net/night | top-20 net/night |
|---|---|---|---|---|
| X6 champion (trees, price/volume only) | 0.036 | +39 bp | +27 bp | +15 bp |
| ridge (linear) | 0.038 | +19 | +9 | +5 |
| best simple rule (5-day pullback + ATR) | 0.018 | −5 | −7 | −10 |
| 12-1 momentum alone | 0.036 | −7 | −6 | −8 |

Adding SEC 8-K events (earnings and material-event filings) changed nothing (IC 0.035 with, 0.035 without). Regime features changed nothing. The trees beat the linear model only in the extreme tail of the ranking — that tail is the whole book.

## 5. Why NOT FIT
- **Acceptance window (Jan–Sep 2026, never touched before):** IC +0.033 with a confidence band that includes zero; top-10 net −7.8 bp/night; no better than the simple rule (p 0.41).
- **Decision time:** training saw the 16:00 ET closing bar; a live run at 15:35 ET does not. Scoring the five late-day features one day stale (an upper bound of the damage) cuts IC 36% and the top-10 excess 43%, leaving +7 bp net with a band through zero.
- **Where the money is:** picks have a median price of $18 (28% under $10). Restricting to names trading ≥ $200M/day, or ≥ $50M/day and ≥ $20, leaves roughly zero net. Real closing/opening-auction fills on sub-$20 volatile names are unmeasured; at 40 bp costs the top-10 book is +7 bp with a band through zero.
- **Regimes and tails:** 2017–19 and 2022 earned about nothing; high-VIX periods earned +50 bp/night versus +16 otherwise; worst night −29% (2020-03-06); maximum drawdown −46% (Apr–Oct 2022).
- **Not a bounce artefact:** picks that closed near the low earned less, and more-liquid picks earned more, so the signal is a persistent overnight effect rather than a closing-print illusion. A one-night-shifted label still shows IC 0.032, so most of the signal should survive a decision-time retrain — to be measured, not assumed.

## 6. The other questions
- **Run time.** The return is overnight: a list computed after the close and bought at the next open captures the intraday leg, which averages −0.3 bp and turns negative for volatile names. So the run is pre-close: 03:35 SGT while the US is on summer time (until 1 Nov 2026), 04:35 SGT after, using the flat-rate TradingView scan (15-min delayed). The Cockpit's 07:25 SGT post-close list would be the wrong leg.
- **How many names.** The pre-registered rule (largest N whose net band stays above zero) says 20; per-dollar return falls with N (+52 / +39 / +27 / +15 bp at 3 / 5 / 10 / 20). If the model ever passes, 5 is the sensible operating size and 10 the conservative one; 2–3 names carry single-night losses of −30% to −89%.
- **News.** Public evidence: news "never seemed to contribute much" (Two Sigma competition); LLM-headline alpha decays with adoption; here the 8-K block added nothing at one day. Source decision: SEC EDGAR 8-K acceptance timestamps (free, point-in-time since 1996, same source for training and live). Excluded by terms or billing: TradingView news, GDELT on BigQuery, Reddit API, anything Yahoo-derived. Need your approval before use: Benzinga headlines via Alpaca's free tier; FINRA daily short-sale volume files. Your IBKR Gateway carries Dow Jones and Briefing.com headlines flat-rate but only about a week of history — a forward-recorded shadow feature at best.
- **Public models.** The best like-for-like result (Microsoft Qlib, Chinese A-shares, 20-seed benchmarks) tops out at next-day rank IC 0.067; trees beat deep nets on engineered features; the famous 90%+ accuracy LSTM repositories predict price levels with look-ahead and are not evidence. Our 0.036 sits inside the published range.

## 7. M-001 and M-022 assessed (docs/ASSESSMENT_M001_M022.md)
M-001 did feature hygiene, calibration and a seven-lane validation well, but one out-of-time window hid a 2020–22 regime failure, the universe had no delistings, and the champion rule was written after the results. M-022 fixed most of that (pre-registered probe and gates, benchmark ladder, exact replication, shadow publication, monitored triggers) but its production rule was beaten by an unregistered one and its gates never required beating the best benchmark. M-023 kept the M-022 discipline and added: a must-beat-benchmark gate, a hit-rate gate against a volatility-matched base rate, an explicit leg/run-time decision from a pre-registered probe, an untouched acceptance window read once by the validator, and a leakage control pair (shuffled and shifted labels).

## 8. What runs now, and the path to a usable model
Installed 2026-10-06 20:20 SGT, localhost only, nothing published or registered:
- `com.digant.m023.shadow` runs Tue–Sat 03:35 and 04:35 SGT (the script keeps the slot that equals 15:35 ET, so the 1 Nov clock change is handled): one flat-rate TradingView scan, features on history plus the partial day bar, scores from the frozen 3-seed model trained through 2026-09-03, top-20 picks plus the three benchmark lists, a min-priority push "M-023 SHADOW (not fit, no orders)" with the top-5. First run: Wed 7 Oct 03:35 SGT.
- `com.digant.m023.settle` runs Tue–Sat 07:45 SGT after the Cockpit close job: official close and open prints as paper MOC/MOO fills, the decision-time gap (15:35 snapshot vs the close), overnight and close-to-close results versus the universe and the benchmarks, a ledger, and a GREEN/AMBER/RED verdict. First settlement: Thu 8 Oct.
- Checks done: scanner bar equals the official bar on the last completed session (100% of closes), the live feature path matches the training features bit-exactly in builder mode, 17 tests pass. Kill switch: `launchctl bootout gui/$(id -u)/com.digant.m023.shadow` (and `.settle`); mute pushes with `touch state/NO_NOTIFY`.
- Owner steps: (1) the Mac must be awake at 03:35/04:35 SGT — no wake schedule is set (the pending `pmset repeat wakeorpoweron` item from the platform brief would need 03:30, not 04:25); a missed slot is logged AMBER, not recovered. (2) Model Hub registration is one command when you say "publish M-023"; it would reach the public site through the 21:00 gap deploy, so it is not done. (3) Approvals if you want headline text or short-volume features tested: Alpaca/Benzinga headlines; FINRA daily short-sale files.

Path (validation §7): at least 120 shadow sessions; retrain on the 15:35 snapshot features the shadow records; costs at the measured auction level; a new hashed pre-registration judged only on data after 2026-09-04; monitoring triggers already defined (RED if the 60-session top-10 net at 40 bp falls below −10 bp/night or the IC t-stat turns negative).

## 9. Files
SPEC.md (brief, probe, pre-registration, verdict) · PROJECT_STATE.md · probe/PROBE_RESULTS.md · research/RESEARCH.md · results/WF_REPORT.md · docs/VAL_M-023_v1.md · docs/ASSESSMENT_M001_M022.md · docs/DEV_M-023_v1.md · docs/MON_M-023_plan.md · MODEL_CARD.json · code/ (build_dataset, wf, finalize, score_shadow, settle_shadow) · results/shadow/ (ledger, latest.json).
