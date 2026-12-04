# Assessment of the two incumbent model programmes (2026-10-06) — what M-023 keeps, fixes and adds

Sources: growth-model/PROJECT_STATE.md + MOONSHOT_V2_VALIDATION findings; swing-excess-ranker/PROJECT_STATE.md, SPEC v0.3, VAL v1/v2 findings.

## M-001 Moonshot Odds (P(+150% in 12m), RF depth 6, OOT AUC 0.846)
| | finding |
|---|---|
| Done well | SPEC before data; feature hygiene (corr > 0.9 pruned, VIF < 10); parsimony swap (XGB won CV, lost OOT → RF kept); two out-of-time windows with CIs; isotonic calibration; 7-lane independent validation with a written report; v2 added point-in-time SEC fundamentals (filing-date joins); v3 fixed the rolling cutoff (train only on cohorts whose labels had resolved) and added a regime gate; quarterly retrain trigger keyed on PSI. |
| What broke (validation) | Total survivorship (0 delisted names → lifts are upper bounds); walk-forward 2020–22 AUC ≈ 0.5 and the 2021 top-20 lost 47% — one OOT window hid a regime failure; isotonic plateau → rank-only use; the $10M liquidity floor cut precision 17→13.7%; the momentum block hurt OOT; champion chosen before the rule was written; no delisting register. |
| Carried into M-023 | Validation by *year* (not one OOT window); regime reporting; rank-vs-level stated; parsimony swap rule; PSI-keyed retrain; a universe that includes delisted names (2016→). |

## M-022 Swing Excess Ranker (21-session excess, XGB on within-date ranks, IC +0.024)
| | finding |
|---|---|
| Done well | Brief refined with "what the evidence forces"; feasibility probe pre-registered and run BEFORE modelling; within-date demeaned target; benchmark ladder on identical folds; walk-forward 2016–2025 plus an untouched acceptance window; S1–S5 success criteria written first; exact book backtest with costs, tranches, disaster stop, scenarios, Monte Carlo; calibration + PBO + deflated Sharpe; independent replication (exact, 18 markets); shadow publication with the benchmark's picks logged beside the model's; monitor with a trigger (rank rho < 0.5) and a diagnosed false alarm; v2 pre-registered before any run; per-market FIT ratings with tracked conditions. |
| What broke | The v1 champion rule was written after the results (V-01); 0/30 configurations passed S1+S2 — the signal is thin; the production rule (score/ATR) created a utilities-sector artefact and the un-registered raw-score rule beat it 18/18; the gates never required beating the strongest benchmark (12-1 momentum beat the champion by 6.5pp/yr); the EDGAR symbol map matched 0% of delisted names so coverage flags encoded survival; 0/25 books beat SPY; daily lists had 27% day-to-day overlap. |
| Carried into M-023 | Everything in "done well", plus the fixes: the selection rule (raw-score top-N) and a must-beat-the-best-benchmark gate (S4) are in SPEC v0.1 before any run; stability (S5) is measured because at one session turnover IS the cost; the EDGAR/news symbol map must be point-in-time (checked on delisted names before use). |

## What M-023 adds beyond both
1. Outcomes settle the next day, so monitoring is daily and the first acceptance read is weeks, not months, away.
2. Explicit leg analysis (overnight vs intraday vs close-to-close) decides the run time instead of assuming "buy at the open".
3. A hit-rate gate against an ATR-matched base rate (S3) so "3–10%" cannot be satisfied by simply picking volatile names.
4. News/events as an increment on identical folds, from a point-in-time source, with the no-news reversal / news-drift distinction tested rather than assumed.
5. The honest ceiling is written down first (IC 0.02–0.05; 51–53% direction); a NOT FIT verdict with measured numbers is an accepted outcome.
