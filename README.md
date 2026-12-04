# Next-Day Upside Ranker (M-023)

Which liquid US stocks gain the most overnight, from the close to the next open? M-023 is a pre-close daily
cross-sectional ranker built to the platform's model-risk discipline: pre-registered spec, point-in-time data,
trivial benchmark first, chronological walk-forward, independent challenge.

Status: **validated, NOT FIT**. It runs in shadow only (paper fills at official prints, no orders) so its live
record keeps accumulating. Part of [markets.digantdc.com](https://markets.digantdc.com) (Model Hub).

| Where | What |
|---|---|
| `SPEC.md`, `MODEL_CARD.json` | refined brief, hypotheses, model card |
| `docs/` | development and monitoring documents |
| `research/` | survey of public next-day-return work and data sources |
| `probe/`, `validation/` | base-rate probes and validation tests |
| `code/` | dataset, walk-forward, shadow scoring (`run_shadow.sh`) and settlement (`run_settle.sh`) |
| `launchd/` | scheduler templates (replace `__HOME__`) |

Data is not included: panels are built from the Trading Cockpit's TradingView pipeline and stay local
(`data/`, `state/` and large artefacts are gitignored).
