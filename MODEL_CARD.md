# GAMEFIVE P06 win model card

## Model details

- **Version:** P06 calibrated logistic model from `src/gamefive/models/win_model.py`.
- **Task:** Estimate a team's probability of winning one game from pre-game Elo, player comfort,
  first-time picks, Fearless depletion, game number, side, and patch information.
- **Intended use:** Exploratory, retrospective analysis of professional League of Legends series.
- **Out of scope:** Betting, player ranking, team selection, causal claims, or guaranteed match
  predictions.

## Training and evaluation data

The model uses Oracle's Elixir 2025–2026 game/pick data. All series stay within a chronological
split; the final pre-2026 segment is reserved for Platt calibration and the 2026 season is the
held-out test. The test contains **10,002 games**, **4,538 series**, and **20,004 team-game rows**.
Comfort pools use picks strictly before the start of the target game's calendar day. GRID is not
used to train or test P06.

## Metrics

| Model | Test Brier | 95% series-bootstrap interval |
|---|---:|---:|
| Elo-only | 0.2237 | 0.2207–0.2267 |
| Calibrated logistic | 0.2218 | 0.2187–0.2252 |

The paired Brier difference (logistic minus Elo-only) is **-0.0019** (95% paired series-bootstrap
interval **-0.0025 to -0.0011**, **4,538 series**). This is predictive evidence on one temporal
holdout, not a causal effect or a guarantee of better real-world outcomes. The full metric table,
additional metrics, and methodology are in [`reports/model_report.md`](reports/model_report.md) and
[`METHODOLOGY.md`](METHODOLOGY.md).

## Known limitations and risks

- The model reflects Oracle's Elixir coverage and its uneven league, patch, and player composition;
  large leagues contribute more observations.
- Player identities and role labels may be incomplete or inconsistent. Same-day cutoffs reduce
  leakage but can discard within-day ordering information.
- The 2026 test is one held-out season. Calibration and predictive performance may shift across
  seasons, leagues, patches, or rule variants.
- The P06 feature explanation reports linear-predictor contributions on the log-odds scale, not
  percentage-point changes in win probability.
- The public Streamlit fixture uses a hand-specified synthetic estimator, not this trained model.

## Appropriate interpretation

Use the model as one component of an exploratory workflow and report its holdout metrics and
uncertainty. Do not treat feature associations as causal, infer player quality from the output, or
use the estimate as a betting or coaching recommendation without independent validation.