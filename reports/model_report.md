# Oracle's Elixir victory model

## Evaluation design

- Training cutoff: 2025-12-31; the last chronological 20% of pre-cutoff series were reserved for Platt calibration.
- Test: 2026-01-01 through 2026-12-20; 10,002 games in 4,538 whole series (20,004 team-game rows).
- Series are grouped before temporal splitting; no series crosses train, calibration, and test. Series crossing the cutoff were excluded: 0.
- Elo starts at 1,500 in each league and updates by K=20 only after a game's pre-game features are recorded. Comfort-pool snapshots use picks strictly before the start of the target game's calendar day, excluding all same-day picks.
- Test rows with a known patch: 100.0%; missing patches use only the missingness indicator and an imputed category.
- Confidence intervals resample complete test series (500 replicates, seed 42).

## Test metrics

| Model | Metric | Estimate | 95% series-bootstrap interval | Series | Team-games |
|---|---|---:|---:|---:|---:|
| side_only | brier | 0.2488 | 0.2483 to 0.2493 | 4,538 | 20,004 |
| side_only | log_loss | 0.6908 | 0.6898 to 0.6917 | 4,538 | 20,004 |
| side_only | auc | 0.5357 | 0.5268 to 0.5446 | 4,538 | 20,004 |
| elo_only | brier | 0.2237 | 0.2207 to 0.2267 | 4,538 | 20,004 |
| elo_only | log_loss | 0.6379 | 0.6312 to 0.6448 | 4,538 | 20,004 |
| elo_only | auc | 0.6854 | 0.6733 to 0.6968 | 4,538 | 20,004 |
| logistic | brier | 0.2218 | 0.2187 to 0.2252 | 4,538 | 20,004 |
| logistic | log_loss | 0.6338 | 0.6270 to 0.6410 | 4,538 | 20,004 |
| logistic | auc | 0.6917 | 0.6790 to 0.7035 | 4,538 | 20,004 |

## Comparison with team strength

Paired Brier difference (logistic - Elo-only): -0.0019; 95% series-bootstrap interval -0.0025 to -0.0011; n=4,538 series.
The paired interval is below zero, consistent with a lower Brier score for the logistic on this held-out sample; this is not a causal claim.
HistGradientBoosting was not retained: it did not beat the Elo-only validation Brier by the predeclared 0.005 margin.

## Main-model coefficients

Coefficients are for standardized numeric inputs and one-hot categorical terms; their sign is conditional association, not causal effect.

| Encoded feature | Coefficient |
|---|---:|
| `numeric__team_strength_diff` | +0.6686 |
| `categorical__side_Red` | -0.1898 |
| `categorical__side_Blue` | +0.1898 |
| `numeric__comfort_sum_diff` | +0.0942 |
| `numeric__first_time_count_diff` | -0.0821 |
| `numeric__depletion_depth` | +0.0067 |
| `numeric__game_number` | -0.0051 |
| `categorical__patch_15.02` | +0.0007 |
| `categorical__patch_15.01` | +0.0006 |
| `categorical__patch_15.04` | -0.0004 |
| `categorical__patch_15.03` | -0.0004 |
| `categorical__patch_15.08` | -0.0003 |
| `categorical__patch_15.07` | -0.0002 |
| `categorical__patch_15.09` | -0.0002 |
| `categorical__patch_15.05` | -0.0002 |
| `categorical__patch_15.06` | +0.0002 |
| `categorical__patch_15.13` | +0.0001 |
| `categorical__patch_15.10` | -0.0001 |
| `categorical__patch_15.14` | +0.0001 |
| `categorical__patch_15.15` | +0.0001 |

## Example explanation format

Each value is a coefficient × transformed-feature contribution on the linear predictor's log-odds scale, not a percentage-point change in win probability.

- categorical__side_Blue: +0.1898 log-odds
- numeric__team_strength_diff: +0.0932 log-odds
- numeric__comfort_sum_diff: +0.0091 log-odds
- numeric__depletion_depth: -0.0045 log-odds
- numeric__game_number: +0.0042 log-odds

## Limits

- The test covers 2026 Oracle's Elixir games only; results are not transferable to GRID.
- Match outcomes and draft choices are observational; coefficients are not causal effects.
- Missing patch rows remain in the evaluation with a missingness flag; patch categories are learned only from known patch values in the training data.
- The model is calibrated on a held-out 2025 time segment. The 2026 test was not used for calibration, threshold selection, or model selection.
