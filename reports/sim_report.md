# Series simulator results

## Scenario design

- 2026 holdout matchup: `T1` vs `Hanwha Life Esports` (`LCK|Hanwha Life Esports|T1|2026-09-02|015`), Oracle's Elixir, Bo5. It was selected from eligible five-game series by prior-pool depth, not predicted win probability.
- Each policy ran 10,000 simulated series with seed 42; confidence intervals are 95% Wilson intervals for the simulated win probability.
- `greedy` always chooses the currently available champion with the highest P04 `p_shrunk`; `reserve` skips that champion when its value is above `tau`, the lookahead permits future use, and the game cannot clinch the series.
- The rival is always greedy. Both teams use P04 pools built strictly before the first game's calendar day. Fearless locks both teams' ten picked champions through the P03 `SeriesState`.
- Side schedule is a parameter (`Blue, Red, Blue, Red, Blue` for this run); the alternating pattern is a scenario input, not a claim about every league's rules.
- `ban_rate=0.10` independently models each ban slot's chance of removing the targeted opponent player's best available champion. Full draft bans and pick/ban strategy are not modeled.
- The P06 calibrated model supplies each game's win probability; Elo is updated after simulated game results using P06's K=20 update.

## Tuning using 2025 only

`tau` and `lookahead` were selected using the P05 game-5 training candidate `LCKC|KT Rolster Challengers|T1 Esports Academy|2025-09-25|008` from 2025 only (300 simulated series per grid point). The objective was the reserve team's simulated series win probability against a greedy opponent; ties prefer a higher (more conservative) `tau`, then shorter lookahead. A champion's reserve value is its P04 `p_shrunk` score. No 2026 outcomes were used for this choice. This single-series tuning sample is small and may overfit.

Tuning used a single series and the objective was flat; the selected values are not informative.

| tau | Lookahead | 2025 simulated win probability |
|---:|---:|---:|
| 0.25 | 1 | 0.500 |
| 0.35 | 1 | 0.500 |
| 0.45 | 1 | 0.500 |
| 0.55 | 1 | 0.497 |
| infinity | 1 | 0.497 |
| 0.25 | 2 | 0.500 |
| 0.35 | 2 | 0.500 |
| 0.45 | 2 | 0.500 |
| 0.55 | 2 | 0.497 |
| infinity | 2 | 0.497 |

Selected `tau=0.45`, `lookahead=1`.

## 2026 holdout matchup

**Under this model, saving comfort champions did not improve series odds.**

| Team A policy | Team B policy | Team A series win probability (95% interval) | Mean games |
|---|---|---:|---:|
| greedy | greedy | 0.474 (0.464-0.483) | 4.17 |
| reserve | greedy | 0.471 (0.462-0.481) | 4.17 |

Reserve minus greedy: **-0.0022** (95% paired Monte Carlo bootstrap interval -0.0034 to -0.0011); -0.22 percentage points. This difference has no practical value for this single matchup and is not causal evidence or a result to generalize to all teams or leagues.

## Counterfactual replay

The replay fixes games 1 and 2 from the selected 2025 P05 game-5 series (Team A: `T1 Esports Academy`; score 1–1). Both rows use the same teams, Fearless locks, score, Elo state, and seed; only Team A's policy changes.

| Team A policy | Series win probability (95% interval) | Simulations |
|---|---:|---:|
| greedy | 0.552 (0.542-0.562) | 10,000 |
| reserve | 0.551 (0.542-0.561) | 10,000 |

The reserved picks below are from the first seeded reserve continuation, not a frequency over all repetitions.

Example reserved champions:

- Game 3: T1 Esports Academy, Guti: `Azir`
- Game 3: T1 Esports Academy, Haetae: `Renekton`
- Game 3: T1 Esports Academy, Vincenzo: `Wukong`
- Game 3: T1 Esports Academy, Cloud: `Neeko`
- Game 3: T1 Esports Academy, Smash: `Kai'Sa`
- Game 4: T1 Esports Academy, Guti: `Azir`
- Game 4: T1 Esports Academy, Haetae: `Renekton`
- Game 4: T1 Esports Academy, Vincenzo: `Lillia`
- Game 4: T1 Esports Academy, Cloud: `Neeko`
- Game 4: T1 Esports Academy, Smash: `Kai'Sa`

> Scenario analysis. The real opponent would have adapted differently.

## Limitations

- P04 pools omit champions with no prior record; P04's shrinkage and comfort-set thresholds are held fixed.
- The ban model is a probability-based reduction of the best available champion pool, not a full draft simulator. No role matchup, champion synergy, side-selection adaptation, substitutions, or opponent adaptation is represented.
- Tuning used one 2025 series and the P06 model; uncertainty in model fit and tuning is not included in the reported Monte Carlo intervals.
- The intervals quantify simulation variability for the fixed scenario, not uncertainty across teams, leagues, patches, or model specifications.
- Results are scenario analysis, not causal evidence. No claim is made that reserve improves real-world series outcomes.
