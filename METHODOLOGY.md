# Methodology

## Sources and series reconstruction

Oracle's Elixir 2025–2026 game, pick, ban, and series CSV exports are the source for the public
aggregate reports. GRID game metadata and draft-event feeds are processed separately for local
cross-source analysis; no GRID values are pooled into the published OE metrics, and GRID-derived
statistics remain private pending written terms review. Software licensing does not grant data
rights; see `DATA_NOTICE.md`.

Games are grouped by the ETL's stable series key and ordered by date, game number, and game ID.
Missing or inconsistent game metadata is retained in quality outputs but excluded from analyses
that require a consistent Bo3/Bo5. The reproducible Fearless state uses `both_teams` scope: every
champion picked by either team in a completed game is locked for both teams in later games of that
series. The P03 engine validates draft actions against its configured champion universe; tournament
first-selection mappings remain a parameter and are not assumed universal.

## Final P05 reading

The measured comfort-pool blocked share rises from 0% in game 1 to 59.2% in game 5
(n=3,517 Game-5 player-games), while
first-time picks rise from 22.6% to 30.0%. Pool blocking is largely mechanical under Fearless
rules. The familiarity association is negative after team/player controls (-0.092 log-odds;
95% CI -0.120 to -0.064), but is nearly zero in the ten major leagues (-0.014; 95% CI -0.058 to
0.030). The exhaustion occurs; its cost in wins is not detected with these data. These are
observational associations, not causal effects; final OE-only details and sample sizes are in
`reports/depletion_public_summary.md`. The separate GRID comparison is not pooled or published
while its data terms remain unconfirmed.

## Player-champion pools

For a prediction at `as_of_date`, only active player picks with `date < as_of_date` are included. A
game on the cutoff date is excluded. Rows with an explicit non-active participation status or a
team/inactive position are excluded. When an Oracle's Elixir player ID is missing, `name:<player>`
is used as a clearly marked fallback key; rows with neither ID nor player name are excluded.

The prior is the pooled win rate over the eligible historical picks. Each player-champion cell is
shrunk toward that prior using

`p_shrunk = (wins + k * p_prior) / (n + k)`.

`estimate_k` uses the method of moments for beta-binomial rates. It estimates the between-cell
variance by subtracting expected binomial sampling variance from the observed variance of cell
rates, then solves `Var(theta) = p * (1 - p) / (k + 1)`. If the estimated between-cell variance
is non-positive, the function warns and uses `k = 1,000,000`, avoiding an unsupported claim of
heterogeneity. The reported `p_low` and `p_high` are equal-tailed 95% beta-posterior intervals.

## Comfort-set thresholds (fixed before P05)

The comfort-set thresholds were fixed on 2026-12-29, before examining P05 exhaustion outcomes, in
`src/gamefive/models/pool_config.py`:

- `COMFORT_MIN_GAMES = 3` excludes one- and two-game cells as unreliable evidence.
- `COMFORT_TOP_SHARE = 0.8` retains eligible champions in descending `p_shrunk` order until their
  historical pick counts cover at least 80% of that player's total historical picks. Ties are
  broken by sample size and then champion name. Sparse cells remain in the coverage denominator
  but cannot enter the comfort set.

These constants must not be tuned against P05's exhaustion curve. For an evaluation game, rebuild
the pool using that game's date as the exclusive `as_of_date`; never use the game result itself or
future picks in its pool.

## Experience and depletion analysis

`prior_games` is the count of earlier games in which the same player used the same champion. Rows
are ordered by match date, game number, then game ID; the current game is never counted. Familiar
picks are defined as `prior_games >= 3`.

Q1 confidence intervals resample complete series clusters. The current P05 run used 500 bootstrap
replicates with seed 42, following the requested run setting. Q2 is a logistic regression with
experience groups `0`, `1-2`, and `3+`, team and
player fixed effects, and standard errors clustered by series. Its reported experience coefficient
contrasts `3+` with `0`; the `1-2` group is a separate model indicator. Small L2 regularization is
applied only to the nuisance fixed effects for numerical stability.

Two robustness specifications are reported separately: champion-by-patch fixed effects added to
team/player controls, and a continuous prior champion usage share (prior uses of that champion
divided by all prior player picks), scaled per 10 percentage points. Neither specification is
combined with the primary contrast.

For Q3, each target series gets a comfort-pool snapshot at the start of its calendar day with an
exclusive cutoff. This deliberately excludes all same-day picks, avoiding within-day leakage when
match ordering is ambiguous. The static dark-theme PNG is drawn from the same Plotly traces as the
interactive HTML; the repository environment has no static Plotly renderer, so the PNG uses Pillow
without installing another package.

## Per-game victory model

`src/gamefive/models/win_model.py` builds one observation for each team in a game. Team Elo is
league-local, starts at 1,500, and updates with K=20 only after features for that timestamp are
recorded; games sharing an identical timestamp are evaluated from the same pre-update ratings.
Player-champion comfort snapshots use the start of the target game's calendar day as their
exclusive cutoff, consistently excluding every same-day pick. `prior_games` and Fearless depletion
use only earlier games in the series.

For performance, eligible player-champion `(n, wins)` cells are aggregated once by day and then
updated incrementally as game-day cutoffs advance. The builder recomputes the pooled prior, P04's
method-of-moments `k`, and `p_shrunk` from those cumulative cells; equivalence with
`build_player_pools` is covered by a synthetic test. Posterior interval columns are omitted from
these snapshots because the victory model does not use them.

The temporal split keeps every series intact: pre-2026 series are divided chronologically into a
training segment and a final 20% calibration segment, while 2026 series are held out for testing.
Platt calibration is fitted only on the calibration segment. HistGradientBoosting is retained only
if its calibrated validation Brier score beats the Elo-only baseline by at least 0.005. Test
confidence intervals resample complete series with seed 42. The logistic Brier difference from
Elo-only is paired by series: -0.0019 (95% interval -0.0025 to -0.0011) over 4,538 held-out
series. It is predictive evidence on this split, not a causal effect. The fitted logistic model is
written to the Git-ignored `models/` directory; it must not be committed.

## Fearless series simulation

`src/gamefive/sim/series.py` simulates best-of-three or best-of-five series. Each team's `TeamPools`
contains the five game-one players and their P04 player-champion estimates as of the start of that
game's calendar day. `greedy` takes each player's highest-`p_shrunk` available champion. `reserve`
skips that champion when its `p_shrunk` exceeds `tau`, the configured lookahead leaves a future game,
and using it now cannot clinch the series. Every picked champion from both teams is passed through
P03 and locked after the game closes.

Full bans are not replayed. Each ban slot independently has probability `ban_rate` of removing a
random opposing player's best available pool champion for that game; otherwise it is an inert
placeholder. This is a reduced availability model, not an opponent's ban strategy. The P06 calibrated
model supplies the team-A game probability from the simulated picks and pre-game Elo; Elo updates
after each simulated result. Replay first applies the actual picks/results from games one and two,
then continues from the resulting Fearless locks, score, and Elo state.

P07 tunes `tau` over `0.25`, `0.35`, `0.45`, `0.55`, and infinity, and lookahead over one or two
games, using 300 series per grid point on one 2025 P05 game-five candidate. The selected values were
`tau=0.45` and lookahead `1`. The 2026 holdout matchup was selected from eligible five-game series
by maximum minimum prior champion-pool depth, not by predicted outcomes. Its default side schedule
was Blue/Red alternating; this is a parameter and must be adjusted for a league's verified rule.
Each policy ran 10,000 series with seed 42 and `ban_rate=0.10`. Policy win probabilities use 95%
Wilson intervals; the `reserve - greedy` interval uses 2,000 paired Monte Carlo bootstrap samples.
The selected tuning grid was flat on one 2025 series and its chosen values are not informative.

Under this model, saving comfort champions did not improve series odds. The 2026 reserve-minus-
greedy difference was -0.0022 (95% paired interval -0.0034 to -0.0011), or -0.22 percentage
points; this has no practical value for this single scenario and does not generalize. Tuning was
flat over one 2025 series, so `tau=0.45` and lookahead `1` are not informative choices. The 2025
counterfactual compares greedy and reserve with the same first two games fixed at a 1–1 score; see
`reports/sim_report.md` for both probabilities, intervals, names, and limitations. The real
opponent would have adapted differently.

## Limitations and what we cannot claim

- The results are observational and scenario-based; they do not establish that Fearless causes a
  win-rate change or that a team should choose reserve over greedy.
- OE coverage, player identity quality, league representation, patch differences, and missing
  same-day ordering can bias estimates; GRID is a separate unpooled source whose metrics stay local.
- P06 has one temporal holdout year and is not a betting, scouting, player-ranking, or outcome
  guarantee. The public Streamlit app defaults to clearly labeled synthetic demo data.
- P07 models availability reduction rather than full draft strategy and uses a single holdout
  matchup; opponent adaptation and uncertainty across matchups are not represented.
- Local full-mode summaries and raw/derived data are not public until data rights are confirmed.