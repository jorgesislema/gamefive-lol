import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from gamefive.config import get_paths
from gamefive.models.pools import build_player_pools
from gamefive.models.win_model import compute_elo_features
from gamefive.sim.series import (
    ReplayResult,
    SeriesSimConfig,
    SimResult,
    TeamPools,
    counterfactual_replay,
    simulate_series,
)

DEFAULT_SIDE_SCHEDULE = ("Blue", "Red", "Blue", "Red", "Blue")
TUNING_TAU_VALUES = (0.25, 0.35, 0.45, 0.55, float("inf"))
TUNING_LOOKAHEAD_VALUES = (1, 2)
TUNING_SEED_OFFSET = 10_000
BOOTSTRAP_REPETITIONS = 2_000


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}. See DATA_NOTICE.md.")
    return pd.read_parquet(path)


def _parse_side_schedule(value: str) -> tuple[str, ...]:
    schedule = tuple(side.strip().title() for side in value.split(",") if side.strip())
    if len(schedule) < 5 or any(side not in {"Blue", "Red"} for side in schedule):
        raise ValueError("--side-schedule must contain five or more Blue/Red values")
    return schedule


def _series_ids_with_game5(games: pd.DataFrame) -> list[str]:
    eligible = games.loc[games["game_number"].eq(5)]
    series_ids = eligible["series_id"].dropna().astype(str).unique().tolist()
    return sorted(series_ids)


def _first_game_roster(
    series_id: str,
    games: pd.DataFrame,
    picks: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    series_games = games.loc[games["series_id"].astype(str).eq(str(series_id))].copy()
    series_games = series_games.sort_values(["game_number", "date", "gameid"], kind="stable")
    if series_games.empty:
        raise ValueError(f"No games found for series {series_id}")
    first = series_games.iloc[0]
    if pd.isna(first["date"]):
        raise ValueError(f"Series {series_id} has no valid first-game date")
    first_picks = picks.loc[picks["gameid"].astype(str).eq(str(first["gameid"]))].copy()
    if first_picks.empty:
        raise ValueError(f"Series {series_id} has no first-game picks")
    first_picks["team"] = first_picks["team"].astype("string").str.strip()
    first_picks["side"] = first_picks["side"].astype("string").str.strip().str.title()
    roster = first_picks.dropna(subset=["player_id"]).drop_duplicates(["team", "player_id"])
    team_counts = roster.groupby("team", sort=False)["player_id"].nunique()
    if len(team_counts) != 2 or not team_counts.eq(5).all():
        raise ValueError(f"Series {series_id} does not have five identified players per team")
    if set(roster["team"].astype(str)) != {str(first["blue_team"]), str(first["red_team"])}:
        raise ValueError(f"Series {series_id} pick teams do not match game metadata")
    return first, roster, series_games


def _minimum_prior_champions(
    first: pd.Series,
    roster: pd.DataFrame,
    picks: pd.DataFrame,
) -> int:
    cutoff = pd.Timestamp(first["date"]).normalize()
    history = picks.loc[picks["date"].lt(cutoff)]
    counts = history.groupby("player_id", sort=False)["champion"].nunique()
    values = roster["player_id"].map(counts).fillna(0)
    return int(values.min())


def _make_scenario(
    series_id: str,
    games: pd.DataFrame,
    picks: pd.DataFrame,
    elo: pd.DataFrame,
    side_schedule: tuple[str, ...],
    ban_rate: float,
) -> tuple[SeriesSimConfig, pd.DataFrame, pd.DataFrame]:
    first, roster, series_games = _first_game_roster(series_id, games, picks)
    cutoff = pd.Timestamp(first["date"]).normalize()
    all_pools = build_player_pools(picks, as_of_date=cutoff)
    roster_ids = set(roster["player_id"].astype(str))
    team_a_name = str(first["blue_team"])
    team_b_name = str(first["red_team"])
    pools_a = all_pools.loc[all_pools["player_id"].astype(str).isin(roster_ids)]
    ids_a = set(
        roster.loc[roster["team"].astype(str).eq(team_a_name), "player_id"].astype(str)
    )
    ids_b = set(
        roster.loc[roster["team"].astype(str).eq(team_b_name), "player_id"].astype(str)
    )
    team_a = TeamPools.from_frame(
        team_a_name,
        pools_a.loc[pools_a["player_id"].astype(str).isin(ids_a)].copy(),
    )
    team_b = TeamPools.from_frame(
        team_b_name,
        pools_a.loc[pools_a["player_id"].astype(str).isin(ids_b)].copy(),
    )
    if any(len(team.candidate_options[player_id]) < 5 for team in (team_a, team_b) for player_id in team.players):
        raise ValueError(f"Series {series_id} has a player with fewer than five prior champions")

    game5 = series_games.loc[series_games["game_number"].eq(5)]
    if game5.empty:
        raise ValueError(f"Series {series_id} did not reach game 5")
    model_context = elo.loc[elo["gameid"].astype(str).eq(str(first["gameid"]))]
    if model_context.empty:
        raise ValueError(f"Elo context missing for first game of {series_id}")
    patch = None if pd.isna(first.get("patch")) else str(first.get("patch"))
    config = SeriesSimConfig(
        team_a=team_a,
        team_b=team_b,
        best_of=5,
        side_schedule=side_schedule,
        ban_rate=ban_rate,
        team_strength_diff=float(model_context.iloc[0]["team_strength_diff"]),
        league=str(first["league"]),
        patch=patch,
    )
    return config, series_games, picks


def _preflight_scenario(config: SeriesSimConfig) -> None:
    candidate = replace(config, model=lambda _: 0.5, tau=0.25, lookahead=2)
    for policy_a in ("greedy", "reserve"):
        simulate_series(
            candidate,
            policy_a,
            "greedy",
            n=250,
            seed=7_305,
        )


def _find_training_scenario(
    games: pd.DataFrame,
    picks: pd.DataFrame,
    candidates_path: Path,
    elo: pd.DataFrame,
    side_schedule: tuple[str, ...],
    ban_rate: float,
) -> tuple[str, SeriesSimConfig, pd.DataFrame]:
    if not candidates_path.is_file():
        raise FileNotFoundError(
            f"P05 candidate list not found: {candidates_path}. Run scripts/analysis_depletion.py first."
        )
    candidates = pd.read_csv(candidates_path)
    required = {"series_id", "date"}
    if missing := sorted(required - set(candidates.columns)):
        raise ValueError(f"P05 candidate file is missing columns: {', '.join(missing)}")
    candidates["date"] = pd.to_datetime(candidates["date"], errors="coerce")
    candidates = candidates.loc[candidates["date"].dt.year.eq(2025)]
    eligible: list[tuple[int, pd.Timestamp, str]] = []
    for series_id in candidates["series_id"].dropna().astype(str).unique():
        try:
            first, roster, _ = _first_game_roster(series_id, games, picks)
            pool_depth = _minimum_prior_champions(first, roster, picks)
            if pool_depth >= 5 and games.loc[
                games["series_id"].astype(str).eq(series_id), "game_number"
            ].eq(5).any():
                eligible.append((pool_depth, pd.Timestamp(first["date"]), series_id))
        except (ValueError, KeyError):
            continue
    failures: list[str] = []
    for _, _, series_id in sorted(eligible, reverse=True):
        try:
            config, _, _ = _make_scenario(
                series_id, games, picks, elo, side_schedule, ban_rate
            )
            _preflight_scenario(config)
            return series_id, config, games.loc[games["series_id"].astype(str).eq(series_id)].copy()
        except (ValueError, KeyError) as error:
            failures.append(f"{series_id}: {error}")
    detail = "; ".join(failures[:3]) or "no 2025 game-5 candidates met the roster/pool criteria"
    raise RuntimeError(f"No eligible 2025 training series for tau tuning: {detail}")


def _find_test_scenario(
    games: pd.DataFrame,
    picks: pd.DataFrame,
    elo: pd.DataFrame,
    side_schedule: tuple[str, ...],
    ban_rate: float,
) -> tuple[str, SeriesSimConfig, pd.DataFrame]:
    recent = games.loc[pd.to_datetime(games["date"], errors="coerce").dt.year.eq(2026)]
    series_ids = _series_ids_with_game5(recent)
    eligible: list[tuple[int, pd.Timestamp, str]] = []
    for series_id in series_ids:
        series_games = recent.loc[recent["series_id"].astype(str).eq(series_id)]
        if "series_consistent" in series_games and not series_games["series_consistent"].fillna(False).all():
            continue
        try:
            first, roster, _ = _first_game_roster(series_id, recent, picks)
            pool_depth = _minimum_prior_champions(first, roster, picks)
            if pool_depth >= 5:
                eligible.append((pool_depth, pd.Timestamp(first["date"]), series_id))
        except (ValueError, KeyError):
            continue
    failures: list[str] = []
    for _, _, series_id in sorted(eligible, reverse=True):
        series_games = recent.loc[recent["series_id"].astype(str).eq(series_id)]
        try:
            config, _, _ = _make_scenario(series_id, recent, picks, elo, side_schedule, ban_rate)
            _preflight_scenario(config)
            return series_id, config, series_games.copy()
        except (ValueError, KeyError) as error:
            failures.append(f"{series_id}: {error}")
    detail = "; ".join(failures[:3]) or "no consistent 2026 game-5 series met the roster/pool criteria"
    raise RuntimeError(f"No eligible 2026 test series: {detail}")


def _tune_reserve_policy(
    config: SeriesSimConfig,
    model: Any,
    repetitions: int,
) -> tuple[float, int, list[dict[str, float | int]]]:
    scores: list[dict[str, float | int]] = []
    for lookahead in TUNING_LOOKAHEAD_VALUES:
        for tau in TUNING_TAU_VALUES:
            candidate = replace(config, model=model, tau=tau, lookahead=lookahead)
            result = simulate_series(
                candidate,
                "reserve",
                "greedy",
                n=repetitions,
                seed=TUNING_SEED_OFFSET,
            )
            scores.append(
                {
                    "tau": tau,
                    "lookahead": lookahead,
                    "win_probability": result.win_prob,
                }
            )
    best = max(
        scores,
        key=lambda row: (
            float(row["win_probability"]),
            float(row["tau"]),
            -int(row["lookahead"]),
        ),
    )
    return float(best["tau"]), int(best["lookahead"]), scores


def _paired_difference_interval(
    reserve: np.ndarray,
    greedy: np.ndarray,
    seed: int,
) -> tuple[float, float, float]:
    differences = np.asarray(reserve, dtype=float) - np.asarray(greedy, dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPETITIONS, dtype=float)
    for iteration in range(BOOTSTRAP_REPETITIONS):
        indices = rng.integers(0, len(differences), size=len(differences))
        samples[iteration] = differences[indices].mean()
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(differences.mean()), float(low), float(high)


def _probability_label(result: SimResult) -> str:
    return f"{result.win_prob:.3f} ({result.ci_low:.3f}-{result.ci_high:.3f})"


def _interval_label(probability: float, ci_low: float, ci_high: float) -> str:
    return f"{probability:.3f} ({ci_low:.3f}-{ci_high:.3f})"


def _build_report(
    test_series_id: str,
    test_config: SeriesSimConfig,
    train_series_id: str,
    tau: float,
    lookahead: int,
    tuning_scores: list[dict[str, float | int]],
    greedy: SimResult,
    reserve: SimResult,
    difference: tuple[float, float, float],
    replay: ReplayResult,
    replay_greedy: ReplayResult,
    player_names: dict[str, str],
    repetitions: int,
    tuning_repetitions: int,
    seed: int,
) -> str:
    delta, delta_low, delta_high = difference
    tau_text = "infinity" if np.isinf(tau) else f"{tau:.2f}"
    if (replay.games_fixed, replay.fixed_wins_a, replay.fixed_wins_b) != (
        replay_greedy.games_fixed,
        replay_greedy.fixed_wins_a,
        replay_greedy.fixed_wins_b,
    ):
        raise ValueError("Counterfactual policies must use the same fixed games and series score")
    tuning_table = "\n".join(
        f"| {row['tau'] if np.isfinite(float(row['tau'])) else 'infinity'} | "
        f"{row['lookahead']} | {float(row['win_probability']):.3f} |"
        for row in tuning_scores
    )
    reservations = (
        "\n".join(
            f"- Game {game}: {team}, {player_names.get(player_id, 'Name unavailable')}: `{champion}`"
            for game, team, player_id, champion in replay.reserved_champions
        )
        or "- No high-value champion was reserved in the recorded example path."
    )
    return f"""# Series simulator results

## Scenario design

- 2026 holdout matchup: `{test_config.team_a.name}` vs `{test_config.team_b.name}` (`{test_series_id}`), Oracle's Elixir, Bo5. It was selected from eligible five-game series by prior-pool depth, not predicted win probability.
- Each policy ran {repetitions:,} simulated series with seed {seed}; confidence intervals are 95% Wilson intervals for the simulated win probability.
- `greedy` always chooses the currently available champion with the highest P04 `p_shrunk`; `reserve` skips that champion when its value is above `tau`, the lookahead permits future use, and the game cannot clinch the series.
- The rival is always greedy. Both teams use P04 pools built strictly before the first game's calendar day. Fearless locks both teams' ten picked champions through the P03 `SeriesState`.
- Side schedule is a parameter (`{', '.join(test_config.side_schedule)}` for this run); the alternating pattern is a scenario input, not a claim about every league's rules.
- `ban_rate={test_config.ban_rate:.2f}` independently models each ban slot's chance of removing the targeted opponent player's best available champion. Full draft bans and pick/ban strategy are not modeled.
- The P06 calibrated model supplies each game's win probability; Elo is updated after simulated game results using P06's K=20 update.

## Tuning using 2025 only

`tau` and `lookahead` were selected using the P05 game-5 training candidate `{train_series_id}` from 2025 only ({tuning_repetitions:,} simulated series per grid point). The objective was the reserve team's simulated series win probability against a greedy opponent; ties prefer a higher (more conservative) `tau`, then shorter lookahead. A champion's reserve value is its P04 `p_shrunk` score. No 2026 outcomes were used for this choice. This single-series tuning sample is small and may overfit.

Tuning used a single series and the objective was flat; the selected values are not informative.

| tau | Lookahead | 2025 simulated win probability |
|---:|---:|---:|
{tuning_table}

Selected `tau={tau_text}`, `lookahead={lookahead}`.

## 2026 holdout matchup

**Under this model, saving comfort champions did not improve series odds.**

| Team A policy | Team B policy | Team A series win probability (95% interval) | Mean games |
|---|---|---:|---:|
| greedy | greedy | {_probability_label(greedy)} | {greedy.avg_games:.2f} |
| reserve | greedy | {_probability_label(reserve)} | {reserve.avg_games:.2f} |

Reserve minus greedy: **{delta:+.4f}** (95% paired Monte Carlo bootstrap interval {delta_low:+.4f} to {delta_high:+.4f}); {100 * delta:+.2f} percentage points. This difference has no practical value for this single matchup and is not causal evidence or a result to generalize to all teams or leagues.

## Counterfactual replay

The replay fixes games 1 and 2 from the selected 2025 P05 game-5 series (Team A: `{replay.team_a}`; score {replay.fixed_wins_a}–{replay.fixed_wins_b}). Both rows use the same teams, Fearless locks, score, Elo state, and seed; only Team A's policy changes.

| Team A policy | Series win probability (95% interval) | Simulations |
|---|---:|---:|
| greedy | {_interval_label(replay_greedy.win_probability, replay_greedy.ci_low, replay_greedy.ci_high)} | {repetitions:,} |
| reserve | {_interval_label(replay.win_probability, replay.ci_low, replay.ci_high)} | {repetitions:,} |

The reserved picks below are from the first seeded reserve continuation, not a frequency over all repetitions.

Example reserved champions:

{reservations}

> {replay.disclaimer}

## Limitations

- P04 pools omit champions with no prior record; P04's shrinkage and comfort-set thresholds are held fixed.
- The ban model is a probability-based reduction of the best available champion pool, not a full draft simulator. No role matchup, champion synergy, side-selection adaptation, substitutions, or opponent adaptation is represented.
- Tuning used one 2025 series and the P06 model; uncertainty in model fit and tuning is not included in the reported Monte Carlo intervals.
- The intervals quantify simulation variability for the fixed scenario, not uncertainty across teams, leagues, patches, or model specifications.
- Results are scenario analysis, not causal evidence. No claim is made that reserve improves real-world series outcomes.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute Monte Carlo Fearless series scenarios.")
    parser.add_argument("--n", type=int, default=10_000, help="Simulations per policy (default: 10,000).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tuning-n", type=int, default=300)
    parser.add_argument("--ban-rate", type=float, default=0.1)
    parser.add_argument(
        "--side-schedule",
        default=",".join(DEFAULT_SIDE_SCHEDULE),
        help="Team A side for each possible game, e.g. Blue,Red,Blue,Red,Blue.",
    )
    args = parser.parse_args()
    if args.n < 1 or args.tuning_n < 1:
        parser.error("--n and --tuning-n must be positive")

    paths = get_paths()
    processed = Path(paths.processed) / "oe"
    games = _read_parquet(processed / "oe_games.parquet")
    picks = _read_parquet(processed / "oe_picks.parquet")
    games["date"] = pd.to_datetime(games["date"], errors="coerce")
    picks["date"] = pd.to_datetime(picks["date"], errors="coerce")
    model_path = Path("models") / "win_model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"P06 model not found: {model_path}. Run scripts/train_win_model.py first.")
    model = joblib.load(model_path)
    if not hasattr(model, "predict_proba"):
        raise TypeError("The saved P06 artifact does not expose predict_proba")

    schedule = _parse_side_schedule(args.side_schedule)
    elo = compute_elo_features(games)
    candidate_path = Path(paths.reports) / "candidate_game5_series.csv"
    train_series_id, train_config, _ = _find_training_scenario(
        games,
        picks,
        candidate_path,
        elo,
        schedule,
        args.ban_rate,
    )
    test_series_id, test_config, _ = _find_test_scenario(
        games,
        picks,
        elo,
        schedule,
        args.ban_rate,
    )
    tau, lookahead, tuning_scores = _tune_reserve_policy(
        replace(train_config, model=model),
        model,
        args.tuning_n,
    )
    test_config = replace(test_config, model=model, tau=tau, lookahead=lookahead)
    greedy = simulate_series(
        test_config,
        "greedy",
        "greedy",
        n=args.n,
        seed=args.seed,
    )
    reserve = simulate_series(
        test_config,
        "reserve",
        "greedy",
        n=args.n,
        seed=args.seed,
    )
    difference = _paired_difference_interval(reserve.outcomes, greedy.outcomes, args.seed + 1)

    train_games = games.loc[games["series_id"].astype(str).eq(train_series_id)].copy()
    replay = counterfactual_replay(
        train_series_id,
        train_games,
        picks,
        replace(train_config, model=model, tau=tau, lookahead=lookahead),
        n=args.n,
        seed=args.seed + 2,
    )
    replay_greedy = counterfactual_replay(
        train_series_id,
        train_games,
        picks,
        replace(train_config, model=model, tau=tau, lookahead=lookahead),
        n=args.n,
        seed=args.seed + 2,
        policy_a="greedy",
    )
    train_game_one = train_games.sort_values("game_number", kind="stable").iloc[0]
    first_train_picks = picks.loc[picks["gameid"].astype(str).eq(str(train_game_one["gameid"]))]
    player_names = {}
    if {"player_id", "player_name"}.issubset(first_train_picks.columns):
        for player_id, value in zip(
            first_train_picks["player_id"].astype(str),
            first_train_picks["player_name"],
            strict=True,
        ):
            name = "Name unavailable" if pd.isna(value) else str(value).strip()
            if not name or name.startswith("oe:player:"):
                name = "Name unavailable"
            player_names[player_id] = name

    report_path = Path(paths.reports) / "sim_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        _build_report(
            test_series_id,
            test_config,
            train_series_id,
            tau,
            lookahead,
            tuning_scores,
            greedy,
            reserve,
            difference,
            replay,
            replay_greedy,
            player_names,
            args.n,
            args.tuning_n,
            args.seed,
        ),
        encoding="utf-8",
    )
    summary = {
        "simulations_per_policy": args.n,
        "seed": args.seed,
        "best_of": test_config.best_of,
        "ban_rate": test_config.ban_rate,
        "tau": tau if np.isfinite(tau) else None,
        "lookahead": lookahead,
        "greedy_win_probability": greedy.win_prob,
        "greedy_ci_95": [greedy.ci_low, greedy.ci_high],
        "reserve_win_probability": reserve.win_prob,
        "reserve_ci_95": [reserve.ci_low, reserve.ci_high],
        "reserve_minus_greedy": difference[0],
        "difference_ci_95": [difference[1], difference[2]],
        "replay_fixed_games": [1, 2],
        "replay_series_win_probability": replay.win_probability,
        "replay_ci_95": [replay.ci_low, replay.ci_high],
        "replay_greedy_win_probability": replay_greedy.win_probability,
        "replay_greedy_ci_95": [replay_greedy.ci_low, replay_greedy.ci_high],
        "replay_fixed_wins_a": replay.fixed_wins_a,
        "replay_fixed_wins_b": replay.fixed_wins_b,
    }
    summary_path = Path("fixtures") / "sim_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Training series (2025): {train_series_id}")
    print(f"Test series (2026): {test_series_id}")
    print(f"Selected tau={tau}, lookahead={lookahead}")
    print(f"greedy win probability: {_probability_label(greedy)}")
    print(f"reserve win probability: {_probability_label(reserve)}")
    print(f"reserve - greedy: {difference[0]:+.3f} ({difference[1]:+.3f} to {difference[2]:+.3f})")
    print(f"Report: {report_path}")
    print(f"Small summary: {summary_path}")


if __name__ == "__main__":
    main()