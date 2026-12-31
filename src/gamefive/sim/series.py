from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from gamefive.models.pool_config import COMFORT_MIN_GAMES, COMFORT_TOP_SHARE
from gamefive.models.pools import comfort_set
from gamefive.models.win_model import ELO_K, ELO_SCALE
from gamefive.rules.fearless import DraftConfig, SeriesState

Policy = Literal["greedy", "reserve"]
DISCLAIMER = "Scenario analysis. The real opponent would have adapted differently."


@dataclass(frozen=True)
class TeamPools:
    """One five-player roster and its P04 player-champion estimates."""

    name: str
    players: Mapping[str, pd.DataFrame]
    comfort_by_player: Mapping[str, frozenset[str]]
    candidate_options: Mapping[str, tuple[tuple[str, float, float], ...]] = field(
        default_factory=dict,
        repr=False,
    )
    candidate_values: Mapping[str, Mapping[str, tuple[float, float]]] = field(
        default_factory=dict,
        repr=False,
    )

    @classmethod
    def from_frame(cls, name: str, pools: pd.DataFrame) -> TeamPools:
        required = {"player_id", "champion", "n", "p_shrunk"}
        missing = sorted(required - set(pools.columns))
        if missing:
            raise ValueError(f"Pools dataframe is missing columns: {', '.join(missing)}")
        frame = pools.copy()
        frame["player_id"] = frame["player_id"].astype("string").str.strip()
        frame["champion"] = frame["champion"].astype("string").str.strip()
        frame["n"] = pd.to_numeric(frame["n"], errors="coerce")
        frame["p_shrunk"] = pd.to_numeric(frame["p_shrunk"], errors="coerce")
        valid = (
            frame["player_id"].notna()
            & frame["player_id"].ne("")
            & frame["champion"].notna()
            & frame["champion"].ne("")
            & frame["n"].notna()
            & frame["n"].ge(0)
            & frame["p_shrunk"].notna()
            & frame["p_shrunk"].between(0, 1)
        )
        if not valid.all():
            raise ValueError("Pools must contain valid player, champion, n, and p_shrunk values")
        if frame.duplicated(["player_id", "champion"]).any():
            raise ValueError("Pools must contain one row per player-champion pair")

        player_frames: dict[str, pd.DataFrame] = {}
        candidate_options: dict[str, tuple[tuple[str, float, float], ...]] = {}
        candidate_values: dict[str, dict[str, tuple[float, float]]] = {}
        for player_id, group in frame.groupby("player_id", sort=True):
            candidates = group.sort_values(
                ["p_shrunk", "n", "champion"],
                ascending=[False, False, True],
                kind="stable",
            ).reset_index(drop=True)
            player_frames[str(player_id)] = candidates
            options = tuple(
                (str(row.champion), float(row.p_shrunk), float(row.n))
                for row in candidates.itertuples(index=False)
            )
            candidate_options[str(player_id)] = options
            candidate_values[str(player_id)] = {
                champion: (rate, n) for champion, rate, n in options
            }
        if len(player_frames) != 5:
            raise ValueError("Each team must have exactly five players")
        if any(group.empty for group in player_frames.values()):
            raise ValueError("Every player must have at least one pool champion")

        comfort = comfort_set(
            frame,
            min_n=COMFORT_MIN_GAMES,
            top_share=COMFORT_TOP_SHARE,
        )
        comfort_by_player = {
            str(player_id): frozenset(group["champion"].astype(str))
            for player_id, group in comfort.groupby("player_id", sort=False)
        }
        return cls(
            name=str(name),
            players=player_frames,
            comfort_by_player=comfort_by_player,
            candidate_options=candidate_options,
            candidate_values=candidate_values,
        )

    @property
    def champion_universe(self) -> frozenset[str]:
        return frozenset(
            champion
            for options in self.candidate_options.values()
            for champion, _, _ in options
        )

    def subset(self, player_id: str) -> TeamPools:
        frame = self.players[player_id]
        return TeamPools(
            name=self.name,
            players={player_id: frame},
            comfort_by_player={player_id: self.comfort_by_player.get(player_id, frozenset())},
            candidate_options={player_id: self.candidate_options[player_id]},
            candidate_values={player_id: self.candidate_values[player_id]},
        )


@dataclass(frozen=True)
class SeriesSimConfig:
    team_a: TeamPools
    team_b: TeamPools
    model: Any = field(default=None, repr=False, compare=False)
    best_of: int = 5
    side_schedule: tuple[str, ...] = ()
    ban_rate: float = 0.1
    tau: float = 0.5
    lookahead: int = 1
    team_strength_diff: float = 0.0
    league: str = ""
    patch: str | None = None
    fearless_scope: str = "both_teams"
    starting_game_number: int = 0
    initial_wins_a: int = 0
    initial_wins_b: int = 0
    initial_locked_champions: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.team_a.name == self.team_b.name:
            raise ValueError("The two teams must have different names")
        if self.best_of not in {3, 5}:
            raise ValueError("best_of must be 3 or 5")
        schedule = self.side_schedule or tuple(
            "Blue" if game_index % 2 == 0 else "Red" for game_index in range(self.best_of)
        )
        if len(schedule) < self.best_of or any(side not in {"Blue", "Red"} for side in schedule):
            raise ValueError("side_schedule must specify Blue or Red for every possible game")
        object.__setattr__(self, "side_schedule", tuple(schedule))
        if not np.isfinite(self.ban_rate) or not 0 <= self.ban_rate <= 1:
            raise ValueError("ban_rate must be between 0 and 1")
        if not (np.isfinite(self.tau) and 0 <= self.tau <= 1) and self.tau != float("inf"):
            raise ValueError("tau must be between 0 and 1 or positive infinity")
        if self.lookahead < 0:
            raise ValueError("lookahead must be non-negative")
        if not np.isfinite(self.team_strength_diff):
            raise ValueError("team_strength_diff must be finite")
        if self.fearless_scope != "both_teams":
            raise ValueError("The simulator requires both_teams Fearless scope")
        if self.starting_game_number < 0:
            raise ValueError("starting_game_number must be non-negative")
        if min(self.initial_wins_a, self.initial_wins_b) < 0:
            raise ValueError("Initial series wins must be non-negative")
        if self.initial_wins_a >= self.best_of // 2 + 1 or self.initial_wins_b >= self.best_of // 2 + 1:
            raise ValueError("Initial wins already decide the series")
        if self.starting_game_number >= self.best_of:
            raise ValueError("starting_game_number must leave at least one possible game")
        if self.starting_game_number != self.initial_wins_a + self.initial_wins_b:
            raise ValueError("starting_game_number must match the initial series score")


@dataclass(frozen=True)
class GameContext:
    config: SeriesSimConfig
    game_number: int
    side_a: str
    team_strength_diff: float
    locked_champions: frozenset[str]
    wins_a: int
    wins_b: int


@dataclass
class SimResult:
    win_prob: float
    ci_low: float
    ci_high: float
    avg_games: float
    outcomes: np.ndarray = field(repr=False)
    example_picks: tuple[tuple[str, ...], ...] = ()
    example_reservations: tuple[tuple[int, str, str, str], ...] = ()


@dataclass(frozen=True)
class ReplayResult:
    series_id: str
    team_a: str
    policy_a: Policy
    policy_b: Policy
    games_fixed: tuple[int, int]
    fixed_wins_a: int
    fixed_wins_b: int
    team_strength_diff_after_fixed: float
    win_probability: float
    ci_low: float
    ci_high: float
    reserved_champions: tuple[tuple[int, str, str, str], ...]
    disclaimer: str = DISCLAIMER


def _locked_for_team(
    locked: SeriesState | set[str] | frozenset[str],
    side: str,
) -> set[str]:
    if isinstance(locked, SeriesState):
        if locked.config.fearless_scope == "both_teams":
            return set(locked.locked_champions["Blue"]) | set(locked.locked_champions["Red"])
        return set(locked.locked_champions[side])
    return set(locked)


def choose_picks(
    policy: Policy,
    team_pools: TeamPools,
    locked: SeriesState | set[str] | frozenset[str],
    game_state: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, str]:
    """Choose one legal champion per player, optionally preserving a high-value pick."""
    if policy not in {"greedy", "reserve"}:
        raise ValueError("policy must be 'greedy' or 'reserve'")
    selected: dict[str, str] = {}
    used = game_state.setdefault("used_champions", set())
    side = str(game_state.get("side", "Blue"))
    team_side = str(game_state.get("team_side", side))
    blocked = _locked_for_team(locked, team_side) | set(used)
    banned_by_player = game_state.get("banned_by_player", {})
    game_number = int(game_state.get("game_number", 1))
    best_of = int(game_state.get("best_of", 5))
    wins = int(game_state.get("wins", 0))
    wins_needed = best_of // 2 + 1
    lookahead = int(game_state.get("lookahead", 0))
    tau = float(game_state.get("tau", float("inf")))
    can_reserve = (
        policy == "reserve"
        and lookahead > 0
        and best_of - game_number >= lookahead
        and wins < wins_needed - 1
    )
    reservations = game_state.setdefault("reservations", [])

    for player_id in team_pools.players:
        player_blocked = blocked | set(banned_by_player.get(player_id, ()))
        available = [
            option
            for option in team_pools.candidate_options[player_id]
            if option[0] not in player_blocked
        ]
        if not available:
            raise ValueError(f"No legal pool champions remain for player {player_id}")
        best = available[0]
        choice = best
        if can_reserve and best[1] > tau and len(available) > 1:
            choice = available[1]
            reservations.append(
                (game_number, team_pools.name, player_id, best[0])
            )
        champion = choice[0]
        selected[str(player_id)] = champion
        used.add(champion)
        blocked.add(champion)

    return selected


def _team_statistics(
    team: TeamPools,
    picks: Mapping[str, str],
    locked: frozenset[str],
) -> tuple[float, int, float]:
    comfort_sum = 0.0
    first_time_count = 0
    comfort_total = 0
    comfort_blocked = 0
    for player_id, champion in picks.items():
        choice = team.candidate_values[player_id].get(champion)
        if choice is None:
            raise ValueError(f"{champion} is not in player {player_id}'s pool")
        rate, n = choice
        comfort_sum += rate
        first_time_count += int(n == 0)
        comfort = team.comfort_by_player.get(player_id, frozenset())
        comfort_total += len(comfort)
        comfort_blocked += len(comfort.intersection(locked))
    depth = comfort_blocked / comfort_total if comfort_total else 0.0
    return comfort_sum, first_time_count, depth


def _feature_row(
    team: TeamPools,
    opponent: TeamPools,
    picks: Mapping[str, str],
    opponent_picks: Mapping[str, str],
    context: GameContext,
    side: str,
) -> pd.DataFrame:
    own_comfort, own_first_time, own_depth = _team_statistics(
        team, picks, context.locked_champions
    )
    other_comfort, other_first_time, _ = _team_statistics(
        opponent, opponent_picks, context.locked_champions
    )
    sign = 1.0 if side == "Blue" else -1.0
    return pd.DataFrame(
        [
            {
                "team_strength_diff": sign * context.team_strength_diff,
                "comfort_sum_diff": own_comfort - other_comfort,
                "first_time_count_diff": own_first_time - other_first_time,
                "depletion_depth": own_depth,
                "game_number": context.game_number,
                "patch_known": context.config.patch is not None,
                "side": side,
                "patch": context.config.patch,
            }
        ]
    )


def play_game(
    model: Any,
    picks_a: Mapping[str, str],
    picks_b: Mapping[str, str],
    context: GameContext,
    rng: np.random.Generator,
) -> str:
    """Draw one game's winner using the calibrated P06 probability function."""
    if set(picks_a) != set(context.config.team_a.players):
        raise ValueError("picks_a must contain exactly the team A roster")
    if set(picks_b) != set(context.config.team_b.players):
        raise ValueError("picks_b must contain exactly the team B roster")
    features = _feature_row(
        context.config.team_a,
        context.config.team_b,
        picks_a,
        picks_b,
        context,
        context.side_a,
    )
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(features), dtype=float)
        if probabilities.shape == (1,):
            win_probability_a = float(probabilities[0])
        elif probabilities.ndim == 2 and probabilities.shape[0] == 1 and probabilities.shape[1] >= 2:
            win_probability_a = float(probabilities[0, 1])
        else:
            raise ValueError("model.predict_proba must return one probability per row")
    elif callable(model):
        win_probability_a = float(model(features))
    else:
        raise TypeError("model must expose predict_proba or be callable")
    if not np.isfinite(win_probability_a):
        raise ValueError("Model returned a non-finite win probability")
    win_probability_a = float(np.clip(win_probability_a, 0.0, 1.0))
    return context.config.team_a.name if rng.random() < win_probability_a else context.config.team_b.name


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total < 1:
        raise ValueError("At least one simulated series is required")
    z = 1.959963984540054
    probability = successes / total
    denominator = 1 + z * z / total
    center = (probability + z * z / (2 * total)) / denominator
    margin = z * np.sqrt(probability * (1 - probability) / total + z * z / (4 * total**2))
    return max(0.0, float(center - margin)), min(1.0, float(center + margin))


def _simulate_one(
    config: SeriesSimConfig,
    model: Any,
    policy_a: Policy,
    policy_b: Policy,
    rng: np.random.Generator,
) -> tuple[int, int, tuple[tuple[str, ...], ...], tuple[tuple[int, str, str, str], ...]]:
    champions = config.team_a.champion_universe | config.team_b.champion_universe
    placeholder_bans = tuple(f"__sim_ban_{i:02d}__" for i in range(10))
    universe = champions | set(placeholder_bans) | set(config.initial_locked_champions)
    state = SeriesState(
        DraftConfig(
            fearless_scope=config.fearless_scope,
            first_selection=False,
            champion_universe=universe,
        )
    )
    for champion in config.initial_locked_champions:
        state.locked_champions["Blue"][champion] = 0
        state.locked_champions["Red"][champion] = 0
    state.game_number = config.starting_game_number
    wins_a = config.initial_wins_a
    wins_b = config.initial_wins_b
    wins_needed = config.best_of // 2 + 1
    blue_elo_diff = config.team_strength_diff
    example_picks: list[tuple[str, ...]] = []
    reservations: list[tuple[int, str, str, str]] = []

    while wins_a < wins_needed and wins_b < wins_needed:
        game_number = state.game_number + 1
        draft = state.start_game(game_number=game_number)
        side_a = config.side_schedule[game_number - 1]
        team_by_side = {
            side_a: config.team_a,
            "Red" if side_a == "Blue" else "Blue": config.team_b,
        }
        policy_by_team = {config.team_a.name: policy_a, config.team_b.name: policy_b}
        player_offsets = {"Blue": 0, "Red": 0}
        picks_by_team: dict[str, dict[str, str]] = {
            config.team_a.name: {},
            config.team_b.name: {},
        }
        game_state: dict[str, Any] = {
            "game_number": game_number,
            "best_of": config.best_of,
            "lookahead": config.lookahead,
            "tau": config.tau,
            "used_champions": set(),
            "reservations": reservations,
        }

        while True:
            try:
                _, _, action, side = draft.next_step()
            except ValueError:
                break
            if action == "ban":
                target_team = team_by_side["Red" if side == "Blue" else "Blue"]
                ban_champion: str | None = None
                if rng.random() < config.ban_rate:
                    target_player = str(rng.choice(list(target_team.players)))
                    already_used = set(game_state["used_champions"])
                    already_used.update(state.locked_champions["Blue"])
                    already_used.update(state.locked_champions["Red"])
                    eligible = [
                        option
                        for option in target_team.candidate_options[target_player]
                        if option[0] not in already_used
                    ]
                    if eligible:
                        ban_champion = eligible[0][0]
                if ban_champion is None:
                    ban_champion = next(
                        champion
                        for champion in placeholder_bans
                        if champion not in game_state["used_champions"]
                    )
                draft.apply(ban_champion)
                game_state["used_champions"].add(ban_champion)
                continue

            team = team_by_side[side]
            player_ids = list(team.players)
            player_index = player_offsets[side]
            if player_index >= len(player_ids):
                raise RuntimeError(f"Draft scheduled too many picks for {side}")
            player_id = player_ids[player_index]
            player_offsets[side] += 1
            policy = policy_by_team[team.name]
            game_state.update(
                {
                    "team_name": team.name,
                    "side": side,
                    "team_side": side,
                    "wins": wins_a if team.name == config.team_a.name else wins_b,
                }
            )
            player_pick = choose_picks(
                policy,
                team.subset(player_id),
                state,
                game_state,
                rng,
            )[player_id]
            draft.apply(player_pick)
            picks_by_team[team.name][player_id] = player_pick

        if any(offset != 5 for offset in player_offsets.values()):
            raise RuntimeError("The P03 draft schedule did not produce five picks per side")
        locked = frozenset(
            set(state.locked_champions["Blue"]) | set(state.locked_champions["Red"])
        )
        context = GameContext(
            config=config,
            game_number=game_number,
            side_a=side_a,
            team_strength_diff=blue_elo_diff,
            locked_champions=locked,
            wins_a=wins_a,
            wins_b=wins_b,
        )
        winner = play_game(
            model,
            picks_by_team[config.team_a.name],
            picks_by_team[config.team_b.name],
            context,
            rng,
        )
        winner_side = side_a if winner == config.team_a.name else "Red" if side_a == "Blue" else "Blue"
        state.close_game(winner_side)
        if winner == config.team_a.name:
            wins_a += 1
        else:
            wins_b += 1

        actual_blue = float(winner_side == "Blue")
        expected_blue = 1.0 / (1.0 + 10.0 ** (-blue_elo_diff / ELO_SCALE))
        blue_elo_diff += 2 * ELO_K * (actual_blue - expected_blue)
        example_picks.append(
            tuple(picks_by_team[config.team_a.name].values())
            + tuple(picks_by_team[config.team_b.name].values())
        )

    return (
        int(wins_a > wins_b),
        state.game_number - config.starting_game_number,
        tuple(example_picks),
        tuple(reservations),
    )


def simulate_series(
    config: SeriesSimConfig,
    policy_a: Policy,
    policy_b: Policy,
    n: int = 10_000,
    seed: int = 42,
) -> SimResult:
    """Run reproducible Monte Carlo series and return a Wilson interval."""
    model = config.model
    if model is None:
        raise ValueError("SeriesSimConfig must include a P06 model")
    if n < 1:
        raise ValueError("n must be at least one")
    if policy_a not in {"greedy", "reserve"} or policy_b not in {"greedy", "reserve"}:
        raise ValueError("Policies must be 'greedy' or 'reserve'")
    outcomes = np.empty(n, dtype=np.int8)
    game_counts = np.empty(n, dtype=np.int8)
    example_picks: tuple[tuple[str, ...], ...] = ()
    example_reservations: tuple[tuple[int, str, str, str], ...] = ()
    for iteration in range(n):
        outcome, games_played, trace, reservations = _simulate_one(
            config,
            model,
            policy_a,
            policy_b,
            np.random.default_rng(seed + iteration),
        )
        outcomes[iteration] = outcome
        game_counts[iteration] = games_played
        if iteration == 0:
            example_picks = trace
            example_reservations = reservations
    win_prob = float(outcomes.mean())
    ci_low, ci_high = _wilson_interval(int(outcomes.sum()), n)
    return SimResult(
        win_prob=win_prob,
        ci_low=ci_low,
        ci_high=ci_high,
        avg_games=float(game_counts.mean()),
        outcomes=outcomes,
        example_picks=example_picks,
        example_reservations=example_reservations,
    )


def _replay_first_two(
    series_id: str,
    games: pd.DataFrame,
    picks: pd.DataFrame,
    config: SeriesSimConfig,
) -> tuple[int, int, frozenset[str], float]:
    required_games = {
        "series_id",
        "gameid",
        "game_number",
        "date",
        "blue_team",
        "red_team",
        "winner_team",
    }
    required_picks = {"gameid", "team", "side", "champion"}
    if missing := sorted(required_games - set(games.columns)):
        raise ValueError(f"Games dataframe is missing columns: {', '.join(missing)}")
    if missing := sorted(required_picks - set(picks.columns)):
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing)}")
    series = games.loc[games["series_id"].astype(str).eq(str(series_id))].copy()
    series["game_number"] = pd.to_numeric(series["game_number"], errors="coerce")
    series = series.sort_values("game_number", kind="stable")
    first_two = series.loc[series["game_number"].isin([1, 2])]
    if set(first_two["game_number"].astype(int)) != {1, 2}:
        raise ValueError(f"Series {series_id} must have recorded games 1 and 2")

    universe = set(config.team_a.champion_universe | config.team_b.champion_universe)
    universe.update(
        picks.loc[picks["gameid"].isin(first_two["gameid"]), "champion"].dropna().astype(str)
    )
    universe.update(f"__replay_ban_{index:02d}__" for index in range(20))
    state = SeriesState(
        DraftConfig(
            fearless_scope=config.fearless_scope,
            first_selection=False,
            champion_universe=universe,
        )
    )
    wins_a = 0
    wins_b = 0
    blue_elo_diff = config.team_strength_diff
    for game in first_two.itertuples(index=False):
        game_picks = picks.loc[picks["gameid"].astype(str).eq(str(game.gameid))].copy()
        game_picks["side"] = game_picks["side"].astype("string").str.strip().str.title()
        game_picks["team"] = game_picks["team"].astype("string").str.strip()
        if "position" in game_picks.columns:
            game_picks = game_picks.sort_values("position", kind="stable")
        by_side = {
            "Blue": game_picks.loc[
                game_picks["side"].eq("Blue") & game_picks["team"].eq(str(game.blue_team))
            ]["champion"].astype(str).tolist(),
            "Red": game_picks.loc[
                game_picks["side"].eq("Red") & game_picks["team"].eq(str(game.red_team))
            ]["champion"].astype(str).tolist(),
        }
        if any(len(by_side[side]) != 5 for side in ("Blue", "Red")):
            raise ValueError(f"Game {game.gameid} must have five picks per side")
        draft = state.start_game(game_number=int(game.game_number))
        pick_offsets = {"Blue": 0, "Red": 0}
        ban_index = 0
        while True:
            try:
                _, _, action, side = draft.next_step()
            except ValueError:
                break
            if action == "pick":
                champion = by_side[side][pick_offsets[side]]
                pick_offsets[side] += 1
            else:
                champion = f"__replay_ban_{ban_index:02d}__"
                ban_index += 1
            draft.apply(champion)
        if pd.isna(game.winner_team) or str(game.winner_team) not in {
            str(game.blue_team),
            str(game.red_team),
        }:
            raise ValueError(f"Game {game.gameid} has no valid recorded winner")
        winner_side = "Blue" if str(game.winner_team) == str(game.blue_team) else "Red"
        state.close_game(winner_side)
        if str(game.winner_team) == config.team_a.name:
            wins_a += 1
        elif str(game.winner_team) == config.team_b.name:
            wins_b += 1
        else:
            raise ValueError("Replay teams do not match SeriesSimConfig")
        actual_blue = float(winner_side == "Blue")
        expected_blue = 1.0 / (1.0 + 10.0 ** (-blue_elo_diff / ELO_SCALE))
        blue_elo_diff += 2 * ELO_K * (actual_blue - expected_blue)

    locked = frozenset(
        set(state.locked_champions["Blue"]) | set(state.locked_champions["Red"])
    )
    return wins_a, wins_b, locked, blue_elo_diff


def counterfactual_replay(
    series_id: str,
    games_df: pd.DataFrame,
    picks_df: pd.DataFrame,
    config: SeriesSimConfig,
    n: int = 10_000,
    seed: int = 42,
    policy_a: Policy = "reserve",
    policy_b: Policy = "greedy",
) -> ReplayResult:
    """Fix games one and two from a real series, then simulate the selected policies."""
    model = config.model
    if model is None:
        raise ValueError("SeriesSimConfig must include a P06 model")
    wins_a, wins_b, locked, blue_elo_diff = _replay_first_two(
        series_id, games_df, picks_df, config
    )
    replay_config = SeriesSimConfig(
        team_a=config.team_a,
        team_b=config.team_b,
        model=model,
        best_of=config.best_of,
        side_schedule=config.side_schedule,
        ban_rate=config.ban_rate,
        tau=config.tau,
        lookahead=config.lookahead,
        team_strength_diff=blue_elo_diff,
        league=config.league,
        patch=config.patch,
        starting_game_number=2,
        initial_wins_a=wins_a,
        initial_wins_b=wins_b,
        initial_locked_champions=locked,
    )
    result = simulate_series(replay_config, policy_a, policy_b, n=n, seed=seed)
    return ReplayResult(
        series_id=str(series_id),
        team_a=config.team_a.name,
        policy_a=policy_a,
        policy_b=policy_b,
        games_fixed=(1, 2),
        fixed_wins_a=wins_a,
        fixed_wins_b=wins_b,
        team_strength_diff_after_fixed=blue_elo_diff,
        win_probability=result.win_prob,
        ci_low=result.ci_low,
        ci_high=result.ci_high,
        reserved_champions=result.example_reservations,
    )