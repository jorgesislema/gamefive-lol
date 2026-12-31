import numpy as np
import pandas as pd
import pytest

from gamefive.models.win_model import compute_elo_features
from gamefive.sim.series import (
    SeriesSimConfig,
    TeamPools,
    choose_picks,
    counterfactual_replay,
    simulate_series,
)


class ConstantWinModel:
    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        return np.tile([1.0 - self.probability, self.probability], (len(rows), 1))


def _pool(team: str, *, champions_per_player: int = 12) -> TeamPools:
    rows = []
    for player_number in range(5):
        player_id = f"{team}-player-{player_number}"
        for champion_number in range(champions_per_player):
            rows.append(
                {
                    "player_id": player_id,
                    "champion": f"{player_id}-champion-{champion_number}",
                    "n": 4 + champion_number,
                    "wins": 2 + champion_number // 2,
                    "p_shrunk": 0.8 - champion_number * 0.025,
                }
            )
    return TeamPools.from_frame(team, pd.DataFrame(rows))


def _config(**kwargs: object) -> SeriesSimConfig:
    values: dict[str, object] = {
        "team_a": _pool("Blue"),
        "team_b": _pool("Red"),
        "model": ConstantWinModel(0.5),
        "best_of": 5,
        "side_schedule": ("Blue", "Red", "Blue", "Red", "Blue"),
        "ban_rate": 0.0,
    }
    values.update(kwargs)
    return SeriesSimConfig(**values)


def test_fixed_half_game_probability_produces_balanced_bo5() -> None:
    result = simulate_series(
        _config(),
        "greedy",
        "greedy",
        n=2_000,
        seed=17,
    )

    assert result.win_prob == pytest.approx(0.5, abs=0.05)
    assert 3.0 <= result.avg_games <= 5.0


def test_team_with_certain_game_win_always_wins_the_series() -> None:
    result = simulate_series(
        _config(model=ConstantWinModel(1.0)),
        "greedy",
        "greedy",
        n=100,
        seed=21,
    )

    assert result.win_prob == 1.0
    assert result.ci_low > 0.9


def test_fearless_champions_do_not_repeat_between_games() -> None:
    result = simulate_series(
        _config(),
        "greedy",
        "greedy",
        n=10,
        seed=5,
    )

    champions = [champion for game in result.example_picks for champion in game]
    assert len(champions) == len(set(champions))


def test_full_ban_pressure_never_targets_champions_locked_by_fearless() -> None:
    result = simulate_series(
        _config(ban_rate=1.0),
        "greedy",
        "greedy",
        n=30,
        seed=15,
    )

    assert len(result.example_picks) >= 3


def test_same_seed_reproduces_series_outcomes() -> None:
    first = simulate_series(
        _config(model=ConstantWinModel(0.57)), "greedy", "reserve", n=100, seed=44
    )
    second = simulate_series(
        _config(model=ConstantWinModel(0.57)), "greedy", "reserve", n=100, seed=44
    )

    np.testing.assert_array_equal(first.outcomes, second.outcomes)
    assert first.avg_games == second.avg_games


def test_infinite_reserve_threshold_is_greedy() -> None:
    config = _config(tau=float("inf"), model=ConstantWinModel(0.53))
    greedy = simulate_series(
        config, "greedy", "greedy", n=100, seed=9
    )
    reserve = simulate_series(
        config, "reserve", "greedy", n=100, seed=9
    )

    np.testing.assert_array_equal(greedy.outcomes, reserve.outcomes)
    assert greedy.example_picks == reserve.example_picks


def test_choose_picks_skips_reserved_best_champion_when_eligible() -> None:
    team = _pool("Blue")
    state = {
        "team_name": "Blue",
        "game_number": 1,
        "best_of": 5,
        "wins": 0,
        "lookahead": 1,
        "tau": 0.5,
    }
    picks = choose_picks("reserve", team, set(), state, np.random.default_rng(1))

    assert picks["Blue-player-0"] == "Blue-player-0-champion-1"
    assert state["reservations"][0] == (
        1,
        "Blue",
        "Blue-player-0",
        "Blue-player-0-champion-0",
    )
    assert len(state["reservations"]) == 5


def test_series_config_rejects_invalid_ban_probability() -> None:
    with pytest.raises(ValueError, match="ban_rate"):
        _config(ban_rate=1.1)


def test_counterfactual_replay_uses_real_first_two_games() -> None:
    games = []
    picks = []
    for game_number in range(1, 6):
        game_id = f"real-game-{game_number}"
        date = pd.Timestamp("2025-09-01") + pd.Timedelta(hours=game_number)
        blue_team, red_team = "Blue", "Red"
        winner = blue_team if game_number in {1, 3, 5} else red_team
        games.append(
            {
                "gameid": game_id,
                "series_id": "real-series",
                "date": date,
                "game_number": game_number,
                "league": "LCK",
                "blue_team": blue_team,
                "red_team": red_team,
                "winner_team": winner,
                "patch": "15.1",
            }
        )
        for team, side in ((blue_team, "Blue"), (red_team, "Red")):
            for player_number in range(5):
                player_id = f"{team}-player-{player_number}"
                picks.append(
                    {
                        "gameid": game_id,
                        "team": team,
                        "side": side,
                        "player_id": player_id,
                        "position": str(player_number),
                        "champion": f"{player_id}-champion-{game_number + 5}",
                    }
                )

    result = counterfactual_replay(
        "real-series",
        pd.DataFrame(games),
        pd.DataFrame(picks),
        _config(team_a=_pool("Blue", champions_per_player=16), team_b=_pool("Red", champions_per_player=16)),
        n=50,
        seed=13,
    )
    greedy_result = counterfactual_replay(
        "real-series",
        pd.DataFrame(games),
        pd.DataFrame(picks),
        _config(team_a=_pool("Blue", champions_per_player=16), team_b=_pool("Red", champions_per_player=16)),
        n=50,
        seed=13,
        policy_a="greedy",
    )

    assert result.games_fixed == (1, 2)
    assert result.fixed_wins_a == 1
    assert result.fixed_wins_b == 1
    expected_elo = compute_elo_features(pd.DataFrame(games)).iloc[1]
    expected_diff = expected_elo["blue_elo_after"] - expected_elo["red_elo_after"]
    assert result.team_strength_diff_after_fixed == pytest.approx(expected_diff)
    assert 0.0 <= result.win_probability <= 1.0
    assert result.team_a == greedy_result.team_a == "Blue"
    assert result.policy_a == "reserve"
    assert greedy_result.policy_a == "greedy"
    assert result.games_fixed == greedy_result.games_fixed
    assert (result.fixed_wins_a, result.fixed_wins_b) == (
        greedy_result.fixed_wins_a,
        greedy_result.fixed_wins_b,
    )
    assert result.disclaimer == "Scenario analysis. The real opponent would have adapted differently."