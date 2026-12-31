import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from gamefive.models.depletion import (
    add_prior_games,
    add_usage_share,
    experience_effect,
    familiarity_by_game,
    locked_pool_share,
)


def _experience_sample(effect: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = 2400
    player_numbers = rng.integers(0, 60, size=rows)
    team_numbers = rng.integers(0, 20, size=rows)
    experience = rng.choice([0, 1, 3], size=rows, p=[0.35, 0.3, 0.35])
    player_effects = rng.normal(0, 0.5, size=60)
    team_effects = rng.normal(0, 0.35, size=20)
    log_odds = (
        player_effects[player_numbers]
        + team_effects[team_numbers]
        + effect * (experience >= 3)
    )
    wins = rng.binomial(1, expit(log_odds))
    return pd.DataFrame(
        {
            "series_id": [f"series-{index // 20}" for index in range(rows)],
            "player_id": [f"player-{index}" for index in player_numbers],
            "team": [f"team-{index}" for index in team_numbers],
            "prior_games": experience,
            "result": wins,
        }
    )


def test_prior_games_never_counts_the_current_game():
    picks = pd.DataFrame(
        {
            "gameid": ["game-2", "game-1", "game-3"],
            "player_id": ["player-1"] * 3,
            "champion": ["Ahri"] * 3,
            "date": pd.to_datetime(["2025-01-02", "2025-01-01", "2025-01-03"]),
            "game_number": [2, 1, 3],
        }
    )

    result = add_prior_games(picks).set_index("gameid")

    assert result["prior_games"].to_dict() == {"game-2": 1, "game-1": 0, "game-3": 2}


def test_usage_share_uses_prior_champion_picks_over_prior_player_picks():
    picks = pd.DataFrame(
        {
            "gameid": ["game-3", "game-1", "game-2"],
            "player_id": ["player-1"] * 3,
            "champion": ["Ahri", "Ahri", "Jinx"],
            "date": pd.to_datetime(["2025-01-03", "2025-01-01", "2025-01-02"]),
        }
    )

    result = add_usage_share(add_prior_games(picks)).set_index("gameid")

    assert result.loc["game-1", "usage_share"] == 0.0
    assert result.loc["game-2", "usage_share"] == 0.0
    assert result.loc["game-3", "usage_share"] == 0.5


def test_familiarity_bootstrap_is_clustered_by_series_and_reproducible():
    picks = pd.DataFrame(
        {
            "series_id": ["s1", "s2", "s3", "s4"],
            "game_number": [1, 1, 1, 1],
            "prior_games": [0, 1, 2, 3],
        }
    )

    first = familiarity_by_game(picks, n_boot=100, seed=7)
    second = familiarity_by_game(picks, n_boot=100, seed=7)

    pd.testing.assert_frame_equal(first, second)
    assert first.loc[0, "share_first_time"] == 0.25
    assert first.loc[0, "share_familiar"] == 0.25
    assert first.loc[0, "n_picks"] == 4
    assert first.loc[0, "ci_low_familiar"] <= 0.25 <= first.loc[0, "ci_high_familiar"]


def test_locked_pool_share_uses_only_champions_from_prior_games():
    picks = pd.DataFrame(
        {
            "series_id": ["s1", "s1"],
            "gameid": ["g1", "g2"],
            "game_number": [1, 2],
            "player_id": ["p1", "p1"],
            "team": ["A", "A"],
            "position": ["mid", "mid"],
            "champion": ["Ahri", "Jinx"],
            "result": [1, 0],
        }
    )
    comfort = pd.DataFrame(
        {"player_id": ["p1"] * 3, "champion": ["Ahri", "Jinx", "Zed"]}
    )
    comfort.attrs["as_of_date"] = "2025-01-01T00:00:00"
    series = pd.DataFrame(
        {"series_id": ["s1"], "start_date": pd.to_datetime(["2025-01-02"])}
    )

    result = locked_pool_share(picks, comfort, series).sort_values("game_number")

    assert result["share_blocked"].tolist() == [0.0, 1 / 3]
    assert result["pool_size"].tolist() == [3, 3]


def test_locked_pool_share_rejects_a_pool_cutoff_after_the_series_start():
    picks = pd.DataFrame(
        {
            "series_id": ["s1"],
            "gameid": ["g1"],
            "game_number": [1],
            "player_id": ["p1"],
            "position": ["mid"],
            "champion": ["Ahri"],
        }
    )
    pools = pd.DataFrame({"player_id": ["p1"], "champion": ["Ahri"]})
    pools.attrs["as_of_date"] = "2025-01-03T00:00:00"
    series = pd.DataFrame(
        {"series_id": ["s1"], "start_date": pd.to_datetime(["2025-01-02"])}
    )

    with pytest.raises(ValueError, match="Pool cutoff must not be after series start"):
        locked_pool_share(picks, pools, series)


def test_experience_effect_is_near_zero_when_experience_has_no_effect():
    result = experience_effect(_experience_sample(effect=0.0, seed=123))

    assert abs(result["coefficient"]) < 0.4
    assert result["n"] == 2400
    assert result["text"].startswith(
        "Effect for 3+ vs 0 prior games, controlling for team and player: "
    )


def test_experience_effect_is_positive_when_experience_helps():
    result = experience_effect(_experience_sample(effect=1.0, seed=456))

    assert result["coefficient"] > 0.3
    assert result["ci_low"] < result["ci_high"]


def test_experience_effect_supports_usage_share_and_champion_patch_fixed_effects():
    sample = _experience_sample(effect=0.0, seed=789)
    sample["champion"] = [f"champion-{index % 5}" for index in range(len(sample))]
    sample["patch"] = [f"patch-{(index // 5) % 3}" for index in range(len(sample))]
    sample["usage_share"] = np.random.default_rng(42).uniform(0, 0.4, len(sample))

    patch_effect = experience_effect(sample, champion_patch_fixed_effects=True)
    usage_effect = experience_effect(sample, usage_share=True)

    assert patch_effect["n_champion_patch_categories"] == 15
    assert "champion-patch" in patch_effect["text"]
    assert usage_effect["effect_mode"] == "usage_share_per_10pp"
    assert "10 percentage point" in usage_effect["text"]
    assert usage_effect["ci_low"] < usage_effect["ci_high"]