import numpy as np
import pandas as pd
import pytest

from gamefive.models.pools import (
    build_player_pools,
    comfort_set,
    estimate_k,
    shrunk_rate,
)


def test_two_wins_in_two_games_shrink_below_twenty_five_of_forty():
    assert shrunk_rate(2, 2, p_prior=0.5, k=10) < 25 / 40


def test_zero_games_returns_prior():
    assert shrunk_rate(0, 0, p_prior=0.43, k=10) == 0.43


def test_estimate_k_warns_and_returns_large_value_below_binomial_noise():
    cells = pd.DataFrame({"wins": [20] * 8, "n": [40] * 8})

    with pytest.warns(
        RuntimeWarning,
        match=r"Observed variance below binomial noise; using k=1000000\.0",
    ):
        k = estimate_k(cells)

    assert k == 1_000_000


def test_estimate_k_recovers_order_of_magnitude_from_simulated_cells():
    rng = np.random.default_rng(42)
    true_k = 20
    rates = rng.beta(0.5 * true_k, 0.5 * true_k, size=3000)
    sample_sizes = np.full(3000, 40)
    wins = rng.binomial(sample_sizes, rates)
    cells = pd.DataFrame({"wins": wins, "n": sample_sizes})

    estimated_k = estimate_k(cells)

    assert 5 < estimated_k < 80


def test_build_player_pools_excludes_games_on_or_after_as_of_date():
    picks = pd.DataFrame(
        {
            "gameid": ["g1", "g2", "g3", "g4", "g5"],
            "player_id": ["p1", "p1", "p1", "p1", None],
            "player_name": ["Player One", "Player One", "Player One", "Player One", "Name Only"],
            "champion": ["Ahri", "Ahri", "Ahri", "Ahri", "Jinx"],
            "date": pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-05", "2025-01-02"]
            ),
            "result": [1, 0, 1, 1, 1],
            "position": ["mid"] * 5,
            "participation_status": ["active", "active", "active", "active", "inactive"],
        }
    )

    pools = build_player_pools(picks, as_of_date="2025-01-03")

    ahri = pools.loc[pools["champion"].eq("Ahri")].iloc[0]
    assert ahri["n"] == 2
    assert ahri["wins"] == 1
    assert ahri["last_played"] == pd.Timestamp("2025-01-02")
    assert "Name Only" not in pools["player_id"].tolist()
    assert set(pools.columns) == {
        "player_id",
        "champion",
        "n",
        "wins",
        "p_raw",
        "p_shrunk",
        "p_low",
        "p_high",
        "last_played",
    }


def test_pool_cutoffs_in_empty_date_interval_do_not_change_history():
    picks = pd.DataFrame(
        {
            "gameid": ["g1", "g2"],
            "player_id": ["p1", "p1"],
            "champion": ["Ahri", "Jinx"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-05"]),
            "result": [1, 0],
        }
    )

    first = build_player_pools(picks, as_of_date="2025-01-03")
    second = build_player_pools(picks, as_of_date="2025-01-04")

    pd.testing.assert_frame_equal(first, second)


def test_as_of_date_before_all_games_returns_empty_pool():
    picks = pd.DataFrame(
        {
            "gameid": ["g1"],
            "player_id": ["p1"],
            "champion": ["Ahri"],
            "date": pd.to_datetime(["2025-01-01"]),
            "result": [1],
        }
    )

    pools = build_player_pools(picks, as_of_date="2024-12-31")

    assert pools.empty
    assert list(pools.columns) == [
        "player_id",
        "champion",
        "n",
        "wins",
        "p_raw",
        "p_shrunk",
        "p_low",
        "p_high",
        "last_played",
    ]


def test_comfort_set_filters_sparse_champions_and_covers_usage_share():
    pools = pd.DataFrame(
        {
            "player_id": ["p1", "p1", "p1"],
            "champion": ["A", "B", "C"],
            "n": [10, 5, 1],
            "p_shrunk": [0.61, 0.59, 0.99],
        }
    )

    comfort = comfort_set(pools, min_n=3, top_share=0.8)

    assert comfort["champion"].tolist() == ["A", "B"]