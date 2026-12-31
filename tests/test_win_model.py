from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gamefive.models.pools import build_player_pools
from gamefive.models.win_model import (
    build_features,
    compute_elo_features,
    explain,
    format_explanation,
    make_incremental_pool_builder,
    save_model,
    train_eval,
)


def _game_rows(game_count: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    games = []
    picks = []
    for game_number in range(1, game_count + 1):
        game_id = f"game-{game_number}"
        game_date = pd.Timestamp("2025-01-01") + pd.Timedelta(days=game_number - 1)
        blue_team = "Blue Club"
        red_team = "Red Club"
        winner = blue_team if game_number % 2 else red_team
        games.append(
            {
                "gameid": game_id,
                "series_id": "series-1",
                "league": "LCK",
                "date": game_date,
                "game_number": game_number,
                "patch": "15.1" if game_number > 1 else pd.NA,
                "blue_team": blue_team,
                "red_team": red_team,
                "winner_team": winner,
            }
        )
        for side, team in (("Blue", blue_team), ("Red", red_team)):
            for slot in range(1, 6):
                picks.append(
                    {
                        "gameid": game_id,
                        "series_id": "series-1",
                        "game_number": game_number,
                        "date": game_date,
                        "team": team,
                        "side": side,
                        "position": ("top", "jng", "mid", "bot", "sup")[slot - 1],
                        "player_id": f"{team}-{slot}",
                        "player_name": f"Player {team} {slot}",
                        "champion": f"Champion {slot}",
                        "result": int(team == winner),
                    }
                )
    return pd.DataFrame(picks), pd.DataFrame(games)


def _synthetic_pool(history: pd.DataFrame, as_of_date: pd.Timestamp) -> pd.DataFrame:
    if not history.empty:
        assert pd.to_datetime(history["date"]).lt(as_of_date).all()
        pools = (
            history.groupby(["player_id", "champion"])
            .agg(n=("result", "size"), wins=("result", "sum"))
            .reset_index()
        )
        pools["p_shrunk"] = (pools["wins"] + 2.0) / (pools["n"] + 4.0)
        pools.attrs["p_prior"] = float(history["result"].mean())
        return pools
    pools = pd.DataFrame(columns=["player_id", "champion", "n", "wins", "p_shrunk"])
    pools.attrs["p_prior"] = 0.5
    return pools


def _evaluation_features() -> pd.DataFrame:
    records = []
    for game_number in range(1, 41):
        year = 2025 if game_number <= 32 else 2026
        date = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(
            days=game_number - 1 if year == 2025 else game_number - 33
        )
        series_id = f"series-{game_number}"
        blue_win = int(game_number % 3 != 0)
        strength = (game_number % 7 - 3) * 35.0
        for team, side, sign, win in (
            ("Blue Club", "Blue", 1, blue_win),
            ("Red Club", "Red", -1, 1 - blue_win),
        ):
            records.append(
                {
                    "series_id": series_id,
                    "gameid": f"game-{game_number}",
                    "date": date,
                    "team": team,
                    "opponent": "Red Club" if side == "Blue" else "Blue Club",
                    "side": side,
                    "win": win,
                    "team_strength_diff": sign * strength,
                    "comfort_sum_diff": sign * ((game_number % 5) - 2) * 0.2,
                    "first_time_count_diff": sign * (game_number % 3 - 1),
                    "depletion_depth": (game_number % 4) / 4,
                    "game_number": game_number % 5 + 1,
                    "patch_known": game_number != 5,
                    "patch": (
                        None
                        if game_number == 5
                        else "15.1"
                        if game_number % 2
                        else "15.2"
                    ),
                }
            )
    return pd.DataFrame(records)


def test_elo_updates_preserve_the_two_team_rating_sum() -> None:
    games = pd.DataFrame(
        [
            {"gameid": "1", "league": "LCK", "date": "2025-01-01", "blue_team": "A", "red_team": "B", "winner_team": "A"},
            {"gameid": "2", "league": "LCK", "date": "2025-01-02", "blue_team": "A", "red_team": "B", "winner_team": "B"},
        ]
    )

    ratings = compute_elo_features(games)

    assert ratings["team_strength_diff"].tolist() == pytest.approx([0.0, 20.0])
    assert np.allclose(ratings["rating_sum_before"], ratings["rating_sum_after"])


def test_elo_does_not_use_another_result_at_the_same_timestamp() -> None:
    games = pd.DataFrame(
        [
            {"gameid": "1", "league": "LCK", "date": "2025-01-01 12:00", "blue_team": "A", "red_team": "B", "winner_team": "A"},
            {"gameid": "2", "league": "LCK", "date": "2025-01-01 12:00", "blue_team": "A", "red_team": "C", "winner_team": "C"},
            {"gameid": "3", "league": "LCK", "date": "2025-01-02 12:00", "blue_team": "A", "red_team": "B", "winner_team": "A"},
        ]
    )

    ratings = compute_elo_features(games).set_index("gameid")

    assert ratings.loc["2", "team_strength_diff"] == pytest.approx(0.0)
    assert ratings.loc["3", "team_strength_diff"] > 0.0


def test_build_features_uses_only_pre_game_pool_and_result() -> None:
    picks, games = _game_rows()
    features = build_features(picks, games, _synthetic_pool)
    changed = picks.copy()
    changed.loc[changed["gameid"].eq("game-1"), "result"] = 1 - changed.loc[
        changed["gameid"].eq("game-1"), "result"
    ]
    changed_games = games.copy()
    changed_games.loc[changed_games["gameid"].eq("game-1"), "winner_team"] = "Red Club"
    changed_features = build_features(changed, changed_games, _synthetic_pool)
    pregame_columns = [
        "team_strength_diff",
        "comfort_sum_diff",
        "first_time_count_diff",
        "depletion_depth",
        "game_number",
        "patch_known",
        "patch",
    ]
    original = features.loc[features["gameid"].eq("game-1")].sort_values("side")
    altered = changed_features.loc[changed_features["gameid"].eq("game-1")].sort_values("side")
    later_original = features.loc[features["gameid"].eq("game-2"), "comfort_sum_diff"].to_numpy()
    later_altered = changed_features.loc[
        changed_features["gameid"].eq("game-2"), "comfort_sum_diff"
    ].to_numpy()

    assert len(features) == 2 * games["gameid"].nunique()
    assert features["win"].isin([0, 1]).all()
    pd.testing.assert_frame_equal(original[pregame_columns].reset_index(drop=True), altered[pregame_columns].reset_index(drop=True))
    assert not np.allclose(later_original, later_altered)


def test_pool_snapshots_use_one_exclusive_calendar_day_cutoff() -> None:
    picks, games = _game_rows(game_count=2)
    games.loc[games["gameid"].eq("game-2"), "date"] = pd.Timestamp("2025-01-01 15:00")
    snapshots = []

    def record_pool_snapshot(history: pd.DataFrame, *, as_of_date: pd.Timestamp) -> pd.DataFrame:
        snapshots.append((history.copy(), as_of_date))
        return _synthetic_pool(history, as_of_date)

    build_features(picks, games, record_pool_snapshot)

    assert len(snapshots) == 1
    assert snapshots[0][1] == pd.Timestamp("2025-01-01")
    assert snapshots[0][0].empty


def test_incremental_pool_snapshots_match_p04_estimator() -> None:
    picks, _ = _game_rows()
    incremental = make_incremental_pool_builder(picks)
    columns = ["player_id", "champion", "n", "wins", "p_shrunk"]

    for cutoff in pd.date_range("2025-01-01", "2025-01-05"):
        observed = incremental(pd.DataFrame(), as_of_date=cutoff)
        expected = build_player_pools(picks, as_of_date=cutoff)
        expected = expected.loc[:, columns].sort_values(
            ["player_id", "champion"], kind="stable"
        ).reset_index(drop=True)
        observed = observed.loc[:, columns].sort_values(
            ["player_id", "champion"], kind="stable"
        ).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            observed,
            expected,
            check_dtype=False,
            check_exact=False,
            rtol=1e-12,
        )


def test_train_eval_keeps_series_groups_disjoint_and_probabilities_bounded() -> None:
    report = train_eval(
        _evaluation_features(),
        {"bootstrap_repetitions": 30, "include_boosting": False, "seed": 7},
    )

    assert not (set(report.train_series) & set(report.validation_series))
    assert not (set(report.train_series) & set(report.test_series))
    assert not (set(report.validation_series) & set(report.test_series))
    assert report.predictions.filter(like="_probability").apply(
        lambda column: column.between(0, 1).all()
    ).all()
    difference = report.paired_brier_difference
    assert difference["estimate"] == pytest.approx(
        report.metrics.loc[
            report.metrics["model"].eq("logistic") & report.metrics["metric"].eq("brier"),
            "value",
        ].iloc[0]
        - report.metrics.loc[
            report.metrics["model"].eq("elo_only") & report.metrics["metric"].eq("brier"),
            "value",
        ].iloc[0]
    )
    assert difference["ci_low"] <= difference["ci_high"]
    assert {"side_only", "elo_only", "logistic"}.issubset(set(report.metrics["model"]))
    assert {"brier", "log_loss", "auc"}.issubset(set(report.metrics["metric"]))


def test_explain_orders_contributions_and_model_can_be_saved(tmp_path: Path) -> None:
    report = train_eval(
        _evaluation_features(),
        {"bootstrap_repetitions": 20, "include_boosting": False, "seed": 11},
    )
    model = report.models["logistic"]
    row = _evaluation_features().iloc[[0]]

    contributions = explain(model, row)
    formatted = format_explanation(model, row)
    saved = tmp_path / "win_model.joblib"
    save_model(model, saved)

    assert contributions
    assert formatted
    assert all(": " in line and " log-odds" in line and "% to win probability" not in line for line in formatted)
    assert [abs(value) for _, value in contributions] == sorted(
        (abs(value) for _, value in contributions), reverse=True
    )
    assert saved.is_file()