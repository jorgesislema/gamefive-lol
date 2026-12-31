from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from gamefive.mcp import queries


def _database(tmp_path: Path) -> tuple[Path, Path]:
    database_path = tmp_path / "gamefive.duckdb"
    grid_path = tmp_path / "grid_draft_actions.parquet"
    with duckdb.connect(str(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE oe_series (
                series_id VARCHAR, league VARCHAR, team_a VARCHAR, team_b VARCHAR,
                n_games INTEGER, max_game INTEGER, reached_game5 BOOLEAN, start_date DATE
            )
            """
        )
        series_rows = [
            ("s1", "LCK", "Blue", "Red", 3, 3, False, "2025-01-10"),
            ("s2", "LCS", "Alpha", "Beta", 0, 0, False, "2025-01-11"),
        ]
        series_rows.extend(
            (f"series-{index:03}", "LCK", "Blue", "Red", 5, 5, True, "2025-02-01")
            for index in range(205)
        )
        connection.executemany(
            "INSERT INTO oe_series VALUES (?, ?, ?, ?, ?, ?, ?, ?)", series_rows
        )
        connection.execute(
            """
            CREATE TABLE oe_games (
                gameid VARCHAR, series_id VARCHAR, league VARCHAR, date DATE,
                game_number INTEGER, blue_team VARCHAR, red_team VARCHAR, winner_team VARCHAR
            )
            """
        )
        game_rows = [
            (f"s1-g{number}", "s1", "LCK", "2025-01-10", number, "Blue", "Red", "Blue")
            for number in range(1, 4)
        ]
        connection.executemany("INSERT INTO oe_games VALUES (?, ?, ?, ?, ?, ?, ?, ?)", game_rows)
        connection.execute(
            """
            CREATE TABLE oe_picks (
                gameid VARCHAR, series_id VARCHAR, game_number INTEGER, date DATE,
                team VARCHAR, position VARCHAR, player_id VARCHAR, player_name VARCHAR,
                champion VARCHAR, result INTEGER, completeness VARCHAR
            )
            """
        )
        pick_rows = []
        for player_id, name, prior_champion in (
            ("p1", "Ada", "Ahri"),
            ("p2", "Bea", "Azir"),
        ):
            for game_number, (played_date, result) in enumerate(
                (("2025-01-01", 1), ("2025-01-02", 0), ("2025-01-03", 1)),
                start=1,
            ):
                pick_rows.append(
                    (
                        f"old-{player_id}-{game_number}", "old", game_number, played_date,
                        "Blue", "mid", player_id, name, prior_champion, result, "complete",
                    )
                )
            for game_number, champion in enumerate((prior_champion, "Caitlyn", "Syndra"), start=1):
                pick_rows.append(
                    (
                        f"s1-g{game_number}", "s1", game_number, "2025-01-10",
                        "Blue", "mid", player_id, name, champion, game_number % 2, "complete",
                    )
                )
        connection.executemany(
            "INSERT INTO oe_picks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", pick_rows
        )
    pd.DataFrame(
        [
            {
                "series_id": "s1",
                "game_number": 1,
                "game_id": "s1-g1",
                "step": 1,
                "phase": "ban1",
                "action": "ban",
                "side": "Blue",
                "champion_id": "champion-1",
                "champion_name": "Aatrox",
                "event_id": "do-not-return-this-id",
            }
        ]
    ).to_parquet(grid_path, index=False)
    return database_path, grid_path


def test_list_series_filters_and_truncates_with_a_bounded_response(tmp_path: Path) -> None:
    database_path, _ = _database(tmp_path)

    result = queries.list_series(
        league="LCK", min_games=1, limit=3, database_path=database_path
    )

    assert len(result["series"]) == 3
    assert result["truncated"] is True
    assert result["message"] == "Result truncated to 3 rows."
    assert all(row["league"] == "LCK" for row in result["series"])
    assert "reached_game5" in result["series"][0]


def test_list_series_returns_empty_for_a_nonmatching_league_and_binds_parameters(
    tmp_path: Path,
) -> None:
    database_path, _ = _database(tmp_path)

    result = queries.list_series(
        league="LCK' OR TRUE --", database_path=database_path
    )

    assert result["series"] == []
    assert result["truncated"] is False


def test_get_draft_returns_actions_without_raw_event_ids(tmp_path: Path) -> None:
    database_path, grid_path = _database(tmp_path)

    result = queries.get_draft(
        "s1", 1, database_path=database_path, grid_actions_path=grid_path
    )

    assert result["actions"] == [
        {"step": 1, "phase": "ban1", "action": "ban", "side": "Blue", "champion": "Aatrox"}
    ]
    assert result["message"] is None
    assert "event_id" not in result["actions"][0]


def test_get_draft_returns_fixed_oe_fallback_when_grid_actions_are_absent(
    tmp_path: Path,
) -> None:
    database_path, grid_path = _database(tmp_path)

    result = queries.get_draft(
        "s2", 1, database_path=database_path, grid_actions_path=grid_path
    )

    assert result["actions"] == []
    assert result["message"] == (
        "Draft order not available for this series (source: Oracle's Elixir)."
    )


def test_get_draft_rejects_an_unknown_series_id(tmp_path: Path) -> None:
    database_path, grid_path = _database(tmp_path)

    with pytest.raises(ValueError, match="Unknown series_id: missing"):
        queries.get_draft(
            "missing", 1, database_path=database_path, grid_actions_path=grid_path
        )


def test_player_pool_returns_p04_rates_and_intervals_as_of_the_exclusive_date(
    tmp_path: Path,
) -> None:
    database_path, _ = _database(tmp_path)

    result = queries.player_pool("Ada", "2025-01-10", database_path=database_path)

    assert result["player_name"] == "Ada"
    ahri = next(row for row in result["pool"] if row["champion"] == "Ahri")
    assert ahri["n"] == 3
    assert 0 <= ahri["p_low"] <= ahri["p_shrunk"] <= ahri["p_high"] <= 1
    assert "player_id" not in ahri


def test_player_pool_returns_empty_and_unknown_player_errors(tmp_path: Path) -> None:
    database_path, _ = _database(tmp_path)

    empty = queries.player_pool("Ada", "2024-12-31", database_path=database_path)
    assert empty["pool"] == []
    with pytest.raises(ValueError, match="Unknown player_name: Nobody"):
        queries.player_pool("Nobody", "2025-01-10", database_path=database_path)


def test_series_depletion_returns_per_game_shares_and_empty_series(tmp_path: Path) -> None:
    database_path, _ = _database(tmp_path)

    result = queries.series_depletion("s1", database_path=database_path)
    empty = queries.series_depletion("s2", database_path=database_path)

    assert [row["game_number"] for row in result["games"]] == [1, 2, 3]
    assert result["games"][0]["share_blocked"] == 0.0
    assert result["games"][1]["share_blocked"] > 0.0
    assert all("n_player_games" in row for row in result["games"])
    assert empty["games"] == []


def test_series_depletion_rejects_an_unknown_series_id(tmp_path: Path) -> None:
    database_path, _ = _database(tmp_path)

    with pytest.raises(ValueError, match="Unknown series_id: missing"):
        queries.series_depletion("missing", database_path=database_path)


def test_read_only_database_connection_rejects_writes(tmp_path: Path) -> None:
    database_path, _ = _database(tmp_path)

    with (
        queries._read_only_connection(database_path) as connection,
        pytest.raises(duckdb.InvalidInputException, match="read-only"),
    ):
        connection.execute("CREATE TABLE forbidden_write (value INTEGER)")