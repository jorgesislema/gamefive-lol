import pandas as pd

from scripts.analysis_depletion import _candidate_table


def test_candidate_table_uses_player_name_without_exposing_player_id() -> None:
    locked = pd.DataFrame(
        [
            {
                "series_id": "series-1",
                "game_number": 5,
                "share_blocked": 0.8,
                "blocked_count": 4,
                "player_id": "oe:player:private-id",
                "player_name": "Known Player",
                "position": "mid",
                "result": 1,
            }
        ]
    )
    series = pd.DataFrame(
        [
            {
                "series_id": "series-1",
                "league": "LCK",
                "start_date": pd.Timestamp("2026-01-01"),
                "team_a": "Blue Team",
                "team_b": "Red Team",
            }
        ]
    )

    result = _candidate_table(locked, series)

    assert "player_id" not in result.columns
    assert result.loc[0, "player"] == "Known Player"
    assert result.loc[0, "player_name"] == "Known Player"
    assert "private-id" not in result.to_csv(index=False)