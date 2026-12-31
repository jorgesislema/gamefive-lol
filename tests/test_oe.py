from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from gamefive.etl.oe import (
    build_all,
    build_quality_report,
    build_series,
    detect_fearless,
    load_oe_year,
    write_tables,
)

FIXTURE = Path(__file__).parent / "fixtures_oe_tiny.csv"


def test_load_oe_year_reads_players_and_team_rows():
    frame = load_oe_year(FIXTURE)

    assert len(frame) == 36
    assert frame["gameid"].nunique() == 3
    assert frame["gameid"].map(frame["gameid"].value_counts()).eq(12).all()
    assert frame.groupby("gameid")["position"].apply(lambda values: values.ne("team").sum()).eq(10).all()
    assert pd.api.types.is_datetime64_any_dtype(frame["date"])
    assert pd.api.types.is_integer_dtype(frame["year"])
    assert frame["playerid"].dropna().map(type).eq(str).all()


def test_load_oe_year_reports_missing_columns(tmp_path):
    path = tmp_path / "missing.csv"
    path.write_text("gameid,league\n1,LCS\n", encoding="utf-8")

    with pytest.raises(ValueError, match="OE file is missing columns:.*datacompleteness"):
        load_oe_year(path)


def test_load_oe_year_rejects_games_without_ten_player_rows(tmp_path):
    frame = pd.read_csv(FIXTURE)
    path = tmp_path / "bad.csv"
    frame = frame.drop(index=frame.index[0])
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match=r"OE game OE-1 has 9 player rows; expected 10"):
        load_oe_year(path)


def test_build_series_keeps_three_games_together_and_splits_after_ten_days():
    games = pd.DataFrame(
        {
            "gameid": ["one", "two", "three", "four"],
            "league": ["LCS"] * 4,
            "blue_team": ["Alpha"] * 4,
            "red_team": ["Bravo"] * 4,
            "date": pd.to_datetime(["2025-06-01", "2025-06-02", "2025-06-03", "2025-06-13"]),
            "game_number": [1, 2, 3, 1],
        }
    )

    result = build_series(games)

    assert result["series_id"].nunique() == 2
    assert result.loc[:2, "series_id"].nunique() == 1
    assert result.loc[3, "series_id"] != result.loc[0, "series_id"]


def test_build_series_splits_when_game_number_restarts():
    games = pd.DataFrame(
        {
            "gameid": ["one", "two"],
            "league": ["LCS", "LCS"],
            "blue_team": ["Alpha", "Alpha"],
            "red_team": ["Bravo", "Bravo"],
            "date": pd.to_datetime(["2025-06-01", "2025-06-02"]),
            "game_number": [2, 1],
        }
    )

    assert build_series(games)["series_id"].nunique() == 2


def test_detect_fearless_flags_champion_repeated_across_games():
    picks = pd.DataFrame(
        {
            "series_id": ["series-1", "series-1", "series-1"],
            "gameid": ["one", "two", "two"],
            "champion": ["Ahri", "Ahri", "Jinx"],
        }
    )

    result = detect_fearless(picks)

    assert result.to_dict("records") == [{"series_id": "series-1", "has_champion_repeat": True}]


def test_build_all_and_write_tables_produces_parquet_and_duckdb_views(tmp_path):
    raw_oe = tmp_path / "raw"
    raw_oe.mkdir()
    fixture = pd.read_csv(FIXTURE)
    for year, day_offset in ((2025, 0), (2026, 300)):
        frame = fixture.copy()
        frame["gameid"] = frame["gameid"].map(lambda gameid, year=year: f"{year}-{gameid}")
        frame["year"] = year
        frame["date"] = pd.to_datetime(frame["date"]) + pd.Timedelta(days=day_offset)
        frame.to_csv(
            raw_oe / f"{year}_LoL_esports_match_data_from_OraclesElixir.csv", index=False
        )
    paths = SimpleNamespace(raw_oe=raw_oe, processed=tmp_path / "processed")

    tables = build_all(paths)
    write_tables(tables, paths)

    assert len(tables["oe_games"]) == 6
    assert len(tables["oe_picks"]) == 60
    assert len(tables["oe_bans"]) == 60
    assert len(tables["oe_series"]) == 2
    for table_name in ("oe_games", "oe_picks", "oe_series", "oe_bans"):
        assert (paths.processed / "oe" / f"{table_name}.parquet").is_file()
    with duckdb.connect(str(paths.processed / "gamefive.duckdb"), read_only=True) as connection:
        assert connection.execute("SELECT count(*) FROM oe_games").fetchone()[0] == 6

    report = build_quality_report(tables)
    assert "- Games: 6" in report
    assert "Empty ban slots omitted from `oe_bans`: 0" in report