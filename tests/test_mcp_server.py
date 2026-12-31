import asyncio
import inspect

import duckdb
from mcp import Client

from gamefive.mcp import server


def test_fastmcp_exposes_only_the_four_read_only_query_tools() -> None:
    expected = {"list_series", "get_draft", "player_pool", "series_depletion"}
    tools = {
        name: getattr(server, name)
        for name in expected
    }

    assert all(callable(tool) for tool in tools.values())
    assert all("sql" not in inspect.signature(tool).parameters for tool in tools.values())


def test_fastmcp_list_series_delegates_to_the_read_only_query_layer(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "gamefive.duckdb"
    with duckdb.connect(str(database_path)) as connection:
        connection.execute(
            "CREATE TABLE oe_series (series_id VARCHAR, league VARCHAR, team_a VARCHAR, "
            "team_b VARCHAR, n_games INTEGER, max_game INTEGER, reached_game5 BOOLEAN, "
            "start_date DATE)"
        )
        connection.execute(
            "INSERT INTO oe_series VALUES ('series-1', 'LCK', 'Blue', 'Red', 5, 5, TRUE, '2025-01-01')"
        )
    monkeypatch.setenv("GAMEFIVE_PROCESSED", str(tmp_path))

    result = server.list_series(league="LCK")

    assert result["series"][0]["series_id"] == "series-1"
    assert result["series"][0]["reached_game5"] is True


def test_mcp_client_discovers_and_calls_list_series(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "gamefive.duckdb"
    with duckdb.connect(str(database_path)) as connection:
        connection.execute(
            "CREATE TABLE oe_series (series_id VARCHAR, league VARCHAR, team_a VARCHAR, "
            "team_b VARCHAR, n_games INTEGER, max_game INTEGER, reached_game5 BOOLEAN, "
            "start_date DATE)"
        )
        connection.execute(
            "INSERT INTO oe_series VALUES ('series-1', 'LCK', 'Blue', 'Red', 5, 5, TRUE, '2025-01-01')"
        )
    monkeypatch.setenv("GAMEFIVE_PROCESSED", str(tmp_path))

    async def verify_connection() -> None:
        async with Client(server.mcp, raise_exceptions=True) as client:
            tools = await client.list_tools()
            result = await client.call_tool("list_series", {"league": "LCK"})

        assert {tool.name for tool in tools.tools} == {
            "list_series", "get_draft", "player_pool", "series_depletion"
        }
        assert result.is_error is False
        assert result.structured_content["series"][0]["series_id"] == "series-1"

    asyncio.run(verify_connection())