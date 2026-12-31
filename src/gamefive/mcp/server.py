from typing import Any

from mcp.server import MCPServer

from gamefive.mcp import queries

mcp = MCPServer(
    "GAMEFIVE read-only",
    instructions="Read-only access to processed Oracle's Elixir tables and optional GRID draft actions.",
)


@mcp.tool()
def list_series(
    league: str | None = None,
    min_games: int = 1,
    limit: int = 50,
) -> dict[str, Any]:
    """List series by optional league and minimum game count."""
    return queries.list_series(league=league, min_games=min_games, limit=limit)


@mcp.tool()
def get_draft(series_id: str, game_number: int) -> dict[str, Any]:
    """Return local GRID draft actions, or the documented OE-only fallback message."""
    return queries.get_draft(series_id=series_id, game_number=game_number)


@mcp.tool()
def player_pool(player_name: str, as_of_date: str) -> dict[str, Any]:
    """Return a player's P04 pool with shrinkage estimates and 95% intervals."""
    return queries.player_pool(player_name=player_name, as_of_date=as_of_date)


@mcp.tool()
def series_depletion(series_id: str) -> dict[str, Any]:
    """Return comfort-pool blocked share by game for one OE series."""
    return queries.series_depletion(series_id=series_id)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()