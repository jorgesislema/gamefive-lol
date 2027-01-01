# Read-only MCP server

The optional `gamefive.mcp.server` process exposes four tools over MCP stdio:

- `list_series(league=None, min_games=1, limit=50)` lists cleaned OE series; responses are capped at 200 rows.
- `get_draft(series_id, game_number)` reads processed GRID draft-action Parquet when present. Otherwise it returns `Draft order not available for this series (source: Oracle's Elixir).`
- `player_pool(player_name, as_of_date)` calculates the P04 pool from picks strictly before the date and returns `p_shrunk`, `n`, 95% bounds, and comfort-set membership.
- `series_depletion(series_id)` returns mean comfort-pool blocked share by series game, with player-game counts.

There is no SQL-execution tool. All query values are bound parameters, the DuckDB file is opened
with `read_only=True`, and GRID event IDs/raw feed data are not returned. The server reads only the
processed tables under `data/processed/`; it does not open files under `data/raw/`.

## Configure in PyCharm / Junie

1. Make sure `data/processed/gamefive.duckdb` exists by running `scripts/build_oe.py` locally.
2. In PyCharm, open **Settings → Tools → AI Assistant → Model Context Protocol (MCP)** and add a
   local STDIO server.
3. Use a project-local Python executable and set `PYTHONPATH` and `GAMEFIVE_PROCESSED` to absolute
   paths. Example JSON (replace the sample root with the local checkout path):

```json
{
  "mcpServers": {
    "gamefive-read-only": {
      "command": "H:\\work\\gamefive-lol\\.venv\\Scripts\\python.exe",
      "args": ["-m", "gamefive.mcp.server"],
      "env": {
        "PYTHONPATH": "H:\\work\\gamefive-lol\\src",
        "GAMEFIVE_PROCESSED": "H:\\work\\gamefive-lol\\data\\processed"
      }
    }
  }
}
```

4. Enable **Pass custom MCP servers** in **Settings → Tools → AI Assistant → Agents**, then restart
   Junie/the IDE and verify `list_series` appears in the available tools.

If the checkout has no processed database, the server reports a clear missing-database error. The
GRID draft tool returns the fixed Oracle's Elixir fallback when the local GRID Parquet is absent;
no raw GRID feed is required or queried by this MCP server.