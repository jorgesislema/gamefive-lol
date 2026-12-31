from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from gamefive.config import get_paths
from gamefive.models.depletion import locked_pool_share
from gamefive.models.pool_config import COMFORT_MIN_GAMES, COMFORT_TOP_SHARE
from gamefive.models.pools import build_player_pools, comfort_set

MAX_ROWS = 200
DRAFT_UNAVAILABLE = "Draft order not available for this series (source: Oracle's Elixir)."


@contextmanager
def _read_only_connection(
    database_path: str | Path | None = None,
) -> Iterator[duckdb.DuckDBPyConnection]:
    path = Path(database_path) if database_path is not None else Path(get_paths().processed) / "gamefive.duckdb"
    if not path.is_file():
        raise FileNotFoundError(f"DuckDB database not found: {path.name}. Run scripts/build_oe.py.")
    connection = duckdb.connect(str(path), read_only=True)
    try:
        yield connection
    finally:
        connection.close()


def _validate_series_id(series_id: str) -> str:
    if not isinstance(series_id, str) or not series_id.strip() or len(series_id) > 200:
        raise ValueError("series_id must be a non-empty string of at most 200 characters")
    return series_id.strip()


def _validate_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_ROWS:
        raise ValueError(f"limit must be an integer between 1 and {MAX_ROWS}")
    return limit


def _bounded_rows(rows: list[dict[str, Any]], limit: int = MAX_ROWS) -> dict[str, Any]:
    selected = rows[:limit]
    truncated = len(rows) > limit
    return {
        "rows": selected,
        "truncated": truncated,
        "message": f"Result truncated to {limit} rows." if truncated else None,
    }


def list_series(
    league: str | None = None,
    min_games: int = 1,
    limit: int = 50,
    *,
    database_path: str | Path | None = None,
) -> dict[str, Any]:
    if league is not None and (
        not isinstance(league, str) or not league.strip() or len(league.strip()) > 120
    ):
        raise ValueError("league must be a non-empty string of at most 120 characters")
    if isinstance(min_games, bool) or not isinstance(min_games, int) or min_games < 1:
        raise ValueError("min_games must be a positive integer")
    row_limit = _validate_limit(limit)
    conditions = ["n_games >= ?"]
    parameters: list[Any] = [min_games]
    if league is not None:
        conditions.append("lower(league) = lower(?)")
        parameters.append(league.strip())
    parameters.append(row_limit + 1)
    query = (
        "SELECT series_id, league, team_a, team_b, n_games, max_game, reached_game5 "
        "FROM oe_series WHERE "
        + " AND ".join(conditions)
        + " ORDER BY start_date DESC, series_id LIMIT ?"
    )
    try:
        with _read_only_connection(database_path) as connection:
            frame = connection.execute(query, parameters).df()
    except duckdb.Error as error:
        raise RuntimeError("Could not query the local Oracle's Elixir series table") from error
    rows = frame.head(row_limit).to_dict(orient="records")
    response = _bounded_rows(rows, row_limit)
    response["truncated"] = len(frame) > row_limit
    response["message"] = (
        f"Result truncated to {row_limit} rows." if response["truncated"] else None
    )
    response["series"] = response.pop("rows")
    return response


def _require_known_series(
    connection: duckdb.DuckDBPyConnection,
    series_id: str,
) -> pd.Series:
    row = connection.execute(
        "SELECT series_id, start_date FROM oe_series WHERE series_id = ? LIMIT 1",
        [series_id],
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown series_id: {series_id}")
    return pd.Series({"series_id": row[0], "start_date": row[1]})


def get_draft(
    series_id: str,
    game_number: int,
    *,
    database_path: str | Path | None = None,
    grid_actions_path: str | Path | None = None,
) -> dict[str, Any]:
    selected_id = _validate_series_id(series_id)
    if isinstance(game_number, bool) or not isinstance(game_number, int) or game_number < 1:
        raise ValueError("game_number must be a positive integer")
    paths = get_paths()
    action_path = (
        Path(grid_actions_path)
        if grid_actions_path is not None
        else Path(paths.processed) / "grid" / "grid_draft_actions.parquet"
    )
    with _read_only_connection(database_path) as connection:
        _require_known_series(connection, selected_id)
        if not action_path.is_file():
            return {"series_id": selected_id, "game_number": game_number, "actions": [], "message": DRAFT_UNAVAILABLE}
        try:
            frame = connection.execute(
                "SELECT step, phase, action, side, champion_name AS champion "
                "FROM read_parquet(?) WHERE series_id = ? AND game_number = ? "
                "ORDER BY step LIMIT ?",
                [str(action_path), selected_id, game_number, MAX_ROWS + 1],
            ).df()
        except duckdb.Error as error:
            raise RuntimeError("Could not read the local GRID draft-action table") from error
    if frame.empty:
        return {"series_id": selected_id, "game_number": game_number, "actions": [], "message": DRAFT_UNAVAILABLE}
    response = _bounded_rows(frame.head(MAX_ROWS).to_dict(orient="records"))
    if len(frame) > MAX_ROWS:
        response["truncated"] = True
        response["message"] = f"Result truncated to {MAX_ROWS} rows."
    return {
        "series_id": selected_id,
        "game_number": game_number,
        "actions": response["rows"],
        "message": response["message"],
    }


def _validate_player_name(player_name: str) -> str:
    if not isinstance(player_name, str) or not player_name.strip() or len(player_name.strip()) > 120:
        raise ValueError("player_name must be a non-empty string of at most 120 characters")
    return player_name.strip()


def _validate_as_of_date(as_of_date: str) -> str:
    if not isinstance(as_of_date, str):
        raise TypeError("as_of_date must use YYYY-MM-DD format")
    if len(as_of_date) != 10 or as_of_date[4] != "-" or as_of_date[7] != "-":
        raise ValueError("as_of_date must use YYYY-MM-DD format")
    try:
        return date.fromisoformat(as_of_date).isoformat()
    except ValueError as error:
        raise ValueError("as_of_date must use YYYY-MM-DD format") from error


def player_pool(
    player_name: str,
    as_of_date: str,
    *,
    database_path: str | Path | None = None,
) -> dict[str, Any]:
    selected_name = _validate_player_name(player_name)
    cutoff = _validate_as_of_date(as_of_date)
    try:
        with _read_only_connection(database_path) as connection:
            identities = connection.execute(
                "SELECT DISTINCT player_id, player_name FROM oe_picks "
                "WHERE lower(trim(player_name)) = lower(?) AND player_id IS NOT NULL "
                "ORDER BY player_id LIMIT ?",
                [selected_name, MAX_ROWS + 1],
            ).df()
            if identities.empty:
                raise ValueError(f"Unknown player_name: {selected_name}")
            player_ids = identities["player_id"].dropna().astype(str).unique().tolist()
            if len(player_ids) != 1:
                raise ValueError(
                    f"Ambiguous player_name: {selected_name}; use a unique full player name"
                )
            history = connection.execute(
                "SELECT gameid, player_id, player_name, position, champion, result, date "
                "FROM oe_picks WHERE CAST(date AS DATE) < CAST(? AS DATE)",
                [cutoff],
            ).df()
    except duckdb.Error as error:
        raise RuntimeError("Could not query local Oracle's Elixir player picks") from error
    pools = build_player_pools(history, as_of_date=cutoff, min_games=1)
    target_id = player_ids[0]
    target = pools.loc[pools["player_id"].astype(str).eq(target_id)].copy()
    comfort = comfort_set(
        pools,
        min_n=COMFORT_MIN_GAMES,
        top_share=COMFORT_TOP_SHARE,
    )
    comfort_champions = set(
        comfort.loc[comfort["player_id"].astype(str).eq(target_id), "champion"].astype(str)
    )
    pool_rows = [
        {
            "champion": str(row.champion),
            "p_shrunk": float(row.p_shrunk),
            "n": int(row.n),
            "p_low": float(row.p_low),
            "p_high": float(row.p_high),
            "comfort": str(row.champion) in comfort_champions,
        }
        for row in target.itertuples(index=False)
    ]
    response = _bounded_rows(pool_rows)
    return {
        "player_name": selected_name,
        "as_of_date": cutoff,
        "pool": response["rows"],
        "truncated": response["truncated"],
        "message": response["message"],
    }


def series_depletion(
    series_id: str,
    *,
    database_path: str | Path | None = None,
) -> dict[str, Any]:
    selected_id = _validate_series_id(series_id)
    try:
        with _read_only_connection(database_path) as connection:
            series_row = _require_known_series(connection, selected_id)
            start_date = pd.Timestamp(series_row["start_date"])
            game_picks = connection.execute(
                "SELECT series_id, gameid, game_number, player_id, player_name, team, position, champion, result "
                "FROM oe_picks WHERE series_id = ? ORDER BY game_number, gameid, player_id",
                [selected_id],
            ).df()
            if game_picks.empty:
                return {"series_id": selected_id, "games": [], "message": None}
            history = connection.execute(
                "SELECT gameid, player_id, player_name, position, champion, result, date "
                "FROM oe_picks WHERE CAST(date AS DATE) < CAST(? AS DATE)",
                [start_date.date().isoformat()],
            ).df()
    except duckdb.Error as error:
        raise RuntimeError("Could not query local Oracle's Elixir series picks") from error
    pools = build_player_pools(history, as_of_date=start_date, min_games=1)
    comfort = comfort_set(
        pools,
        min_n=COMFORT_MIN_GAMES,
        top_share=COMFORT_TOP_SHARE,
    )
    series_meta = pd.DataFrame([{"series_id": selected_id, "start_date": start_date}])
    blocked = locked_pool_share(game_picks, comfort, series_meta)
    rows = []
    for game_number, group in blocked.groupby("game_number", sort=True):
        known = group["share_blocked"].dropna()
        rows.append(
            {
                "game_number": int(game_number),
                "share_blocked": float(known.mean()) if not known.empty else None,
                "n_player_games": len(known),
            }
        )
    response = _bounded_rows(rows)
    return {
        "series_id": selected_id,
        "games": response["rows"],
        "truncated": response["truncated"],
        "message": response["message"],
    }