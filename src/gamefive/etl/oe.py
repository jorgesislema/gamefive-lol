from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = (
    "gameid",
    "datacompleteness",
    "league",
    "year",
    "split",
    "playoffs",
    "date",
    "game",
    "patch",
    "side",
    "position",
    "playername",
    "playerid",
    "teamname",
    "teamid",
    "champion",
    "ban1",
    "ban2",
    "ban3",
    "ban4",
    "ban5",
    "pick1",
    "pick2",
    "pick3",
    "pick4",
    "pick5",
    "result",
)
STRING_COLUMNS = (
    "gameid",
    "datacompleteness",
    "league",
    "split",
    "patch",
    "side",
    "position",
    "playername",
    "playerid",
    "teamname",
    "teamid",
    "champion",
    "ban1",
    "ban2",
    "ban3",
    "ban4",
    "ban5",
    "pick1",
    "pick2",
    "pick3",
    "pick4",
    "pick5",
)
INTEGER_COLUMNS = ("year", "playoffs", "game", "result")
TABLE_NAMES = ("oe_games", "oe_picks", "oe_series", "oe_bans")


def load_oe_year(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    columns = pd.read_csv(path, nrows=0).columns
    missing = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"OE file is missing columns: {', '.join(missing)}")

    frame = pd.read_csv(
        path,
        usecols=list(REQUIRED_COLUMNS),
        dtype={column: "string" for column in STRING_COLUMNS},
        low_memory=False,
    )
    for column in STRING_COLUMNS:
        frame[column] = frame[column].str.strip()
    frame["position"] = frame["position"].str.lower()
    frame["side"] = frame["side"].str.title()
    frame["datacompleteness"] = frame["datacompleteness"].str.lower()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in INTEGER_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")

    missing_gameids = int(frame["gameid"].isna().sum())
    if missing_gameids:
        raise ValueError(f"OE file has {missing_gameids} rows without gameid")

    player_rows = frame.loc[frame["position"].fillna("").ne("team")]
    player_counts = player_rows.groupby("gameid", dropna=False).size()
    invalid_counts = player_counts[player_counts.ne(10)]
    if not invalid_counts.empty:
        gameid = invalid_counts.index[0]
        count = int(invalid_counts.iloc[0])
        raise ValueError(f"OE game {gameid} has {count} player rows; expected 10")

    return frame


def build_series(games_df: pd.DataFrame) -> pd.DataFrame:
    required = {"gameid", "league", "blue_team", "red_team", "date", "game_number"}
    missing = sorted(required - set(games_df.columns))
    if missing:
        raise ValueError(f"Games dataframe is missing columns: {', '.join(missing)}")

    games = games_df.copy().reset_index(drop=True)
    if games["gameid"].isna().any() or games["gameid"].duplicated().any():
        raise ValueError("Games dataframe must have one non-null row per gameid")

    for column in ("league", "blue_team", "red_team"):
        games[column] = games[column].astype("string").str.strip()
        if games[column].isna().any() or games[column].eq("").any():
            raise ValueError(f"Games dataframe has missing values in {column}")

    games["_date"] = pd.to_datetime(games["date"], errors="coerce")
    games["_game_number"] = pd.to_numeric(games["game_number"], errors="coerce")
    if games["_game_number"].isna().any():
        raise ValueError("Games dataframe has missing or invalid game_number values")
    games["_pair"] = [
        "|".join(sorted((blue, red)))
        for blue, red in zip(games["blue_team"], games["red_team"])
    ]
    games["_league"] = games["league"]
    games["_input_order"] = range(len(games))
    ordered = games.sort_values(
        ["_league", "_pair", "_date", "_input_order"], kind="stable", na_position="last"
    )

    series_ids: list[str | None] = [None] * len(games)
    for (league, team_pair), group in ordered.groupby(
        ["_league", "_pair"], sort=False, dropna=False
    ):
        series_number = 0
        previous_game_number = None
        previous_date = None
        current_series_id = ""
        for index, row in group.iterrows():
            game_number = int(row["_game_number"])
            game_date = row["_date"]
            starts_series = previous_game_number is None
            if previous_game_number is not None:
                starts_series = game_number <= previous_game_number
                if (
                    pd.isna(game_date)
                    or pd.isna(previous_date)
                    or (game_date - previous_date).days > 2
                ):
                    starts_series = True

            if starts_series:
                series_number += 1
                date_label = "undated" if pd.isna(game_date) else game_date.date().isoformat()
                current_series_id = (
                    f"{league}|{team_pair}|{date_label}|{series_number:03d}"
                )
            series_ids[index] = current_series_id
            previous_game_number = game_number
            previous_date = game_date

    games["series_id"] = pd.Series(series_ids, dtype="string")
    return games.drop(columns=["_date", "_game_number", "_pair", "_league", "_input_order"])


def detect_fearless(picks_df: pd.DataFrame) -> pd.DataFrame:
    required = {"series_id", "gameid", "champion"}
    missing = sorted(required - set(picks_df.columns))
    if missing:
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing)}")

    series_ids = picks_df["series_id"].dropna().drop_duplicates().tolist()
    valid_picks = picks_df.dropna(subset=["series_id", "gameid", "champion"])
    game_counts = valid_picks.groupby(["series_id", "champion"])["gameid"].nunique()
    repeated = game_counts[game_counts.gt(1)].index.get_level_values("series_id").unique()
    repeated_series = set(repeated)
    return pd.DataFrame(
        {
            "series_id": series_ids,
            "has_champion_repeat": [series_id in repeated_series for series_id in series_ids],
        }
    )


def _build_games(frame: pd.DataFrame) -> pd.DataFrame:
    team_rows = frame.loc[frame["position"].eq("team")]
    records = []
    for gameid, rows in team_rows.groupby("gameid", sort=False):
        if len(rows) != 2 or set(rows["side"].dropna()) != {"Blue", "Red"}:
            raise ValueError(f"OE game {gameid} must have one Blue and one Red team row")
        blue = rows.loc[rows["side"].eq("Blue")].iloc[0]
        red = rows.loc[rows["side"].eq("Red")].iloc[0]
        if pd.isna(blue["teamname"]) or pd.isna(red["teamname"]):
            raise ValueError(f"OE game {gameid} has a missing team name")
        winners = rows.loc[rows["result"].eq(1), "teamname"]
        winner = winners.iloc[0] if len(winners) == 1 else pd.NA
        records.append(
            {
                "gameid": gameid,
                "league": blue["league"],
                "split": blue["split"],
                "playoffs": blue["playoffs"],
                "date": blue["date"],
                "game_number": blue["game"],
                "patch": blue["patch"],
                "completeness": blue["datacompleteness"],
                "blue_team": blue["teamname"],
                "red_team": red["teamname"],
                "winner_team": winner,
            }
        )
    return pd.DataFrame.from_records(records)


def _build_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    games = _build_games(frame)
    games = build_series(games)

    player_rows = frame.loc[frame["position"].fillna("").ne("team")].copy()
    player_rows = player_rows.rename(
        columns={
            "game": "game_number",
            "datacompleteness": "completeness",
            "teamname": "team",
            "position": "position",
            "playerid": "player_id",
            "playername": "player_name",
        }
    )
    picks = player_rows.merge(games[["gameid", "series_id"]], on="gameid", validate="many_to_one")
    picks = picks[
        [
            "gameid",
            "series_id",
            "game_number",
            "date",
            "team",
            "side",
            "position",
            "player_id",
            "player_name",
            "champion",
            "result",
            "completeness",
        ]
    ].reset_index(drop=True)

    series_flags = detect_fearless(picks).set_index("series_id")["has_champion_repeat"]
    series_records = []
    for series_id, group in games.groupby("series_id", sort=False):
        game_numbers = group["game_number"].dropna()
        max_game = int(game_numbers.max()) if not game_numbers.empty else pd.NA
        teams = sorted(set(group["blue_team"]) | set(group["red_team"]))
        repeated = bool(series_flags.get(series_id, False))
        series_records.append(
            {
                "series_id": series_id,
                "league": group["league"].iloc[0],
                "team_a": teams[0],
                "team_b": teams[1],
                "start_date": group["date"].min(),
                "n_games": int(group["gameid"].nunique()),
                "max_game": max_game,
                "consistent": len(group) == max_game,
                "has_champion_repeat": repeated,
                "fearless_like": not repeated,
                "reached_game3": max_game >= 3,
                "reached_game4": max_game >= 4,
                "reached_game5": max_game >= 5,
            }
        )
    series = pd.DataFrame.from_records(series_records)
    games = games.merge(
        series[["series_id", "consistent"]].rename(columns={"consistent": "series_consistent"}),
        on="series_id",
        validate="many_to_one",
    )
    games = games[
        [
            "gameid",
            "series_id",
            "league",
            "split",
            "playoffs",
            "date",
            "game_number",
            "patch",
            "completeness",
            "blue_team",
            "red_team",
            "winner_team",
            "series_consistent",
        ]
    ].reset_index(drop=True)

    team_rows = frame.loc[frame["position"].eq("team")]
    ban_columns = [f"ban{slot}" for slot in range(1, 6)]
    bans = team_rows[["gameid", "teamname", *ban_columns]].melt(
        id_vars=["gameid", "teamname"],
        value_vars=ban_columns,
        var_name="ban_slot",
        value_name="champion",
    )
    bans = bans.dropna(subset=["champion"]).rename(columns={"teamname": "team"})
    bans["ban_slot"] = bans["ban_slot"].str.removeprefix("ban").astype("int64")
    bans = bans[["gameid", "team", "ban_slot", "champion"]].reset_index(drop=True)

    return {
        "oe_games": games,
        "oe_picks": picks,
        "oe_series": series,
        "oe_bans": bans,
    }


def build_all(paths) -> dict[str, pd.DataFrame]:
    frames = [
        load_oe_year(Path(paths.raw_oe) / f"{year}_LoL_esports_match_data_from_OraclesElixir.csv")
        for year in (2025, 2026)
    ]
    overlap = set(frames[0]["gameid"]) & set(frames[1]["gameid"])
    if overlap:
        raise ValueError(f"OE gameid values overlap between year files ({len(overlap)} IDs)")
    return _build_tables(pd.concat(frames, ignore_index=True))


def write_tables(tables: dict[str, pd.DataFrame], paths) -> None:
    import duckdb

    output_dir = Path(paths.processed) / "oe"
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = Path(paths.processed) / "gamefive.duckdb"
    database_path.parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(str(database_path)) as connection:
        for table_name in TABLE_NAMES:
            if table_name not in tables:
                raise ValueError(f"Missing output table: {table_name}")
            parquet_path = (output_dir / f"{table_name}.parquet").resolve()
            tables[table_name].to_parquet(parquet_path, index=False)
            parquet_sql_path = str(parquet_path).replace("\\", "/").replace("'", "''")
            connection.execute(
                f"CREATE OR REPLACE VIEW {table_name} "
                f"AS SELECT * FROM read_parquet('{parquet_sql_path}')"
            )


def build_quality_report(tables: dict[str, pd.DataFrame]) -> str:
    games = tables["oe_games"]
    picks = tables["oe_picks"]
    series = tables["oe_series"]
    bans = tables["oe_bans"]
    wiki_games = games.loc[games["completeness"].eq("wiki-only")]
    missing_wiki_patches = int(wiki_games["patch"].isna().sum())
    missing_wiki_pct = (
        100 * missing_wiki_patches / len(wiki_games) if len(wiki_games) else 0.0
    )
    fearless_pct = 100 * series["fearless_like"].mean() if len(series) else 0.0
    consistent_count = int(series["consistent"].sum())
    consistent_pct = 100 * consistent_count / len(series) if len(series) else 0.0
    expected_ban_slots = len(games) * 10
    omitted_ban_slots = max(0, expected_ban_slots - len(bans))

    lines = [
        "# Oracle's Elixir quality report",
        "",
        "All values below are calculated from the local Oracle's Elixir CSVs by `scripts/build_oe.py`.",
        "",
        "## Volume",
        f"- Games: {len(games):,}",
        f"- Series: {len(series):,}",
        (
            f"- Series with game count equal to max game: {consistent_pct:.1f}% "
            f"({consistent_count:,}/{len(series):,})"
        ),
        f"- Multi-game series: {int(series['n_games'].gt(1).sum()):,}",
        (
            f"- Series reaching game 3 / 4 / 5: {int(series['reached_game3'].sum()):,} / "
            f"{int(series['reached_game4'].sum()):,} / {int(series['reached_game5'].sum()):,}"
        ),
        f"- Fearless-like series (no champion repeated across games): {fearless_pct:.1f}%",
        "- Historical planning-summary counts do not fully reconcile; see `docs/trazabilidad/T01.md`.",
        "",
        "## Games by completeness",
    ]
    completeness_counts = games["completeness"].value_counts(dropna=False).sort_index()
    lines.extend(f"- {label}: {count:,}" for label, count in completeness_counts.items())
    lines.extend(
        [
            (
                f"- Wiki-only games missing patch: {missing_wiki_patches:,}/"
                f"{len(wiki_games):,} ({missing_wiki_pct:.1f}%)"
            ),
            "",
            "## Transformation accounting",
            f"- Player rows preserved in `oe_picks`: {len(picks):,}",
            f"- Team rows used to construct games and bans: {len(games) * 2:,}",
            f"- Empty ban slots omitted from `oe_bans`: {omitted_ban_slots:,}",
            "- Ban slots retain Oracle's Elixir column order; draft action order is not inferred.",
            "",
            "## Nulls in key columns",
        ]
    )
    key_columns = {
        "oe_games": (games, ("gameid", "date", "patch", "winner_team", "series_id")),
        "oe_picks": (picks, ("gameid", "player_id", "champion", "result")),
        "oe_series": (series, ("team_a", "team_b", "start_date", "max_game")),
        "oe_bans": (bans, ("gameid", "team", "champion")),
    }
    for table_name, (frame, columns) in key_columns.items():
        null_counts = ", ".join(f"{column}={int(frame[column].isna().sum()):,}" for column in columns)
        lines.append(f"- {table_name}: {null_counts}")
    return "\n".join(lines) + "\n"