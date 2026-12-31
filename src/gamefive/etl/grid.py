import io
import json
import time
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import zstandard

ACTION_TYPES = {
    "team-banned-character": "ban",
    "team-picked-character": "pick",
}
EXPECTED_DRAFT_SEQUENCE = (
    ("ban1", "ban", "Blue"),
    ("ban1", "ban", "Red"),
    ("ban1", "ban", "Blue"),
    ("ban1", "ban", "Red"),
    ("ban1", "ban", "Blue"),
    ("ban1", "ban", "Red"),
    ("pick1", "pick", "Blue"),
    ("pick1", "pick", "Red"),
    ("pick1", "pick", "Red"),
    ("pick1", "pick", "Blue"),
    ("pick1", "pick", "Blue"),
    ("pick1", "pick", "Red"),
    ("ban2", "ban", "Red"),
    ("ban2", "ban", "Blue"),
    ("ban2", "ban", "Red"),
    ("ban2", "ban", "Blue"),
    ("pick2", "pick", "Red"),
    ("pick2", "pick", "Blue"),
    ("pick2", "pick", "Blue"),
    ("pick2", "pick", "Red"),
)
ACTION_COLUMNS = (
    "series_id",
    "game_number",
    "game_id",
    "step",
    "phase",
    "action",
    "side",
    "team_id",
    "champion_id",
    "champion_name",
    "event_id",
)
GRID_TABLE_NAMES = ("grid_draft_actions", "grid_games", "grid_series")
CHECKPOINT_INTERVAL_SECONDS = 300


def _merge_by_id(current: Any, update: Any) -> Any:
    if isinstance(current, Mapping) and isinstance(update, Mapping):
        merged = deepcopy(dict(current))
        for key, value in update.items():
            if key in merged:
                merged[key] = _merge_by_id(merged[key], value)
            else:
                merged[key] = deepcopy(value)
        return merged

    if isinstance(current, list) and isinstance(update, list):
        if not update:
            return deepcopy(current)
        keyed_lists = all(
            isinstance(item, Mapping) and item.get("id") is not None
            for item in [*current, *update]
        )
        if not keyed_lists:
            return deepcopy(update)

        merged = deepcopy(current)
        positions = {str(item["id"]): index for index, item in enumerate(merged)}
        for item in update:
            item_id = str(item["id"])
            if item_id in positions:
                index = positions[item_id]
                merged[index] = _merge_by_id(merged[index], item)
            else:
                positions[item_id] = len(merged)
                merged.append(deepcopy(item))
        return merged

    return deepcopy(update)


def _compact_series_state(state: Any) -> dict[str, Any]:
    if not isinstance(state, Mapping):
        return {}
    compact: dict[str, Any] = {}
    if state.get("id") is not None:
        compact["id"] = str(state["id"])

    games = []
    for game in state.get("games", []):
        if not isinstance(game, Mapping) or game.get("id") is None:
            continue
        compact_game: dict[str, Any] = {"id": str(game["id"])}
        if game.get("sequenceNumber") is not None:
            compact_game["sequenceNumber"] = game["sequenceNumber"]
        draft_actions = game.get("draftActions")
        if isinstance(draft_actions, list):
            compact_game["draftActions"] = [
                {"id": str(action["id"])}
                if isinstance(action, Mapping) and action.get("id") is not None
                else action
                for action in draft_actions
            ]
        games.append(compact_game)
    if "games" in state:
        compact["games"] = games
    return compact


def iter_feed_events(path: str | Path) -> Iterator[dict[str, Any]]:
    feed_path = Path(path)
    if not feed_path.is_file():
        raise FileNotFoundError(f"Data folder not found: {feed_path}. See DATA_NOTICE.md.")

    series_state: dict[str, Any] = {}
    feed_order = 0
    feed_session_number = 1
    previous_sequence_number: int | None = None
    decompressor = zstandard.ZstdDecompressor()
    with (
        feed_path.open("rb") as compressed,
        decompressor.stream_reader(compressed) as reader,
        io.TextIOWrapper(reader, encoding="utf-8") as text,
    ):
        for line_number, line in enumerate(text, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in GRID feed {feed_path} at line {line_number}"
                ) from error
            if not isinstance(record, Mapping):
                raise TypeError(
                    f"GRID feed record at line {line_number} must be a JSON object"
                )

            try:
                sequence_number = int(record["sequenceNumber"])
            except (KeyError, TypeError, ValueError):
                sequence_number = None
            if (
                sequence_number is not None
                and previous_sequence_number is not None
                and sequence_number < previous_sequence_number
            ):
                feed_session_number += 1
                series_state = {}
            if sequence_number is not None:
                previous_sequence_number = sequence_number

            events = record.get("events", [])
            if not isinstance(events, list):
                raise TypeError(f"GRID feed events at line {line_number} must be a list")
            for event in events:
                if not isinstance(event, Mapping):
                    raise TypeError(f"GRID event at line {line_number} must be a JSON object")
                current_event = dict(event)
                full_state = _compact_series_state(current_event.get("seriesState"))
                state_delta = _compact_series_state(current_event.get("seriesStateDelta"))
                if current_event.get("includesFullState") is True:
                    series_state = full_state
                else:
                    series_state = _merge_by_id(series_state, state_delta)

                delta_games = state_delta.get("games", [])
                current_event["_grid_changed_game_ids"] = [
                    str(game["id"])
                    for game in delta_games
                    if isinstance(game, Mapping) and game.get("id") is not None
                ]
                current_event["_grid_merged_game_ids"] = [
                    str(game["id"])
                    for game in series_state.get("games", [])
                    if isinstance(game, Mapping) and game.get("id") is not None
                ]
                current_event["_grid_merged_games"] = [
                    {
                        "id": str(game["id"]),
                        "sequenceNumber": game.get("sequenceNumber"),
                        "draftActions": game.get("draftActions", []),
                    }
                    for game in series_state.get("games", [])
                    if isinstance(game, Mapping) and game.get("id") is not None
                ]
                current_event["_feed_series_id"] = record.get("seriesId")
                current_event["_feed_sequence_number"] = record.get("sequenceNumber")
                current_event["_feed_session_number"] = feed_session_number
                current_event["_feed_order"] = feed_order
                feed_order += 1
                yield current_event


def _normalize_game_map(games_for_series: Any) -> dict[str, dict[str, Any]]:
    if isinstance(games_for_series, pd.DataFrame):
        records = games_for_series.to_dict("records")
    elif isinstance(games_for_series, Mapping):
        if "game_id" in games_for_series:
            records = [dict(games_for_series)]
        else:
            normalized = {}
            for game_id, game in games_for_series.items():
                info = dict(game) if isinstance(game, Mapping) else {"game_number": game}
                info.setdefault("game_id", game_id)
                normalized[str(game_id)] = info
            return normalized
    elif isinstance(games_for_series, Iterable) and not isinstance(
        games_for_series, (str, bytes)
    ):
        records = list(games_for_series)
    else:
        raise TypeError("games_for_series must be a mapping, dataframe, or iterable of rows")

    game_map = {}
    for record in records:
        if not isinstance(record, Mapping) or record.get("game_id") is None:
            continue
        game_map[str(record["game_id"])] = dict(record)
    return game_map


def assign_game(event: Mapping[str, Any], games_for_series: Any) -> str:
    game_map = _normalize_game_map(games_for_series)
    event_id = str(event.get("id", "<missing>"))
    candidates: list[str] = []
    delta_state = event.get("seriesStateDelta")
    if isinstance(delta_state, Mapping):
        delta_games = delta_state.get("games", [])
        referenced_games = []
        direct_games = []
        for game in delta_games:
            if isinstance(game, Mapping) and game.get("id") is not None:
                game_id = str(game["id"])
                if game_id in game_map:
                    actions = game.get("draftActions", [])
                    references_event = any(
                        isinstance(action, Mapping) and str(action.get("id")) == event_id
                        for action in actions
                    )
                    (referenced_games if references_event else direct_games).append(game_id)
        candidates.extend(referenced_games or direct_games)

    if not candidates:
        state = event.get("seriesState")
        if isinstance(state, Mapping):
            for game in state.get("games", []):
                if not isinstance(game, Mapping) or game.get("id") is None:
                    continue
                game_id = str(game["id"])
                if game_id not in game_map:
                    continue
                actions = game.get("draftActions", [])
                if any(
                    isinstance(action, Mapping) and str(action.get("id")) == event_id
                    for action in actions
                ):
                    candidates.append(game_id)

    if not candidates:
        for game in event.get("_grid_merged_games", []):
            if game.get("id") not in game_map:
                continue
            if any(
                isinstance(action, Mapping) and str(action.get("id")) == event_id
                for action in game.get("draftActions", [])
            ):
                candidates.append(str(game["id"]))

    actor = event.get("actor")
    actor_state = actor.get("state", {}) if isinstance(actor, Mapping) else {}
    actor_game = actor_state.get("game", {}) if isinstance(actor_state, Mapping) else {}
    possible_ids = [
        event.get("game_id"),
        (event.get("target") or {}).get("id")
        if isinstance(event.get("target"), Mapping)
        else None,
        actor_game.get("id") if isinstance(actor_game, Mapping) else None,
    ]
    candidates.extend(str(game_id) for game_id in possible_ids if game_id is not None and str(game_id) in game_map)

    unique_candidates = list(dict.fromkeys(candidates))
    if len(unique_candidates) == 1:
        return unique_candidates[0]
    if len(unique_candidates) > 1:
        raise ValueError(f"Cannot assign draft event {event_id} to a game unambiguously")
    raise ValueError(f"Cannot assign draft event {event_id} to a game")


def _is_true(value: Any) -> bool:
    if value is None or pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _character_names(characters: Any) -> dict[str, str]:
    if characters is None:
        return {}
    if isinstance(characters, pd.DataFrame):
        if not {"character_id", "name"}.issubset(characters.columns):
            raise ValueError("Characters dataframe requires character_id and name columns")
        return {
            str(row.character_id): str(row.name)
            for row in characters[["character_id", "name"]].itertuples(index=False)
            if not pd.isna(row.character_id) and not pd.isna(row.name)
        }
    if isinstance(characters, Mapping):
        return {str(key): str(value) for key, value in characters.items() if value is not None}
    raise TypeError("characters must be a mapping or dataframe")


def _phase_for_step(step: int) -> str | None:
    if step <= 6:
        return "ban1"
    if step <= 12:
        return "pick1"
    if step <= 16:
        return "ban2"
    if step <= 20:
        return "pick2"
    return None


def _expected_draft_sequence(first_pick_side: str) -> tuple[tuple[str, str, str], ...]:
    if first_pick_side == "Red":
        return tuple(
            (phase, action, "Red" if side == "Blue" else "Blue")
            for phase, action, side in EXPECTED_DRAFT_SEQUENCE
        )
    return EXPECTED_DRAFT_SEQUENCE


def _align_draft_steps(game_actions: list[dict[str, Any]]) -> list[int] | None:
    first_pick = next((action for action in game_actions if action["action"] == "pick"), None)
    first_pick_side = first_pick["side"] if first_pick else "Blue"
    expected_actions = [
        (action, side) for _, action, side in _expected_draft_sequence(first_pick_side)
    ]
    steps = []
    next_expected = 0
    for action in game_actions:
        observed = (action["action"], action["side"])
        match = next(
            (
                index
                for index in range(next_expected, len(expected_actions))
                if expected_actions[index] == observed
            ),
            None,
        )
        if match is None:
            return None
        steps.append(match + 1)
        next_expected = match + 1
    return steps


def _optional_string(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def extract_draft(
    path: str | Path,
    game_map: Any,
    characters: Any = None,
    unassigned_events: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    normalized_games = _normalize_game_map(game_map)
    names = _character_names(characters)
    seen_event_ids: set[str] = set()
    actions_by_game: dict[str, list[dict[str, Any]]] = {}

    for event in iter_feed_events(path):
        action = ACTION_TYPES.get(str(event.get("type")))
        if action is None:
            continue
        event_id = _optional_string(event.get("id"))
        if event_id is None:
            raise ValueError("GRID draft event is missing its id")
        if event_id in seen_event_ids:
            continue
        seen_event_ids.add(event_id)

        try:
            game_id = assign_game(event, normalized_games)
        except ValueError as error:
            if unassigned_events is not None:
                unassigned_events.append(
                    {
                        "series_id": str(event.get("_feed_series_id", "")),
                        "event_id": event_id,
                        "reason": (
                            f"{error}; no unique games.csv game_id match, so it was not assigned"
                        ),
                    }
                )
                continue
            raise ValueError(f"{error} in feed {Path(path).name}") from error
        game_info = normalized_games[game_id]
        if not _is_true(game_info.get("session_valid", True)):
            continue

        actor = event.get("actor")
        target = event.get("target")
        actor = actor if isinstance(actor, Mapping) else {}
        target = target if isinstance(target, Mapping) else {}
        actor_state = actor.get("state") if isinstance(actor.get("state"), Mapping) else {}
        target_state = target.get("state") if isinstance(target.get("state"), Mapping) else {}
        target_delta = (
            target.get("stateDelta") if isinstance(target.get("stateDelta"), Mapping) else {}
        )
        character_id = _optional_string(target.get("id"))
        side = _optional_string(actor_state.get("side"))
        team_id = _optional_string(actor.get("id"))
        if character_id is None or side is None or team_id is None:
            raise ValueError(f"GRID draft event {event_id} is missing team or champion data")

        champion_name = names.get(character_id)
        if champion_name is None:
            champion_name = _optional_string(target_state.get("name")) or _optional_string(
                target_delta.get("name")
            )
        game_number_value = pd.to_numeric(game_info.get("game_number"), errors="coerce")
        game_number = int(game_number_value) if not pd.isna(game_number_value) else None
        series_id = _optional_string(game_info.get("series_id")) or _optional_string(
            event.get("_feed_series_id")
        )
        actions_by_game.setdefault(game_id, []).append(
            {
                "feed_order": int(event.get("_feed_order", 0)),
                "series_id": series_id,
                "game_number": game_number,
                "game_id": game_id,
                "action": action,
                "side": side.strip().title(),
                "team_id": team_id,
                "champion_id": character_id,
                "champion_name": champion_name,
                "event_id": event_id,
            }
        )

    result = []
    for game_id, game_actions in actions_by_game.items():
        steps = _align_draft_steps(game_actions)
        if steps is None:
            steps = list(range(1, len(game_actions) + 1))
        for action, step in zip(game_actions, steps):
            result.append(
                {
                    "series_id": action["series_id"],
                    "game_number": action["game_number"],
                    "game_id": game_id,
                    "step": step,
                    "phase": _phase_for_step(step),
                    "action": action["action"],
                    "side": action["side"],
                    "team_id": action["team_id"],
                    "champion_id": action["champion_id"],
                    "champion_name": action["champion_name"],
                    "event_id": action["event_id"],
                }
            )
    return result


def _required_csv(path: Path, columns: Iterable[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Data folder not found: {path}. See DATA_NOTICE.md.")
    frame = pd.read_csv(path, dtype="string", low_memory=False)
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"GRID file {path.name} is missing columns: {', '.join(missing)}")
    return frame


def _build_grid_games(games: pd.DataFrame) -> pd.DataFrame:
    required = {
        "series_id",
        "game_id",
        "game_number",
        "winner_team_id",
        "team1_id",
        "team1_side",
        "team2_id",
        "team2_side",
        "session_valid",
    }
    missing = sorted(required - set(games.columns))
    if missing:
        raise ValueError(f"GRID games file is missing columns: {', '.join(missing)}")

    result = games.copy()
    result["is_valid"] = result["session_valid"].map(_is_true).astype(bool)

    def winner_side(row: pd.Series) -> Any:
        winner_id = row["winner_team_id"]
        if pd.isna(winner_id):
            return pd.NA
        if winner_id == row["team1_id"]:
            side = _optional_string(row["team1_side"])
            return side.title() if side else pd.NA
        if winner_id == row["team2_id"]:
            side = _optional_string(row["team2_side"])
            return side.title() if side else pd.NA
        return pd.NA

    result["winner_side"] = pd.Series(
        [winner_side(row) for _, row in result.iterrows()], dtype="string", index=result.index
    )
    return result


def _build_grid_series(series: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    required = {"series_id", "event", "stage"}
    missing = sorted(required - set(series.columns))
    if missing:
        raise ValueError(f"GRID series file is missing columns: {', '.join(missing)}")

    valid_games = games.loc[games["is_valid"]].copy()
    valid_games["_game_number"] = pd.to_numeric(valid_games["game_number"], errors="coerce")
    counts = (
        valid_games.groupby("series_id", dropna=False)
        .agg(n_valid_games=("game_id", "nunique"), max_game=("_game_number", "max"))
        .reset_index()
    )
    result = series[["series_id", "event", "stage"]].merge(
        counts, on="series_id", how="left", validate="one_to_one"
    )
    result["n_valid_games"] = result["n_valid_games"].fillna(0).astype("Int64")
    result["max_game"] = pd.to_numeric(result["max_game"], errors="coerce").astype("Int64")
    return result[["series_id", "event", "stage", "n_valid_games", "max_game"]]


def _checkpoint_path(paths: Any) -> Path:
    return Path(paths.processed) / "grid" / ".grid_resume.json"


def _write_checkpoint(
    path: Path,
    processed_series: set[str],
    actions: list[dict[str, Any]],
    unassigned_events: list[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    payload = {
        "processed_series": sorted(processed_series),
        "actions": actions,
        "unassigned_events": unassigned_events,
    }
    temporary_path.write_text(json.dumps(payload), encoding="utf-8")
    temporary_path.replace(path)


def _append_progress(path: Path, completed: int, total: int, current_series: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as log:
        log.write(
            f"{timestamp} processed {completed}/{total} series; last series {current_series}\n"
        )


def build_draft_actions(
    paths: Any,
    limit: int | None = None,
    resume: bool = False,
) -> dict[str, pd.DataFrame]:
    raw_lol = Path(paths.raw_grid_lol)
    raw_meta = Path(paths.raw_grid_meta)
    series = _required_csv(raw_lol / "series.csv", ("series_id", "event", "stage"))
    games = _required_csv(
        raw_meta / "games.csv",
        (
            "series_id",
            "game_id",
            "game_number",
            "winner_team_id",
            "team1_id",
            "team1_side",
            "team2_id",
            "team2_side",
            "session",
            "session_valid",
        ),
    )
    characters = _required_csv(raw_meta / "characters.csv", ("character_id", "name"))
    grid_games = _build_grid_games(games)
    grid_series = _build_grid_series(series, grid_games)
    character_lookup = _character_names(characters)

    feed_series = []
    missing_feed_series = []
    for series_id in series["series_id"].dropna().drop_duplicates():
        feed_path = raw_lol / f"events_{series_id}_grid.jsonl.zst"
        if feed_path.is_file():
            feed_series.append((str(series_id), feed_path))
        else:
            missing_feed_series.append(str(series_id))
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be zero or greater")
        all_feed_series = feed_series
        feed_series = all_feed_series[:limit]
        limit_skipped_series = {series_id for series_id, _ in all_feed_series[limit:]}
    else:
        limit_skipped_series = set()

    selected_series = {series_id for series_id, _ in feed_series}
    checkpoint_path = _checkpoint_path(paths)
    checkpoint_actions: list[dict[str, Any]] = []
    unassigned_events: list[dict[str, str]] = []
    processed_series: set[str] = set()
    if resume and checkpoint_path.is_file():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        processed_series = set(checkpoint.get("processed_series", [])) & selected_series
        checkpoint_actions = [
            action
            for action in checkpoint.get("actions", [])
            if str(action.get("series_id")) in processed_series
        ]
        unassigned_events = [
            event
            for event in checkpoint.get("unassigned_events", [])
            if str(event.get("series_id")) in processed_series
        ]

    actions = list(checkpoint_actions)
    progress_path = Path("logs") / "grid_progress.log"
    last_checkpoint = time.monotonic()
    total_series = len(feed_series)
    games_by_series = {
        str(series_id): group.to_dict("records")
        for series_id, group in games.groupby("series_id", dropna=False, sort=False)
    }

    for series_id, feed_path in feed_series:
        if series_id in processed_series:
            continue
        series_games = games_by_series.get(series_id, [])
        actions.extend(
            extract_draft(
                feed_path,
                series_games,
                character_lookup,
                unassigned_events=unassigned_events,
            )
        )
        processed_series.add(series_id)
        now = time.monotonic()
        if now - last_checkpoint >= CHECKPOINT_INTERVAL_SECONDS:
            _write_checkpoint(checkpoint_path, processed_series, actions, unassigned_events)
            _append_progress(progress_path, len(processed_series), total_series, series_id)
            last_checkpoint = now

    _write_checkpoint(checkpoint_path, processed_series, actions, unassigned_events)
    _append_progress(progress_path, len(processed_series), total_series, "complete")

    draft_actions = pd.DataFrame.from_records(actions, columns=ACTION_COLUMNS)
    draft_actions.attrs["processed_series"] = sorted(processed_series)
    draft_actions.attrs["missing_feed_series"] = missing_feed_series
    draft_actions.attrs["unprocessed_series"] = sorted(
        (selected_series - processed_series) | limit_skipped_series
    )
    draft_actions.attrs["unassigned_events"] = unassigned_events
    tables = {
        "grid_draft_actions": draft_actions,
        "grid_games": grid_games,
        "grid_series": grid_series,
    }
    return tables


def build_grid_quality_report(tables: Mapping[str, pd.DataFrame]) -> str:
    actions = tables["grid_draft_actions"]
    games = tables["grid_games"]
    processed_series = actions.attrs.get("processed_series")
    if processed_series is None:
        processed_series = games["series_id"].dropna().astype(str).unique().tolist()
    processed_games = games.loc[
        games["is_valid"] & games["series_id"].astype("string").isin(processed_series)
    ]
    action_counts = actions.groupby("game_id").size()
    ban_counts = actions.loc[actions["action"].eq("ban")].groupby("game_id").size()
    pick_counts = actions.loc[actions["action"].eq("pick")].groupby("game_id").size()
    counts = processed_games[["series_id", "game_id", "game_number"]].copy()
    counts["action_count"] = counts["game_id"].map(action_counts).fillna(0).astype(int)
    counts["ban_count"] = counts["game_id"].map(ban_counts).fillna(0).astype(int)
    counts["pick_count"] = counts["game_id"].map(pick_counts).fillna(0).astype(int)
    unassigned_by_series = pd.Series(
        [event["series_id"] for event in actions.attrs.get("unassigned_events", [])]
    ).value_counts()
    counts["unassigned_in_series"] = (
        counts["series_id"].astype("string").map(unassigned_by_series).fillna(0).astype(int)
    )
    steps_by_game = actions.groupby("game_id")["step"].agg(lambda steps: set(steps))
    duplicate_steps_by_game = actions.groupby("game_id")["step"].apply(
        lambda steps: int(steps.duplicated().sum())
    )
    counts["missing_steps"] = counts["game_id"].map(
        lambda game_id: sorted(set(range(1, 21)) - steps_by_game.get(game_id, set()))
    )
    counts["duplicate_steps"] = counts["game_id"].map(duplicate_steps_by_game).fillna(0).astype(int)
    mismatches_by_game = {}
    first_pick_sides = {}
    for game_id, game_actions in actions.groupby("game_id", sort=False):
        first_pick = game_actions.loc[game_actions["action"].eq("pick")].sort_values("step")
        first_pick_side = first_pick.iloc[0]["side"] if not first_pick.empty else "Blue"
        first_pick_sides[first_pick_side] = first_pick_sides.get(first_pick_side, 0) + 1
        expected = {
            step: (action, side)
            for step, (_, action, side) in enumerate(
                _expected_draft_sequence(first_pick_side), start=1
            )
        }
        mismatches = sum(
            row.step not in expected or (row.action, row.side) != expected[row.step]
            for row in game_actions.itertuples()
        )
        if mismatches:
            mismatches_by_game[game_id] = mismatches
    mismatches_by_game = pd.Series(mismatches_by_game, dtype="int64")
    counts["schedule_mismatches"] = (
        counts["game_id"].map(mismatches_by_game).fillna(0).astype(int)
    )
    exactly = counts.loc[counts["action_count"].eq(20)]
    fewer = counts.loc[counts["action_count"].lt(20)]
    more = counts.loc[counts["action_count"].gt(20)]
    duplicated = counts.loc[counts["duplicate_steps"].gt(0)]
    misordered = counts.loc[counts["schedule_mismatches"].gt(0)]
    bans = actions.loc[actions["action"].eq("ban")].groupby("game_id").size()
    picks = actions.loc[actions["action"].eq("pick")].groupby("game_id").size()
    missing_feed = actions.attrs.get("missing_feed_series", [])
    unprocessed = actions.attrs.get("unprocessed_series", [])
    unassigned_events = actions.attrs.get("unassigned_events", [])

    def format_games(frame: pd.DataFrame) -> str:
        return ", ".join(
            f"{row.series_id} game {row.game_number} (total={row.action_count}, "
            f"bans={row.ban_count}, picks={row.pick_count}, "
            f"missing steps={row.missing_steps}, duplicate steps={row.duplicate_steps}, "
            f"schedule mismatches={row.schedule_mismatches}, "
            f"unassigned series events={row.unassigned_in_series})"
            for row in frame.itertuples(index=False)
        ) or "none"

    ban_counts = bans.value_counts().sort_index().to_dict()
    pick_counts = picks.value_counts().sort_index().to_dict()
    lines = [
        "# GRID draft quality report",
        "",
        f"- Series processed: {len(processed_series)}",
        f"- Valid games in processed series: {len(processed_games)}",
        f"- Games with exactly 20 draft actions: {len(exactly)}",
        f"- Games with fewer than 20 actions: {len(fewer)} — {format_games(fewer)}",
        f"- Games with more than 20 actions: {len(more)} — {format_games(more)}",
        f"- Games with duplicate source steps: {len(duplicated)} — {format_games(duplicated)}",
        f"- Games with draft-order mismatches: {len(misordered)} — {format_games(misordered)}",
        f"- First pick side distribution: {first_pick_sides}",
        f"- Series without a feed: {len(missing_feed)}",
        f"- Feed series not processed (limit): {len(unprocessed)}",
        f"- Unassigned draft events (not linked to any games.csv game_id): {len(unassigned_events)}",
        f"- Ban counts per game: {ban_counts}",
        f"- Pick counts per game: {pick_counts}",
        "- Unassigned event details:",
        *(
            f"  - series {event['series_id']}, event {event['event_id']}: {event['reason']}"
            for event in unassigned_events
        ),
        "",
        (
            "This report is generated from local GRID files and must not be committed or shared "
            "without confirming the GRID data terms."
        ),
        "",
    ]
    return "\n".join(lines)


def write_grid_tables(tables: Mapping[str, pd.DataFrame], paths: Any) -> None:
    output_directory = Path(paths.processed) / "grid"
    output_directory.mkdir(parents=True, exist_ok=True)
    for table_name in GRID_TABLE_NAMES:
        tables[table_name].to_parquet(output_directory / f"{table_name}.parquet", index=False)