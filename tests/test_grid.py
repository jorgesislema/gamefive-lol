import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import zstandard

from gamefive.config import get_paths
from gamefive.etl.grid import (
    _align_draft_steps,
    _build_grid_games,
    _build_grid_series,
    _merge_by_id,
    assign_game,
    build_draft_actions,
    build_grid_quality_report,
    extract_draft,
    iter_feed_events,
    write_grid_tables,
)

SIDES = (
    ["blue", "red", "blue", "red", "blue", "red"]
    + ["blue", "red", "red", "blue", "blue", "red"]
    + ["red", "blue", "red", "blue"]
    + ["red", "blue", "blue", "red"]
)
PICK_STEPS = {7, 8, 9, 10, 11, 12, 17, 18, 19, 20}


def _draft_event(step: int, side: str) -> dict:
    action = "picked" if step in PICK_STEPS else "banned"
    event_id = f"event-{step}"
    character_id = f"character-{step}"
    return {
        "id": event_id,
        "type": f"team-{action}-character",
        "action": action,
        "includesFullState": False,
        "actor": {"type": "team", "id": f"team-{side}", "state": {"side": side}},
        "target": {
            "type": "character",
            "id": character_id,
            "state": {"id": character_id, "name": f"Fixture Champion {step}"},
        },
        "seriesStateDelta": {
            "id": "series-1",
            "games": [
                {
                    "id": "game-1",
                    "draftActions": [
                        {
                            "id": f"draft-action-{step}",
                            "sequenceNumber": step,
                            "type": "pick" if action == "picked" else "ban",
                            "drafter": {"id": f"team-{side}"},
                            "draftable": {"id": character_id},
                        }
                    ],
                }
            ],
        },
    }


def _write_feed(
    path: Path,
    events: list[dict],
    duplicate_first: bool = False,
    sequence_numbers: list[int] | None = None,
) -> None:
    records = [
        {
            "id": f"record-{index}",
            "seriesId": "series-1",
            "sequenceNumber": sequence_numbers[index - 1] if sequence_numbers else index,
            "events": [event],
        }
        for index, event in enumerate(events, start=1)
    ]
    if duplicate_first:
        duplicate = dict(events[0])
        records.append(
            {
                "id": "record-duplicate",
                "seriesId": "series-1",
                "sequenceNumber": len(records) + 1,
                "events": [duplicate],
            }
        )
    payload = "\n".join(json.dumps(record) for record in records).encode("utf-8")
    path.write_bytes(zstandard.ZstdCompressor().compress(payload))


def _tiny_game_map() -> dict:
    return {
        "game-1": {
            "series_id": "series-1",
            "game_number": 1,
            "session": "1",
            "session_valid": True,
        }
    }


def test_extract_draft_streams_and_returns_twenty_actions_in_feed_order(tmp_path):
    path = tmp_path / "events_series-1_grid.jsonl.zst"
    _write_feed(path, [_draft_event(step, side) for step, side in enumerate(SIDES, start=1)])

    events = list(iter_feed_events(path))
    actions = extract_draft(path, _tiny_game_map())

    assert len(events) == 20
    assert [action["step"] for action in actions] == list(range(1, 21))
    assert [action["side"].lower() for action in actions] == SIDES
    assert [action["action"] for action in actions] == [
        "ban" if step not in PICK_STEPS else "pick" for step in range(1, 21)
    ]
    assert [action["phase"] for action in actions] == (
        ["ban1"] * 6 + ["pick1"] * 6 + ["ban2"] * 4 + ["pick2"] * 4
    )


def test_extract_draft_accepts_red_first_selection(tmp_path):
    path = tmp_path / "events_series-1_grid.jsonl.zst"
    sides = ["red" if side == "blue" else "blue" for side in SIDES]
    _write_feed(path, [_draft_event(step, side) for step, side in enumerate(sides, start=1)])

    actions = extract_draft(path, _tiny_game_map())

    assert [action["step"] for action in actions] == list(range(1, 21))
    assert [action["side"].lower() for action in actions] == sides
    assert [action["phase"] for action in actions] == (
        ["ban1"] * 6 + ["pick1"] * 6 + ["ban2"] * 4 + ["pick2"] * 4
    )


def test_extract_draft_deduplicates_repeated_event_ids(tmp_path):
    path = tmp_path / "events_series-1_grid.jsonl.zst"
    events = [_draft_event(step, side) for step, side in enumerate(SIDES, start=1)]
    _write_feed(path, events, duplicate_first=True)

    actions = extract_draft(path, _tiny_game_map())

    assert len(actions) == 20
    assert len({action["event_id"] for action in actions}) == 20


def test_extract_draft_aligns_compressed_numbering_after_missing_action(tmp_path):
    path = tmp_path / "events_series-1_grid.jsonl.zst"
    events = [
        _draft_event(step, SIDES[step - 1]) for step in range(1, 21) if step != 6
    ]
    for source_step, event in enumerate(events, start=1):
        event["seriesStateDelta"]["games"][0]["draftActions"][0]["sequenceNumber"] = (
            source_step
        )
    _write_feed(path, events)

    actions = extract_draft(path, _tiny_game_map())

    assert [action["step"] for action in actions] == [
        step for step in range(1, 21) if step != 6
    ]
    assert actions[5]["phase"] == "pick1"


def test_align_draft_steps_returns_none_for_unrecognized_side():
    assert _align_draft_steps([{"action": "ban", "side": "Green"}]) is None


def test_partial_state_merges_nested_lists_by_id():
    state = {
        "id": "series-1",
        "games": [{"id": "game-1", "draftActions": [{"id": "event-1", "action": "ban"}]}],
    }

    merged = _merge_by_id(
        state,
        {
            "games": [
                {"id": "game-1", "draftActions": [{"id": "event-2", "action": "pick"}]}
            ]
        },
    )

    assert [action["id"] for action in merged["games"][0]["draftActions"]] == [
        "event-1",
        "event-2",
    ]


def test_assign_game_does_not_guess_from_sequence_when_ids_differ():
    event = _draft_event(1, "blue")
    event["seriesStateDelta"]["games"][0]["id"] = "runtime-game"
    event["seriesState"] = {
        "games": [{"id": "runtime-game", "sequenceNumber": 1}],
    }
    event["_feed_session_number"] = 1
    games = {
        "metadata-game": {
            "game_number": 1,
            "session": "1",
            "session_valid": True,
        }
    }

    with pytest.raises(ValueError, match="Cannot assign draft event event-1 to a game"):
        assign_game(event, games)


def test_feed_session_counter_advances_when_sequence_restarts(tmp_path):
    path = tmp_path / "events_series-1_grid.jsonl.zst"
    events = [_draft_event(step, side) for step, side in enumerate(SIDES[:3], start=1)]
    _write_feed(path, events, sequence_numbers=[1, 2, 1])

    feed_events = list(iter_feed_events(path))

    assert [event["_feed_session_number"] for event in feed_events] == [1, 1, 2]


def test_assign_game_fails_clearly_when_event_cannot_be_matched():
    with pytest.raises(ValueError, match="Cannot assign draft event missing to a game"):
        assign_game({"id": "missing", "seriesStateDelta": {"games": []}}, _tiny_game_map())


def test_extract_draft_records_unassigned_events_when_requested(tmp_path):
    path = tmp_path / "events_series-1_grid.jsonl.zst"
    event = _draft_event(1, "blue")
    event["seriesStateDelta"]["games"][0]["id"] = "orphan-game"
    _write_feed(path, [event])
    unassigned_events = []

    actions = extract_draft(path, _tiny_game_map(), unassigned_events=unassigned_events)

    assert actions == []
    assert len(unassigned_events) == 1
    assert unassigned_events[0]["event_id"] == "event-1"


def test_extract_draft_excludes_invalid_sessions(tmp_path):
    path = tmp_path / "events_series-1_grid.jsonl.zst"
    _write_feed(path, [_draft_event(step, side) for step, side in enumerate(SIDES, start=1)])
    game_map = _tiny_game_map()
    game_map["game-1"]["session_valid"] = False

    assert extract_draft(path, game_map) == []


def test_grid_metadata_adds_winner_side_and_valid_series_counts():
    games = pd.DataFrame(
        {
            "series_id": ["series-1", "series-1"],
            "game_id": ["game-1", "game-2"],
            "game_number": ["1", "2"],
            "winner_team_id": ["team-blue", "team-unknown"],
            "team1_id": ["team-blue", "team-blue"],
            "team1_side": ["blue", "blue"],
            "team2_id": ["team-red", "team-red"],
            "team2_side": ["red", "red"],
            "session_valid": ["true", "false"],
        }
    )
    grid_games = _build_grid_games(games)
    grid_series = _build_grid_series(
        pd.DataFrame({"series_id": ["series-1", "series-2"], "event": ["E", "E"], "stage": ["S", "S"]}),
        grid_games,
    )

    assert grid_games["winner_side"].tolist()[0] == "Blue"
    assert pd.isna(grid_games["winner_side"].tolist()[1])
    assert grid_series["n_valid_games"].tolist() == [1, 0]
    assert grid_series["max_game"].tolist()[0] == 1
    assert pd.isna(grid_series["max_game"].tolist()[1])


def test_build_grid_tables_writes_outputs_and_can_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw_lol = tmp_path / "raw" / "lol"
    raw_meta = tmp_path / "raw" / "meta"
    raw_lol.mkdir(parents=True)
    raw_meta.mkdir(parents=True)
    pd.DataFrame(
        [{"series_id": "series-1", "event": "Fixture", "stage": "Final"}]
    ).to_csv(raw_lol / "series.csv", index=False)
    pd.DataFrame(
        [
            {
                "series_id": "series-1",
                "game_id": "game-1",
                "game_number": 1,
                "winner_team_id": "team-blue",
                "team1_id": "team-blue",
                "team1_side": "blue",
                "team2_id": "team-red",
                "team2_side": "red",
                "session": "1",
                "session_valid": True,
            }
        ]
    ).to_csv(raw_meta / "games.csv", index=False)
    pd.DataFrame(
        [{"character_id": f"character-{step}", "name": f"Champion {step}"} for step in range(1, 21)]
    ).to_csv(raw_meta / "characters.csv", index=False)
    events = [_draft_event(step, side) for step, side in enumerate(SIDES, start=1)]
    _write_feed(raw_lol / "events_series-1_grid.jsonl.zst", events)
    paths = SimpleNamespace(
        raw_grid_lol=raw_lol,
        raw_grid_meta=raw_meta,
        processed=tmp_path / "processed",
        reports=tmp_path / "reports",
    )

    tables = build_draft_actions(paths, limit=1)
    write_grid_tables(tables, paths)
    report = build_grid_quality_report(tables)
    resumed = build_draft_actions(paths, limit=1, resume=True)

    assert len(tables["grid_draft_actions"]) == 20
    assert len(resumed["grid_draft_actions"]) == 20
    assert "Games with exactly 20 draft actions: 1" in report
    assert "First pick side distribution: {'Blue': 1}" in report
    assert all(
        (paths.processed / "grid" / f"{name}.parquet").is_file()
        for name in ("grid_draft_actions", "grid_games", "grid_series")
    )


def test_grid_draft_picks_match_active_rosters_when_data_is_available():
    paths = get_paths()
    games_path = paths.raw_grid_meta / "games.csv"
    rosters_path = paths.raw_grid_meta / "rosters.csv"
    feeds_path = paths.raw_grid_lol
    if not all(path.is_file() for path in (games_path, rosters_path, feeds_path / "series.csv")):
        pytest.skip("GRID metadata and feeds are not available locally")

    games = pd.read_csv(
        games_path,
        dtype={"series_id": "string", "game_id": "string", "session": "string"},
    )
    valid_games = games.loc[games["session_valid"].astype("string").str.lower().eq("true")]
    rosters = pd.read_csv(
        rosters_path,
        dtype={"series_id": "string", "game_id": "string", "character_id": "string"},
    )

    for series_id in valid_games["series_id"].dropna().drop_duplicates():
        feed_path = feeds_path / f"events_{series_id}_grid.jsonl.zst"
        if not feed_path.is_file():
            continue
        series_games = games.loc[games["series_id"].eq(series_id)]
        game_map = {
            row["game_id"]: row.to_dict()
            for _, row in series_games.iterrows()
        }
        actions = extract_draft(feed_path, game_map)
        picks = pd.DataFrame(action for action in actions if action["action"] == "pick")
        active_rosters = rosters.loc[
            rosters["series_id"].eq(series_id)
            & rosters["participation_status"].eq("active")
        ]
        for game_id, game_picks in picks.groupby("game_id"):
            expected = set(active_rosters.loc[active_rosters["game_id"].eq(game_id), "character_id"])
            assert set(game_picks["champion_id"]) == expected
            assert len(game_picks) == len(expected) == 10
        return

    pytest.skip("No locally available valid GRID series with a feed")