import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gamefive.rules.fearless import (
    DEFAULT_DRAFT_SEQUENCE,
    DraftConfig,
    GameDraft,
    IllegalAction,
    SeriesState,
    replay_series,
    validate_corpus,
)


def _config(scope="both_teams", first_selection=False):
    return DraftConfig(
        fearless_scope=scope,
        first_selection=first_selection,
        champion_universe={f"Champion {index}" for index in range(40)} | {"BanMe"},
    )


def _complete_game(draft: GameDraft, champions=None):
    champions = champions or [f"Champion {index}" for index in range(20)]
    for champion in champions:
        draft.apply(champion)


def test_draft_order_has_twenty_actions_with_fixed_phase_sides():
    draft = SeriesState(_config()).start_game()
    observed = []
    for step in range(20):
        observed.append(draft.next_step())
        draft.apply(f"Champion {step}")

    assert observed == [
        (1, "ban1", "ban", "Blue"),
        (2, "ban1", "ban", "Red"),
        (3, "ban1", "ban", "Blue"),
        (4, "ban1", "ban", "Red"),
        (5, "ban1", "ban", "Blue"),
        (6, "ban1", "ban", "Red"),
        (7, "pick1", "pick", "Blue"),
        (8, "pick1", "pick", "Red"),
        (9, "pick1", "pick", "Red"),
        (10, "pick1", "pick", "Blue"),
        (11, "pick1", "pick", "Blue"),
        (12, "pick1", "pick", "Red"),
        (13, "ban2", "ban", "Red"),
        (14, "ban2", "ban", "Blue"),
        (15, "ban2", "ban", "Red"),
        (16, "ban2", "ban", "Blue"),
        (17, "pick2", "pick", "Red"),
        (18, "pick2", "pick", "Blue"),
        (19, "pick2", "pick", "Blue"),
        (20, "pick2", "pick", "Red"),
    ]


def test_first_selection_configuration_flips_side_order():
    draft = SeriesState(_config(first_selection=True)).start_game()

    assert draft.next_step() == (1, "ban1", "ban", "Red")
    draft.apply("Champion 0")
    assert draft.next_step() == (2, "ban1", "ban", "Blue")


@pytest.mark.parametrize("scope", ["both_teams", "own_team"])
def test_fearless_picks_are_unavailable_to_picker_in_next_game(scope):
    state = SeriesState(_config(scope))
    first_game = state.start_game()
    first_pick = "Champion 6"
    _complete_game(first_game)
    state.close_game("Blue")
    second_game = state.start_game()
    for step in range(6):
        second_game.apply(f"Champion {20 + step}")

    assert second_game.next_step() == (7, "pick1", "pick", "Blue")
    assert first_pick not in second_game.available()
    with pytest.raises(IllegalAction, match="Champion locked by Fearless from game 1: Champion 6"):
        second_game.apply(first_pick)


def test_own_team_scope_allows_the_other_team_to_pick_previous_champion():
    state = SeriesState(_config("own_team"))
    first_game = state.start_game()
    _complete_game(first_game)
    state.close_game("Blue")
    second_game = state.start_game()
    for step in range(6):
        second_game.apply(f"Champion {20 + step}")
    second_game.apply("Champion 26")

    assert second_game.next_step() == (8, "pick1", "pick", "Red")
    assert "Champion 6" in second_game.available()


def test_bans_do_not_carry_over_between_games():
    state = SeriesState(_config())
    first_game = state.start_game()
    first_game.apply("BanMe")
    _complete_game(first_game, [f"Champion {index}" for index in range(19)])
    state.close_game("Red")
    second_game = state.start_game()

    assert "BanMe" in second_game.available()
    second_game.apply("BanMe")


@settings(max_examples=30, deadline=None)
@given(champions=st.lists(st.integers(min_value=0, max_value=39), min_size=20, max_size=20, unique=True))
def test_available_never_contains_a_champion_already_used(champions):
    universe = {f"Champion {index}" for index in range(40)}
    draft = SeriesState(
        DraftConfig("both_teams", False, universe)
    ).start_game()
    used = set()

    for index in champions:
        assert draft.available().isdisjoint(used)
        champion = f"Champion {index}"
        draft.apply(champion)
        used.add(champion)


def test_apply_after_twenty_actions_uses_fixed_message():
    draft = SeriesState(_config()).start_game()
    _complete_game(draft)

    with pytest.raises(IllegalAction, match=r"^Draft is complete \(20 actions\)\.$"):
        draft.apply("BanMe")


def test_duplicate_champion_in_game_uses_fixed_message():
    draft = SeriesState(_config()).start_game()
    draft.apply("Champion 0")

    with pytest.raises(IllegalAction, match="^Champion already used in this game: Champion 0$"):
        draft.apply("Champion 0")


def test_replay_series_reports_incomplete_draft_without_shifting_phase():
    rows = []
    for step in range(1, 21):
        if step == 6:
            continue
        phase, action, side = (
            ("ban1", "ban", "Blue") if step == 1 else ("ban1", "ban", "Red")
        )
        if 3 <= step <= 5:
            side = "Blue" if step % 2 else "Red"
        elif step == 7:
            phase, action, side = "pick1", "pick", "Blue"
        elif 8 <= step <= 12:
            phase, action = "pick1", "pick"
            side = {8: "Red", 9: "Red", 10: "Blue", 11: "Blue", 12: "Red"}[step]
        elif 13 <= step <= 16:
            phase, action = "ban2", "ban"
            side = {13: "Red", 14: "Blue", 15: "Red", 16: "Blue"}[step]
        elif 17 <= step <= 20:
            phase, action = "pick2", "pick"
            side = {17: "Red", 18: "Blue", 19: "Blue", 20: "Red"}[step]
        rows.append(
            {
                "series_id": "series-1",
                "game_number": 1,
                "step": step,
                "phase": phase,
                "action": action,
                "side": side,
                "champion_name": f"Champion {step}",
                "event_id": f"event-{step}",
            }
        )
    config = DraftConfig("both_teams", False, {f"Champion {index}" for index in range(40)})

    report = replay_series(pd.DataFrame(rows), config)

    assert report.violations == []
    assert report.incomplete_games == [{"game_number": 1, "missing_steps": [6]}]


def test_replay_series_detects_fearless_repeat_across_games():
    rows = []
    for game_number in (1, 2):
        for step, (phase, action, side) in enumerate(DEFAULT_DRAFT_SEQUENCE, start=1):
            champion = (
                "Repeated"
                if step == 7
                else f"Game {game_number} Champion {step}"
            )
            rows.append(
                {
                    "series_id": "series-1",
                    "game_id": f"game-{game_number}",
                    "game_number": game_number,
                    "step": step,
                    "phase": phase,
                    "action": action,
                    "side": side,
                    "champion_name": champion,
                    "event_id": f"game-{game_number}-event-{step}",
                }
            )
    config = DraftConfig(
        "both_teams",
        False,
        {"Repeated"}
        | {
            f"Game {game_number} Champion {step}"
            for game_number in (1, 2)
            for step in range(1, 21)
        },
    )

    report = replay_series(pd.DataFrame(rows), config)

    assert any(
        violation.reason == "Champion locked by Fearless from game 1: Repeated"
        for violation in report.violations
    )


def test_validate_corpus_reports_non_fearless_oe_series_separately():
    grid_actions = pd.DataFrame(
        columns=["series_id", "game_number", "step", "phase", "action", "side", "champion_id"]
    )
    oe_picks = pd.DataFrame(
        {
            "series_id": ["fearless", "fearless", "repeat", "repeat"],
            "game_number": [1, 2, 1, 2],
            "champion": ["Ahri", "Jinx", "Ahri", "Ahri"],
        }
    )

    report = validate_corpus(grid_actions, oe_picks)

    assert report.oe_not_fearless == ["repeat"]
    assert report.oe_fearless_series == 1


def test_validate_corpus_infers_first_selection_for_each_game():
    grid_rows = []
    for game_number, red_first in ((1, False), (2, True)):
        schedule = [
            (phase, action, "Red" if side == "Blue" else "Blue")
            if red_first
            else (phase, action, side)
            for phase, action, side in DEFAULT_DRAFT_SEQUENCE
        ]
        for step, (phase, action, side) in enumerate(schedule, start=1):
            grid_rows.append(
                {
                    "series_id": "series-1",
                    "game_id": f"game-{game_number}",
                    "game_number": game_number,
                    "step": step,
                    "phase": phase,
                    "action": action,
                    "side": side,
                    "champion_name": f"Champion {game_number}-{step}",
                }
            )
    oe_picks = pd.DataFrame(
        {"series_id": ["series-1"], "game_number": [1], "champion": ["Ahri"]}
    )

    report = validate_corpus(pd.DataFrame(grid_rows), oe_picks)

    assert report.grid_series_reviewed == 1
    assert report.grid_violations == []