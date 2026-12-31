from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

DEFAULT_DRAFT_SEQUENCE = (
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
SIDES = ("Blue", "Red")


@dataclass(frozen=True)
class DraftConfig:
    fearless_scope: str = "both_teams"
    first_selection: bool | None = False
    champion_universe: Iterable[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.fearless_scope not in {"both_teams", "own_team"}:
            raise ValueError("fearless_scope must be 'both_teams' or 'own_team'")
        if self.first_selection is not None and not isinstance(self.first_selection, bool):
            raise TypeError("first_selection must be a bool or None for replay inference")
        if isinstance(self.champion_universe, str):
            raise TypeError("champion_universe must be an iterable of champion names")
        try:
            universe = frozenset(self.champion_universe)
        except TypeError as error:
            raise TypeError("champion_universe must be an iterable of champion names") from error
        if any(not isinstance(champion, str) or not champion for champion in universe):
            raise ValueError("champion_universe must contain non-empty strings")
        object.__setattr__(self, "champion_universe", universe)


class IllegalAction(ValueError):
    pass


@dataclass(frozen=True)
class ReplayViolation:
    series_id: str
    game_number: int
    step: int | None
    event_id: str | None
    action: str | None
    reason: str


@dataclass
class ReplayReport:
    series_id: str
    games_reviewed: int = 0
    actions_reviewed: int = 0
    violations: list[ReplayViolation] = field(default_factory=list)
    incomplete_games: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CorpusReport:
    grid_series_reviewed: int = 0
    grid_actions_reviewed: int = 0
    grid_violations: list[ReplayViolation] = field(default_factory=list)
    grid_incomplete_games: list[dict[str, Any]] = field(default_factory=list)
    oe_series_reviewed: int = 0
    oe_picks_reviewed: int = 0
    oe_fearless_series: int = 0
    oe_not_fearless: list[str] = field(default_factory=list)
    oe_violations: list[dict[str, Any]] = field(default_factory=list)


def _schedule(
    config: DraftConfig,
    first_selection: bool | None = None,
) -> tuple[tuple[str, str, str], ...]:
    selected_first = config.first_selection if first_selection is None else first_selection
    if not selected_first:
        return DEFAULT_DRAFT_SEQUENCE
    return tuple(
        (phase, action, "Red" if side == "Blue" else "Blue")
        for phase, action, side in DEFAULT_DRAFT_SEQUENCE
    )


def _side(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    normalized = str(value).strip().lower()
    if normalized == "blue":
        return "Blue"
    if normalized == "red":
        return "Red"
    return str(value).strip()


class SeriesState:
    def __init__(self, config: DraftConfig):
        self.config = config
        self.locked_champions: dict[str, dict[str, int]] = {side: {} for side in SIDES}
        self.game_number = 0
        self.history: list[dict[str, Any]] = []
        self._active_draft: GameDraft | None = None

    def start_game(
        self,
        game_number: int | None = None,
        first_selection: bool | None = None,
    ) -> GameDraft:
        if self._active_draft is not None:
            raise RuntimeError("Close the active game before starting another game")
        if game_number is None:
            self.game_number += 1
        else:
            if game_number < 1:
                raise ValueError("game_number must be positive")
            self.game_number = game_number
        selected_first = self.config.first_selection if first_selection is None else first_selection
        self._active_draft = GameDraft(self, self.game_number, selected_first or False)
        return self._active_draft

    def close_game(self, winner_side: str | None) -> None:
        if self._active_draft is None:
            raise RuntimeError("There is no active game to close")
        draft = self._active_draft
        if draft._position < len(DEFAULT_DRAFT_SEQUENCE):
            raise ValueError("Cannot close a game before all 20 draft steps are accounted for")
        normalized_winner = _side(winner_side) if winner_side is not None else None
        if normalized_winner not in {None, *SIDES}:
            raise ValueError("winner_side must be Blue, Red, or None")

        for side, champion in draft.picks:
            lock_sides = SIDES if self.config.fearless_scope == "both_teams" else (side,)
            for lock_side in lock_sides:
                self.locked_champions[lock_side].setdefault(champion, self.game_number)

        self.history.append(
            {
                "game_number": self.game_number,
                "winner_side": normalized_winner,
                "picks": [{"side": side, "champion": champion} for side, champion in draft.picks],
                "bans": [{"side": side, "champion": champion} for side, champion in draft.bans],
                "missing_steps": sorted(draft.missing_steps),
            }
        )
        self._active_draft = None


class GameDraft:
    def __init__(self, series_state: SeriesState, game_number: int, first_selection: bool):
        self.series_state = series_state
        self.config = series_state.config
        self.game_number = game_number
        self._schedule = _schedule(self.config, first_selection)
        self._position = 0
        self._used: set[str] = set()
        self.picks: list[tuple[str, str]] = []
        self.bans: list[tuple[str, str]] = []
        self.actions: list[dict[str, Any]] = []
        self.missing_steps: set[int] = set()

    def next_step(self) -> tuple[int, str, str, str]:
        if self._position >= len(self._schedule):
            raise IllegalAction("Draft is complete (20 actions).")
        phase, action, side = self._schedule[self._position]
        return self._position + 1, phase, action, side

    def available(self) -> set[str]:
        if self._position >= len(self._schedule):
            return set()
        side = self._schedule[self._position][2]
        locked = self.series_state.locked_champions[side]
        return set(self.config.champion_universe) - self._used - set(locked)

    def apply(self, champion: str) -> None:
        step, _, action, side = self.next_step()
        self._apply_observed(champion, action, side, step)

    def _apply_observed(
        self,
        champion: Any,
        action: Any,
        side: Any,
        step: int | None = None,
    ) -> None:
        if self._position >= len(self._schedule):
            raise IllegalAction("Draft is complete (20 actions).")
        if not isinstance(champion, str) or not champion:
            raise IllegalAction("Champion name must be a non-empty string.")
        normalized_side = _side(side)
        normalized_action = str(action).strip().lower()
        if normalized_side not in SIDES or normalized_action not in {"ban", "pick"}:
            raise ValueError(f"Invalid observed action or side: {normalized_action}/{normalized_side}")
        if champion in self._used:
            raise IllegalAction(f"Champion already used in this game: {champion}")
        locked_game = self._locked_game(champion, normalized_side)
        if locked_game is not None:
            raise IllegalAction(
                f"Champion locked by Fearless from game {locked_game}: {champion}"
            )
        if champion not in self.config.champion_universe:
            raise IllegalAction(f"Champion not in configured universe: {champion}")

        phase, _, _ = self._schedule[self._position]
        current_step = self._position + 1
        action_step = step if step is not None else current_step
        self._used.add(champion)
        if normalized_action == "pick":
            self.picks.append((normalized_side, champion))
        else:
            self.bans.append((normalized_side, champion))
        self.actions.append(
            {
                "step": action_step,
                "phase": phase,
                "action": normalized_action,
                "side": normalized_side,
                "champion": champion,
            }
        )
        self._position += 1

    def _locked_game(self, champion: str, side: str) -> int | None:
        if self.config.fearless_scope == "both_teams":
            values = [self.series_state.locked_champions[team].get(champion) for team in SIDES]
            locked = [game for game in values if game is not None]
            return min(locked) if locked else None
        return self.series_state.locked_champions[side].get(champion)

    def _advance_missing_step(self) -> None:
        if self._position >= len(self._schedule):
            raise IllegalAction("Draft is complete (20 actions).")
        self.missing_steps.add(self._position + 1)
        self._position += 1


def _required_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} dataframe is missing columns: {', '.join(missing)}")


def _value(row: pd.Series, name: str) -> Any:
    value = row.get(name)
    if value is None or pd.isna(value):
        return None
    return value


def replay_series(actions_df: pd.DataFrame, config: DraftConfig) -> ReplayReport:
    _required_columns(
        actions_df,
        ("series_id", "game_number", "step", "action", "side"),
        "Actions",
    )
    series_ids = actions_df["series_id"].dropna().astype(str).unique().tolist()
    if len(series_ids) > 1:
        raise ValueError("replay_series accepts actions for exactly one series")
    report = ReplayReport(series_id=series_ids[0] if series_ids else "")
    if actions_df.empty:
        return report

    game_key = "game_id" if "game_id" in actions_df.columns else "game_number"
    state = SeriesState(config)
    ordered = actions_df.copy()
    ordered["_step_order"] = pd.to_numeric(ordered["step"], errors="coerce")
    for _, unsorted_game in ordered.groupby(game_key, sort=False, dropna=False):
        game_rows = unsorted_game.sort_values("_step_order", kind="stable")
        game_number_value = pd.to_numeric(game_rows["game_number"], errors="coerce").dropna()
        game_number = int(game_number_value.iloc[0]) if not game_number_value.empty else None
        first_selection = config.first_selection
        if first_selection is None:
            picks = game_rows.loc[game_rows["action"].astype("string").str.lower().eq("pick")]
            if not picks.empty:
                first_selection = _side(picks.iloc[0]["side"]) == "Red"
            else:
                first_selection = False
        draft = state.start_game(game_number=game_number, first_selection=first_selection)
        missing_steps: set[int] = set()

        for _, row in game_rows.iterrows():
            report.actions_reviewed += 1
            observed_step_value = pd.to_numeric(row.get("step"), errors="coerce")
            event_id = str(_value(row, "event_id")) if _value(row, "event_id") is not None else None
            observed_action = str(_value(row, "action") or "").strip().lower()
            observed_side = _side(_value(row, "side"))
            if pd.isna(observed_step_value):
                report.violations.append(
                    ReplayViolation(
                        report.series_id,
                        draft.game_number,
                        None,
                        event_id,
                        observed_action or None,
                        "Draft action has no numeric step",
                    )
                )
                continue
            observed_step = int(observed_step_value)
            if observed_step > len(DEFAULT_DRAFT_SEQUENCE):
                report.violations.append(
                    ReplayViolation(
                        report.series_id,
                        draft.game_number,
                        observed_step,
                        event_id,
                        observed_action or None,
                        "Draft step exceeds 20 actions",
                    )
                )
                continue
            expected_step = draft._position + 1
            if observed_step < expected_step:
                report.violations.append(
                    ReplayViolation(
                        report.series_id,
                        draft.game_number,
                        observed_step,
                        event_id,
                        observed_action or None,
                        f"Duplicate or out-of-order step; expected step {expected_step}",
                    )
                )
                continue
            while draft._position + 1 < observed_step:
                missing_steps.add(draft._position + 1)
                draft._advance_missing_step()

            expected_step, expected_phase, expected_action, expected_side = draft.next_step()
            observed_phase = _value(row, "phase")
            mismatch_parts = []
            if observed_action != expected_action:
                mismatch_parts.append(f"action expected {expected_action}, observed {observed_action}")
            if observed_side != expected_side:
                mismatch_parts.append(f"side expected {expected_side}, observed {observed_side}")
            if observed_phase is not None and str(observed_phase) != expected_phase:
                mismatch_parts.append(f"phase expected {expected_phase}, observed {observed_phase}")
            if mismatch_parts:
                report.violations.append(
                    ReplayViolation(
                        report.series_id,
                        draft.game_number,
                        expected_step,
                        event_id,
                        observed_action or None,
                        "; ".join(mismatch_parts),
                    )
                )

            champion = _value(row, "champion_name")
            if champion is None:
                champion = _value(row, "champion_id")
            try:
                draft._apply_observed(champion, observed_action, observed_side, expected_step)
            except (IllegalAction, ValueError) as error:
                report.violations.append(
                    ReplayViolation(
                        report.series_id,
                        draft.game_number,
                        expected_step,
                        event_id,
                        observed_action or None,
                        str(error),
                    )
                )
                draft._advance_missing_step()
                missing_steps.add(expected_step)

        while draft._position < len(DEFAULT_DRAFT_SEQUENCE):
            missing_steps.add(draft._position + 1)
            draft._advance_missing_step()
        if missing_steps:
            report.incomplete_games.append(
                {"game_number": draft.game_number, "missing_steps": sorted(missing_steps)}
            )
        winner_side = None
        if "winner_side" in game_rows.columns:
            winners = game_rows["winner_side"].dropna()
            if not winners.empty:
                winner_side = _side(winners.iloc[0])
        state.close_game(winner_side)
        report.games_reviewed += 1
    return report


def validate_corpus(grid_actions_df: pd.DataFrame, oe_picks_df: pd.DataFrame) -> CorpusReport:
    _required_columns(
        grid_actions_df,
        ("series_id", "game_number", "step", "action", "side"),
        "GRID actions",
    )
    _required_columns(oe_picks_df, ("series_id", "game_number", "champion"), "OE picks")

    champion_universe: set[str] = set()
    for column in ("champion_name", "champion_id"):
        if column in grid_actions_df.columns:
            champion_universe.update(
                grid_actions_df[column].dropna().astype(str).loc[lambda values: values.ne("")]
            )

    report = CorpusReport()
    for _, series_actions in grid_actions_df.groupby("series_id", sort=False, dropna=True):
        config = DraftConfig(
            fearless_scope="both_teams",
            first_selection=None,
            champion_universe=champion_universe,
        )
        series_report = replay_series(series_actions, config)
        report.grid_series_reviewed += 1
        report.grid_actions_reviewed += series_report.actions_reviewed
        report.grid_violations.extend(series_report.violations)
        report.grid_incomplete_games.extend(
            {"series_id": series_report.series_id, **game}
            for game in series_report.incomplete_games
        )

    valid_oe_picks = oe_picks_df.dropna(subset=["series_id", "game_number", "champion"]).copy()
    valid_oe_picks["series_id"] = valid_oe_picks["series_id"].astype(str)
    report.oe_picks_reviewed = len(valid_oe_picks)
    oe_series = sorted(valid_oe_picks["series_id"].unique())
    report.oe_series_reviewed = len(oe_series)
    repeats = (
        valid_oe_picks.groupby(["series_id", "champion"])["game_number"]
        .nunique()
        .loc[lambda counts: counts.gt(1)]
    )
    report.oe_not_fearless = sorted(
        repeats.index.get_level_values("series_id").unique().tolist()
    )
    report.oe_fearless_series = report.oe_series_reviewed - len(report.oe_not_fearless)
    return report