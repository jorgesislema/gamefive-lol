from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from gamefive.rules.fearless import DraftConfig, IllegalAction, SeriesState


def _draft_for_game(summary: dict[str, Any], game_number: int) -> Any:
    champions = {
        row["champion"]
        for team in summary["teams"]
        for player in team["players"]
        for row in player.get("pool", [])
    }
    history = sorted(summary["history"], key=lambda game: int(game["game_number"]))
    for game in history:
        for picks in game["picks"].values():
            champions.update(picks)
    fillers = {
        f"__ui_ban_{game}_{step}__"
        for game in range(1, game_number + 1)
        for step in range(1, 21)
    }
    filler_pick = "__ui_filler_pick__"
    universe = champions | fillers | {filler_pick}
    state = SeriesState(
        DraftConfig(fearless_scope="both_teams", first_selection=False, champion_universe=universe)
    )
    games_by_number = {int(game["game_number"]): game for game in history}
    for previous_number in range(1, game_number):
        game = games_by_number.get(previous_number)
        if game is None:
            raise ValueError(f"Series history is missing game {previous_number}")
        draft = state.start_game(game_number=previous_number)
        offsets = {"Blue": 0, "Red": 0}
        while True:
            try:
                step, _, action, side = draft.next_step()
            except IllegalAction:
                break
            if action == "ban":
                champion = f"__ui_ban_{previous_number}_{step}__"
            else:
                side_picks = game["picks"].get(side, [])
                offset = offsets[side]
                if offset >= len(side_picks):
                    raise ValueError(f"Game {previous_number} is missing a pick for {side}")
                champion = side_picks[offset]
                offsets[side] += 1
            draft.apply(champion)
        state.close_game(game.get("winner_side"))

    draft = state.start_game(game_number=game_number)
    for step in range(1, 7):
        draft.apply(f"__ui_ban_{game_number}_{step}__")
    return draft


def render(summary: dict[str, Any]) -> None:
    st.title("DRAFT LAB")
    teams = summary.get("teams", [])
    if len(teams) < 2:
        st.info("Choose a summary with two teams to open Draft Lab.")
        return

    team_names = [team["name"] for team in teams]
    controls = st.columns(4)
    team_a_name = controls[0].selectbox("Team A", team_names, index=0, key="draft_team_a")
    team_b_name = controls[1].selectbox("Team B", team_names, index=1, key="draft_team_b")
    game_numbers = sorted(int(game["game_number"]) for game in summary.get("history", []))
    if not game_numbers:
        st.info("No series history is available yet.")
        return
    game_number = controls[2].selectbox(
        "Game", game_numbers, index=min(2, len(game_numbers) - 1), key="draft_game"
    )
    side = controls[3].selectbox("Side to pick", ["Blue", "Red"], key="draft_side")
    if team_a_name == team_b_name:
        st.info("Select two different teams for the matchup.")
        return

    team_a = next(team for team in teams if team["name"] == team_a_name)
    team_b = next(team for team in teams if team["name"] == team_b_name)
    selected_team = team_a if side == "Blue" else team_b
    try:
        draft = _draft_for_game(summary, int(game_number))
        step, phase, action, current_side = draft.next_step()
        if current_side != side or action != "pick":
            raise ValueError(f"P03 expected {current_side} {action} at this point, not {side} pick")
    except (ValueError, RuntimeError) as error:
        st.error(f"Draft state unavailable: {error}")
        return

    st.caption(f"P03 Fearless draft · game {game_number} · step {step} · {phase} · {side}")
    player_names = [player["name"] for player in selected_team["players"]]
    player_name = st.selectbox("Player", player_names, key="draft_player")
    player = next(item for item in selected_team["players"] if item["name"] == player_name)
    available = draft.available()
    pool = player.get("pool", [])
    locked = {
        item["champion"]: min(
            int(game["game_number"])
            for game in summary["history"]
            if int(game["game_number"]) < int(game_number)
            and item["champion"] in game["picks"].get("Blue", []) + game["picks"].get("Red", [])
        )
        for item in pool
        if item["champion"] not in available
    }
    pool_rows = [
        {
            "champion": row["champion"],
            "p_shrunk": row["p_shrunk"],
            "n": row["n"],
            "availability": "Available" if row["champion"] in available else "Locked / used",
        }
        for row in pool
    ]
    st.dataframe(pool_rows, hide_index=True, width="stretch")
    if not pool:
        st.info("No champion pool is available for this player.")
        return
    champion = st.selectbox(
        "Champion", [row["champion"] for row in pool],
        format_func=lambda value: f"{value}  ·  locked from game {locked[value]}"
        if value in locked else value,
        key="draft_champion",
    )
    if st.button("Apply pick", type="primary", key="draft_apply"):
        try:
            if side == "Red":
                draft.apply("__ui_filler_pick__")
            draft.apply(champion)
            st.success(f"Legal P03 pick: {champion}")
        except IllegalAction as error:
            st.error(str(error))

    prediction = summary.get("draft_lab", {})
    st.subheader("Win probability · P06")
    if not prediction:
        st.info("No win-model summary is available.")
        return
    st.caption(prediction.get("model_label", "Precomputed model estimate"))
    probability = float(prediction.get("probability_a", 0.5))
    displayed_probability = probability if team_a_name == prediction.get("team_a") else 1.0 - probability
    st.metric(f"{team_a_name} win probability · n = {prediction.get('sample_size', 1)}", f"{displayed_probability:.1%}")
    contributions = prediction.get("contributions", [])
    if contributions:
        figure = go.Figure(
            go.Bar(
                x=[item["value"] for item in contributions],
                y=[f"{item['feature']} · n = {item.get('n', prediction.get('sample_size', 1))}" for item in contributions],
                orientation="h",
                marker_color=["#00d1b2" if item["value"] >= 0 else "#718096" for item in contributions],
            )
        )
        figure.update_layout(
            template="plotly_dark", title="Feature contributions (log-odds scale)",
            height=max(240, 36 * len(contributions) + 80),
            margin={"l": 20, "r": 20, "t": 45, "b": 20},
        )
        st.plotly_chart(figure, width="stretch", key="draft_explanation")