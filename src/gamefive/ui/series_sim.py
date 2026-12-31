from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

DISCLAIMER = "Scenario analysis. The real opponent would have adapted differently."


def render(summary: dict[str, Any]) -> None:
    st.title("SERIES SIM")
    result = summary.get("series_sim", {})
    if not result:
        st.info("No precomputed series summary is available.")
        return
    st.subheader("Under this model, saving comfort champions did not improve series odds.")
    st.warning(
        result.get(
            "tuning_warning",
            "Tuning used a single series and the objective was flat; the selected values are not informative.",
        )
    )

    curve = result.get("depletion_curve", [])
    if curve:
        st.subheader("Comfort-pool depletion · P05")
        games = [int(row["game_number"]) for row in curve]
        shares = [float(row["blocked_share"]) for row in curve]
        figure = go.Figure()
        if all(row.get("ci_low") is not None and row.get("ci_high") is not None for row in curve):
            lows = [float(row["ci_low"]) for row in curve]
            highs = [float(row["ci_high"]) for row in curve]
            figure.add_trace(
                go.Scatter(x=games, y=highs, mode="lines", line={"width": 0}, showlegend=False)
            )
            figure.add_trace(
                go.Scatter(
                    x=games, y=lows, mode="lines", line={"width": 0}, fill="tonexty",
                    fillcolor="rgba(0, 209, 178, 0.16)", name="95% interval",
                )
            )
        figure.add_trace(
            go.Scatter(
                x=games, y=shares, mode="lines+markers", name="Blocked pool share",
                line={"color": "#00d1b2", "width": 3},
                text=[f"n = {row['n']}" for row in curve],
                hovertemplate="Game %{x}<br>Blocked %{y:.1%}<br>%{text}<extra></extra>",
            )
        )
        figure.update_layout(
            template="plotly_dark", xaxis_title="Series game", yaxis={"tickformat": ".0%", "range": [0, 1]},
            margin={"l": 20, "r": 20, "t": 20, "b": 35},
        )
        st.plotly_chart(figure, width="stretch", key="depletion_curve")
        st.caption("Sample sizes by game: " + " · ".join(f"G{row['game_number']} n = {row['n']}" for row in curve))
    else:
        st.info("No depletion curve is available for this summary.")

    greedy = result.get("greedy")
    reserve = result.get("reserve")
    difference = result.get("difference")
    if not greedy or not reserve or not difference:
        st.info("Greedy/reserve comparison is unavailable.")
    else:
        st.subheader("Policy comparison · P07")
        policy_rows = [("greedy", greedy), ("reserve", reserve)]
        figure = go.Figure()
        for name, row in policy_rows:
            figure.add_trace(
                go.Scatter(
                    x=[float(row["probability"])], y=[name], mode="markers",
                    marker={"color": "#00d1b2", "size": 14}, name=name,
                    error_x={
                        "type": "data", "symmetric": False,
                        "array": [float(row["ci_high"]) - float(row["probability"])],
                        "arrayminus": [float(row["probability"]) - float(row["ci_low"])],
                    },
                    text=[f"n = {row['n']}; 95% CI"],
                    hovertemplate="%{y}: %{x:.1%}<br>%{text}<extra></extra>",
                )
            )
        figure.update_layout(
            template="plotly_dark", xaxis={"range": [0, 1], "tickformat": ".0%", "title": "Series win probability"},
            yaxis_title="Policy", height=240, margin={"l": 20, "r": 20, "t": 20, "b": 35},
            showlegend=False,
        )
        st.plotly_chart(figure, width="stretch", key="policy_comparison")
        st.metric(
            f"Reserve − greedy · n = {difference['n']}",
            f"{float(difference['value']):+.1%}",
            f"95% interval {float(difference['ci_low']):+.1%} to {float(difference['ci_high']):+.1%}",
        )
        if float(difference["ci_low"]) <= 0 <= float(difference["ci_high"]):
            st.info("No measurable advantage for this matchup.")
        else:
            st.caption("This difference has no practical value for this single matchup; it is not causal evidence.")

    replay = result.get("replay", {})
    replay_greedy = result.get("replay_greedy", {})
    st.subheader("Counterfactual replay")
    if not replay or not replay_greedy:
        st.info("A same-matchup greedy/reserve replay comparison is not available.")
        return
    replay_columns = st.columns(2)
    for column, label, estimate in (
        (replay_columns[0], "Greedy continuation", replay_greedy),
        (replay_columns[1], "Reserve continuation", replay),
    ):
        column.metric(
            f"{label} · n = {estimate['n']}",
            f"{float(estimate['probability']):.1%}",
            f"95% interval {float(estimate['ci_low']):.1%} to {float(estimate['ci_high']):.1%}",
        )
    fixed_games = ", ".join(str(game) for game in replay.get("fixed_games", []))
    st.caption(f"Observed games fixed in replay: {fixed_games or 'None'}")
    reserved = replay.get("reserved_champions", [])
    if reserved:
        st.dataframe(reserved, hide_index=True, width="stretch")
    else:
        st.caption("No champions reserved in the example continuation.")
    st.info(DISCLAIMER)