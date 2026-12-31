from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st


def _locked_before_game(summary: dict[str, Any], game_number: int) -> set[str]:
    return {
        champion
        for game in summary["history"]
        if int(game["game_number"]) < game_number
        for picks in game["picks"].values()
        for champion in picks
    }


def _brief_markdown(
    team: dict[str, Any],
    snapshot_date: str,
    game_number: int,
    players: list[dict[str, Any]],
    locked: set[str],
) -> str:
    lines = [
        f"# Scout brief — {team['name']}",
        f"Date: {snapshot_date}",
        f"Series game: {game_number}",
        "",
        "## Player pools",
    ]
    for player in players:
        familiar = ", ".join(player.get("comfort_champions", [])) or "None recorded"
        lines.extend(
            [
                f"### {player['name']} ({player.get('role', 'Player')})",
                f"Familiar champions: {familiar}",
                "Pool: "
                + ", ".join(
                    f"{item['champion']} (p={item['p_shrunk']:.3f}, n={item['n']})"
                    for item in player.get("pool", [])[:5]
                ),
            ]
        )
    lines.extend(["", "## Champions locked by Fearless", "", ", ".join(sorted(locked)) or "None"])
    if summary_source := team.get("_synthetic_source"):
        lines.extend(["", f"Source: {summary_source}"])
    return "\n".join(lines) + "\n"


def render(summary: dict[str, Any]) -> None:
    st.title("SCOUT")
    teams = summary.get("teams", [])
    if not teams:
        st.info("No team summary is available for this date.")
        return

    dates = summary.get("available_dates") or [summary.get("as_of_date", "Unknown date")]
    left, right = st.columns(2)
    team_name = left.selectbox("Team", [team["name"] for team in teams], key="scout_team")
    snapshot_date = right.selectbox(
        "Date", dates, index=len(dates) - 1, key="scout_date"
    )
    snapshot = summary.get("snapshots", {}).get(str(snapshot_date), {})
    snapshot_teams = snapshot.get("teams", teams)
    game_numbers = sorted(int(game["game_number"]) for game in summary.get("history", []))
    if not game_numbers:
        st.info("No series history is available yet.")
        return
    game_number = st.selectbox("Series game", game_numbers, index=min(2, len(game_numbers) - 1))
    team = next((item for item in snapshot_teams if item["name"] == team_name), None)
    if team is None or not team.get("players"):
        st.info("No player pool is available for this team.")
        return

    locked = _locked_before_game(summary, int(game_number))
    st.caption(f"Pools as of {snapshot_date} · Fearless locks before game {game_number}")
    rows = []
    brief_players = []
    for player in team["players"]:
        st.subheader(f"{player['name']} · {player.get('role', 'Player')}")
        pool = player.get("pool", [])
        if not pool:
            st.info("No champion pool available for this player.")
            continue
        figure = go.Figure(
            go.Bar(
                x=[row["p_shrunk"] for row in pool[:8]],
                y=[f"{row['champion']} · n = {row['n']}" for row in pool[:8]],
                orientation="h",
                marker_color="#00d1b2",
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [max(0.0, row["p_high"] - row["p_shrunk"]) for row in pool[:8]],
                    "arrayminus": [max(0.0, row["p_shrunk"] - row["p_low"]) for row in pool[:8]],
                },
                customdata=[[row["n"]] for row in pool[:8]],
                hovertemplate="%{y}<br>shrunk rate=%{x:.1%}<extra></extra>",
            )
        )
        figure.update_layout(
            template="plotly_dark",
            height=max(240, min(360, 28 * min(len(pool), 8) + 80)),
            margin={"l": 20, "r": 20, "t": 16, "b": 24},
            xaxis={"range": [0, 1], "tickformat": ".0%", "title": "Shrunk win rate (95% interval)"},
            yaxis={"autorange": "reversed"},
            showlegend=False,
        )
        st.plotly_chart(figure, width="stretch", key=f"scout_{player['player_id']}")
        familiar = player.get("comfort_champions", [])
        st.caption("Familiar champions: " + (", ".join(familiar) if familiar else "None recorded"))
        unavailable = sorted(locked.intersection(row["champion"] for row in pool))
        st.caption("Champions unavailable by Fearless: " + (", ".join(unavailable) or "None"))
        rows.append(
            {
                "player": player["name"],
                "role": player.get("role", "Player"),
                "pool champions": len(pool),
                "sample games": sum(int(row["n"]) for row in pool),
            }
        )
        brief_players.append(player)
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    markdown_team = dict(team)
    if summary.get("synthetic"):
        markdown_team["_synthetic_source"] = summary["source"]
    st.download_button(
        "Export brief (Markdown)",
        data=_brief_markdown(markdown_team, str(snapshot_date), int(game_number), brief_players, locked),
        file_name=f"scout-{team_name.lower().replace(' ', '-')}.md",
        mime="text/markdown",
        key="scout_export",
    )