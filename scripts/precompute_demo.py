import argparse
import json
import re
import runpy
from dataclasses import replace
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from gamefive.config import get_paths
from gamefive.models.pool_config import COMFORT_MIN_GAMES, COMFORT_TOP_SHARE
from gamefive.models.pools import build_player_pools, comfort_set
from gamefive.models.win_model import compute_elo_features, explain
from gamefive.sim.series import (
    SeriesSimConfig,
    TeamPools,
    counterfactual_replay,
    simulate_series,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "fixtures" / "demo_summary.json"
FULL_PATH = ROOT / "data" / "processed" / "ui_summary.json"
SIMULATIONS = 500
BOOTSTRAP_REPETITIONS = 1_000
SIDE_SCHEDULE = ("Blue", "Red", "Blue", "Red", "Blue")
ROLE_NAMES = ("Top", "Jungle", "Mid", "Bot", "Support")
PLAYER_NAMES = (
    "Aster", "Bram", "Cyra", "Dax", "Eira",
    "Fenn", "Gale", "Hale", "Iona", "Jory",
)
TEAM_NAMES = ("Northstar Foxes", "Cobalt Comets")
CHAMPIONS = (
    "Aatrox", "Ahri", "Akali", "Alistar", "Amumu", "Anivia", "Annie", "Aphelios",
    "Ashe", "Aurelion Sol", "Azir", "Bard", "Bel'Veth", "Blitzcrank", "Brand", "Braum",
    "Briar", "Caitlyn", "Camille", "Cassiopeia", "Cho'Gath", "Corki", "Darius", "Diana",
    "Dr. Mundo", "Draven", "Ekko", "Elise", "Evelynn", "Ezreal", "Fiddlesticks", "Fiora",
    "Fizz", "Galio", "Garen", "Gnar", "Gragas", "Graves", "Gwen", "Hecarim",
    "Heimerdinger", "Hwei", "Illaoi", "Irelia", "Ivern", "Janna", "Jarvan IV", "Jax",
    "Jayce", "Jhin", "Jinx", "Kai'Sa", "Kalista", "Karma", "Karthus", "Kassadin",
    "Katarina", "Kayle", "Kayn", "Kennen", "Kha'Zix", "Kindred", "Kled", "Kog'Maw",
    "LeBlanc", "Lee Sin", "Leona", "Lillia", "Lissandra", "Lucian", "Lulu", "Lux",
    "Malphite", "Maokai", "Master Yi", "Milio", "Miss Fortune", "Mordekaiser", "Morgana",
    "Nami", "Nasus", "Nautilus", "Neeko", "Nidalee", "Nocturne", "Nunu & Willump", "Olaf",
    "Orianna", "Ornn", "Pantheon", "Poppy", "Pyke", "Qiyana", "Quinn", "Rakan",
)


class DemoWinModel:
    """Transparent, hand-specified synthetic estimator for the public demo only."""

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        logit = (
            0.004 * pd.to_numeric(rows["team_strength_diff"], errors="coerce").fillna(0)
            + 0.25 * pd.to_numeric(rows["comfort_sum_diff"], errors="coerce").fillna(0)
            - 0.12 * pd.to_numeric(rows["first_time_count_diff"], errors="coerce").fillna(0)
            - 0.2 * pd.to_numeric(rows["depletion_depth"], errors="coerce").fillna(0)
        )
        probability = expit(logit.to_numpy(dtype=float))
        return np.column_stack((1.0 - probability, probability))


def _demo_teams(age_days: int = 0) -> list[dict[str, Any]]:
    teams: list[dict[str, Any]] = []
    for team_index, team_name in enumerate(TEAM_NAMES):
        players = []
        for player_index in range(5):
            roster_index = team_index * 5 + player_index
            champion_offset = roster_index * 8
            champion_rows = []
            for rank, champion in enumerate(CHAMPIONS[champion_offset : champion_offset + 8]):
                rate = round(
                    0.69 - 0.035 * rank + 0.008 * (player_index - team_index) - 0.005 * age_days,
                    3,
                )
                champion_rows.append(
                    {
                        "champion": champion,
                        "n": max(1, 12 + rank * 4 + player_index - age_days * 2),
                        "p_shrunk": rate,
                        "p_low": round(max(0.05, rate - 0.14), 3),
                        "p_high": round(min(0.95, rate + 0.14), 3),
                    }
                )
            players.append(
                {
                    "player_id": f"demo-{team_index}-{player_index}",
                    "name": PLAYER_NAMES[roster_index],
                    "role": ROLE_NAMES[player_index],
                    "pool": champion_rows,
                    "comfort_champions": [row["champion"] for row in champion_rows[:4]],
                }
            )
        teams.append({"name": team_name, "players": players})
    return teams


def _demo_history(teams: list[dict[str, Any]]) -> list[dict[str, Any]]:
    history = []
    for game_number in range(1, 6):
        picks = {
            "Blue": [player["pool"][game_number - 1]["champion"] for player in teams[0]["players"]],
            "Red": [player["pool"][game_number - 1]["champion"] for player in teams[1]["players"]],
        }
        history.append(
            {
                "game_number": game_number,
                "winner_side": "Blue" if game_number % 2 else "Red",
                "picks": picks,
            }
        )
    return history


def _team_pools(team: dict[str, Any]) -> TeamPools:
    frame = pd.DataFrame(
        [
            {
                "player_id": player["player_id"],
                "champion": pick["champion"],
                "n": pick["n"],
                "p_shrunk": pick["p_shrunk"],
            }
            for player in team["players"]
            for pick in player["pool"]
        ]
    )
    return TeamPools.from_frame(team["name"], frame)


def _paired_difference(
    reserve: np.ndarray,
    greedy: np.ndarray,
    seed: int = 42,
) -> tuple[float, float, float]:
    differences = np.asarray(reserve, dtype=float) - np.asarray(greedy, dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPETITIONS, dtype=float)
    for iteration in range(BOOTSTRAP_REPETITIONS):
        samples[iteration] = differences[
            rng.integers(0, len(differences), size=len(differences))
        ].mean()
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(differences.mean()), float(low), float(high)


def _demo_summary() -> dict[str, Any]:
    snapshot_dates = ("2026-12-28", "2026-12-29", "2026-12-30")
    snapshots = {
        snapshot_date: {"teams": _demo_teams(age_days=len(snapshot_dates) - index - 1)}
        for index, snapshot_date in enumerate(snapshot_dates)
    }
    teams = snapshots[snapshot_dates[-1]]["teams"]
    history = _demo_history(teams)
    model = DemoWinModel()
    contributions = [
        {"feature": "Team strength", "value": 0.048, "n": 1},
        {"feature": "Comfort score", "value": 0.045, "n": 1},
        {"feature": "First-time picks", "value": -0.12, "n": 1},
        {"feature": "Pool depletion", "value": -0.044, "n": 1},
    ]
    logit = sum(row["value"] for row in contributions)
    probability = float(expit(logit))
    simulation_config = SeriesSimConfig(
        team_a=_team_pools(teams[0]),
        team_b=_team_pools(teams[1]),
        model=model,
        best_of=5,
        side_schedule=SIDE_SCHEDULE,
        ban_rate=0.0,
        tau=float("inf"),
        lookahead=1,
    )
    greedy = simulate_series(simulation_config, "greedy", "greedy", n=SIMULATIONS, seed=2408)
    reserve = simulate_series(simulation_config, "reserve", "greedy", n=SIMULATIONS, seed=2408)
    delta, delta_low, delta_high = _paired_difference(reserve.outcomes, greedy.outcomes)
    curve = [
        {"game_number": game, "blocked_share": share, "ci_low": max(0.0, share - 0.04),
         "ci_high": min(1.0, share + 0.04), "n": 500}
        for game, share in enumerate((0.0, 0.18, 0.34, 0.47, 0.59), start=1)
    ]
    sim_games = pd.DataFrame(
        [
            {
                "series_id": "synthetic-demo-series",
                "gameid": f"demo-game-{game['game_number']}",
                "game_number": game["game_number"],
                "date": pd.Timestamp("2026-12-30"),
                "blue_team": teams[0]["name"],
                "red_team": teams[1]["name"],
                "winner_team": teams[0]["name"] if game["winner_side"] == "Blue" else teams[1]["name"],
            }
            for game in history
        ]
    )
    sim_picks = pd.DataFrame(
        [
            {
                "gameid": f"demo-game-{game['game_number']}",
                "team": teams[0]["name"] if side == "Blue" else teams[1]["name"],
                "side": side,
                "position": index,
                "champion": champion,
            }
            for game in history
            for side, picks in game["picks"].items()
            for index, champion in enumerate(picks)
        ]
    )
    replay = counterfactual_replay(
        "synthetic-demo-series",
        sim_games,
        sim_picks,
        simulation_config,
        n=SIMULATIONS,
        seed=2410,
    )
    replay_greedy = counterfactual_replay(
        "synthetic-demo-series",
        sim_games,
        sim_picks,
        simulation_config,
        n=SIMULATIONS,
        seed=2410,
        policy_a="greedy",
    )
    return {
        "schema_version": 1,
        "source": "synthetic demo data",
        "synthetic": True,
        "as_of_date": "2026-12-30",
        "available_dates": list(snapshot_dates),
        "snapshots": snapshots,
        "teams": teams,
        "history": history,
        "draft_lab": {
            "team_a": teams[0]["name"],
            "team_b": teams[1]["name"],
            "game_number": 3,
            "probability_a": probability,
            "sample_size": 1,
            "model_label": "Synthetic illustrative estimator, not fitted P06",
            "contributions": contributions,
        },
        "series_sim": {
            "simulations_per_policy": SIMULATIONS,
            "tuning_warning": "Tuning used a single series and the objective was flat; the selected values are not informative.",
            "depletion_curve": curve,
            "greedy": {"probability": greedy.win_prob, "ci_low": greedy.ci_low,
                       "ci_high": greedy.ci_high, "n": SIMULATIONS},
            "reserve": {"probability": reserve.win_prob, "ci_low": reserve.ci_low,
                        "ci_high": reserve.ci_high, "n": SIMULATIONS},
            "difference": {"value": delta, "ci_low": delta_low, "ci_high": delta_high,
                           "n": SIMULATIONS},
            "replay": {
                "probability": replay.win_probability,
                "ci_low": replay.ci_low,
                "ci_high": replay.ci_high,
                "fixed_games": list(replay.games_fixed),
                "fixed_wins_a": replay.fixed_wins_a,
                "fixed_wins_b": replay.fixed_wins_b,
                "reserved_champions": [
                    {"game": game, "team": team, "champion": champion}
                    for game, team, _player, champion in replay.reserved_champions
                ],
                "n": SIMULATIONS,
                "disclaimer": replay.disclaimer,
            },
            "replay_greedy": {
                "probability": replay_greedy.win_probability,
                "ci_low": replay_greedy.ci_low,
                "ci_high": replay_greedy.ci_high,
                "fixed_games": list(replay_greedy.games_fixed),
                "n": SIMULATIONS,
            },
        },
    }


def _serialize_team_at_date(
    team_name: str,
    roster: pd.DataFrame,
    pools: pd.DataFrame,
) -> dict[str, Any]:
    comfort = comfort_set(
        pools,
        min_n=COMFORT_MIN_GAMES,
        top_share=COMFORT_TOP_SHARE,
    )
    comfort_by_player = {
        str(player_id): frozenset(group["champion"].astype(str))
        for player_id, group in comfort.groupby("player_id", sort=False)
    }
    players = []
    for row in roster.drop_duplicates("player_id").itertuples(index=False):
        player_id = str(row.player_id)
        player_pools = pools.loc[pools["player_id"].astype(str).eq(player_id)].sort_values(
            ["p_shrunk", "n", "champion"],
            ascending=[False, False, True],
            kind="stable",
        )
        entries = []
        for pick in player_pools.itertuples(index=False):
            rate = float(pick.p_shrunk)
            entries.append(
                {
                    "champion": str(pick.champion),
                    "n": int(pick.n),
                    "p_shrunk": rate,
                    "p_low": float(pick.p_low) if pd.notna(pick.p_low) else rate,
                    "p_high": float(pick.p_high) if pd.notna(pick.p_high) else rate,
                }
            )
        players.append(
            {
                "player_id": player_id,
                "name": _safe_player_name(getattr(row, "player_name", None), len(players) + 1),
                "role": str(getattr(row, "position", "Player")),
                "pool": entries,
                "comfort_champions": sorted(comfort_by_player.get(player_id, frozenset())),
            }
        )
    return {"name": team_name, "players": players}


def _safe_player_name(value: Any, position: int) -> str:
    if value is None or pd.isna(value):
        return f"Player {position}"
    name = str(value).strip()
    if not name or name.startswith("oe:player:"):
        return f"Player {position}"
    return name


def _full_summary() -> dict[str, Any]:
    paths = get_paths()
    processed = Path(paths.processed) / "oe"
    games_path = processed / "oe_games.parquet"
    picks_path = processed / "oe_picks.parquet"
    model_path = ROOT / "models" / "win_model.joblib"
    required = (games_path, picks_path, model_path, ROOT / "fixtures" / "sim_summary.json")
    absent = [path.name for path in required if not path.is_file()]
    if absent:
        raise FileNotFoundError(
            f"Full summary inputs missing: {', '.join(absent)}. Run the existing P01, P06, and P07 scripts first."
        )

    simulator_helpers = runpy.run_path(str(ROOT / "scripts" / "precompute_sim.py"))
    find_test_scenario = simulator_helpers["_find_test_scenario"]
    default_side_schedule = simulator_helpers["DEFAULT_SIDE_SCHEDULE"]

    games = pd.read_parquet(games_path)
    picks = pd.read_parquet(picks_path)
    games["date"] = pd.to_datetime(games["date"], errors="coerce")
    picks["date"] = pd.to_datetime(picks["date"], errors="coerce")
    elo = compute_elo_features(games)
    series_id, config, series_games = find_test_scenario(
        games, picks, elo, default_side_schedule, 0.1
    )
    config = replace(config, model=joblib.load(model_path))
    series_games = series_games.sort_values("game_number", kind="stable")
    first = series_games.iloc[0]
    first_picks = picks.loc[picks["gameid"].astype(str).eq(str(first["gameid"]))].copy()
    first_date = pd.Timestamp(first["date"]).normalize()
    earlier_dates = sorted(
        pd.Timestamp(value)
        for value in games.loc[games["date"].lt(first_date), "date"].dropna().dt.normalize().unique()
    )
    candidate_dates = earlier_dates[-5:] + [first_date]
    roster_by_team = {
        config.team_a.name: first_picks.loc[first_picks["team"].astype(str).eq(config.team_a.name)],
        config.team_b.name: first_picks.loc[first_picks["team"].astype(str).eq(config.team_b.name)],
    }
    snapshots = {}
    for cutoff in candidate_dates:
        historical_pools = build_player_pools(picks, as_of_date=cutoff)
        snapshots[cutoff.date().isoformat()] = {
            "teams": [
                _serialize_team_at_date(team_name, roster, historical_pools)
                for team_name, roster in roster_by_team.items()
            ]
        }
    available_dates = list(snapshots)
    summary_teams = snapshots[available_dates[-1]]["teams"]
    history = []
    for game in series_games.itertuples(index=False):
        game_picks = picks.loc[picks["gameid"].astype(str).eq(str(game.gameid))].copy()
        game_picks["side"] = game_picks["side"].astype("string").str.strip().str.title()
        if "position" in game_picks:
            game_picks = game_picks.sort_values("position", kind="stable")
        side_picks = {
            "Blue": game_picks.loc[game_picks["side"].eq("Blue"), "champion"].astype(str).tolist(),
            "Red": game_picks.loc[game_picks["side"].eq("Red"), "champion"].astype(str).tolist(),
        }
        if len(side_picks["Blue"]) != 5 or len(side_picks["Red"]) != 5:
            raise ValueError(f"Game {game.gameid} does not have five picks per side")
        history.append(
            {
                "game_number": int(game.game_number),
                "winner_side": "Blue" if str(game.winner_team) == str(game.blue_team) else "Red",
                "picks": side_picks,
            }
        )

    from gamefive.sim.series import GameContext, _feature_row

    picks_a = dict(zip(
        first_picks.loc[first_picks["team"].astype(str).eq(config.team_a.name), "player_id"].astype(str),
        first_picks.loc[first_picks["team"].astype(str).eq(config.team_a.name), "champion"].astype(str),
        strict=True,
    ))
    picks_b = dict(zip(
        first_picks.loc[first_picks["team"].astype(str).eq(config.team_b.name), "player_id"].astype(str),
        first_picks.loc[first_picks["team"].astype(str).eq(config.team_b.name), "champion"].astype(str),
        strict=True,
    ))
    row = _feature_row(
        config.team_a,
        config.team_b,
        picks_a,
        picks_b,
        GameContext(config, 1, "Blue", config.team_strength_diff, frozenset(), 0, 0),
        "Blue",
    )
    model = config.model
    probability = float(model.predict_proba(row)[0])
    contributions = [
        {"feature": feature, "value": value, "n": 1}
        for feature, value in explain(model, row)[:8]
    ]

    curve_pattern = re.compile(r"^\|\s*(\d+)\s*\|\s*Total\s*\|\s*([\d.]+)%\s*\|\s*(\d+)\s*\|")
    curve = []
    findings_path = ROOT / "reports" / "depletion_findings.md"
    if findings_path.is_file():
        for line in findings_path.read_text(encoding="utf-8").splitlines():
            match = curve_pattern.match(line)
            if match:
                game_number, share, count = match.groups()
                curve.append(
                    {"game_number": int(game_number), "blocked_share": float(share) / 100,
                     "ci_low": None, "ci_high": None, "n": int(count)}
                )
    sim_path = ROOT / "fixtures" / "sim_summary.json"
    sim = json.loads(sim_path.read_text(encoding="utf-8"))
    n = int(sim["simulations_per_policy"])
    replay_champions = []
    report_path = ROOT / "reports" / "sim_report.md"
    if report_path.is_file():
        for line in report_path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"- Game (\d+): ([^,]+), [^:]+: `([^`]+)`", line)
            if match:
                replay_champions.append(
                    {"game": int(match.group(1)), "team": match.group(2), "champion": match.group(3)}
                )

    return {
        "schema_version": 1,
        "source": "Oracle's Elixir local full mode (private summary)",
        "synthetic": False,
        "as_of_date": pd.Timestamp(first["date"]).date().isoformat(),
        "available_dates": available_dates,
        "snapshots": snapshots,
        "series_id": str(series_id),
        "teams": summary_teams,
        "history": history,
        "draft_lab": {
            "team_a": config.team_a.name,
            "team_b": config.team_b.name,
            "game_number": 1,
            "probability_a": probability,
            "sample_size": 1,
            "model_label": "P06 calibrated logistic model; one selected matchup",
            "contributions": contributions,
        },
        "series_sim": {
            "simulations_per_policy": n,
            "tuning_warning": "Tuning used a single series and the objective was flat; the selected values are not informative.",
            "depletion_curve": curve,
            "greedy": {"probability": sim["greedy_win_probability"],
                       "ci_low": sim["greedy_ci_95"][0], "ci_high": sim["greedy_ci_95"][1], "n": n},
            "reserve": {"probability": sim["reserve_win_probability"],
                        "ci_low": sim["reserve_ci_95"][0], "ci_high": sim["reserve_ci_95"][1], "n": n},
            "difference": {"value": sim["reserve_minus_greedy"],
                           "ci_low": sim["difference_ci_95"][0],
                           "ci_high": sim["difference_ci_95"][1], "n": n},
            "replay": {
                "probability": sim["replay_series_win_probability"],
                "ci_low": sim["replay_ci_95"][0], "ci_high": sim["replay_ci_95"][1],
                "fixed_games": sim["replay_fixed_games"], "fixed_wins_a": None,
                "fixed_wins_b": None, "reserved_champions": replay_champions, "n": n,
                "disclaimer": "Scenario analysis. The real opponent would have adapted differently.",
            },
            "replay_greedy": {
                "probability": sim["replay_greedy_win_probability"],
                "ci_low": sim["replay_greedy_ci_95"][0],
                "ci_high": sim["replay_greedy_ci_95"][1],
                "fixed_games": sim["replay_fixed_games"],
                "n": n,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute a small synthetic or local full UI summary.")
    parser.add_argument("--full", action="store_true", help="Use local processed Oracle's Elixir artifacts.")
    args = parser.parse_args()
    output = FULL_PATH if args.full else DEMO_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = _full_summary() if args.full else _demo_summary()
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Summary written: {output}")
    print(f"Source: {summary['source']}; synthetic={summary['synthetic']}")


if __name__ == "__main__":
    main()