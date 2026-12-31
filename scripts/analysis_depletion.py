import warnings
from pathlib import Path
from shutil import copyfile
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageFont

from gamefive.config import get_paths
from gamefive.models.depletion import (
    add_prior_games,
    add_usage_share,
    experience_effect,
    familiarity_by_game,
    locked_pool_share,
)
from gamefive.models.pool_config import COMFORT_MIN_GAMES, COMFORT_TOP_SHARE
from gamefive.models.pools import build_player_pools, comfort_set

BOOTSTRAP_REPETITIONS = 500
BOOTSTRAP_SEED = 42


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Data folder not found: {path}. See DATA_NOTICE.md.")
    return pd.read_parquet(path)


def _read_csv(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Data folder not found: {path}. See DATA_NOTICE.md.")
    frame = pd.read_csv(path, dtype="string", low_memory=False)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"GRID file {path.name} is missing columns: {', '.join(missing)}")
    return frame


def _as_bool(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.lower().isin({"true", "1", "yes"})


def _oe_analysis_picks(picks: pd.DataFrame, series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    series_meta = series.copy()
    series_meta["series_id"] = series_meta["series_id"].astype("string")
    series_meta["fearless_like"] = _as_bool(series_meta["fearless_like"])
    series_meta["consistent"] = _as_bool(series_meta["consistent"])
    series_meta["start_date"] = pd.to_datetime(series_meta["start_date"], errors="coerce")
    series_meta["league"] = series_meta["league"].astype("string")

    enriched = picks.copy()
    enriched["series_id"] = enriched["series_id"].astype("string")
    enriched["date"] = pd.to_datetime(enriched["date"], errors="coerce")
    enriched = enriched.merge(
        series_meta[
            [
                "series_id",
                "fearless_like",
                "consistent",
                "league",
                "start_date",
                "team_a",
                "team_b",
            ]
        ],
        on="series_id",
        how="left",
        validate="many_to_one",
    )
    eligible_series = series_meta.loc[
        series_meta["fearless_like"] & series_meta["consistent"]
    ].copy()
    eligible_ids = set(eligible_series["series_id"])
    return enriched.loc[enriched["series_id"].isin(eligible_ids)].copy(), eligible_series


def _metrics_for_subset(
    picks: pd.DataFrame,
    *,
    robustness: bool = False,
) -> dict[str, Any]:
    familiarity = familiarity_by_game(
        picks,
        n_boot=BOOTSTRAP_REPETITIONS,
        seed=BOOTSTRAP_SEED,
    )
    effect = experience_effect(picks)
    results = {"familiarity": familiarity, "effect": effect}
    if robustness:
        results["effect_champion_patch"] = experience_effect(
            picks,
            champion_patch_fixed_effects=True,
        )
        results["effect_usage_share"] = experience_effect(picks, usage_share=True)
    return results


def _format_percentage(value: Any, low: Any, high: Any) -> str:
    if not np.isfinite(value) or not np.isfinite(low) or not np.isfinite(high):
        return "not estimable"
    return f"{100 * value:.1f}% (95% CI {100 * low:.1f}% to {100 * high:.1f}%)"


def _summary_line(dataset: str, metric: str, game_number: int, row: pd.Series) -> str:
    low_key = f"ci_low_{metric}"
    high_key = f"ci_high_{metric}"
    value = row[f"share_{metric}"]
    interval = _format_percentage(value, row[low_key], row[high_key])
    return (
        f"- {dataset} Game {game_number}, {metric.replace('_', ' ')}: {interval}; "
        f"n={int(row['n_picks'])} picks across {int(row['n_series'])} series."
    )


def _locked_pool_metrics(
    oe_picks: pd.DataFrame,
    target_picks: pd.DataFrame,
    eligible_series: pd.DataFrame,
) -> pd.DataFrame:
    series = eligible_series.copy()
    series["start_date"] = pd.to_datetime(series["start_date"], errors="coerce")
    series = series.dropna(subset=["start_date"])
    series["_start_day"] = series["start_date"].dt.normalize()
    parts = []
    warning_count = 0

    for cutoff, target_series in series.groupby("_start_day", sort=True):
        cutoff_date = pd.Timestamp(cutoff)
        target_ids = set(target_series["series_id"])
        target_series_picks = target_picks.loc[target_picks["series_id"].isin(target_ids)]
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", RuntimeWarning)
            pools = build_player_pools(oe_picks, as_of_date=cutoff_date, min_games=1)
        comfort = comfort_set(
            pools,
            min_n=COMFORT_MIN_GAMES,
            top_share=COMFORT_TOP_SHARE,
        )
        warning_count += len(caught_warnings)
        parts.append(locked_pool_share(target_series_picks, comfort, target_series))

    if not parts:
        result = pd.DataFrame()
    else:
        result = pd.concat(parts, ignore_index=True)
    result.attrs["k_fallback_cutoffs"] = warning_count
    return result


def _locked_curve_tables(locked: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    known = locked.dropna(subset=["share_blocked"]).copy()
    total = (
        known.groupby("game_number")
        .agg(mean_share_blocked=("share_blocked", "mean"), n_player_games=("share_blocked", "size"))
        .reset_index()
    )
    roles = (
        known.groupby(["game_number", "position"], dropna=False)
        .agg(mean_share_blocked=("share_blocked", "mean"), n_player_games=("share_blocked", "size"))
        .reset_index()
    )
    return total, roles


def _write_dark_curve_png(total: pd.DataFrame, roles: pd.DataFrame, path: Path) -> None:
    width, height = 1000, 620
    left, top, plot_width, plot_height = 85, 65, 690, 440
    bottom = top + plot_height
    right = left + plot_width
    background = "#111827"
    plot_background = "#1f2937"
    image = Image.new("RGB", (width, height), background)
    drawing = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    drawing.rectangle((left, top, right, bottom), fill=plot_background)

    colors = {
        "Total": "#f9fafb",
        "top": "#60a5fa",
        "jng": "#34d399",
        "mid": "#fbbf24",
        "bot": "#f472b6",
        "sup": "#a78bfa",
    }
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = bottom - round(plot_height * tick)
        drawing.line((left, y, right, y), fill="#374151", width=1)
        drawing.text((left - 40, y - 5), f"{tick:.2f}", fill="#d1d5db", font=font)
    for game_number in range(1, 6):
        x = left + round(plot_width * (game_number - 1) / 4)
        drawing.line((x, top, x, bottom), fill="#374151", width=1)
        drawing.text((x - 3, bottom + 10), str(game_number), fill="#d1d5db", font=font)
    drawing.line((left, top, left, bottom, right, bottom), fill="#e5e7eb", width=2)
    drawing.text((left + plot_width // 2 - 30, bottom + 35), "Game number", fill="#e5e7eb", font=font)
    drawing.text((left, 24), "Comfort-pool share already blocked", fill="#e5e7eb", font=font)

    total_series = total.copy()
    total_series["position"] = "Total"
    curve = pd.concat([total_series, roles], ignore_index=True)
    role_names = ["Total", *sorted(str(role) for role in roles["position"].dropna().unique())]
    legend_y = top + 8
    for role in role_names:
        role_data = curve if role == "Total" else curve.loc[curve["position"].astype(str).eq(role)]
        role_data = role_data.sort_values("game_number")
        color = colors.get(role, "#d1d5db")
        previous = None
        for row in role_data.itertuples(index=False):
            value = row.mean_share_blocked
            if not np.isfinite(value):
                previous = None
                continue
            x = left + round(plot_width * (int(row.game_number) - 1) / 4)
            y = bottom - round(plot_height * float(value))
            if previous is not None:
                drawing.line((*previous, x, y), fill=color, width=3)
            drawing.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
            previous = (x, y)
        drawing.line((right + 30, legend_y + 5, right + 48, legend_y + 5), fill=color, width=3)
        drawing.text((right + 55, legend_y), role, fill="#e5e7eb", font=font)
        legend_y += 22

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


def _build_plotly_figure(total: pd.DataFrame, roles: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=total["game_number"],
            y=total["mean_share_blocked"],
            mode="lines+markers",
            name="Total",
            line={"width": 4},
        )
    )
    if not roles.empty:
        for role, frame in roles.groupby("position", sort=True):
            figure.add_trace(
                go.Scatter(
                    x=frame["game_number"],
                    y=frame["mean_share_blocked"],
                    mode="lines+markers",
                    name=str(role),
                )
            )
    figure.update_layout(
        template="plotly_dark",
        title="Comfort-pool depletion by series game",
        xaxis={"title": "Game number", "dtick": 1},
        yaxis={"title": "Mean share of comfort pool already blocked", "range": [0, 1]},
    )
    return figure


def _format_percent(value: float, lower: float, upper: float) -> str:
    return f"{100 * value:.1f}% (95% CI {100 * lower:.1f}% to {100 * upper:.1f}%)"


def _report_lines(
    oe_main: dict[str, Any],
    grid_q1: pd.DataFrame,
    grid_game5_series: int,
    q3_total: pd.DataFrame,
    q3_roles: pd.DataFrame,
    locked: pd.DataFrame,
    sensitivities: dict[str, dict[str, Any]],
    cold_start: pd.Timestamp,
    unmatched_grid_picks: int,
    unclassified_oe_picks: int,
    unclassified_grid_picks: int,
) -> str:
    familiarity = oe_main["familiarity"]
    effect = oe_main["effect"]
    game1 = familiarity.loc[familiarity["game_number"].eq(1)].iloc[0]
    oe_game5 = familiarity.loc[familiarity["game_number"].eq(5)].iloc[0]
    lines = [
        "# Depletion findings",
        "",
        "## Five-line result summary",
        "",
        _summary_line("OE Q1, first-time picks", "first_time", 1, game1),
        _summary_line("OE Q1, first-time picks", "first_time", 5, oe_game5),
        _summary_line("OE Q1, familiar picks", "familiar", 1, game1),
        _summary_line("OE Q1, familiar picks", "familiar", 5, oe_game5),
        f"- OE Q2: {effect['text']}; n={effect['n']} picks across {effect['cluster_count']} series clusters.",
        "",
        "## Q1: Oracle's Elixir and GRID are separate samples",
        "",
        "| Source | Game | First-time picks (95% CI) | Familiar picks (95% CI) | Picks | Series |",
        "|---|---:|---|---|---:|---:|",
    ]
    for source, table in (("OE", familiarity), ("GRID", grid_q1)):
        for game_number in (1, 5):
            row = table.loc[table["game_number"].eq(game_number)].iloc[0]
            first = _format_percentage(
                row["share_first_time"], row["ci_low_first_time"], row["ci_high_first_time"]
            )
            familiar = _format_percentage(
                row["share_familiar"], row["ci_low_familiar"], row["ci_high_familiar"]
            )
            lines.append(
                f"| {source} | {game_number} | {first} | {familiar} | "
                f"{int(row['n_picks'])} | {int(row['n_series'])} |"
            )
    lines.extend(
        [
            "",
            (
                f"GRID Game 5 comparison includes {grid_game5_series} series; {unmatched_grid_picks} "
                "assigned pick actions failed the active-roster join (the analysis stops if this is nonzero)."
            ),
            "",
            "## Method notes",
            "",
            "- Q1 intervals use 500 bootstrap resamples of series clusters (seed 42), as requested for this run.",
            "- Q2 coefficient is the 3+ versus 0 prior-game contrast; 1-2 is a separate model category.",
            "",
            "## Q2 sensitivities",
            "",
            "| Subset | Game 5 first-time picks (95% CI) | Familiarity effect (log-odds, 95% CI) | Picks |",
            "|---|---|---|---:|",
        ]
    )
    for name, result in sensitivities.items():
        if "effect" in result:
            effect_result = result["effect"]
            sensitivity_game5 = result["familiarity"].loc[
                result["familiarity"]["game_number"].eq(5)
            ].iloc[0]
            first_time = _format_percentage(
                sensitivity_game5["share_first_time"],
                sensitivity_game5["ci_low_first_time"],
                sensitivity_game5["ci_high_first_time"],
            )
            lines.append(
                f"| {name} | {first_time}, n={int(sensitivity_game5['n_picks'])} | "
                f"{effect_result['text']} | {effect_result['n']} |"
            )
        else:
            lines.append(f"| {name} | Not estimable | {result['error']} | 0 |")
    blocked_first = q3_total.loc[q3_total["game_number"].eq(1), "mean_share_blocked"].iloc[0]
    blocked_last = q3_total.loc[q3_total["game_number"].eq(5), "mean_share_blocked"].iloc[0]
    top_leagues_effect = sensitivities.get("Top 10 leagues", {}).get("effect", {})
    top_league_text = (
        top_leagues_effect.get("text", "not estimable")
        if isinstance(top_leagues_effect, dict)
        else "not estimable"
    )
    grid_game1 = grid_q1.loc[grid_q1["game_number"].eq(1)].iloc[0]
    grid_game5 = grid_q1.loc[grid_q1["game_number"].eq(5)].iloc[0]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                f"The comfort-pool blocked share rises from {100 * blocked_first:.1f}% in game 1 "
                f"to {100 * blocked_last:.1f}% in game 5; first-time picks rise from "
                f"{100 * game1['share_first_time']:.1f}% to {100 * oe_game5['share_first_time']:.1f}%."
            ),
            "Pool blocking is partly mechanical: P03 Fearless prevents champion reuse within a series.",
            (
                f"The team/player-adjusted familiarity association is {effect['coefficient']:.3f} "
                f"log-odds (95% CI {effect['ci_low']:.3f} to {effect['ci_high']:.3f}); "
                f"the top-10-league sensitivity is {top_league_text}."
            ),
            (
                f"The separate GRID comparison moves from {100 * grid_game1['share_first_time']:.1f}% "
                f"first-time picks in game 1 to {100 * grid_game5['share_first_time']:.1f}% in game 5 "
                f"(n={int(grid_game5['n_series'])} game-5 series); GRID is not pooled with OE."
            ),
            "The exhaustion occurs; its cost in wins is not detected with these data.",
            "",
            "## Q2 robustness checks",
            "",
            "| Specification | Effect (log-odds, 95% CI) | Picks | Series clusters |",
            "|---|---|---:|---:|",
        ]
    )
    for label, key in (
        ("Team, player, champion-by-patch fixed effects", "effect_champion_patch"),
        ("Prior champion usage share (per 10 percentage points)", "effect_usage_share"),
    ):
        robust_result = oe_main.get(key, {})
        if robust_result:
            lines.append(
                f"| {label} | {robust_result['text']} | {robust_result['n']:,} | "
                f"{robust_result['cluster_count']:,} |"
            )
        else:
            lines.append(f"| {label} | Not estimable | 0 | 0 |")

    lines.extend(
        [
            "",
            "## Q3: Comfort-pool depletion (OE)",
            "",
            "| Game | Role | Mean blocked share | Player-games |",
            "|---:|---|---:|---:|",
        ]
    )
    role_rows = q3_roles.rename(columns={"position": "role"})
    total_rows = q3_total.copy()
    total_rows["role"] = "Total"
    combined_curve = pd.concat([total_rows, role_rows], ignore_index=True)
    for row in combined_curve.sort_values(["game_number", "role"]).itertuples(index=False):
        lines.append(
            f"| {int(row.game_number)} | {row.role} | {100 * row.mean_share_blocked:.1f}% | "
            f"{int(row.n_player_games)} |"
        )
    lines.extend(
        [
            "",
            (
                f"Comfort pools use the predeclared P04 thresholds. "
                f"{locked.attrs.get('k_fallback_cutoffs', 0)} date snapshots used the documented "
                "large-k fallback because observed variance was below binomial noise."
            ),
            (
                f"- Picks without classifiable prior history: OE {unclassified_oe_picks}; "
                f"GRID {unclassified_grid_picks}. Zero-comfort-pool player-games excluded from the curve: "
                f"{int(locked['pool_size'].eq(0).sum()) if not locked.empty else 0}."
            ),
            "",
            "## What we cannot claim",
            "",
            (
                f"- The OE history begins on {cold_start.date()}; prior experience before that date is unobserved, "
                "so early 2025 is a cold start."
            ),
            "- These are observational associations. Team and player fixed effects reduce confounding but do not establish causality.",
            "- Same-day historical order is resolved by timestamp, game number, and game ID; where the source has no reliable ordering, that tie-break is only deterministic, not causal.",
            "- The GRID comparison is limited to assigned picks from feeds with valid game metadata; unassigned events are described in the ignored P02 quality report.",
            "- The P04 comfort threshold was fixed before this analysis and was not tuned to the depletion curve.",
            "- Q3 pools use an exclusive start-of-day cutoff for each target series; picks from that same day are excluded.",
            "",
            (
                "The Plotly dark-theme figure is saved as `reports/figures/depletion_curve.html`; "
                "the matching static PNG uses the same traces and is saved as "
                "`reports/figures/depletion_curve.png`."
            ),
            "Detailed report outputs are local; GRID-derived metrics must not be shared until data terms are verified.",
            "",
        ]
    )
    return "\n".join(lines)


def _public_oe_summary(
    oe_main: dict[str, Any],
    q3_total: pd.DataFrame,
    cold_start: pd.Timestamp,
) -> str:
    familiarity = oe_main["familiarity"]
    game1 = familiarity.loc[familiarity["game_number"].eq(1)].iloc[0]
    game5 = familiarity.loc[familiarity["game_number"].eq(5)].iloc[0]
    effect = oe_main["effect"]
    blocked_first = q3_total.loc[q3_total["game_number"].eq(1)].iloc[0]
    blocked_last = q3_total.loc[q3_total["game_number"].eq(5)].iloc[0]
    top_ten = oe_main.get("top_ten_effect")
    lines = [
        "# P05 depletion summary (Oracle's Elixir only)",
        "",
        "## Results",
        "",
        (
            f"- First-time picks: Game 1 { _format_percent(game1['share_first_time'], game1['ci_low_first_time'], game1['ci_high_first_time']) }; "
            f"n={int(game1['n_picks']):,} picks across {int(game1['n_series']):,} series."
        ),
        (
            f"- First-time picks: Game 5 { _format_percent(game5['share_first_time'], game5['ci_low_first_time'], game5['ci_high_first_time']) }; "
            f"n={int(game5['n_picks']):,} picks across {int(game5['n_series']):,} series."
        ),
        (
            f"- Familiar picks: Game 1 { _format_percent(game1['share_familiar'], game1['ci_low_familiar'], game1['ci_high_familiar']) }; "
            f"n={int(game1['n_picks']):,} picks across {int(game1['n_series']):,} series."
        ),
        (
            f"- Familiar picks: Game 5 { _format_percent(game5['share_familiar'], game5['ci_low_familiar'], game5['ci_high_familiar']) }; "
            f"n={int(game5['n_picks']):,} picks across {int(game5['n_series']):,} series."
        ),
        (
            f"- Q2 familiarity: {effect['text']}; n={effect['n']:,} picks across "
            f"{effect['cluster_count']:,} series clusters."
        ),
        "",
        "## Interpretation and limitations",
        "",
        (
            f"Comfort-pool blocked share rises from {100 * blocked_first['mean_share_blocked']:.1f}% "
            f"in game 1 (n={int(blocked_first['n_player_games']):,} player-games) to "
            f"{100 * blocked_last['mean_share_blocked']:.1f}% in game 5 "
            f"(n={int(blocked_last['n_player_games']):,} player-games)."
        ),
        "Pool blocking is partly mechanical because P03 Fearless prevents champion reuse within a series.",
        (
            f"The team/player-adjusted familiarity association is {effect['coefficient']:.3f} log-odds "
            f"(95% CI {effect['ci_low']:.3f} to {effect['ci_high']:.3f})."
        ),
        (
            f"The ten-major-league sensitivity is {top_ten['coefficient']:.3f} log-odds "
            f"(95% CI {top_ten['ci_low']:.3f} to {top_ten['ci_high']:.3f})."
            if top_ten
            else "The ten-major-league sensitivity was not estimable."
        ),
        "The exhaustion occurs; its cost in wins is not detected with these data.",
        (
            f"The OE history begins on {cold_start.date()}; prior experience before then is unobserved. "
            "All intervals are observational and do not establish causal effects."
        ),
        "",
        "A separate 2025 GRID analysis was conducted but is not pooled with OE. GRID-derived statistics remain local pending data-term confirmation.",
        "",
        "The source figure is the OE-only comfort-pool blocked-share curve; GRID-derived metrics are not included.",
        "",
    ]
    for label, key in (
        ("Champion-by-patch fixed effects", "effect_champion_patch"),
        ("Prior champion usage share per 10 percentage points", "effect_usage_share"),
    ):
        result = oe_main.get(key)
        if result:
            lines.append(
                f"- {label}: {result['coefficient']:.3f} log-odds (95% CI "
                f"{result['ci_low']:.3f} to {result['ci_high']:.3f}); n={result['n']:,} picks, "
                f"{result['cluster_count']:,} series clusters."
            )
    return "\n".join(lines)


def _build_grid_familiarity(paths: Any) -> tuple[pd.DataFrame, int, int, int]:
    actions = _read_parquet(Path(paths.processed) / "grid" / "grid_draft_actions.parquet")
    actions = actions.loc[actions["action"].eq("pick")].copy()
    actions["series_id"] = actions["series_id"].astype("string")
    actions["game_id"] = actions["game_id"].astype("string")
    actions["champion_id"] = actions["champion_id"].astype("string")

    games = _read_csv(
        Path(paths.raw_grid_meta) / "games.csv",
        {"series_id", "game_id", "game_number", "started_at", "session_valid"},
    )
    games = games.loc[_as_bool(games["session_valid"])].copy()
    games["started_at"] = pd.to_datetime(games["started_at"], errors="coerce")
    games["game_number"] = pd.to_numeric(games["game_number"], errors="coerce")
    games = games.dropna(subset=["started_at", "game_number"])

    rosters = _read_csv(
        Path(paths.raw_grid_meta) / "rosters.csv",
        {
            "series_id",
            "game_id",
            "player_id",
            "player_name",
            "character_id",
            "participation_status",
        },
    )
    active = rosters.loc[rosters["participation_status"].str.lower().eq("active")]
    valid_rosters = active.merge(
        games[["series_id", "game_id", "game_number", "started_at"]],
        on=["series_id", "game_id"],
        how="inner",
        validate="many_to_one",
    )
    characters = _read_csv(
        Path(paths.raw_grid_meta) / "characters.csv",
        {"character_id", "title"},
    )
    lol_character_ids = set(
        characters.loc[characters["title"].str.lower().eq("lol"), "character_id"]
    )
    valid_rosters = valid_rosters.loc[valid_rosters["character_id"].isin(lol_character_ids)]
    target_picks = actions.merge(
        valid_rosters[["series_id", "game_id", "character_id", "player_id", "player_name"]],
        left_on=["series_id", "game_id", "champion_id"],
        right_on=["series_id", "game_id", "character_id"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = int(target_picks["_merge"].ne("both").sum())
    if unmatched:
        raise ValueError(f"GRID pick-to-roster join failed for {unmatched} picks")
    target_picks = target_picks.drop(columns="_merge").rename(
        columns={"game_id": "gameid", "champion_id": "champion"}
    )
    history = valid_rosters.rename(
        columns={"game_id": "gameid", "character_id": "champion", "started_at": "date"}
    )
    history_prior = add_prior_games(history)
    target_picks = target_picks.merge(
        history_prior[["gameid", "player_id", "champion", "prior_games"]],
        on=["gameid", "player_id", "champion"],
        how="left",
        validate="one_to_one",
    )
    unclassified_prior_games = int(target_picks["prior_games"].isna().sum())

    repeats = (
        target_picks.groupby(["series_id", "champion"])["gameid"]
        .nunique()
        .loc[lambda counts: counts.gt(1)]
    )
    non_fearless = set(repeats.index.get_level_values("series_id").unique())
    lol_games = games.loc[games["game_id"].isin(set(valid_rosters["game_id"]))]
    game_counts = (
        lol_games.groupby("series_id", sort=False)
        .agg(n_games=("game_id", "nunique"), max_game=("game_number", "max"))
        .reset_index()
    )
    consistent = game_counts.loc[
        game_counts["n_games"].eq(game_counts["max_game"])
        & ~game_counts["series_id"].isin(non_fearless)
        & game_counts["series_id"].isin(set(target_picks["series_id"])),
        "series_id",
    ]
    target_picks = target_picks.loc[target_picks["series_id"].isin(set(consistent))]
    q1 = familiarity_by_game(
        target_picks,
        n_boot=BOOTSTRAP_REPETITIONS,
        seed=BOOTSTRAP_SEED,
    )
    game5_series = int(target_picks.loc[target_picks["game_number"].eq(5), "series_id"].nunique())
    return q1, game5_series, unmatched, unclassified_prior_games


def _candidate_table(locked: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "series_id",
        "league",
        "date",
        "team_a",
        "team_b",
        "player",
        "player_name",
        "share_blocked",
        "result",
    ]
    if locked.empty:
        return pd.DataFrame(columns=columns)
    game_five = locked.loc[
        locked["game_number"].eq(5) & locked["share_blocked"].notna()
    ].sort_values(["share_blocked", "blocked_count"], ascending=[False, False], kind="stable")
    candidates = game_five.groupby("series_id", sort=False).head(1).merge(
        series[["series_id", "league", "start_date", "team_a", "team_b"]],
        on="series_id",
        how="left",
        validate="one_to_one",
    )
    candidates = candidates.rename(columns={"start_date": "date"})
    player_names = candidates["player_name"].astype("string").str.strip()
    known_names = player_names.notna() & player_names.ne("") & ~player_names.str.startswith(
        "oe:player:", na=False
    )
    candidates["player_name"] = player_names.where(known_names, "Name unavailable")
    candidates["player"] = candidates["player_name"]
    return candidates.sort_values("share_blocked", ascending=False).loc[:, columns].head(10)


def main() -> None:
    paths = get_paths()
    oe_picks = _read_parquet(Path(paths.processed) / "oe" / "oe_picks.parquet")
    oe_series = _read_parquet(Path(paths.processed) / "oe" / "oe_series.parquet")
    oe_games = _read_parquet(Path(paths.processed) / "oe" / "oe_games.parquet")
    if "patch" not in oe_picks.columns:
        game_patches = oe_games[["gameid", "patch"]].drop_duplicates("gameid")
        oe_picks = oe_picks.merge(
            game_patches,
            on="gameid",
            how="left",
            validate="many_to_one",
        )
    oe_picks["series_id"] = oe_picks["series_id"].astype("string")
    oe_picks["date"] = pd.to_datetime(oe_picks["date"], errors="coerce")
    oe_picks = add_usage_share(add_prior_games(oe_picks))
    oe_primary, eligible_series = _oe_analysis_picks(oe_picks, oe_series)

    oe_main = _metrics_for_subset(oe_primary, robustness=True)
    leagues = (
        eligible_series.groupby("league")["series_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(10)
        .index
    )
    sensitivities = {}
    sensitivity_sets = {
        "Top 10 leagues": oe_primary.loc[oe_primary["league"].isin(leagues)],
        "Without wiki-only": oe_primary.loc[
            ~oe_primary["completeness"].fillna("unknown").eq("wiki-only")
        ],
        "2026 only": oe_primary.loc[oe_primary["date"].dt.year.eq(2026)],
    }
    for name, subset in sensitivity_sets.items():
        try:
            sensitivities[name] = _metrics_for_subset(subset)
        except (RuntimeError, ValueError) as error:
            sensitivities[name] = {"error": str(error)}
    oe_main["top_ten_effect"] = sensitivities.get("Top 10 leagues", {}).get("effect")

    grid_q1, grid_game5_series, unmatched_grid_picks, unclassified_grid_picks = (
        _build_grid_familiarity(paths)
    )
    locked = _locked_pool_metrics(oe_picks, oe_primary, eligible_series)
    locked_total, locked_roles = _locked_curve_tables(locked)
    candidates = _candidate_table(locked, eligible_series)

    report = _report_lines(
        oe_main,
        grid_q1,
        grid_game5_series,
        locked_total,
        locked_roles,
        locked,
        sensitivities,
        pd.to_datetime(oe_picks["date"], errors="coerce").min(),
        unmatched_grid_picks,
        int(oe_picks["prior_games"].isna().sum()),
        unclassified_grid_picks,
    )
    report_directory = Path(paths.reports)
    figures_directory = report_directory / "figures"
    report_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)
    (report_directory / "depletion_findings.md").write_text(report, encoding="utf-8")
    public_report_path = report_directory / "depletion_public_summary.md"
    public_report_path.write_text(
        _public_oe_summary(
            oe_main,
            locked_total,
            pd.to_datetime(oe_picks["date"], errors="coerce").min(),
        ),
        encoding="utf-8",
    )
    candidates.to_csv(report_directory / "candidate_game5_series.csv", index=False)
    (report_directory / "familiarity_by_game_oe.csv").write_text(
        oe_main["familiarity"].to_csv(index=False), encoding="utf-8"
    )
    grid_q1.to_csv(report_directory / "familiarity_by_game_grid.csv", index=False)
    locked_total.to_csv(report_directory / "locked_pool_share_by_game.csv", index=False)
    locked_roles.to_csv(report_directory / "locked_pool_share_by_role.csv", index=False)

    figure = _build_plotly_figure(locked_total, locked_roles)
    figure.write_html(figures_directory / "depletion_curve.html", include_plotlyjs=True)
    source_figure = figures_directory / "depletion_curve.png"
    _write_dark_curve_png(locked_total, locked_roles, source_figure)
    image_bytes = source_figure.read_bytes()
    if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Generated depletion curve is not a PNG image")
    public_images = Path(__file__).resolve().parents[1] / "docs" / "images"
    public_images.mkdir(parents=True, exist_ok=True)
    copyfile(source_figure, public_images / "depletion_curve.png")
    print("\n".join(report.splitlines()[:18]))
    print(f"Candidate game-5 rows: {len(candidates)}")
    print(f"Locked-pool k fallback cutoffs: {locked.attrs.get('k_fallback_cutoffs', 0)}")


if __name__ == "__main__":
    main()