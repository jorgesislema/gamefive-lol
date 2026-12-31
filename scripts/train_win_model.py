import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageFont

from gamefive.config import get_paths
from gamefive.models.win_model import (
    BOOSTING_MIN_BRIER_IMPROVEMENT,
    ModelConfig,
    ModelReport,
    build_features,
    format_explanation,
    make_incremental_pool_builder,
    save_model,
    train_eval,
)


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Data folder not found: {path}. See DATA_NOTICE.md.")
    return pd.read_parquet(path)


def _build_markdown(report: ModelReport, features: pd.DataFrame) -> str:
    predictions = report.predictions
    test_games = predictions["gameid"].nunique()
    test_series_count = predictions["series_id"].nunique()
    test_start = predictions["date"].min().date()
    test_end = predictions["date"].max().date()
    patch_known_share = float(
        features.loc[features["series_id"].astype(str).isin(report.test_series), "patch_known"].mean()
    )
    lines = [
        "# Oracle's Elixir victory model",
        "",
        "## Evaluation design",
        "",
        (
            f"- Training cutoff: {report.train_end}; the last chronological 20% of pre-cutoff series "
            "were reserved for Platt calibration."
        ),
        (
            f"- Test: {test_start} through {test_end}; {test_games:,} games in "
            f"{test_series_count:,} whole series ({len(predictions):,} team-game rows)."
        ),
        (
            "- Series are grouped before temporal splitting; no series crosses train, calibration, "
            "and test. Series crossing the cutoff were excluded: "
            f"{len(report.boundary_series):,}."
        ),
        (
            "- Elo starts at 1,500 in each league and updates by K=20 only after a game's pre-game "
            "features are recorded. Comfort-pool snapshots use picks strictly before the start of "
            "the target game's calendar day, excluding all same-day picks."
        ),
        (
            f"- Test rows with a known patch: {patch_known_share:.1%}; missing patches use only the "
            "missingness indicator and an imputed category."
        ),
        "- Confidence intervals resample complete test series (500 replicates, seed 42).",
        "",
        "## Test metrics",
        "",
        "| Model | Metric | Estimate | 95% series-bootstrap interval | Series | Team-games |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in report.metrics.itertuples(index=False):
        interval = (
            f"{row.ci_low:.4f} to {row.ci_high:.4f}"
            if np.isfinite(row.ci_low) and np.isfinite(row.ci_high)
            else "not estimable"
        )
        estimate = f"{row.value:.4f}" if np.isfinite(row.value) else "not estimable"
        lines.append(
            f"| {row.model} | {row.metric} | {estimate} | {interval} | "
            f"{row.n_series:,} | {row.n_team_games:,} |"
        )

    brier_difference = report.paired_brier_difference
    difference = brier_difference["estimate"]
    lines.extend(["", "## Comparison with team strength", ""])
    interval_text = (
        f"{brier_difference['ci_low']:+.4f} to {brier_difference['ci_high']:+.4f}"
    )
    comparison = (
        f"Paired Brier difference (logistic - Elo-only): {difference:+.4f}; 95% "
        f"series-bootstrap interval {interval_text}; n={int(brier_difference['n_series']):,} series."
    )
    lines.append(comparison)
    if brier_difference["ci_low"] <= 0 <= brier_difference["ci_high"]:
        lines.append(
            "The paired interval includes zero; the logistic does not measurably improve the "
            "team-strength baseline on these data."
        )
    elif difference < 0:
        lines.append(
            "The paired interval is below zero, consistent with a lower Brier score for the logistic "
            "on this held-out sample; this is not a causal claim."
        )
    else:
        lines.append(
            "The paired interval is above zero, so the logistic has a worse Brier score than the "
            "team-strength baseline on this held-out sample."
        )
    if "hist_gradient_boosting" in report.models:
        lines.append(
            "HistGradientBoosting was retained because its calibrated validation Brier improved "
            f"on Elo-only by at least {BOOSTING_MIN_BRIER_IMPROVEMENT:.3f}."
        )
    else:
        lines.append(
            "HistGradientBoosting was not retained: it did not beat the Elo-only validation Brier "
            f"by the predeclared {BOOSTING_MIN_BRIER_IMPROVEMENT:.3f} margin."
        )

    lines.extend(
        [
            "",
            "## Main-model coefficients",
            "",
            (
                "Coefficients are for standardized numeric inputs and one-hot categorical terms; "
                "their sign is conditional association, not causal effect."
            ),
            "",
            "| Encoded feature | Coefficient |",
            "|---|---:|",
        ]
    )
    for row in report.feature_importance.head(20).itertuples(index=False):
        lines.append(f"| `{row.feature}` | {row.coefficient:+.4f} |")

    example = features.loc[
        features["series_id"].astype(str).isin(report.test_series)
    ].sort_values(["date", "gameid", "side"], kind="stable").head(1)
    explanation = format_explanation(report.models["logistic"], example)
    lines.extend(
        [
            "",
            "## Example explanation format",
            "",
            (
                "Each value is a coefficient × transformed-feature contribution on the linear "
                "predictor's log-odds scale, not a percentage-point change in win probability."
            ),
            "",
        ]
    )
    lines.extend(f"- {text}" for text in explanation[:5])
    lines.extend(
        [
            "",
            "## Limits",
            "",
            "- The test covers 2026 Oracle's Elixir games only; results are not transferable to GRID.",
            "- Match outcomes and draft choices are observational; coefficients are not causal effects.",
            (
                "- Missing patch rows remain in the evaluation with a missingness flag; patch categories "
                "are learned only from known patch values in the training data."
            ),
            (
                "- The model is calibrated on a held-out 2025 time segment. The 2026 test was not used "
                "for calibration, threshold selection, or model selection."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _calibration_points(actual: pd.Series, predicted: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    bins = pd.cut(predicted, bins=np.linspace(0, 1, 11), include_lowest=True, duplicates="drop")
    grouped = pd.DataFrame({"actual": actual, "predicted": predicted, "bin": bins}).groupby(
        "bin", observed=True
    )
    summary = grouped.agg(observed=("actual", "mean"), predicted=("predicted", "mean"))
    return summary["predicted"].to_numpy(), summary["observed"].to_numpy()


def _write_calibration_figures(report: ModelReport, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line={"dash": "dash"})
    )
    colors = ("#00d1b2", "#ff6b6b", "#4dabf7", "#ffd43b")
    for (model_name, column), color in zip(
        ((name, f"{name}_probability") for name in report.models), colors, strict=False
    ):
        x, y = _calibration_points(report.predictions["win"], report.predictions[column])
        figure.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines+markers",
                name=model_name,
                line={"color": color},
                marker={"size": 8},
            )
        )
    figure.update_layout(
        title="2026 test calibration by model",
        xaxis_title="Mean predicted win probability",
        yaxis_title="Observed win rate",
        template="plotly_dark",
        xaxis={"range": [0, 1]},
        yaxis={"range": [0, 1]},
    )
    figure.write_html(directory / "win_model_calibration.html", include_plotlyjs=True)

    width, height = 720, 600
    left, top, size = 90, 55, 460
    image = Image.new("RGB", (width, height), "#171923")
    drawing = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    drawing.line((left, top, left, top + size, left + size, top + size), fill="#d9e2f2", width=2)
    drawing.line((left, top + size, left + size, top), fill="#718096", width=1)
    drawing.text((left + size // 2 - 60, top + size + 38), "Predicted probability", fill="white", font=font)
    drawing.text((left, top - 25), "Observed win rate", fill="white", font=font)
    for model_name, column in ((name, f"{name}_probability") for name in report.models):
        x_values, y_values = _calibration_points(report.predictions["win"], report.predictions[column])
        color = colors[list(report.models).index(model_name) % len(colors)]
        points = [
            (left + round(float(x) * size), top + size - round(float(y) * size))
            for x, y in zip(x_values, y_values, strict=True)
        ]
        for point in points:
            drawing.ellipse((point[0] - 4, point[1] - 4, point[0] + 4, point[1] + 4), fill=color)
    image.save(directory / "win_model_calibration.png", format="PNG")


def _write_coefficient_figures(report: ModelReport, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    table = report.feature_importance.head(20).sort_values("coefficient", kind="stable")
    figure = go.Figure(
        go.Bar(
            x=table["coefficient"],
            y=table["feature"],
            orientation="h",
            marker_color=np.where(table["coefficient"] >= 0, "#00d1b2", "#ff6b6b"),
        )
    )
    figure.update_layout(
        title="Regularized logistic coefficients (standardized inputs)",
        xaxis_title="Coefficient",
        yaxis_title="Encoded feature",
        template="plotly_dark",
    )
    figure.write_html(directory / "win_model_coefficients.html", include_plotlyjs=True)

    width, row_height = 1000, 26
    height = max(440, 100 + len(table) * row_height)
    image = Image.new("RGB", (width, height), "#171923")
    drawing = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    zero_x = 720
    drawing.text((24, 20), "Logistic coefficient terms (standardized inputs)", fill="white", font=font)
    drawing.line((zero_x, 55, zero_x, height - 24), fill="#d9e2f2", width=1)
    maximum = max(float(table["coefficient"].abs().max()), 1e-9)
    scale = 300 / maximum
    for index, row in enumerate(table.itertuples(index=False)):
        y = 62 + index * row_height
        value = float(row.coefficient)
        endpoint = zero_x + round(value * scale)
        color = "#00d1b2" if value >= 0 else "#ff6b6b"
        drawing.text((24, y + 3), str(row.feature)[:70], fill="#e2e8f0", font=font)
        drawing.rectangle((min(zero_x, endpoint), y, max(zero_x, endpoint), y + 15), fill=color)
        drawing.text((840, y + 3), f"{value:+.3f}", fill="#e2e8f0", font=font)
    image.save(directory / "win_model_coefficients.png", format="PNG")


def main() -> None:
    paths = get_paths()
    oe_directory = Path(paths.processed) / "oe"
    games = _read_parquet(oe_directory / "oe_games.parquet")
    picks = _read_parquet(oe_directory / "oe_picks.parquet")
    incremental_pools = make_incremental_pool_builder(picks)
    pool_snapshot_count = 0

    def time_safe_pools(history: pd.DataFrame, *, as_of_date: pd.Timestamp) -> pd.DataFrame:
        nonlocal pool_snapshot_count
        pool_snapshot_count += 1
        if pool_snapshot_count % 50 == 0:
            print(f"Built {pool_snapshot_count:,} daily pool snapshots...", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return incremental_pools(history, as_of_date=as_of_date)

    time_safe_pools.incremental = True

    print("Building pre-game OE features (same-day picks are excluded from pool snapshots)...", flush=True)
    features = build_features(picks, games, time_safe_pools)
    print(f"Built {len(features):,} team-game rows from {features['gameid'].nunique():,} games.", flush=True)
    print("Training calibrated baselines and logistic model; evaluating on 2026 series...", flush=True)
    config = ModelConfig()
    report = train_eval(features, config)

    report_path = Path(paths.reports) / "model_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_build_markdown(report, features), encoding="utf-8")
    figures_directory = Path(paths.reports) / "figures"
    _write_calibration_figures(report, figures_directory)
    _write_coefficient_figures(report, figures_directory)
    model_path = Path("models") / "win_model.joblib"
    save_model(report.models["logistic"], model_path)

    print(f"Report: {report_path}")
    print(f"Calibration and coefficient figures: {figures_directory}")
    print(f"Local model (ignored by Git): {model_path}")
    print(report.metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()