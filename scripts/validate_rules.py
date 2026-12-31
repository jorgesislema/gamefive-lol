import sys
from pathlib import Path

import pandas as pd

from gamefive.config import get_paths
from gamefive.rules.fearless import CorpusReport, validate_corpus


def build_report(report: CorpusReport) -> str:
    grid_series_with_violations = sorted(
        {violation.series_id for violation in report.grid_violations}
    )
    lines = [
        "# Fearless rule validation",
        "",
        "## GRID replay",
        "",
        f"- Series reviewed: {report.grid_series_reviewed}",
        f"- Draft actions reviewed: {report.grid_actions_reviewed}",
        f"- Rule/order violations: {len(report.grid_violations)}",
        f"- Series with violations: {len(grid_series_with_violations)}",
        f"- Incomplete games (missing events): {len(report.grid_incomplete_games)}",
        "",
        "### Violations",
    ]
    if report.grid_violations:
        lines.extend(
            f"- Series {violation.series_id}, game {violation.game_number}, "
            f"step {violation.step}, action {violation.action or 'unknown'}, "
            f"event {violation.event_id or 'unknown'}: {violation.reason}"
            for violation in report.grid_violations
        )
    else:
        lines.append("- None")

    lines.extend(["", "### Incomplete games"])
    if report.grid_incomplete_games:
        lines.extend(
            f"- Series {game['series_id']}, game {game['game_number']}: "
            f"missing steps {game['missing_steps']}"
            for game in report.grid_incomplete_games
        )
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            "## Oracle's Elixir Fearless check",
            "",
            f"- Series reviewed: {report.oe_series_reviewed}",
            f"- Picks reviewed: {report.oe_picks_reviewed}",
            f"- Fearless-like series: {report.oe_fearless_series}",
            (
                f"- Series not Fearless (reported, not treated as engine errors): "
                f"{len(report.oe_not_fearless)}"
            ),
            f"- Fearless violations: {len(report.oe_violations)}",
            "",
            "### Series not Fearless",
        ]
    )
    lines.extend(f"- {series_id}" for series_id in report.oe_not_fearless)
    if not report.oe_not_fearless:
        lines.append("- None")
    lines.extend(
        [
            "",
            (
                "GRID events without a unique `games.csv` game ID were excluded by P02 and are "
                "listed in the ignored `reports/grid_quality.md`. First-pick side is inferred per "
                "series for replay; this is a data-alignment choice, not a claim about tournament rules."
            ),
            "",
            "This report uses local GRID data. Do not commit or share it until GRID terms are verified.",
            "",
        ]
    )
    return "\n".join(lines)


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Data folder not found: {path}. See DATA_NOTICE.md.")
    return pd.read_parquet(path)


def main() -> None:
    paths = get_paths()
    grid_actions = _read_parquet(Path(paths.processed) / "grid" / "grid_draft_actions.parquet")
    oe_picks = _read_parquet(Path(paths.processed) / "oe" / "oe_picks.parquet")
    report = build_report(validate_corpus(grid_actions, oe_picks))
    report_path = Path(paths.reports) / "rules_validation.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    print(report, end="")


if __name__ == "__main__":
    main()