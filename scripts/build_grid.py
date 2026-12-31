import argparse
from pathlib import Path

from gamefive.config import get_paths
from gamefive.etl.grid import (
    _checkpoint_path,
    build_draft_actions,
    build_grid_quality_report,
    write_grid_tables,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean GRID draft tables.")
    parser.add_argument("--limit", type=int, help="Process at most this many feed series.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from a local checkpoint if one exists.",
    )
    args = parser.parse_args()

    paths = get_paths()
    tables = build_draft_actions(paths, limit=args.limit, resume=args.resume)
    write_grid_tables(tables, paths)
    report = build_grid_quality_report(tables)
    report_path = Path(paths.reports) / "grid_quality.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    _checkpoint_path(paths).unlink(missing_ok=True)
    print(report, end="")


if __name__ == "__main__":
    main()