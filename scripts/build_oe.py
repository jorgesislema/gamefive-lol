from pathlib import Path

from gamefive.config import get_paths
from gamefive.etl.oe import build_all, build_quality_report, write_tables


def main() -> None:
    paths = get_paths()
    tables = build_all(paths)
    write_tables(tables, paths)
    report = build_quality_report(tables)
    report_path = Path(paths.reports) / "oe_quality.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()