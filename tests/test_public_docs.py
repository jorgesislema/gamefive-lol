import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_local_links_point_to_existing_files() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", readme)
    local_links = [link for link in links if not link.startswith(("http://", "https://", "#"))]

    assert local_links
    missing = [
        link
        for link in local_links
        if not (ROOT / link.split("#", maxsplit=1)[0]).is_file()
    ]
    assert not missing, missing


def test_every_published_readme_result_number_is_in_its_source_report() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    result_section = readme.split("## Evidence-based results", maxsplit=1)[1].split(
        "The separate 2025 GRID analysis", maxsplit=1
    )[0]
    bullets = [f"- {part}" for part in result_section.split("\n- ") if part.strip()]
    reports = [
        ROOT / "reports" / "depletion_public_summary.md",
        ROOT / "reports" / "model_report.md",
        ROOT / "reports" / "sim_report.md",
    ]
    assert len(bullets) == len(reports)

    for bullet, report_path in zip(bullets, reports, strict=True):
        report = report_path.read_text(encoding="utf-8")
        values = re.findall(r"(?<![\w-])-?\d+(?:,\d{3})*(?:\.\d+)?%?", bullet)
        assert report_path.is_file()
        for value in values:
            assert value in report


def test_readme_and_public_oe_summary_do_not_contain_grid_metrics() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    public_report = (ROOT / "reports" / "depletion_public_summary.md").read_text(encoding="utf-8")

    assert "23.9%" not in readme + public_report
    assert "32.7%" not in readme + public_report
    assert "728" not in readme + public_report