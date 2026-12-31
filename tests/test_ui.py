import ast
import json
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from gamefive.ui.data_access import load_summary

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "gamefive" / "ui" / "app.py"


def _summary() -> dict[str, object]:
    return {
        "schema_version": 1,
        "source": "synthetic demo data",
        "synthetic": True,
        "as_of_date": "2026-12-30",
        "teams": [],
        "history": [],
        "draft_lab": {},
        "series_sim": {},
    }


def test_load_summary_reads_a_small_summary_file(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    expected = _summary()
    path.write_text(json.dumps(expected), encoding="utf-8")

    assert load_summary(path=path) == expected


def test_load_summary_reports_the_required_precompute_command(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError, match="Required summary file not found: missing.json"):
        load_summary(path=path)


def test_load_summary_rejects_an_incomplete_contract(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"source": "synthetic demo data"}), encoding="utf-8")

    with pytest.raises(ValueError, match="missing required fields"):
        load_summary(path=path)


@pytest.mark.parametrize("screen", ["SCOUT", "DRAFT LAB", "SERIES SIM"])
def test_each_screen_loads_with_synthetic_demo_data(screen: str) -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=10)
    app.session_state["screen"] = screen

    app.run()

    assert not app.exception
    banner_visible = any("Synthetic demo data. Not real matches." in item.value for item in app.warning)
    assert banner_visible is (os.environ.get("GAMEFIVE_FULL") != "1")


@pytest.mark.parametrize("choose_locked", [True, False])
def test_draft_lab_rejects_locked_and_accepts_available_picks(choose_locked: bool) -> None:
    summary = load_summary()
    locked = {
        champion
        for game in summary["history"]
        if int(game["game_number"]) < 3
        for picks in game["picks"].values()
        for champion in picks
    }
    player = summary["teams"][0]["players"][0]
    pool = [row["champion"] for row in player["pool"]]
    locked_pick = next((champion for champion in pool if champion in locked), None)
    available_pick = next((champion for champion in pool if champion not in locked), None)
    if locked_pick is None or available_pick is None:
        pytest.skip("This roster snapshot has no locked and available pool pair.")
    champion = locked_pick if choose_locked else available_pick

    app = AppTest.from_file(str(APP_PATH), default_timeout=10)
    app.session_state["screen"] = "DRAFT LAB"
    app.run()
    assert not app.error, [item.value for item in app.error]
    app.selectbox(key="draft_champion").set_value(champion)
    app.button(key="draft_apply").click()
    app.run()

    assert not app.exception
    if choose_locked:
        assert any(champion in item.value for item in app.error)
    else:
        assert any(f"Legal P03 pick: {champion}" in item.value for item in app.success)


def test_ui_import_graph_does_not_read_raw_data() -> None:
    ui_dir = ROOT / "src" / "gamefive" / "ui"
    for path in ui_dir.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_modules = [
            node.module or ""
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
        ]
        imported_modules.extend(
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        )

        assert not any(module.startswith("gamefive.etl") for module in imported_modules)
        assert "data/raw" not in source.replace("\\", "/")