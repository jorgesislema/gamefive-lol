import os
from pathlib import Path

from gamefive.config import get_paths


def test_get_paths_defaults(monkeypatch):
    for variable in (
        "GAMEFIVE_RAW_GRID_LOL",
        "GAMEFIVE_RAW_GRID_META",
        "GAMEFIVE_RAW_OE",
        "GAMEFIVE_PROCESSED",
        "GAMEFIVE_REPORTS",
    ):
        monkeypatch.delenv(variable, raising=False)

    paths = get_paths()

    assert paths.raw_grid_lol == Path("data/raw/lol")
    assert paths.raw_grid_meta == Path("data/raw/meta")
    assert paths.raw_oe == Path("data/raw/oe")
    assert paths.processed == Path("data/processed")
    assert paths.reports == Path("reports")


def test_get_paths_env_override(monkeypatch, tmp_path):
    overrides = {
        "GAMEFIVE_RAW_GRID_LOL": tmp_path / "grid-lol",
        "GAMEFIVE_RAW_GRID_META": tmp_path / "grid-meta",
        "GAMEFIVE_RAW_OE": tmp_path / "oe",
        "GAMEFIVE_PROCESSED": tmp_path / "processed",
        "GAMEFIVE_REPORTS": tmp_path / "reports",
    }
    for variable, path in overrides.items():
        monkeypatch.setenv(variable, os.fspath(path))

    paths = get_paths()

    assert paths.raw_grid_lol == overrides["GAMEFIVE_RAW_GRID_LOL"]
    assert paths.raw_grid_meta == overrides["GAMEFIVE_RAW_GRID_META"]
    assert paths.raw_oe == overrides["GAMEFIVE_RAW_OE"]
    assert paths.processed == overrides["GAMEFIVE_PROCESSED"]
    assert paths.reports == overrides["GAMEFIVE_REPORTS"]