import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    raw_grid_lol: Path
    raw_grid_meta: Path
    raw_oe: Path
    processed: Path
    reports: Path


def get_paths() -> Paths:
    return Paths(
        raw_grid_lol=Path(os.environ.get("GAMEFIVE_RAW_GRID_LOL", "data/raw/lol")),
        raw_grid_meta=Path(os.environ.get("GAMEFIVE_RAW_GRID_META", "data/raw/meta")),
        raw_oe=Path(os.environ.get("GAMEFIVE_RAW_OE", "data/raw/oe")),
        processed=Path(os.environ.get("GAMEFIVE_PROCESSED", "data/processed")),
        reports=Path(os.environ.get("GAMEFIVE_REPORTS", "reports")),
    )