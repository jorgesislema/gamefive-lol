import json
import os
from pathlib import Path
from typing import Any

from streamlit import cache_data

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEMO_SUMMARY = PROJECT_ROOT / "fixtures" / "demo_summary.json"
FULL_SUMMARY = PROJECT_ROOT / "data" / "processed" / "ui_summary.json"
MAX_SUMMARY_BYTES = 5 * 1024 * 1024
REQUIRED_FIELDS = {
    "schema_version",
    "source",
    "synthetic",
    "as_of_date",
    "teams",
    "history",
    "draft_lab",
    "series_sim",
}


@cache_data(show_spinner=False)
def load_summary(
    *,
    path: str | Path | None = None,
    full: bool | None = None,
) -> dict[str, Any]:
    """Load the small UI summary; this module is the UI's only file reader."""
    use_full = os.environ.get("GAMEFIVE_FULL") == "1" if full is None else full
    summary_path = Path(path) if path is not None else (FULL_SUMMARY if use_full else DEMO_SUMMARY)
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Required summary file not found: {summary_path.name}. Run scripts/precompute_demo.py."
        )
    if summary_path.stat().st_size > MAX_SUMMARY_BYTES:
        raise ValueError(f"Summary file exceeds the {MAX_SUMMARY_BYTES // (1024 * 1024)} MB limit")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read summary JSON: {summary_path.name}") from error
    if not isinstance(summary, dict):
        raise TypeError("Summary must be a JSON object")
    missing = sorted(REQUIRED_FIELDS - set(summary))
    if missing:
        raise ValueError(f"Summary is missing required fields: {', '.join(missing)}")
    if summary["schema_version"] != 1:
        raise ValueError(f"Unsupported summary schema version: {summary['schema_version']}")
    if not isinstance(summary["source"], str) or not summary["source"].strip():
        raise ValueError("Summary source must be a non-empty string")
    if not isinstance(summary["synthetic"], bool):
        raise TypeError("Summary synthetic marker must be a boolean")
    if not isinstance(summary["teams"], list):
        raise TypeError("Summary teams must be a list")
    if not isinstance(summary["history"], list):
        raise TypeError("Summary history must be a list")
    if not isinstance(summary["draft_lab"], dict) or not isinstance(summary["series_sim"], dict):
        raise TypeError("Summary screen data must be JSON objects")
    return summary