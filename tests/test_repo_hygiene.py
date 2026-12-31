import subprocess
from pathlib import Path, PurePosixPath

FORBIDDEN_SUFFIXES = {".zst", ".jsonl", ".parquet", ".duckdb", ".db", ".pkl", ".joblib"}


def test_repo_hygiene():
    repository_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        check=True,
        capture_output=True,
        cwd=repository_root,
    )
    tracked_files = result.stdout.decode().split("\0")
    tracked_files = [path for path in tracked_files if path]

    forbidden_files = [
        path
        for path in tracked_files
        if PurePosixPath(path).parts[0] == "data"
        or Path(path).suffix.lower() in FORBIDDEN_SUFFIXES
    ]

    assert not forbidden_files, f"Forbidden files are tracked: {forbidden_files}"


def test_generated_model_directory_is_ignored_without_hiding_source_package():
    repository_root = Path(__file__).resolve().parents[1]
    source_result = subprocess.run(
        ["git", "check-ignore", "-q", "--", "src/gamefive/models/win_model.py"],
        cwd=repository_root,
        check=False,
    )
    artifact_result = subprocess.run(
        ["git", "check-ignore", "-q", "--", "models/win_model.tmp"],
        cwd=repository_root,
        check=False,
    )

    assert source_result.returncode == 1, "Source package must not be hidden by generated-model ignores"
    assert artifact_result.returncode == 0, "Root generated models directory must remain ignored"