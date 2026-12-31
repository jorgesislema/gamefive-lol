import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_entry_imports_without_an_installed_gamefive_package() -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = ""
    code = (
        "import sys; from pathlib import Path; import streamlit_app; "
        "assert streamlit_app.main.__module__ == 'gamefive.ui.app'; "
        "assert str(Path(streamlit_app.__file__).resolve().parent / 'src') in sys.path"
    )

    result = subprocess.run(
        [sys.executable, "-S", "-c", code],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr


def test_cloud_requirements_match_the_allowed_runtime_and_precompute_packages() -> None:
    requirements = {
        line.split(">=", maxsplit=1)[0].strip().lower()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    expected = {"streamlit", "pandas", "numpy", "plotly", "scikit-learn", "scipy", "joblib"}
    imported_modules = set()
    source_files = list((ROOT / "src" / "gamefive").rglob("*.py"))
    source_files.append(ROOT / "scripts" / "precompute_demo.py")
    for path in source_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported_modules.update(
            node.module.split(".", maxsplit=1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        )
        imported_modules.update(
            alias.name.split(".", maxsplit=1)[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        )
    distribution_to_module = {
        "streamlit": "streamlit",
        "pandas": "pandas",
        "numpy": "numpy",
        "plotly": "plotly",
        "scikit-learn": "sklearn",
        "scipy": "scipy",
        "joblib": "joblib",
    }

    assert requirements == expected
    assert {distribution for distribution, module in distribution_to_module.items() if module in imported_modules} == expected


def test_project_python_syntax_is_compatible_with_python_311() -> None:
    source_files = list((ROOT / "src" / "gamefive").rglob("*.py"))
    source_files.extend((ROOT / "scripts").glob("*.py"))
    source_files.append(ROOT / "streamlit_app.py")

    for path in source_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 11))