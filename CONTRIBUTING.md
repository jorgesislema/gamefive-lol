# Contributing

## Development setup

Use Python 3.11 or newer. Install the project and development tools in an isolated environment:

```powershell
python -m pip install -e ".[dev]"
```

## Validation

```powershell
ruff check .
pytest
```

Add synthetic tests for changed behavior. Keep temporal cutoffs explicit, preserve series-level
grouping for inference, and do not weaken tests to hide a failure.

## Data and privacy

Do not commit raw or derived data, credentials, local model artifacts, or GRID-derived reports
without an explicit written rights decision. The public UI must default to the synthetic fixture.
Keep MCP read-only and use bound query parameters; do not add arbitrary SQL or write tools. Never
claim causal or generalizable results from the current observational analyses.

## Documentation and changes

Write public documentation in English, cite generated reports for every numeric claim, and update
the relevant trace under `docs/trazabilidad/` plus `logs/errores.md` when fixing a failure. Do not
commit or push unless the project owner explicitly requests it.