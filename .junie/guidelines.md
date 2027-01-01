# Project guidelines for the coding agent

Project: GAMEFIVE (`gamefive-lol`). Series-level draft intelligence for professional League of Legends under Fearless Draft. Hackathon: Cloud9 x JetBrains, Category 2.

## Stack
- Python 3.13 (3.13.1 installed). Do not require 3.14.
- pandas, DuckDB, pyarrow, zstandard, scikit-learn, plotly, streamlit, pytest, hypothesis, ruff.
- Layout: `src/gamefive/{etl,rules,models,sim,ui,mcp}`, `tests/`, `scripts/`, `docs/`, `fixtures/`.
- Language of code, comments, docs and commit messages: English.

## Hard rules
1. Never stage or commit anything under `data/`, nor any `*.zst`, `*.jsonl`, `*.parquet`, `*.duckdb`, `*.pkl`, `*.joblib`. Before every commit run `git diff --cached --name-only` and read it.
2. GRID feeds are large. Read them line by line with `zstandard` streaming. Never load a whole feed into memory.
3. In GRID feeds, `seriesState` is partial unless `includesFullState` is true. Merge by id. Never treat a missing key as deleted.
4. Filter games with `session_valid == True`. `sequenceNumber` restarts in every session.
5. Ids are strings. Join GRID supplements to events by `grid_event_id`.
6. Write the tests first. A task is done only when `pytest` and `ruff check` pass.
7. No result may be invented. Every number in docs comes from a script in `scripts/`.
8. Be honest in docs: small samples, caveats and failures are written down.
9. Riot disclaimer must stay in the README. Do not copy Riot art. Champion names and icons come from Data Dragon.

## Data sources
- GRID starter (local, private): `data/raw/lol/`, `data/raw/meta/`.
- Oracle's Elixir CSVs (local): `data/raw/oe/2025_*.csv`, `data/raw/oe/2026_*.csv`.
- Oracle's Elixir has no series id. Series are rebuilt from league, team pair and date.

## Working method
- Work autonomously. Do not ask for permission before individual actions, commands or file edits. Complete the whole task, then stop and report. Ask for approval only once, at the end of each task, before starting the next one.
- Stop early only for a real blocker you cannot solve (for example missing data files or a failing tool). Write it in the report.
- Never do these, even without being asked to confirm: `git commit`, `git push`, deleting files you did not create, installing packages outside `pyproject.toml`, reading or printing secrets, touching anything under `data/` other than reading it and writing to `data/processed/`. If the task seems to need one of these, skip it and list it in the report.
- Read the task file in `prompts/` first. Write a short plan in the report, not as a question.
- After each task, write `docs/trazabilidad/Tnn.md` using `docs/trazabilidad/_TEMPLATE.md`.
- Log every error you hit and how you fixed it in `logs/errores.md`.
