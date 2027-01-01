# GAMEFIVE

Everyone drafts to win Game 1. We draft to win Game 5.

![CI](https://github.com/jorgesislema/gamefive-lol/actions/workflows/ci.yml/badge.svg)

## 30-second overview

Fearless Draft prevents champion reuse across games in a series. GAMEFIVE studies how that rule
changes player comfort pools and evaluates a small, pre-game win model and a counterfactual
series simulator. The intended audience is analysts, coaches, and researchers who need a
reproducible view of late-series drafts—not a promise of better win rates.

## Evidence-based results

- In Oracle's Elixir, first-time picks rise from **22.6%** in Game 1 (n=97,206) to **30.0%** in
  Game 5 (n=3,802); the comfort-pool blocked share reaches **59.2%** among **3,517 Game-5
  player-games**. Pool blocking is partly mechanical under Fearless, and its cost in wins is not
  detected with these data. See
  [`reports/depletion_public_summary.md`](reports/depletion_public_summary.md).
- On the 2026 holdout, logistic Brier was **0.2218** versus **0.2237** for Elo-only. The paired
  difference was **-0.0019** (95% series-bootstrap interval **-0.0025 to -0.0011**, 4,538 series);
  this is predictive evidence for this test split, not a causal result. See
  [`reports/model_report.md`](reports/model_report.md).
- In one simulated matchup, reserve minus greedy was **-0.0022** (95% paired interval
  **-0.0034 to -0.0011**), or **-0.22 percentage points**. This has no practical value for that
  single scenario and does not generalize. See [`reports/sim_report.md`](reports/sim_report.md).

The separate 2025 GRID analysis is not pooled with Oracle's Elixir. GRID-derived statistics remain
local pending data-term confirmation; see [`DATA_NOTICE.md`](DATA_NOTICE.md).

## Comfort-pool depletion

![Oracle's Elixir comfort-pool blocked share by series game](docs/images/depletion_curve.png)

Figure generated from the OE-only P05 report; role lines are descriptive. See the report for
sample sizes, intervals, and limitations.

## What each role can look at

| Role | Relevant work |
|---|---|
| Data analyst | [`reports/depletion_public_summary.md`](reports/depletion_public_summary.md), [`scripts/analysis_depletion.py`](scripts/analysis_depletion.py) |
| Data scientist | [`reports/model_report.md`](reports/model_report.md), [`src/gamefive/models/win_model.py`](src/gamefive/models/win_model.py) |
| Data engineer | [`src/gamefive/etl/oe.py`](src/gamefive/etl/oe.py), [`src/gamefive/mcp/queries.py`](src/gamefive/mcp/queries.py), [`DATA_CARD.md`](DATA_CARD.md) |
| AI engineer | [`src/gamefive/mcp/server.py`](src/gamefive/mcp/server.py), [`src/gamefive/ui/app.py`](src/gamefive/ui/app.py), [`docs/AI_SHOWCASE.md`](docs/AI_SHOWCASE.md) |

## Tooling

Junie was used for repository analysis, implementation, and test-driven review in the JetBrains
workflow. No Air session is recorded. Human PyCharm/Junie screenshots and the hosted demo still
need to be supplied by the project owner; none are simulated here.

## Install and rebuild local data

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/build_oe.py
```

`build_oe.py` requires authorized Oracle's Elixir CSVs in the configured local raw-data directory.
Do not add raw inputs or derived Parquet/DuckDB files to Git. GRID ETL additionally requires
authorized GRID access; it is not needed for the public UI.

## Local UI and tests

```powershell
python scripts/precompute_demo.py
streamlit run streamlit_app.py
pytest
ruff check .
```

The default app uses only the deterministic synthetic fixture; team names, rates, intervals,
history, and simulation outcomes are invented. Its P06-style panel is explicitly labeled as an
illustrative estimator, not the trained P06 model.

## Live demo and deployment

Hosted URL: **Pending deployment by the project owner.** The public repository is currently empty;
the badge and URL will become meaningful after the reviewed files are committed and published.

To deploy the synthetic app on Streamlit Community Cloud, select this repository and branch, set
the main file to `streamlit_app.py`, then deploy. No secrets or data uploads are required. If the
hosted app is asleep, use its wake-up prompt and wait for startup; no fixed latency is promised.

For private local exploration only, `python scripts/precompute_demo.py --full` writes an ignored
summary under `data/processed/`. Set `GAMEFIVE_FULL=1` before launching the app. Do not publish
full mode until the applicable data terms are confirmed in writing.

## JetBrains AI workflow

See [`docs/AI_SHOWCASE.md`](docs/AI_SHOWCASE.md) for what was delegated, evidence, and the human
review items still required. MCP setup is documented in [`docs/mcp.md`](docs/mcp.md).

## License and notices

Software is MIT licensed; that license does not grant rights to Oracle's Elixir, GRID, Riot, or
team/player data. Review [`LICENSE`](LICENSE) and [`DATA_NOTICE.md`](DATA_NOTICE.md). GAMEFIVE is
not endorsed by Riot Games.

## Riot Games disclaimer

GAMEFIVE is not endorsed by Riot Games and does not reflect the views or opinions of Riot Games or
anyone officially involved in producing or managing Riot Games properties. Riot Games and all
associated properties are trademarks or registered trademarks of Riot Games, Inc.