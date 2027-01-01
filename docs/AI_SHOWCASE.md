# AI-assisted development evidence

## Workflow and accountability

The project owner supplied structured prompt files and issue updates (`prompts/P00`–`P10`) and
approved implementation scopes. No separate planning-assistant transcript is recorded, so this
showcase does not claim that another assistant wrote the prompts. Junie performed repository
analysis, implementation, test authoring, report checks, and documentation in the JetBrains
workflow. No Air session is recorded.

The person selected goals and granted approvals through the project prompts; no line-by-line human
code review is evidenced in this trace. Human review, actual PyCharm screenshots, public deployment,
and publication decisions remain explicit owner tasks. There are **11 task trace files** from T00
through T10; this is a count of artifacts, not a count of AI sessions. Session count is not recorded
and is not inferred from task traces.

## Delegation

| Task | Tool/actor | What the person reviewed | Result |
|---|---|---|---|
| ETL, Fearless rules, P04–P07 analysis | Junie and Python tests | Prompt scopes and approval checkpoints are recorded; code-review sign-off is not recorded. | Synthetic tests, local data outputs, and trace entries T01–T07. |
| Streamlit UI | Junie, Streamlit AppTest | Screen behavior is checked by tests; human browser/IDE review remains pending. | Three screens; synthetic data is the default. |
| MCP | Junie, MCP SDK client, pytest | The local in-memory MCP client discovered and called the tool; IDE registration still needs owner verification. | Four bounded, read-only tools over processed tables. |
| Public docs and evidence | Junie, repository tests | Links and numbers are checked locally; public deployment and media remain unchecked. | README, methodology, data/model cards, checklist, and bilingual video script. |

## Three successes with trace evidence

1. **Time-safe P06 features became tractable.** An initial full build exceeded an hour; the
   incremental calendar-day pool builder passed parity tests and completed the 2026 holdout with
   10,002 games in 4,538 series. See `docs/trazabilidad/T06.md` and the P06 entries in
   `logs/errores.md`.
2. **P03 illegal-ban and replay issues were caught before final P07 output.** A simulation ban
   could otherwise select a champion locked by Fearless; the fix excluded both teams' locks and
   added a regression test. See `docs/trazabilidad/T07.md` and `logs/errores.md`.
3. **Draft Lab's later ban phase was exercised.** The app test found a missing placeholder at P03
   step 13; adding placeholders for the complete 20-action schedule enabled legal-pick and locked-
   pick tests. See `docs/trazabilidad/T08.md` and `logs/errores.md`.

## Two failures and corrections

1. **P06 feature generation timed out.** Repeated full-history pool rebuilding was replaced by
   incremental day-level aggregates with synthetic parity coverage (T06).
2. **P03 replay rejected `__ui_ban_1_13__`.** The UI had reserved placeholders for only the first
   six bans; it now creates unique placeholders for all 20 scheduled actions (T08).

These are real logged development failures, not deliberately fabricated demos. The complete error
log includes expected red-phase test failures as well as implementation defects; see
[`../logs/errores.md`](../logs/errores.md).

## Countable metrics

- Task trace artifacts: **11** (`T00`–`T10`), not a session count.
- Automated test count and test-detected failure count: see the final T10 verification record and
  the CI workflow after it has run on a published commit.
- Resolved error-log rows: countable in `logs/errores.md`; not every row is a production defect
  (several are expected test-first red phases or diagnostic corrections).
- IDE screenshots: **0** currently included. The project owner must take and add genuine PyCharm /
  Junie captures under `docs/screenshots/`.

## Media and publication

The hosted app URL, CI badge status, YouTube video, repository description/About metadata, and the
person-selected P05 series for the video opening are pending owner actions. `docs/VIDEO_SCRIPT.md`
is a 2:50 script with Spanish translations, not a rendered or uploaded video. No GRID terms decision
is asserted here.