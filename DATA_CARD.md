# GAMEFIVE data card

## Sources and license boundary

- **Oracle's Elixir:** Local 2025–2026 CSV exports are transformed into game, pick, ban, and series
  tables. The public reports cite aggregate results only. Review the source's applicable terms
  before redistributing source records or derived exports.
- **GRID:** Raw GRID feeds and metadata are local inputs only. GRID is analyzed separately from OE;
  no GRID metrics, event IDs, or feed records are included in the public demo fixture. Detailed
  GRID-derived results stay local until written terms allow publication.
- **Riot Games:** Champion names are text labels only; the app does not bundle Riot logos, art, or
  icons. GAMEFIVE is not endorsed by Riot Games.
- **Software:** The repository code is MIT licensed. MIT does not grant data rights.

## Derived tables

| Table | Grain | Main fields | Source and handling |
|---|---|---|---|
| `oe_games` | One game | `gameid`, `series_id`, date, league, teams, winner, patch, game number | Cleaned OE metadata; retained locally as Parquet and a DuckDB table. |
| `oe_picks` | One player pick in a game | `gameid`, `series_id`, player/role, champion, result | Cleaned OE pick rows; inactive/team slots are excluded from player pools. |
| `oe_bans` | One ban in a game | `gameid`, team, champion | Cleaned OE ban rows. |
| `oe_series` | One reconstructed series | `series_id`, teams, league, dates, game count, consistency flags | Derived from eligible game records; ambiguous/inconsistent series are identified. |
| GRID action tables | One draft action | local series/game key, step, action, side, champion | Local processed GRID data only; the optional local MCP returns action labels to its configured user, never raw event IDs or feed payloads. |
| P04 pool snapshot | One player–champion–cutoff | `p_shrunk`, `n`, 95% interval, comfort membership | Derived only from picks strictly before the requested cutoff. |
| P05/P06/P07 outputs | Aggregate, model metric, or scenario | estimates, sample counts, intervals | Published OE-only aggregates are linked from README; local GRID outputs remain private. |

## Public and private artifacts

The default UI reads `fixtures/demo_summary.json`, a small synthetic dataset whose teams, player
pools, history, rates, intervals, and simulation values are invented. The UI does not read raw
files. `GAMEFIVE_FULL=1` is an explicit private local mode; its summary is written under ignored
`data/processed/` and must not be published before data terms are confirmed. Raw CSV/JSONL/Zstandard,
Parquet, DuckDB, and model artifacts must remain outside Git.

## Privacy and quality

MCP responses are bounded, parameterized, read-only, and omit raw GRID event IDs. Reports replace
unresolved player identifiers with `Name unavailable`; P05's candidate export omits the internal
player ID. Dates use exclusive cutoffs to avoid including the target game in its own pool.
Incomplete series and missing participation data can still bias aggregates; consult
[`METHODOLOGY.md`](METHODOLOGY.md) and `DATA_NOTICE.md` before reuse.