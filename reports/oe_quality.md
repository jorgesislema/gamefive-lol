# Oracle's Elixir quality report

All values below are calculated from the local Oracle's Elixir CSVs by `scripts/build_oe.py`.

## Volume
- Games: 21,111
- Series: 9,808
- Series with game count equal to max game: 99.7% (9,780/9,808)
- Multi-game series: 6,590
- Series reaching game 3 / 4 / 5: 3,441 / 908 / 384
- Fearless-like series (no champion repeated across games): 99.4%
- Historical planning-summary counts do not fully reconcile; see `docs/trazabilidad/T01.md`.

## Games by completeness
- complete: 19,067
- partial: 1,000
- wiki-only: 1,044
- Wiki-only games missing patch: 901/1,044 (86.3%)

## Transformation accounting
- Player rows preserved in `oe_picks`: 211,110
- Team rows used to construct games and bans: 42,222
- Empty ban slots omitted from `oe_bans`: 1,637
- Ban slots retain Oracle's Elixir column order; draft action order is not inferred.

## Nulls in key columns
- oe_games: gameid=0, date=0, patch=901, winner_team=0, series_id=0
- oe_picks: gameid=0, player_id=3,576, champion=0, result=0
- oe_series: team_a=0, team_b=0, start_date=0, max_game=0
- oe_bans: gameid=0, team=0, champion=0
