# Data notice

GAMEFIVE uses official esports data provided by GRID for the Cloud9 x JetBrains
"Sky's The Limit" hackathon. **No GRID data is included in this repository.**

To reproduce the results you need your own copy of the GRID hackathon starter
(request access through the hackathon). Put it at `data/raw/` (ignored by git):

```
data/raw/lol/series.csv
data/raw/lol/events_<series_id>_grid.jsonl.zst
data/raw/meta/{games,rosters,players,teams,characters,tournaments}.csv
```

The public/default P08 demo runs on the deterministic synthetic fixture in
`fixtures/demo_summary.json`. Its teams, player pools, sample sizes, confidence intervals,
history, and simulation outputs are invented; it does not contain GRID or Oracle's Elixir match
records. The app does not bundle Riot logos, champion artwork, or icons.

`GAMEFIVE_FULL=1` is an explicit private local mode. Its summary is generated from local processed
Oracle's Elixir Parquet files and P05/P06/P07 artifacts, stays under ignored `data/processed/`, and
must not be published unless the applicable terms permit it and the decision is recorded in
`docs/DATA_DECISION.md`. The Streamlit UI itself reads only the compact summary JSON, not raw data.

GAMEFIVE is not endorsed by Riot Games and does not reflect the views or opinions
of Riot Games or anyone officially involved in producing or managing Riot Games
properties. Riot Games and all associated properties are trademarks or registered
trademarks of Riot Games, Inc.
