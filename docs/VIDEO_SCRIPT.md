# GAMEFIVE video script — 2:50

**Status:** Script only; no video has been recorded or uploaded. All result scenes below refer to
the reports in this repository. The opening needs a real game-five candidate chosen by the project
owner from the local `reports/candidate_game5_series.csv`; that file may be ignored/private, so
review data rights before showing a team or player name. Do not use GRID-derived values.

## Scene 1 — 0:00–0:25 — Human-selected series opening

**English narration:** “This series reaches a fifth game. The person presenting selected this
matchup from the Oracle’s Elixir candidate report. Fearless Draft locks champions picked in earlier
games, so what does the remaining comfort pool look like?”

**Español:** “Esta serie llega a un quinto juego. La persona que presenta eligió este enfrentamiento
del informe de candidatos de Oracle’s Elixir. Fearless Draft bloquea los campeones usados antes:
¿cómo queda el pool de confianza?”

**On screen:** The owner inserts the selected report row and its documented source; do not reveal an
internal player ID.

## Scene 2 — 0:25–0:55 — P05 curve

**English narration:** “In the OE sample, first-time picks rise from 22.6 percent in Game 1 to 30.0
percent in Game 5. The comfort-pool blocked share reaches 59.2 percent among 3,517 Game-5
player-games. Some blocking is mechanical because Fearless prevents reuse.”

**Español:** “En la muestra de OE, las selecciones de primera vez suben de 22,6 % en el juego 1 a
30,0 % en el juego 5. La proporción del pool de confianza bloqueada llega a 59,2 % entre 3.517
jugador-juegos del juego 5. Parte del bloqueo es mecánica: Fearless impide repetir campeones.”

**On screen:** `docs/images/depletion_curve.png`; cite
`reports/depletion_public_summary.md` and show its sample counts/intervals.

## Scene 3 — 0:55–1:25 — What the depletion does not prove

**English narration:** “The team- and player-adjusted familiarity association is negative at minus
0.092 log-odds, with a 95 percent interval from minus 0.120 to minus 0.064. In the ten major
leagues it is close to zero: minus 0.014, interval minus 0.058 to 0.030. These are observational
results. The exhaustion occurs; its cost in wins is not detected with these data.”

**Español:** “La asociación de familiaridad ajustada por equipo y jugador es negativa: menos 0,092
log-odds, con intervalo del 95 % de menos 0,120 a menos 0,064. En las diez ligas principales es
casi cero: menos 0,014, intervalo de menos 0,058 a 0,030. Son resultados observacionales. El
agotamiento ocurre; su costo en victorias no se detecta con estos datos.”

**On screen:** The P05 Q2 and sensitivity rows; identify that the separate GRID analysis is not
pooled and display no GRID measurements.

## Scene 4 — 1:25–1:55 — P06 validation

**English narration:** “On 4,538 held-out 2026 series, logistic Brier is 0.2218 versus 0.2237 for
Elo-only. The paired difference is minus 0.0019, with a 95 percent interval from minus 0.0025 to
minus 0.0011. That is predictive evidence on this split, not a causal explanation.”

**Español:** “En 4.538 series de prueba de 2026, el Brier logístico es 0,2218 frente a 0,2237 de
Elo. La diferencia emparejada es menos 0,0019, con intervalo del 95 % de menos 0,0025 a menos
0,0011. Es evidencia predictiva en esta partición, no una explicación causal.”

**On screen:** `reports/model_report.md`, including the paired interval and test sample.

## Scene 5 — 1:55–2:25 — P07 scenario

**English narration:** “In one simulated 2026 matchup, reserve minus greedy is minus 0.0022, or
minus 0.22 percentage points, with a paired interval from minus 0.0034 to minus 0.0011. Saving
comfort champions did not improve series odds here; this is one model-based scenario, not a
general rule.”

**Español:** “En un enfrentamiento simulado de 2026, reserva menos greedy da menos 0,0022, o menos
0,22 puntos porcentuales, con intervalo emparejado de menos 0,0034 a menos 0,0011. Reservar
campeones de confianza no mejoró las probabilidades en esta serie; es un escenario del modelo, no
una regla general.”

**On screen:** `reports/sim_report.md`; state that the tuning grid was flat on one 2025 series and
the real opponent would have adapted differently.

## Scene 6 — 2:25–2:50 — Product and limits

**English narration:** “GAMEFIVE brings scouting, legal Fearless pick checks, model explanations,
and series scenarios into one workflow. The public app uses clearly labeled synthetic data. The
results are exploratory, rights-reviewed, and not endorsed by Riot Games.”

**Español:** “GAMEFIVE reúne scouting, validación de picks Fearless, explicaciones del modelo y
escenarios de serie en un flujo. La app pública usa datos sintéticos claramente identificados. Los
resultados son exploratorios, requieren revisión de derechos y no cuentan con el respaldo de Riot
Games.”

**On screen:** Synthetic-default Streamlit app, `DATA_NOTICE.md`, and the Riot disclaimer.