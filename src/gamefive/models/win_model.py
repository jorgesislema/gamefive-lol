from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gamefive.models.depletion import add_prior_games
from gamefive.models.pool_config import COMFORT_MIN_GAMES, COMFORT_TOP_SHARE
from gamefive.models.pools import comfort_set, estimate_k, shrunk_rate

NUMERIC_FEATURES = (
    "team_strength_diff",
    "comfort_sum_diff",
    "first_time_count_diff",
    "depletion_depth",
    "game_number",
    "patch_known",
)
CATEGORICAL_FEATURES = ("side", "patch")
ALL_FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
TARGET_COLUMN = "win"
ELO_START = 1500.0
ELO_K = 20.0
ELO_SCALE = 400.0
BOOSTING_MIN_BRIER_IMPROVEMENT = 0.005
MODEL_NAMES = ("side_only", "elo_only", "logistic")
POOL_FUNCTION = Callable[..., pd.DataFrame]


@dataclass(frozen=True)
class ModelConfig:
    train_end: str = "2025-12-31"
    validation_fraction: float = 0.2
    bootstrap_repetitions: int = 500
    seed: int = 42
    include_boosting: bool = True


@dataclass
class FittedWinModel:
    name: str
    feature_columns: tuple[str, ...]
    pipeline: Pipeline
    calibrator: LogisticRegression
    feature_names: tuple[str, ...]

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        raw_probability = self.pipeline.predict_proba(rows.loc[:, self.feature_columns])[:, 1]
        calibrated = self.calibrator.predict_proba(_logit_values(raw_probability))[:, 1]
        return np.clip(calibrated, 0.0, 1.0)


@dataclass
class ModelReport:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    models: dict[str, FittedWinModel]
    feature_importance: pd.DataFrame
    train_series: tuple[str, ...]
    validation_series: tuple[str, ...]
    test_series: tuple[str, ...]
    boundary_series: tuple[str, ...]
    validation_brier: dict[str, float]
    train_end: str
    paired_brier_difference: dict[str, float]


def _validate_game_frame(games_df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "gameid",
        "league",
        "date",
        "blue_team",
        "red_team",
        "winner_team",
    }
    missing = sorted(required - set(games_df.columns))
    if missing:
        raise ValueError(f"Games dataframe is missing columns: {', '.join(missing)}")
    games = games_df.copy()
    if games["gameid"].isna().any() or games["gameid"].duplicated().any():
        raise ValueError("Games dataframe must have one non-null row per gameid")
    games["gameid"] = games["gameid"].astype("string")
    games["league"] = games["league"].astype("string").str.strip()
    games["blue_team"] = games["blue_team"].astype("string").str.strip()
    games["red_team"] = games["red_team"].astype("string").str.strip()
    games["date"] = pd.to_datetime(games["date"], errors="coerce")
    if games["date"].dt.tz is not None:
        games["date"] = games["date"].dt.tz_convert(None)
    return games


def compute_elo_features(games_df: pd.DataFrame) -> pd.DataFrame:
    """Return each game's league-local Elo difference before its result is applied."""
    games = _validate_game_frame(games_df)
    ordered = games.assign(_input_order=np.arange(len(games))).sort_values(
        ["league", "date", "gameid", "_input_order"],
        kind="stable",
        na_position="last",
    )
    ratings: dict[tuple[str, str], float] = {}
    records: list[dict[str, Any]] = []

    batches = ordered.groupby(["league", "date"], sort=False, dropna=False)
    for _, batch in batches:
        updates: dict[tuple[str, str], float] = {}
        for row in batch.itertuples(index=False):
            league = str(row.league)
            blue_team = str(row.blue_team)
            red_team = str(row.red_team)
            blue_key = (league, blue_team)
            red_key = (league, red_team)
            blue_before = ratings.get(blue_key, ELO_START)
            red_before = ratings.get(red_key, ELO_START)
            before_sum = blue_before + red_before
            strength_diff = blue_before - red_before

            blue_after = blue_before
            red_after = red_before
            winner = None if pd.isna(row.winner_team) else str(row.winner_team)
            if pd.notna(row.date) and winner in {blue_team, red_team}:
                expected_blue = 1.0 / (1.0 + 10.0 ** (-strength_diff / ELO_SCALE))
                actual_blue = float(winner == blue_team)
                update = ELO_K * (actual_blue - expected_blue)
                blue_after += update
                red_after -= update
                updates[blue_key] = updates.get(blue_key, 0.0) + update
                updates[red_key] = updates.get(red_key, 0.0) - update

            records.append(
                {
                    "gameid": str(row.gameid),
                    "team_strength_diff": strength_diff,
                    "blue_elo_before": blue_before,
                    "red_elo_before": red_before,
                    "blue_elo_after": blue_after,
                    "red_elo_after": red_after,
                    "rating_sum_before": before_sum,
                    "rating_sum_after": blue_after + red_after,
                }
            )
        for team_key, update in updates.items():
            ratings[team_key] = ratings.get(team_key, ELO_START) + update
    return pd.DataFrame.from_records(records)


def _clean_pools(pools: pd.DataFrame) -> tuple[dict[tuple[str, str], float], dict[str, set[str]], float]:
    required = {"player_id", "champion", "p_shrunk"}
    missing = sorted(required - set(pools.columns))
    if missing:
        raise ValueError(f"Pools dataframe is missing columns: {', '.join(missing)}")
    prior = pd.to_numeric(pd.Series([pools.attrs.get("p_prior", 0.5)]), errors="coerce").iloc[0]
    if pd.isna(prior) or not np.isfinite(prior):
        prior = 0.5
    prior = float(np.clip(prior, 0.0, 1.0))
    rates: dict[tuple[str, str], float] = {}
    for row in pools.dropna(subset=["player_id", "champion", "p_shrunk"]).itertuples(index=False):
        value = float(row.p_shrunk)
        if np.isfinite(value):
            rates[(str(row.player_id), str(row.champion))] = float(np.clip(value, 0.0, 1.0))
    comfort = comfort_set(
        pools,
        min_n=COMFORT_MIN_GAMES,
        top_share=COMFORT_TOP_SHARE,
    )
    comfort_by_player = {
        str(player_id): set(group["champion"].astype(str))
        for player_id, group in comfort.dropna(subset=["player_id", "champion"])
        .groupby("player_id", sort=False)
    }
    return rates, comfort_by_player, prior


def _player_identity(frame: pd.DataFrame) -> pd.Series:
    identity = frame["player_id"].astype("string").str.strip()
    identity = identity.mask(identity.eq(""))
    if "player_name" in frame.columns:
        names = frame["player_name"].astype("string").str.strip().mask(
            frame["player_name"].astype("string").str.strip().eq("")
        )
        identity = identity.fillna(names.map(lambda name: f"name:{name}" if not pd.isna(name) else pd.NA))
    return identity


def make_incremental_pool_builder(picks_df: pd.DataFrame) -> POOL_FUNCTION:
    """Create ordered daily pool snapshots without regrouping the full pick history."""
    required = {"champion", "date", "result"}
    missing = sorted(required - set(picks_df.columns))
    if missing:
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing)}")
    if "player_id" not in picks_df.columns and "player_name" not in picks_df.columns:
        raise ValueError("Picks dataframe requires player_id or player_name")

    frame = picks_df.copy()
    if "participation_status" in frame.columns:
        frame = frame.loc[
            frame["participation_status"].astype("string").str.strip().str.lower().eq("active")
        ].copy()
    if "position" in frame.columns:
        position = frame["position"].astype("string").str.strip().str.lower()
        frame = frame.loc[
            position.notna() & position.ne("") & ~position.isin({"team", "inactive"})
        ].copy()

    if "player_id" in frame.columns:
        player_ids = frame["player_id"].astype("string").str.strip()
    else:
        player_ids = pd.Series(pd.NA, index=frame.index, dtype="string")
    player_ids = player_ids.mask(player_ids.eq(""))
    if "player_name" in frame.columns:
        names = frame["player_name"].astype("string").str.strip()
        fallback_ids = names.mask(names.eq("")).map(
            lambda name: f"name:{name}" if not pd.isna(name) else pd.NA
        )
        player_ids = player_ids.fillna(fallback_ids)
    frame["_player_id"] = player_ids
    frame = frame.loc[frame["_player_id"].notna()].copy()
    frame["champion"] = frame["champion"].astype("string").str.strip()
    frame = frame.loc[frame["champion"].notna() & frame["champion"].ne("")].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].dt.tz is not None:
        frame["date"] = frame["date"].dt.tz_convert(None)
    frame["result"] = pd.to_numeric(frame["result"], errors="coerce")
    frame = frame.loc[frame["date"].notna() & frame["result"].isin([0, 1])].copy()
    if "gameid" in frame.columns:
        frame = frame.drop_duplicates(["_player_id", "champion", "gameid"])
    frame["_pool_date"] = frame["date"].dt.normalize()
    daily = (
        frame.groupby(["_pool_date", "_player_id", "champion"], sort=True)
        .agg(n=("result", "size"), wins=("result", "sum"))
        .reset_index()
    )
    daily_by_date = {
        pd.Timestamp(day): group
        for day, group in daily.groupby("_pool_date", sort=True)
    }
    days = list(daily_by_date)
    next_day_index = 0
    cumulative: dict[tuple[str, str], list[int]] = {}
    last_cutoff: pd.Timestamp | None = None

    def build_snapshot(_history: pd.DataFrame, *, as_of_date: pd.Timestamp) -> pd.DataFrame:
        nonlocal next_day_index, last_cutoff
        cutoff = pd.Timestamp(as_of_date).normalize()
        if last_cutoff is not None and cutoff < last_cutoff:
            raise ValueError("Incremental pool snapshots must be requested chronologically")
        while next_day_index < len(days) and days[next_day_index] < cutoff:
            for _, player_id, champion, n, wins in daily_by_date[
                days[next_day_index]
            ].itertuples(index=False, name=None):
                key = (str(player_id), str(champion))
                counts = cumulative.setdefault(key, [0, 0])
                counts[0] += int(n)
                counts[1] += int(wins)
            next_day_index += 1
        last_cutoff = cutoff

        pools = pd.DataFrame.from_records(
            [
                {"player_id": player_id, "champion": champion, "n": n, "wins": wins}
                for (player_id, champion), (n, wins) in cumulative.items()
            ],
            columns=["player_id", "champion", "n", "wins"],
        )
        if pools.empty:
            pools["p_shrunk"] = pd.Series(dtype=float)
            pools.attrs["p_prior"] = 0.5
            pools.attrs["as_of_date"] = cutoff.isoformat()
            return pools

        prior = float(pools["wins"].sum() / pools["n"].sum())
        k = estimate_k(pools[["wins", "n"]])
        pools["p_shrunk"] = [
            shrunk_rate(wins, n, prior, k)
            for wins, n in zip(pools["wins"], pools["n"], strict=True)
        ]
        pools.attrs["p_prior"] = prior
        pools.attrs["k"] = k
        pools.attrs["as_of_date"] = cutoff.isoformat()
        return pools

    build_snapshot.incremental = True
    return build_snapshot


def build_features(
    picks_df: pd.DataFrame,
    games_df: pd.DataFrame,
    pools_fn: POOL_FUNCTION,
) -> pd.DataFrame:
    """Build two pre-game team rows per game, using only date-prior history."""
    required_picks = {"gameid", "team", "side", "champion", "result", "player_id"}
    missing = sorted(required_picks - set(picks_df.columns))
    if missing and not (set(missing) == {"player_id"} and "player_name" in picks_df.columns):
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing)}")
    if not callable(pools_fn):
        raise TypeError("pools_fn must be callable")
    required_games = {
        "gameid",
        "series_id",
        "league",
        "date",
        "game_number",
        "patch",
        "blue_team",
        "red_team",
        "winner_team",
    }
    missing_games = sorted(required_games - set(games_df.columns))
    if missing_games:
        raise ValueError(f"Games dataframe is missing columns: {', '.join(missing_games)}")

    games = _validate_game_frame(games_df)
    games["series_id"] = games["series_id"].astype("string")
    games["game_number"] = pd.to_numeric(games["game_number"], errors="coerce")
    games["patch"] = games["patch"].astype("string").str.strip()
    games["patch"] = games["patch"].mask(games["patch"].eq(""))
    games["patch_known"] = games["patch"].notna()
    games["game_number"] = games["game_number"].astype("Int64")
    metadata = games[
        [
            "gameid",
            "series_id",
            "league",
            "date",
            "game_number",
            "patch",
            "patch_known",
            "blue_team",
            "red_team",
            "winner_team",
        ]
    ]
    picks = picks_df.copy()
    picks["gameid"] = picks["gameid"].astype("string")
    picks = picks.drop(columns=[column for column in ("series_id", "date", "game_number") if column in picks])
    picks = picks.merge(metadata, on="gameid", how="inner", validate="many_to_one")
    if picks.empty:
        raise ValueError("No picks match the games dataframe")
    picks["team"] = picks["team"].astype("string").str.strip()
    picks["side"] = picks["side"].astype("string").str.strip().str.title()
    picks["champion"] = picks["champion"].astype("string").str.strip()
    picks["player_id"] = _player_identity(picks)
    picks["result"] = pd.to_numeric(picks["result"], errors="coerce")
    picks = add_prior_games(picks)

    elo = compute_elo_features(games)
    games = games.merge(elo, on="gameid", how="left", validate="one_to_one")
    games = games.sort_values(
        ["date", "game_number", "gameid"], kind="stable", na_position="last"
    )
    picks_by_game = {str(game_id): group for game_id, group in picks.groupby("gameid", sort=False)}
    pool_cache: dict[pd.Timestamp, tuple[dict[tuple[str, str], float], dict[str, set[str]], float]] = {}
    prior_champions: dict[str, set[str]] = {}
    records: list[dict[str, Any]] = []

    for game in games.itertuples(index=False):
        game_id = str(game.gameid)
        game_date = game.date
        if pd.isna(game_date) or pd.isna(game.game_number):
            continue
        blue_team = str(game.blue_team)
        red_team = str(game.red_team)
        winner = None if pd.isna(game.winner_team) else str(game.winner_team)
        game_picks = picks_by_game.get(game_id)
        if game_picks is None or game_picks.empty:
            continue
        series_id = str(game.series_id)
        blocked_champions = prior_champions.setdefault(series_id, set())
        if winner not in {blue_team, red_team}:
            blocked_champions.update(game_picks["champion"].dropna().astype(str))
            continue

        cutoff = pd.Timestamp(game_date).normalize()
        if cutoff not in pool_cache:
            historical = (
                picks.iloc[0:0].copy()
                if getattr(pools_fn, "incremental", False)
                else picks.loc[picks["date"].lt(cutoff)].copy()
            )
            pools = pools_fn(historical, as_of_date=cutoff)
            if not isinstance(pools, pd.DataFrame):
                raise TypeError("pools_fn must return a pandas DataFrame")
            pool_cache[cutoff] = _clean_pools(pools)
        pool_rates, comfort_by_player, prior = pool_cache[cutoff]
        teams: dict[str, pd.DataFrame] = {}
        for side, team_name in (("Blue", blue_team), ("Red", red_team)):
            team_picks = game_picks.loc[
                game_picks["team"].eq(team_name) & game_picks["side"].eq(side)
            ].copy()
            teams[side] = team_picks
        if teams["Blue"].empty or teams["Red"].empty:
            continue

        comfort_sums: dict[str, float] = {}
        first_time_counts: dict[str, int] = {}
        depletion_depths: dict[str, float] = {}
        for side, team_picks in teams.items():
            team_rates = []
            numerator = 0
            denominator = 0
            for pick in team_picks.itertuples(index=False):
                player_id = None if pd.isna(pick.player_id) else str(pick.player_id)
                champion = None if pd.isna(pick.champion) else str(pick.champion)
                if champion is not None and champion:
                    team_rates.append(
                        pool_rates.get((player_id, champion), prior)
                        if player_id is not None
                        else prior
                    )
                    comfort_pool = comfort_by_player.get(player_id, set()) if player_id else set()
                    denominator += len(comfort_pool)
                    numerator += len(comfort_pool.intersection(blocked_champions))
            comfort_sums[side] = float(np.sum(team_rates))
            prior_games = pd.to_numeric(team_picks["prior_games"], errors="coerce")
            first_time_counts[side] = int(prior_games.eq(0).sum())
            depletion_depths[side] = numerator / denominator if denominator else float("nan")

        blue_strength = float(game.team_strength_diff)
        for side, own_team, opponent, sign in (
            ("Blue", blue_team, red_team, 1.0),
            ("Red", red_team, blue_team, -1.0),
        ):
            own_picks = teams[side]
            other_side = "Red" if side == "Blue" else "Blue"
            records.append(
                {
                    "series_id": series_id,
                    "gameid": game_id,
                    "date": cutoff,
                    "league": str(game.league),
                    "team": own_team,
                    "opponent": opponent,
                    "side": side,
                    "win": int(winner == own_team),
                    "team_strength_diff": sign * blue_strength,
                    "comfort_sum_diff": comfort_sums[side] - comfort_sums[other_side],
                    "first_time_count_diff": first_time_counts[side] - first_time_counts[other_side],
                    "depletion_depth": depletion_depths[side],
                    "game_number": int(game.game_number),
                    "patch_known": bool(game.patch_known),
                    "patch": None if pd.isna(game.patch) else str(game.patch),
                    "n_team_picks": len(own_picks),
                }
            )

        played = game_picks["champion"].dropna().astype(str)
        blocked_champions.update(played)

    features = pd.DataFrame.from_records(records)
    if features.empty:
        raise ValueError("No complete, labeled game-team rows were built")
    return features.sort_values(["date", "gameid", "side"], kind="stable").reset_index(drop=True)


def _logit_values(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float).reshape(-1, 1)
    return logit(np.clip(values, 1e-6, 1 - 1e-6))


def _parse_config(config: ModelConfig | Mapping[str, Any] | None) -> ModelConfig:
    if config is None:
        parsed = ModelConfig()
    elif isinstance(config, ModelConfig):
        parsed = config
    elif isinstance(config, Mapping):
        known = {key: value for key, value in config.items() if key in ModelConfig.__dataclass_fields__}
        parsed = ModelConfig(**known)
    else:
        raise TypeError("config must be a ModelConfig, mapping, or None")
    if not 0 < parsed.validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if parsed.bootstrap_repetitions < 1:
        raise ValueError("bootstrap_repetitions must be at least 1")
    return parsed


def _temporal_split(
    frame: pd.DataFrame,
    config: ModelConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
    cutoff = pd.Timestamp(config.train_end).normalize() + pd.Timedelta(days=1) - pd.Timedelta(1, unit="ns")
    series_dates = frame.groupby("series_id", sort=False)["date"].agg(["min", "max"])
    boundary = series_dates.loc[(series_dates["min"] <= cutoff) & (series_dates["max"] > cutoff)]
    development_ids = series_dates.index[series_dates["max"] <= cutoff].astype(str).tolist()
    test_ids = series_dates.index[series_dates["min"] > cutoff].astype(str).tolist()
    if len(development_ids) < 3:
        raise ValueError("At least three pre-cutoff series are required for train/validation")
    if not test_ids:
        raise ValueError("No post-cutoff series are available for the 2026 test")

    development_dates = series_dates.loc[development_ids, "min"].sort_values(kind="stable")
    validation_count = max(1, int(np.ceil(len(development_dates) * config.validation_fraction)))
    validation_ids = development_dates.index[-validation_count:].astype(str).tolist()
    train_ids = development_dates.index[:-validation_count].astype(str).tolist()
    if not train_ids:
        raise ValueError("Temporal validation split leaves no training series")
    train = frame.loc[frame["series_id"].astype(str).isin(train_ids)].copy()
    validation = frame.loc[frame["series_id"].astype(str).isin(validation_ids)].copy()
    test = frame.loc[frame["series_id"].astype(str).isin(test_ids)].copy()
    if set(train["series_id"].astype(str)) & set(validation["series_id"].astype(str)):
        raise AssertionError("A series appears in both training and validation")
    if set(train["series_id"].astype(str)) & set(test["series_id"].astype(str)):
        raise AssertionError("A series appears in both training and test")
    if set(validation["series_id"].astype(str)) & set(test["series_id"].astype(str)):
        raise AssertionError("A series appears in both validation and test")
    return train, validation, test, tuple(sorted(boundary.index.astype(str)))


def _build_pipeline(feature_columns: tuple[str, ...], *, dense: bool = False) -> ColumnTransformer:
    numeric = [column for column in feature_columns if column in NUMERIC_FEATURES]
    categorical = [column for column in feature_columns if column in CATEGORICAL_FEATURES]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=not dense),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.0 if dense else 1.0,
        verbose_feature_names_out=True,
    )


def _fit_calibrated_model(
    name: str,
    feature_columns: tuple[str, ...],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    seed: int,
    boosting: bool = False,
) -> FittedWinModel:
    transformer = _build_pipeline(feature_columns, dense=boosting)
    estimator: Any
    if boosting:
        estimator = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=seed,
            early_stopping=False,
        )
    else:
        estimator = LogisticRegression(alpha=1.0, max_iter=1_000, solver="lbfgs")
    pipeline = Pipeline([("features", transformer), ("model", estimator)])
    x_train = train.loc[:, feature_columns]
    y_train = train[TARGET_COLUMN].astype(int)
    x_validation = validation.loc[:, feature_columns]
    y_validation = validation[TARGET_COLUMN].astype(int)
    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError(f"{name} requires both outcome classes in train and validation")
    pipeline.fit(x_train, y_train)
    validation_probability = pipeline.predict_proba(x_validation)[:, 1]
    calibrator = LogisticRegression(alpha=1e-6, max_iter=1_000, solver="lbfgs")
    calibrator.fit(_logit_values(validation_probability), y_validation)
    feature_names = tuple(pipeline.named_steps["features"].get_feature_names_out())
    return FittedWinModel(name, feature_columns, pipeline, calibrator, feature_names)


def _metric_values(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    probability = np.clip(np.asarray(predicted, dtype=float), 1e-12, 1 - 1e-12)
    values = {
        "brier": float(brier_score_loss(actual, probability)),
        "log_loss": float(log_loss(actual, probability, labels=[0, 1])),
    }
    try:
        values["auc"] = float(roc_auc_score(actual, probability))
    except ValueError:
        values["auc"] = float("nan")
    return values


def _bootstrap_metric_intervals(
    test: pd.DataFrame,
    probability_columns: Mapping[str, str],
    *,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    grouped = {
        str(series_id): group.index.to_numpy()
        for series_id, group in test.groupby("series_id", sort=False)
    }
    series_ids = np.array(list(grouped), dtype=object)
    rng = np.random.default_rng(seed)
    records = []
    actual_all = test[TARGET_COLUMN].to_numpy(dtype=int)
    for model_name, column in probability_columns.items():
        probabilities = test[column].to_numpy(dtype=float)
        observed = _metric_values(actual_all, probabilities)
        bootstrap: dict[str, list[float]] = {metric: [] for metric in observed}
        for _ in range(repetitions):
            sampled_series = rng.choice(series_ids, size=len(series_ids), replace=True)
            positions = np.concatenate([grouped[str(series_id)] for series_id in sampled_series])
            sample_metrics = _metric_values(actual_all[positions], probabilities[positions])
            for metric, value in sample_metrics.items():
                if np.isfinite(value):
                    bootstrap[metric].append(value)
        for metric, value in observed.items():
            intervals = bootstrap[metric]
            low, high = (
                np.quantile(intervals, [0.025, 0.975]) if intervals else (np.nan, np.nan)
            )
            records.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "value": value,
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "n_series": len(series_ids),
                    "n_team_games": len(test),
                }
            )
    return pd.DataFrame.from_records(records)


def _bootstrap_paired_brier_difference(
    test: pd.DataFrame,
    *,
    repetitions: int,
    seed: int,
) -> dict[str, float]:
    required = {"series_id", TARGET_COLUMN, "logistic_probability", "elo_only_probability"}
    missing = sorted(required - set(test.columns))
    if missing:
        raise ValueError(f"Paired Brier comparison is missing columns: {', '.join(missing)}")
    frame = test.loc[:, sorted(required)].copy()
    frame["brier_difference"] = (
        (frame["logistic_probability"] - frame[TARGET_COLUMN]) ** 2
        - (frame["elo_only_probability"] - frame[TARGET_COLUMN]) ** 2
    )
    by_series = frame.groupby("series_id", sort=False)["brier_difference"].agg(["sum", "size"])
    sums = by_series["sum"].to_numpy(dtype=float)
    sizes = by_series["size"].to_numpy(dtype=float)
    if len(sums) < 2:
        raise ValueError("Paired Brier intervals require at least two test series")
    estimate = float(sums.sum() / sizes.sum())
    rng = np.random.default_rng(seed)
    replicates = np.empty(repetitions, dtype=float)
    for iteration in range(repetitions):
        selected = rng.integers(0, len(sums), size=len(sums))
        replicates[iteration] = sums[selected].sum() / sizes[selected].sum()
    low, high = np.quantile(replicates, [0.025, 0.975])
    return {
        "estimate": estimate,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_series": float(len(sums)),
        "n_team_games": float(len(frame)),
    }


def train_eval(
    features_df: pd.DataFrame,
    config: ModelConfig | Mapping[str, Any] | None,
) -> ModelReport:
    """Fit time-split, series-disjoint calibrated models and evaluate once on 2026."""
    parsed = _parse_config(config)
    required = {"series_id", "date", TARGET_COLUMN, *ALL_FEATURES}
    missing = sorted(required - set(features_df.columns))
    if missing:
        raise ValueError(f"Features dataframe is missing columns: {', '.join(missing)}")
    frame = features_df.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame[TARGET_COLUMN] = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")
    frame = frame.dropna(subset=["series_id", "date", TARGET_COLUMN]).copy()
    frame = frame.loc[frame[TARGET_COLUMN].isin([0, 1])].copy()
    frame["series_id"] = frame["series_id"].astype(str)
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype(object)
        frame[column] = frame[column].where(frame[column].notna(), np.nan)
        frame[column] = frame[column].replace("", np.nan)
    train, validation, test, boundary_series = _temporal_split(frame, parsed)
    feature_sets = {
        "side_only": ("side",),
        "elo_only": ("team_strength_diff",),
        "logistic": ALL_FEATURES,
    }
    models: dict[str, FittedWinModel] = {}
    validation_brier: dict[str, float] = {}
    for name, columns in feature_sets.items():
        model = _fit_calibrated_model(
            name,
            tuple(columns),
            train,
            validation,
            seed=parsed.seed,
        )
        models[name] = model
        validation_brier[name] = brier_score_loss(
            validation[TARGET_COLUMN].astype(int), model.predict_proba(validation)
        )

    if parsed.include_boosting:
        boosting = _fit_calibrated_model(
            "hist_gradient_boosting",
            ALL_FEATURES,
            train,
            validation,
            seed=parsed.seed,
            boosting=True,
        )
        boosting_brier = brier_score_loss(
            validation[TARGET_COLUMN].astype(int), boosting.predict_proba(validation)
        )
        validation_brier["hist_gradient_boosting"] = float(boosting_brier)
        if boosting_brier < validation_brier["elo_only"] - BOOSTING_MIN_BRIER_IMPROVEMENT:
            models["hist_gradient_boosting"] = boosting

    predictions = test[
        ["series_id", "gameid", "date", "team", "opponent", "side", TARGET_COLUMN]
    ].copy().reset_index(drop=True)
    probability_columns: dict[str, str] = {}
    for name, model in models.items():
        column = f"{name}_probability"
        predictions[column] = model.predict_proba(test)
        probability_columns[name] = column
    metrics = _bootstrap_metric_intervals(
        predictions,
        probability_columns,
        repetitions=parsed.bootstrap_repetitions,
        seed=parsed.seed,
    )
    paired_brier_difference = _bootstrap_paired_brier_difference(
        predictions,
        repetitions=parsed.bootstrap_repetitions,
        seed=parsed.seed + 1,
    )

    logistic = models["logistic"]
    coefficients = logistic.pipeline.named_steps["model"].coef_[0]
    importance = pd.DataFrame(
        {"feature": logistic.feature_names, "coefficient": coefficients}
    )
    importance["absolute_coefficient"] = importance["coefficient"].abs()
    importance = importance.sort_values(
        "absolute_coefficient", ascending=False, kind="stable"
    ).reset_index(drop=True)
    return ModelReport(
        metrics=metrics,
        predictions=predictions,
        models=models,
        feature_importance=importance,
        train_series=tuple(sorted(train["series_id"].unique())),
        validation_series=tuple(sorted(validation["series_id"].unique())),
        test_series=tuple(sorted(test["series_id"].unique())),
        boundary_series=boundary_series,
        validation_brier=validation_brier,
        train_end=parsed.train_end,
        paired_brier_difference=paired_brier_difference,
    )


def explain(model: FittedWinModel, row: pd.DataFrame | pd.Series) -> list[tuple[str, float]]:
    """Return exact coefficient-times-transformed-feature contributions, largest first."""
    estimator = model.pipeline.named_steps["model"]
    if not hasattr(estimator, "coef_"):
        raise TypeError("explain requires a linear model")
    frame = row.to_frame().T if isinstance(row, pd.Series) else row.copy()
    transformed = model.pipeline.named_steps["features"].transform(
        frame.loc[:, model.feature_columns]
    )
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    values = np.asarray(transformed, dtype=float)[0]
    contributions = [
        (name, float(coefficient * value))
        for name, coefficient, value in zip(
            model.feature_names, estimator.coef_[0], values, strict=True
        )
    ]
    return sorted(contributions, key=lambda item: abs(item[1]), reverse=True)


def format_explanation(model: FittedWinModel, row: pd.DataFrame | pd.Series) -> list[str]:
    return [
        f"{feature}: {contribution:+.4f} log-odds"
        for feature, contribution in explain(model, row)
    ]


def save_model(model: FittedWinModel, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)