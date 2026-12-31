from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import expit

PLAYER_GROUP = ("player_id", "champion")
EXPERIENCE_GROUPS = ("0", "1-2", "3+")
FIXED_EFFECT_L2 = 1e-4
LOGISTIC_MAX_ITERATIONS = 1_000
BOOTSTRAP_LOW = 0.025
BOOTSTRAP_HIGH = 0.975


def _player_ids(frame: pd.DataFrame) -> pd.Series:
    if "player_id" in frame.columns:
        player_ids = frame["player_id"].astype("string").str.strip().mask(
            frame["player_id"].astype("string").str.strip().eq("")
        )
    else:
        player_ids = pd.Series(pd.NA, index=frame.index, dtype="string")
    if "player_name" in frame.columns:
        names = frame["player_name"].astype("string").str.strip().mask(
            frame["player_name"].astype("string").str.strip().eq("")
        )
        fallback = names.map(lambda name: f"name:{name}" if not pd.isna(name) else pd.NA)
        player_ids = player_ids.fillna(fallback)
    return player_ids


def _experience_group(prior_games: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(prior_games, errors="coerce")
    groups = pd.Series(pd.NA, index=prior_games.index, dtype="string")
    groups.loc[numeric.eq(0)] = "0"
    groups.loc[numeric.between(1, 2)] = "1-2"
    groups.loc[numeric.ge(3)] = "3+"
    return groups


def add_prior_games(picks_df: pd.DataFrame) -> pd.DataFrame:
    required = {"gameid", "champion", "date"}
    missing = sorted(required - set(picks_df.columns))
    if missing:
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing)}")
    if "player_id" not in picks_df.columns and "player_name" not in picks_df.columns:
        raise ValueError("Picks dataframe requires player_id or player_name")

    result = picks_df.copy()
    result["player_id"] = _player_ids(result)
    result["champion"] = result["champion"].astype("string").str.strip()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    if result["date"].dt.tz is not None:
        result["date"] = result["date"].dt.tz_convert(None)
    result["prior_games"] = pd.Series(pd.NA, index=result.index, dtype="Int64")

    valid = result.loc[
        result["player_id"].notna()
        & result["champion"].notna()
        & result["champion"].ne("")
        & result["date"].notna()
        & result["gameid"].notna()
    ].copy()
    unique_games = valid.drop_duplicates([*PLAYER_GROUP, "gameid"]).copy()
    sort_columns = ["player_id", "champion", "date"]
    if "game_number" in unique_games.columns:
        sort_columns.append("game_number")
    sort_columns.append("gameid")
    unique_games = unique_games.sort_values(sort_columns, kind="stable")
    unique_games["prior_games"] = unique_games.groupby(list(PLAYER_GROUP), sort=False).cumcount()
    prior_by_game = unique_games[[*PLAYER_GROUP, "gameid", "prior_games"]]
    result = result.merge(
        prior_by_game,
        on=[*PLAYER_GROUP, "gameid"],
        how="left",
        suffixes=("", "_calculated"),
        validate="many_to_one",
    )
    result["prior_games"] = result.pop("prior_games_calculated").astype("Int64")
    result["experience_group"] = _experience_group(result["prior_games"])
    result.attrs["unmatched_player_rows"] = int(result["player_id"].isna().sum())
    result.attrs["unclassified_pick_rows"] = int(result["prior_games"].isna().sum())
    return result


def add_usage_share(picks_df: pd.DataFrame) -> pd.DataFrame:
    """Add prior player-champion usage as a share of the player's earlier picks."""
    required = {"gameid", "player_id", "champion", "date", "prior_games"}
    missing = sorted(required - set(picks_df.columns))
    if missing:
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing)}")
    result = picks_df.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    sort_columns = ["player_id", "date"]
    if "game_number" in result:
        sort_columns.append("game_number")
    sort_columns.append("gameid")
    unique_player_games = result.drop_duplicates(["player_id", "gameid"]).sort_values(
        sort_columns, kind="stable"
    )
    unique_player_games["prior_player_picks"] = unique_player_games.groupby(
        "player_id", sort=False
    ).cumcount()
    prior_counts = unique_player_games[["player_id", "gameid", "prior_player_picks"]]
    result = result.merge(
        prior_counts,
        on=["player_id", "gameid"],
        how="left",
        validate="many_to_one",
    )
    denominator = pd.to_numeric(result["prior_player_picks"], errors="coerce")
    numerator = pd.to_numeric(result["prior_games"], errors="coerce")
    result["usage_share"] = numerator.div(denominator.where(denominator.gt(0))).fillna(0.0)
    result.attrs["unclassified_usage_rows"] = int(result["usage_share"].isna().sum())
    return result


def _bootstrap_ci(
    series_counts: pd.DataFrame,
    numerator_column: str,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    if series_counts.empty:
        return float("nan"), float("nan")
    numerators = series_counts[numerator_column].to_numpy(dtype=float)
    denominators = series_counts["n_picks"].to_numpy(dtype=float)
    series_count = len(series_counts)
    shares = np.empty(n_boot, dtype=float)
    for iteration in range(n_boot):
        sample = rng.integers(0, series_count, size=series_count)
        denominator = denominators[sample].sum()
        shares[iteration] = numerators[sample].sum() / denominator if denominator else np.nan
    finite_shares = shares[np.isfinite(shares)]
    if finite_shares.size == 0:
        return float("nan"), float("nan")
    return (
        float(np.quantile(finite_shares, BOOTSTRAP_LOW)),
        float(np.quantile(finite_shares, BOOTSTRAP_HIGH)),
    )


def familiarity_by_game(
    picks_df: pd.DataFrame,
    n_boot: int = 2_000,
    seed: int = 42,
) -> pd.DataFrame:
    required = {"series_id", "game_number", "prior_games"}
    missing = sorted(required - set(picks_df.columns))
    if missing:
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing)}")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")

    picks = picks_df.dropna(subset=["series_id", "game_number", "prior_games"]).copy()
    picks["game_number"] = pd.to_numeric(picks["game_number"], errors="coerce")
    picks["prior_games"] = pd.to_numeric(picks["prior_games"], errors="coerce")
    picks = picks.dropna(subset=["game_number", "prior_games"])
    picks["first_time"] = picks["prior_games"].eq(0)
    picks["familiar"] = picks["prior_games"].ge(3)
    rng = np.random.default_rng(seed)
    records = []

    for game_number in range(1, 6):
        game_picks = picks.loc[picks["game_number"].eq(game_number)]
        if game_picks.empty:
            records.append(
                {
                    "game_number": game_number,
                    "share_first_time": np.nan,
                    "share_familiar": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "ci_low_first_time": np.nan,
                    "ci_high_first_time": np.nan,
                    "ci_low_familiar": np.nan,
                    "ci_high_familiar": np.nan,
                    "n_picks": 0,
                    "n_series": 0,
                }
            )
            continue

        counts = (
            game_picks.groupby("series_id", sort=False)
            .agg(
                first_time=("first_time", "sum"),
                familiar=("familiar", "sum"),
                n_picks=("prior_games", "size"),
            )
            .reset_index()
        )
        n_picks = int(counts["n_picks"].sum())
        share_first_time = float(counts["first_time"].sum() / n_picks)
        share_familiar = float(counts["familiar"].sum() / n_picks)
        low_first, high_first = _bootstrap_ci(counts, "first_time", n_boot, rng)
        low_familiar, high_familiar = _bootstrap_ci(counts, "familiar", n_boot, rng)
        records.append(
            {
                "game_number": game_number,
                "share_first_time": share_first_time,
                "share_familiar": share_familiar,
                "ci_low": low_familiar,
                "ci_high": high_familiar,
                "ci_low_first_time": low_first,
                "ci_high_first_time": high_first,
                "ci_low_familiar": low_familiar,
                "ci_high_familiar": high_familiar,
                "n_picks": n_picks,
                "n_series": len(counts),
            }
        )
    return pd.DataFrame.from_records(records)


def locked_pool_share(
    picks_df: pd.DataFrame,
    pools_df: pd.DataFrame,
    series_df: pd.DataFrame,
) -> pd.DataFrame:
    required_picks = {"series_id", "gameid", "game_number", "player_id", "champion"}
    missing_picks = sorted(required_picks - set(picks_df.columns))
    if missing_picks:
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing_picks)}")
    missing_pools = sorted({"player_id", "champion"} - set(pools_df.columns))
    if missing_pools:
        raise ValueError(f"Pools dataframe is missing columns: {', '.join(missing_pools)}")
    missing_series = sorted({"series_id", "start_date"} - set(series_df.columns))
    if missing_series:
        raise ValueError(f"Series dataframe is missing columns: {', '.join(missing_series)}")
    if "as_of_date" not in pools_df.attrs:
        raise ValueError("pools_df must carry its exclusive as_of_date metadata")

    pool_cutoff = pd.Timestamp(pools_df.attrs["as_of_date"])
    series_dates = series_df.set_index("series_id")["start_date"]
    if series_dates.isna().any():
        raise ValueError("Every target series must have a start_date for leak-safe pools")
    if any(pool_cutoff > pd.Timestamp(start_date) for start_date in series_dates.dropna()):
        raise ValueError("Pool cutoff must not be after series start")

    comfort_by_player = {
        str(player_id): set(player_pools["champion"].astype(str))
        for player_id, player_pools in pools_df.dropna(subset=["player_id", "champion"])
        .groupby("player_id", sort=False)
    }
    picks = picks_df.copy()
    picks["game_number"] = pd.to_numeric(picks["game_number"], errors="coerce")
    picks = picks.dropna(subset=["series_id", "gameid", "game_number", "player_id", "champion"])
    target_series = set(series_df["series_id"].dropna())
    picks = picks.loc[picks["series_id"].isin(target_series)]
    records = []

    for series_id, series_picks in picks.groupby("series_id", sort=False):
        prior_champions: set[str] = set()
        for game_number, game_picks in series_picks.groupby("game_number", sort=True):
            for _, row in game_picks.iterrows():
                player_id = str(row["player_id"])
                player_pool = comfort_by_player.get(player_id, set())
                blocked = player_pool.intersection(prior_champions)
                record = {
                    "series_id": series_id,
                    "gameid": row["gameid"],
                    "game_number": int(game_number),
                    "player_id": player_id,
                    "champion": str(row["champion"]),
                    "pool_size": len(player_pool),
                    "blocked_count": len(blocked),
                    "share_blocked": len(blocked) / len(player_pool) if player_pool else np.nan,
                }
                for optional_column in ("position", "team", "player_name", "result"):
                    if optional_column in game_picks.columns:
                        record[optional_column] = row[optional_column]
                records.append(record)
            prior_champions.update(game_picks["champion"].astype(str))

    return pd.DataFrame.from_records(records)


def _categorical_indicators(values: pd.Series) -> tuple[csr_matrix, int]:
    codes, categories = pd.factorize(values.astype("string"), sort=True)
    category_count = len(categories)
    selected = codes > 0
    matrix = csr_matrix(
        (
            np.ones(int(selected.sum()), dtype=float),
            (np.flatnonzero(selected), codes[selected] - 1),
        ),
        shape=(len(values), max(0, category_count - 1)),
    )
    return matrix, category_count


def experience_effect(
    picks_df: pd.DataFrame,
    *,
    champion_patch_fixed_effects: bool = False,
    usage_share: bool = False,
) -> dict[str, Any]:
    required = {"series_id", "player_id", "team", "prior_games", "result"}
    if usage_share:
        required.add("usage_share")
    if champion_patch_fixed_effects:
        required.update({"champion", "patch"})
    missing = sorted(required - set(picks_df.columns))
    if missing:
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing)}")
    frame = picks_df.dropna(subset=list(required)).copy()
    frame["result"] = pd.to_numeric(frame["result"], errors="coerce")
    frame["prior_games"] = pd.to_numeric(frame["prior_games"], errors="coerce")
    frame = frame.loc[frame["result"].isin([0, 1]) & frame["prior_games"].ge(0)].copy()
    frame["experience_group"] = _experience_group(frame["prior_games"])
    frame = frame.dropna(subset=["experience_group"])
    if frame.empty or frame["series_id"].nunique() < 2:
        raise ValueError("Experience effect requires valid picks from at least two series")
    if not usage_share and not set(EXPERIENCE_GROUPS).issubset(set(frame["experience_group"].unique())):
        raise ValueError("Experience effect requires 0, 1-2, and 3+ prior-game groups")

    frame["team"] = frame["team"].astype("string")
    frame["player_id"] = frame["player_id"].astype("string")
    if usage_share:
        share = pd.to_numeric(frame["usage_share"], errors="coerce")
        frame = frame.loc[share.between(0, 1)].copy()
    team_matrix, team_categories = _categorical_indicators(frame["team"])
    player_matrix, player_categories = _categorical_indicators(frame["player_id"])
    if usage_share:
        share = pd.to_numeric(frame["usage_share"], errors="coerce")
        experience_matrix = csr_matrix((share.to_numpy(dtype=float) * 10).reshape(-1, 1))
        target_index = 1
    else:
        experience_matrix = csr_matrix(
            np.column_stack(
                [
                    frame["experience_group"].eq("1-2").to_numpy(dtype=float),
                    frame["experience_group"].eq("3+").to_numpy(dtype=float),
                ]
            )
        )
        target_index = 2
    matrices = [
        csr_matrix(np.ones((len(frame), 1), dtype=float)),
        experience_matrix,
        team_matrix,
        player_matrix,
    ]
    champion_patch_categories = 0
    if champion_patch_fixed_effects:
        frame["champion_patch"] = (
            frame["champion"].astype("string") + "@" + frame["patch"].astype("string")
        )
        champion_patch_matrix, champion_patch_categories = _categorical_indicators(
            frame["champion_patch"]
        )
        matrices.append(champion_patch_matrix)
    design = hstack(matrices, format="csr")
    observations = frame["result"].to_numpy(dtype=float)
    coefficient_count = design.shape[1]
    penalty_mask = np.ones(coefficient_count, dtype=float)
    penalty_mask[: target_index + 1] = 0
    objective_scale = float(len(frame))

    def objective(coefficients: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.asarray(design @ coefficients).ravel()
        probabilities = expit(logits)
        loss = np.logaddexp(0, logits).sum() - observations @ logits
        loss += 0.5 * FIXED_EFFECT_L2 * np.sum(penalty_mask * coefficients**2)
        gradient = np.asarray(design.T @ (probabilities - observations)).ravel()
        gradient += FIXED_EFFECT_L2 * penalty_mask * coefficients
        return float(loss / objective_scale), gradient / objective_scale

    fit = minimize(
        objective,
        np.zeros(coefficient_count, dtype=float),
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": LOGISTIC_MAX_ITERATIONS,
            "ftol": 1e-12,
            "gtol": 5e-5,
            "maxls": 60,
            "maxcor": 20,
        },
    )
    if not fit.success:
        gradient_size = float(np.max(np.abs(fit.jac)))
        raise RuntimeError(
            "Experience fixed-effect logistic regression failed after "
            f"{fit.nit} iterations (gradient infinity norm {gradient_size:.6g}): {fit.message}"
        )

    coefficients = fit.x
    probabilities = expit(np.asarray(design @ coefficients).ravel())
    weights = probabilities * (1 - probabilities)
    hessian_diagonal = np.asarray(design.power(2).T @ weights).ravel()
    hessian_diagonal += FIXED_EFFECT_L2 * penalty_mask
    hessian_diagonal = np.maximum(hessian_diagonal, 1e-10)

    def hessian_product(vector: np.ndarray) -> np.ndarray:
        projected = np.asarray(design @ vector).ravel()
        return np.asarray(design.T @ (weights * projected)).ravel() + (
            FIXED_EFFECT_L2 * penalty_mask * vector
        )

    hessian = LinearOperator(
        (coefficient_count, coefficient_count),
        matvec=hessian_product,
        dtype=float,
    )
    preconditioner = LinearOperator(
        (coefficient_count, coefficient_count),
        matvec=lambda vector: vector / hessian_diagonal,
        dtype=float,
    )
    target = np.zeros(coefficient_count, dtype=float)
    target[target_index] = 1.0
    direction, solve_info = cg(
        hessian,
        target,
        rtol=1e-8,
        atol=1e-10,
        maxiter=2_000,
        M=preconditioner,
    )
    if solve_info != 0:
        raise RuntimeError(f"Cluster-robust covariance solve did not converge: {solve_info}")

    score_projection = (observations - probabilities) * np.asarray(design @ direction).ravel()
    cluster_scores = (
        pd.DataFrame({"series_id": frame["series_id"].to_numpy(), "score": score_projection})
        .groupby("series_id", sort=False)["score"]
        .sum()
        .to_numpy()
    )
    cluster_count = len(cluster_scores)
    if cluster_count < 2:
        raise ValueError("Cluster-robust errors require at least two series")
    correction = (cluster_count / (cluster_count - 1)) * (
        (len(frame) - 1) / max(1, len(frame) - coefficient_count)
    )
    variance = correction * float(np.sum(cluster_scores**2))
    standard_error = float(np.sqrt(max(variance, 0)))
    coefficient = float(coefficients[target_index])
    ci_low = coefficient - 1.96 * standard_error
    ci_high = coefficient + 1.96 * standard_error
    if usage_share:
        label = "Effect per 10 percentage point increase in the player's prior champion usage share"
        effect_mode = "usage_share_per_10pp"
    else:
        label = "Effect for 3+ vs 0 prior games"
        effect_mode = "prior_game_count"
    controls = "team, player, and champion-patch" if champion_patch_fixed_effects else "team and player"
    text = f"{label}, controlling for {controls}: {coefficient:.3f} (95% CI {ci_low:.3f} to {ci_high:.3f})"
    return {
        "coefficient": coefficient,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "interval": (ci_low, ci_high),
        "n": len(frame),
        "cluster_count": cluster_count,
        "team_categories": team_categories,
        "player_categories": player_categories,
        "n_champion_patch_categories": champion_patch_categories,
        "effect_mode": effect_mode,
        "text": text,
    }