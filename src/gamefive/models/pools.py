import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta

POOL_COLUMNS = (
    "player_id",
    "champion",
    "n",
    "wins",
    "p_raw",
    "p_shrunk",
    "p_low",
    "p_high",
    "last_played",
)
MAX_K = 1_000_000.0
CI_TAIL = 0.025


def _validate_cells(cells_df: pd.DataFrame) -> pd.DataFrame:
    missing = sorted({"wins", "n"} - set(cells_df.columns))
    if missing:
        raise ValueError(f"Cells dataframe is missing columns: {', '.join(missing)}")
    cells = cells_df[["wins", "n"]].copy()
    cells["wins"] = pd.to_numeric(cells["wins"], errors="coerce")
    cells["n"] = pd.to_numeric(cells["n"], errors="coerce")
    invalid = (
        cells["wins"].isna()
        | cells["n"].isna()
        | cells["wins"].lt(0)
        | cells["n"].lt(0)
        | cells["wins"].gt(cells["n"])
        | ~np.isfinite(cells["wins"].fillna(0).to_numpy(dtype=float))
        | ~np.isfinite(cells["n"].fillna(0).to_numpy(dtype=float))
    )
    if invalid.any():
        raise ValueError("Cells must have finite counts with 0 <= wins <= n")
    return cells.loc[cells["n"].gt(0)].astype(float)


def _warn_max_k() -> float:
    warnings.warn(
        f"Observed variance below binomial noise; using k={MAX_K}",
        RuntimeWarning,
        stacklevel=2,
    )
    return MAX_K


def estimate_k(cells_df: pd.DataFrame) -> float:
    cells = _validate_cells(cells_df)
    if cells.empty:
        return _warn_max_k()

    n = cells["n"].to_numpy(dtype=float)
    wins = cells["wins"].to_numpy(dtype=float)
    prior = float(wins.sum() / n.sum())
    if prior <= 0 or prior >= 1:
        return _warn_max_k()

    rates = wins / n
    observed_variance = float(np.var(rates, ddof=1)) if len(rates) > 1 else 0.0
    mean_inverse_n = float(np.mean(1 / n))
    if mean_inverse_n >= 1:
        return _warn_max_k()

    binomial_noise = prior * (1 - prior) * mean_inverse_n
    between_cell_variance = (observed_variance - binomial_noise) / (1 - mean_inverse_n)
    if not np.isfinite(between_cell_variance) or between_cell_variance <= 0:
        return _warn_max_k()

    k = prior * (1 - prior) / between_cell_variance - 1
    if not np.isfinite(k) or k >= MAX_K:
        return MAX_K
    return max(0.0, float(k))


def shrunk_rate(wins: float, n: float, p_prior: float, k: float) -> float:
    wins = float(wins)
    n = float(n)
    p_prior = float(p_prior)
    k = float(k)
    if not np.isfinite([wins, n, p_prior, k]).all():
        raise ValueError("wins, n, p_prior, and k must be finite")
    if n < 0 or wins < 0 or wins > n:
        raise ValueError("Counts must satisfy 0 <= wins <= n")
    if not 0 <= p_prior <= 1:
        raise ValueError("p_prior must be between 0 and 1")
    if k < 0:
        raise ValueError("k must be non-negative")
    if n == 0:
        return p_prior
    if n + k == 0:
        return p_prior
    return (wins + k * p_prior) / (n + k)


def _as_of_timestamp(as_of_date: Any) -> pd.Timestamp:
    as_of = pd.Timestamp(as_of_date)
    if pd.isna(as_of):
        raise ValueError("as_of_date must be a valid date")
    if as_of.tzinfo is not None:
        as_of = as_of.tz_convert(None)
    return as_of


def _empty_pools(filters: dict[str, int] | None = None) -> pd.DataFrame:
    result = pd.DataFrame(columns=POOL_COLUMNS)
    result.attrs["filters"] = filters or {}
    return result


def build_player_pools(
    picks_df: pd.DataFrame,
    as_of_date: Any,
    min_games: int = 1,
) -> pd.DataFrame:
    required = {"champion", "date", "result"}
    missing = sorted(required - set(picks_df.columns))
    if missing:
        raise ValueError(f"Picks dataframe is missing columns: {', '.join(missing)}")
    if "player_id" not in picks_df.columns and "player_name" not in picks_df.columns:
        raise ValueError("Picks dataframe requires player_id or player_name")
    if min_games < 1:
        raise ValueError("min_games must be at least 1")
    cutoff = _as_of_timestamp(as_of_date)
    frame = picks_df.copy()
    filters: dict[str, int] = {"input_rows": len(frame)}

    def retain(mask: pd.Series, name: str) -> None:
        nonlocal frame
        valid_mask = mask.fillna(False).astype(bool)
        filters[name] = len(frame) - int(valid_mask.sum())
        frame = frame.loc[valid_mask].copy()

    if "participation_status" in frame.columns:
        retain(
            frame["participation_status"].astype("string").str.strip().str.lower().eq("active"),
            "inactive_or_unknown_status",
        )
    if "position" in frame.columns:
        position = frame["position"].astype("string").str.strip().str.lower()
        retain(position.notna() & position.ne("") & ~position.isin({"team", "inactive"}), "non_player_rows")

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
    retain(frame["_player_id"].notna(), "missing_player_identity")

    frame["champion"] = frame["champion"].astype("string").str.strip()
    retain(frame["champion"].notna() & frame["champion"].ne(""), "missing_champion")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].dt.tz is not None:
        frame["date"] = frame["date"].dt.tz_convert(None)
    retain(frame["date"].notna(), "invalid_date")
    frame["result"] = pd.to_numeric(frame["result"], errors="coerce")
    retain(frame["result"].isin([0, 1]), "invalid_result")
    retain(frame["date"].lt(cutoff), "not_before_as_of_date")

    if "gameid" in frame.columns:
        before_deduplication = len(frame)
        frame = frame.drop_duplicates(["_player_id", "champion", "gameid"])
        filters["duplicate_player_game_rows"] = before_deduplication - len(frame)

    if frame.empty:
        result = _empty_pools(filters)
        result.attrs["as_of_date"] = cutoff.isoformat()
        return result

    cells = (
        frame.groupby(["_player_id", "champion"], sort=True)
        .agg(n=("result", "size"), wins=("result", "sum"), last_played=("date", "max"))
        .reset_index()
        .rename(columns={"_player_id": "player_id"})
    )
    prior = float(cells["wins"].sum() / cells["n"].sum())
    k = estimate_k(cells[["wins", "n"]])
    cells["p_raw"] = cells["wins"] / cells["n"]
    cells["p_shrunk"] = [
        shrunk_rate(wins, n, prior, k)
        for wins, n in zip(cells["wins"], cells["n"], strict=True)
    ]
    prior_alpha = max(prior * k, np.finfo(float).eps)
    prior_beta = max((1 - prior) * k, np.finfo(float).eps)
    cells["p_low"] = beta.ppf(CI_TAIL, cells["wins"] + prior_alpha, cells["n"] - cells["wins"] + prior_beta)
    cells["p_high"] = beta.ppf(
        1 - CI_TAIL,
        cells["wins"] + prior_alpha,
        cells["n"] - cells["wins"] + prior_beta,
    )
    before_min_games = len(cells)
    cells = cells.loc[cells["n"].ge(min_games), list(POOL_COLUMNS)]
    filters["below_min_games"] = before_min_games - len(cells)
    cells = cells.sort_values(
        ["player_id", "p_shrunk", "n", "champion"],
        ascending=[True, False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    cells.attrs["as_of_date"] = cutoff.isoformat()
    cells.attrs["p_prior"] = prior
    cells.attrs["k"] = k
    cells.attrs["filters"] = filters
    return cells


def comfort_set(
    pools_df: pd.DataFrame,
    min_n: int = 3,
    top_share: float = 0.8,
) -> pd.DataFrame:
    required = {"player_id", "champion", "n", "p_shrunk"}
    missing = sorted(required - set(pools_df.columns))
    if missing:
        raise ValueError(f"Pools dataframe is missing columns: {', '.join(missing)}")
    if min_n < 1:
        raise ValueError("min_n must be at least 1")
    if not np.isfinite(top_share) or not 0 < top_share <= 1:
        raise ValueError("top_share must be greater than 0 and at most 1")
    if pools_df.empty:
        return pools_df.copy()

    pools = pools_df.copy().reset_index(drop=True)
    pools["_usage"] = pd.to_numeric(pools["n"], errors="raise")
    pools["_total_usage"] = pools.groupby("player_id", sort=False, dropna=False)["_usage"].transform(
        "sum"
    )
    eligible = pools.loc[pools["_usage"].ge(min_n)].sort_values(
        ["player_id", "p_shrunk", "n", "champion"],
        ascending=[True, False, False, True],
        kind="stable",
    )
    eligible["_cumulative_usage"] = eligible.groupby(
        "player_id", sort=False, dropna=False
    )["_usage"].cumsum()
    eligible["_previous_usage"] = eligible["_cumulative_usage"] - eligible["_usage"]
    selected = eligible.loc[
        eligible["_previous_usage"] < top_share * eligible["_total_usage"]
    ]
    result = selected.drop(
        columns=["_usage", "_total_usage", "_cumulative_usage", "_previous_usage"]
    ).reset_index(drop=True)
    result.attrs = pools_df.attrs.copy()
    return result