"""Generate predictions for an upcoming round.

Takes a fitted model, the feature store, and a target round, then
produces per-player P(ATS) predictions with model-vs-market edge.
"""

from __future__ import annotations

import logging
import sqlite3

import numpy as np
import pandas as pd

from src.config import ELIGIBLE_POSITION_CODES
from src.features.feature_store import build_feature_store
from src.models.baseline import BaseModel
from src.odds.devig import devig_betfair_market, devig_binary, devig_bookmaker_ats

LOGGER = logging.getLogger(__name__)


def predict_round(
    model: BaseModel,
    feature_store: pd.DataFrame,
    season: int,
    round_number: int,
    conn: sqlite3.Connection | None = None,
    exclude_player_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Generate predictions for a single round.

    Parameters
    ----------
    model : BaseModel
        Fitted model.
    feature_store : pd.DataFrame
        Full feature store (used to extract round data).
    season : int
        Season year.
    round_number : int
        Round to predict.
    conn : sqlite3.Connection, optional
        Database connection. If provided and season >= 2026, multi-bookmaker
        odds are loaded and used for edge calculation.
    exclude_player_ids : set[int], optional
        Player IDs to exclude from predictions (e.g. late withdrawals).

    Returns
    -------
    pd.DataFrame
        Predictions with columns: match_id, player_id, squad_id,
        position_code, position_group, model_prob, betfair_implied_prob,
        betfair_closing_odds, edge, is_eligible, and (if bookmaker odds
        available) best_odds, best_bookmaker, best_implied_prob.
    """
    mask = (
        (feature_store["season"] == season)
        & (feature_store["round_number"] == round_number)
    )
    round_df = feature_store[mask].copy()

    # Exclude withdrawn/dropped players
    if exclude_player_ids:
        n_before = len(round_df)
        round_df = round_df[~round_df["player_id"].isin(exclude_player_ids)]
        n_excluded = n_before - len(round_df)
        if n_excluded > 0:
            LOGGER.info(
                "Excluded %d players by ID: %s", n_excluded, exclude_player_ids,
            )

    if round_df.empty:
        LOGGER.warning("No data for season %d round %d", season, round_number)
        return pd.DataFrame(columns=[
            "match_id", "player_id", "squad_id", "round_number", "season",
            "model_prob", "edge", "is_eligible",
        ])

    # Predict (with conformal intervals if available)
    from src.models.conformal import ConformalModel

    if isinstance(model, ConformalModel):
        probs, lower, upper, is_confident = model.predict_with_intervals(round_df)
        round_df["model_prob"] = probs
        round_df["prob_lower"] = lower
        round_df["prob_upper"] = upper
        round_df["is_confident"] = is_confident
        round_df["interval_width"] = upper - lower
    else:
        model_probs = model.predict_proba(round_df)
        round_df["model_prob"] = model_probs

    # Compute edge vs market using Shin devigging where possible
    round_df = _compute_devigged_edge(round_df)

    # Enrich with multi-bookmaker odds for 2026+ seasons
    if conn is not None and season >= 2026:
        round_df = _add_bookmaker_odds(round_df, conn, round_number, season)

    # Mark eligibility — use best_implied_prob when available (bookmaker we'd bet with)
    implied_col = (
        "best_implied_prob"
        if "best_implied_prob" in round_df.columns
        else "betfair_implied_prob"
    )
    round_df["is_eligible"] = (
        round_df["position_code"].isin(ELIGIBLE_POSITION_CODES)
        & round_df[implied_col].notna()
        & (round_df[implied_col] > 0)
    )
    # Filter out low-confidence predictions (conformal intervals too wide)
    if "is_confident" in round_df.columns:
        n_before = round_df["is_eligible"].sum()
        round_df["is_eligible"] = round_df["is_eligible"] & round_df["is_confident"]
        n_filtered = n_before - round_df["is_eligible"].sum()
        if n_filtered > 0:
            LOGGER.info(
                "Conformal filter: removed %d low-confidence predictions", n_filtered,
            )

    # Add player name from DB
    if conn is not None:
        round_df = _add_player_names(round_df, conn, season)

    # Add per-match rank by model probability (1 = most likely to score)
    round_df["match_rank"] = (
        round_df.groupby("match_id")["model_prob"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    # Select output columns — include per-bookmaker odds columns
    output_cols = [
        "match_id", "player_id", "player_name", "squad_name",
        "squad_id", "opponent_squad_id",
        "round_number", "season",
        "position_code", "position_group", "is_starter", "is_home",
        "model_prob", "match_rank",
        "betfair_implied_prob", "betfair_closing_odds",
        "devigged_true_prob",
        "prob_lower", "prob_upper", "interval_width", "is_confident",
        "edge", "is_eligible",
        "best_odds", "best_bookmaker", "best_implied_prob",
    ]
    # Append any odds_<bookmaker> columns
    odds_cols = sorted([c for c in round_df.columns if c.startswith("odds_")])
    output_cols.extend(odds_cols)

    available = [c for c in output_cols if c in round_df.columns]
    result = round_df[available].copy()

    # Sort by match then rank
    result = result.sort_values(
        ["match_id", "match_rank"], ascending=[True, True],
    )

    LOGGER.info(
        "Predictions for season %d round %d: %d players, %d eligible, %d with positive edge",
        season, round_number, len(result),
        result["is_eligible"].sum(),
        (result["edge"] > 0).sum() if "edge" in result.columns else 0,
    )

    return result.reset_index(drop=True)


def _compute_devigged_edge(df: pd.DataFrame) -> pd.DataFrame:
    """Compute edge using binary devigging on Betfair back/lay prices.

    ATS markets are non-mutually-exclusive — standard devigging (Shin,
    multiplicative to sum=1) is wrong. Instead, we devig each player's
    binary market individually using the back/lay midpoint.

    When lay price data is available via betfair_spread, uses
    ``devig_binary(back, lay)`` for precise per-player true probability.
    Otherwise falls back to a ~2% Betfair commission estimate.

    Parameters
    ----------
    df : pd.DataFrame
        Round predictions with betfair_closing_odds, betfair_implied_prob,
        betfair_spread, and model_prob columns.

    Returns
    -------
    pd.DataFrame
        With updated ``edge`` and new ``devigged_true_prob`` columns.
    """
    if "betfair_closing_odds" not in df.columns:
        df["edge"] = np.nan
        return df

    df["devigged_true_prob"] = np.nan
    df["edge"] = np.nan

    has_spread = "betfair_spread" in df.columns
    n_binary = 0
    n_fallback = 0

    for idx in df.index:
        back = df.loc[idx, "betfair_closing_odds"]
        if pd.isna(back) or back <= 1.0:
            continue

        lay = None
        if has_spread:
            spread = df.loc[idx, "betfair_spread"]
            if pd.notna(spread) and spread != 0:
                # spread = back - lay (from betfair.py)
                lay = back - spread
                if lay <= 1.0:
                    lay = None

        true_prob = devig_binary(back, lay)
        df.loc[idx, "devigged_true_prob"] = true_prob
        df.loc[idx, "edge"] = df.loc[idx, "model_prob"] - true_prob

        if lay is not None:
            n_binary += 1
        else:
            n_fallback += 1

    n_total = df["betfair_closing_odds"].notna().sum()
    if n_total > 0:
        LOGGER.info(
            "Betfair devigging: %d binary (back/lay), %d fallback (~2%% est), %d total",
            n_binary, n_fallback, n_total,
        )

    return df


def _add_player_names(
    df: pd.DataFrame,
    conn: sqlite3.Connection,
    season: int,
) -> pd.DataFrame:
    """Add player_name and squad_name columns from team_lists or players table.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain player_id and squad_id columns.
    conn : sqlite3.Connection
        Database connection.
    season : int
        Season year.

    Returns
    -------
    pd.DataFrame
        With player_name and squad_name columns added.
    """
    from src.db import table_exists

    name_df = pd.DataFrame()

    # Try team_lists first (has player_name and squad_name directly)
    tl_table = f"team_lists_{season}"
    if table_exists(conn, tl_table):
        name_df = pd.read_sql_query(
            f"SELECT DISTINCT player_id, player_name, squad_id, squad_name "
            f"FROM {tl_table} WHERE player_id IS NOT NULL",
            conn,
        )

    # Merge on (player_id, squad_id) to handle transfers correctly
    if not name_df.empty and "squad_id" in df.columns and "squad_id" in name_df.columns:
        df = df.merge(name_df, on=["player_id", "squad_id"], how="left")
    elif not name_df.empty:
        name_df = name_df.drop(columns=["squad_id", "squad_name"], errors="ignore")
        df = df.merge(name_df, on="player_id", how="left")

    # Fallback to players table for player_name
    if "player_name" not in df.columns or df["player_name"].isna().all():
        for yr in [season, season - 1]:
            p_table = f"players_{yr}"
            if table_exists(conn, p_table):
                fallback = pd.read_sql_query(
                    f"SELECT DISTINCT player_id, display_name AS player_name FROM {p_table}",
                    conn,
                )
                if "player_name" not in df.columns:
                    df = df.merge(fallback, on="player_id", how="left")
                else:
                    mask = df["player_name"].isna()
                    if mask.any():
                        lookup = fallback.set_index("player_id")["player_name"]
                        df.loc[mask, "player_name"] = df.loc[mask, "player_id"].map(lookup)
                break

    # Fallback for squad_name: resolve from teams master table
    if "squad_name" not in df.columns:
        df["squad_name"] = None
    if df["squad_name"].isna().any() and "squad_id" in df.columns:
        teams_df = pd.read_sql_query("SELECT squad_id, squad_name FROM teams", conn)
        lookup = teams_df.set_index("squad_id")["squad_name"]
        mask = df["squad_name"].isna()
        df.loc[mask, "squad_name"] = df.loc[mask, "squad_id"].map(lookup)

    if "player_name" not in df.columns:
        df["player_name"] = None

    return df


def build_and_predict_round(
    conn: sqlite3.Connection,
    model: BaseModel,
    training_store: pd.DataFrame,
    season: int,
    round_number: int,
    exclude_player_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Build features for a round and generate predictions.

    This is the main entry point for weekly pipeline predictions.
    It rebuilds features for the target round using latest data,
    fits the model on all prior data, and predicts.

    Parameters
    ----------
    conn : sqlite3.Connection
        Database connection.
    model : BaseModel
        Model to fit and predict with.
    training_store : pd.DataFrame
        Historical feature store for training (all prior rounds).
    season : int
        Target season.
    round_number : int
        Target round.
    exclude_player_ids : set[int], optional
        Player IDs to exclude from predictions (e.g. late withdrawals).

    Returns
    -------
    pd.DataFrame
        Predictions (same format as predict_round).
    """
    # Build feature store for the target round
    LOGGER.info("Building features for season %d round %d", season, round_number)
    round_store = build_feature_store(
        conn, season, as_of_round=round_number, include_target=False,
    )

    if round_store.empty:
        LOGGER.warning("No feature store data for round %d", round_number)
        return pd.DataFrame(columns=[
            "match_id", "player_id", "squad_id", "round_number", "season",
            "model_prob", "edge", "is_eligible",
        ])

    # Fit model on training data
    if "scored_try" in training_store.columns:
        LOGGER.info("Fitting model on %d training rows", len(training_store))
        model.fit(training_store, training_store["scored_try"].values)
    else:
        LOGGER.warning("No scored_try in training store; model must be pre-fitted")

    # Predict
    return predict_round(
        model, round_store, season, round_number,
        exclude_player_ids=exclude_player_ids,
    )


def _add_bookmaker_odds(
    df: pd.DataFrame,
    conn: sqlite3.Connection,
    round_number: int,
    season: int,
) -> pd.DataFrame:
    """Enrich predictions with multi-bookmaker odds.

    Adds best_odds, best_bookmaker, best_implied_prob, and per-bookmaker
    price columns. Recomputes edge against the best bookmaker price.

    Parameters
    ----------
    df : pd.DataFrame
        Round predictions (must have match_id, player_id, model_prob).
    conn : sqlite3.Connection
        Database connection.
    round_number : int
        Round number.
    season : int
        Season year.

    Returns
    -------
    pd.DataFrame
        Enriched predictions.
    """
    try:
        from src.odds.bookmaker import (
            get_bookmaker_correction,
            get_round_bookmaker_odds,
        )

        bk_df = get_round_bookmaker_odds(conn, round_number, season)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Could not load bookmaker odds: %s", exc)
        return df

    if bk_df.empty:
        LOGGER.info("No bookmaker odds available for round %d", round_number)
        return df

    # Merge bookmaker odds onto predictions
    df = df.merge(
        bk_df,
        on=["match_id", "player_id"],
        how="left",
    )

    # Devig bookmaker odds: per-bookmaker margin correction
    # For ATS (non-mutually-exclusive), use empirical correction factors
    if "best_implied_prob" in df.columns and "best_bookmaker" in df.columns:
        for idx in df.index:
            bk = df.loc[idx, "best_bookmaker"]
            ip = df.loc[idx, "best_implied_prob"]
            if pd.notna(bk) and pd.notna(ip):
                correction = get_bookmaker_correction(bk)
                df.loc[idx, "best_implied_prob"] = devig_bookmaker_ats(
                    df.loc[idx, "best_odds"],
                    bookmaker_correction=correction,
                ) if pd.notna(df.loc[idx, "best_odds"]) else ip * correction

    # Recompute edge against devigged bookmaker implied prob
    if "best_implied_prob" in df.columns:
        df["edge"] = np.where(
            df["best_implied_prob"].notna(),
            df["model_prob"] - df["best_implied_prob"],
            df["edge"],
        )

    n_with_bk = df["best_odds"].notna().sum() if "best_odds" in df.columns else 0
    LOGGER.info(
        "Bookmaker odds: %d/%d players have bookmaker prices", n_with_bk, len(df)
    )

    return df
