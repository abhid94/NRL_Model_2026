"""LightGBM models for ATS prediction.

Two variants:
- GBMModel: uses all features including Betfair odds
- GBMModelNoBetfair: excludes Betfair columns (ablation study)
"""

from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.baseline import BaseModel

LOGGER = logging.getLogger(__name__)

# Columns that are IDs, metadata, or targets — never features
EXCLUDE_COLS = frozenset({
    "match_id", "player_id", "squad_id", "opponent_squad_id",
    "round_number", "season", "tries", "scored_try",
    "round_number_team_own", "round_number_context", "round_number_matchup",
    "squad_id_matchup", "squad_id_context",
    "opponent_squad_id_matchup", "opponent_squad_id_context",
    "is_home_team_own", "is_home_context",
    "position_label",
    "betfair_odds_source",
})

BETFAIR_COLS_PREFIX = "betfair_"

# Categorical columns to encode as LightGBM native categoricals
CATEGORICAL_COLS = {"position_group", "position_code", "player_edge", "odds_band"}


def _detect_features(
    df: pd.DataFrame,
    exclude_betfair: bool = False,
) -> list[str]:
    """Auto-detect feature columns from a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Feature store DataFrame.
    exclude_betfair : bool
        If True, exclude all columns starting with 'betfair_'.

    Returns
    -------
    list[str]
        Sorted list of feature column names.
    """
    features = []
    for col in df.columns:
        if col in EXCLUDE_COLS:
            continue
        if exclude_betfair and col.startswith(BETFAIR_COLS_PREFIX):
            continue
        # Only keep numeric or known categorical columns
        if df[col].dtype in ("float64", "float32", "int64", "int32", "bool"):
            features.append(col)
        elif col in CATEGORICAL_COLS:
            features.append(col)
    return sorted(features)


class GBMModel(BaseModel):
    """LightGBM model using all available features.

    Handles NaN natively. Encodes categorical columns as LightGBM
    native categoricals for proper split handling.

    Parameters
    ----------
    n_estimators : int
        Number of boosting rounds.
    max_depth : int
        Maximum tree depth.
    learning_rate : float
        Boosting learning rate.
    min_child_samples : int
        Minimum samples per leaf.
    subsample : float
        Row subsampling ratio.
    colsample_bytree : float
        Column subsampling ratio.
    reg_alpha : float
        L1 regularization.
    reg_lambda : float
        L2 regularization.
    exclude_betfair : bool
        If True, exclude Betfair features (for ablation).
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        min_child_samples: int = 50,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 1.0,
        reg_lambda: float = 1.0,
        exclude_betfair: bool = False,
    ) -> None:
        self._params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
        }
        self._exclude_betfair = exclude_betfair
        self._model: lgb.LGBMClassifier | None = None
        self._features: list[str] = []
        self._cat_features: list[str] = []

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        """Fit LightGBM on training data.

        Parameters
        ----------
        X : pd.DataFrame
            Feature store DataFrame.
        y : array-like
            Binary target (0/1).
        sample_weight : array-like, optional
            Per-sample weights (e.g., recency weights: 2026=1.0,
            2025=0.8, 2024=0.5). If None, all samples weighted equally.
        """
        y = np.asarray(y, dtype=int)
        self._features = _detect_features(X, exclude_betfair=self._exclude_betfair)
        self._cat_features = [c for c in self._features if c in CATEGORICAL_COLS]

        X_train = self._prepare(X)

        # Auto-calculate scale_pos_weight
        n_pos = y.sum()
        n_neg = len(y) - n_pos
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        self._model = lgb.LGBMClassifier(
            **self._params,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            verbose=-1,
            importance_type="gain",
        )

        fit_kwargs: dict = {
            "categorical_feature": self._cat_features if self._cat_features else "auto",
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = np.asarray(sample_weight, dtype=float)

        self._model.fit(X_train, y, **fit_kwargs)

        weight_info = ""
        if sample_weight is not None:
            weight_info = f", weighted (unique weights: {np.unique(sample_weight).tolist()})"
        LOGGER.info(
            "GBM fitted on %d rows × %d features (exclude_betfair=%s%s)",
            len(y), len(self._features), self._exclude_betfair, weight_info,
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(ATS) for each row.

        Parameters
        ----------
        X : pd.DataFrame

        Returns
        -------
        np.ndarray
            Predicted probabilities.
        """
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_pred = self._prepare(X)
        return self._model.predict_proba(X_pred)[:, 1]

    def feature_names(self) -> list[str]:
        """Return list of feature names the model uses."""
        return list(self._features)

    def feature_importance(self) -> pd.DataFrame:
        """Return feature importance sorted by gain.

        Returns
        -------
        pd.DataFrame
            Columns: feature, importance
        """
        if self._model is None:
            raise RuntimeError("Model not fitted.")
        importances = self._model.feature_importances_
        return (
            pd.DataFrame({
                "feature": self._features,
                "importance": importances,
            })
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select and encode features.

        Parameters
        ----------
        X : pd.DataFrame
            Raw feature store.

        Returns
        -------
        pd.DataFrame
            Ready for LightGBM.
        """
        # Handle missing features gracefully (e.g., new season with fewer features)
        missing = [f for f in self._features if f not in X.columns]
        if missing:
            LOGGER.warning(
                "%d/%d features missing from input — filling with NaN: %s",
                len(missing), len(self._features), missing[:10],
            )
            df = X.reindex(columns=self._features).copy()
        else:
            df = X[self._features].copy()
        for col in self._cat_features:
            if col in df.columns:
                df[col] = df[col].astype("category")
        # Safety net: coerce any remaining object columns to numeric
        # (e.g., from empty DataFrames merged with object dtype)
        for col in df.columns:
            if df[col].dtype == object and col not in self._cat_features:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        return df


class ProfitGBMModel(GBMModel):
    """GBMModel with profit-weighted sample weights.

    Gives higher training weight to samples where the model's prediction
    diverges from market implied probability, aligning model training with
    the actual betting objective.

    Parameters
    ----------
    edge_weight : float
        How much to upweight high-edge samples (0.0-1.0).
    min_edge : float
        Minimum edge threshold for upweighting.
    **kwargs
        Additional GBMModel parameters.
    """

    def __init__(self, edge_weight: float = 0.3, min_edge: float = 0.03, **kwargs) -> None:
        super().__init__(**kwargs)
        self._edge_weight = edge_weight
        self._min_edge = min_edge

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        **kwargs,
    ) -> None:
        """Fit LightGBM with profit-weighted samples.

        If ``betfair_implied_prob`` is present in *X*, samples where the
        actual outcome diverges from the market implied probability by at
        least ``min_edge`` receive higher weight, steering the model
        toward patterns that matter for betting profit.

        Parameters
        ----------
        X : pd.DataFrame
            Feature store DataFrame.
        y : array-like
            Binary target (0/1).
        sample_weight : array-like, optional
            Per-sample weights (e.g., recency weights). Profit weights
            are multiplied on top of these.
        **kwargs
            Forwarded to ``GBMModel.fit``.
        """
        # Compute profit weights from betfair_implied_prob if available
        if "betfair_implied_prob" in X.columns:
            implied = X["betfair_implied_prob"].values
            valid = ~np.isnan(implied)

            profit_weight = np.ones(len(y))

            # Upweight samples where actual outcome diverges from market
            # For scorers (y=1): upweight if market had low implied prob (underpriced by market)
            # For non-scorers (y=0): upweight if market had high implied prob (overpriced by market)
            if valid.sum() > 0:
                divergence = np.abs(y - implied)
                high_divergence = divergence >= self._min_edge
                profit_weight[valid & high_divergence] = (
                    1.0 + self._edge_weight * divergence[valid & high_divergence] * 5
                )

            # Combine with existing sample_weight
            if sample_weight is not None:
                sample_weight = np.asarray(sample_weight, dtype=float) * profit_weight
            else:
                sample_weight = profit_weight

            LOGGER.info(
                "ProfitGBMModel: applied profit weights (mean=%.3f, max=%.3f, "
                "%d upweighted samples)",
                sample_weight.mean(),
                sample_weight.max(),
                (profit_weight > 1.0).sum(),
            )

        super().fit(X, y, sample_weight=sample_weight, **kwargs)


class GBMModelNoBetfair(GBMModel):
    """LightGBM model excluding all Betfair features (ablation study)."""

    def __init__(self, **kwargs) -> None:
        kwargs["exclude_betfair"] = True
        super().__init__(**kwargs)
