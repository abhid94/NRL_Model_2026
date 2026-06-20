"""XGBoost model for ATS prediction.

XGBoost uses depth-first tree building (vs LightGBM's leaf-wise), providing
prediction diversity for ensembling. Handles missing values natively.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.baseline import BaseModel
from src.models.gbm import CATEGORICAL_COLS, EXCLUDE_COLS, _detect_features

LOGGER = logging.getLogger(__name__)


class XGBoostModel(BaseModel):
    """XGBoost model for ATS prediction.

    Parameters
    ----------
    n_estimators : int
        Number of boosting rounds.
    max_depth : int
        Maximum tree depth.
    learning_rate : float
        Boosting learning rate.
    reg_lambda : float
        L2 regularization.
    reg_alpha : float
        L1 regularization.
    subsample : float
        Row subsampling ratio.
    colsample_bytree : float
        Column subsampling ratio.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        reg_lambda: float = 5.0,
        reg_alpha: float = 1.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
    ) -> None:
        self._params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "reg_lambda": reg_lambda,
            "reg_alpha": reg_alpha,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
        }
        self._model: xgb.XGBClassifier | None = None
        self._features: list[str] = []

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        **kwargs,
    ) -> None:
        """Fit XGBoost on training data."""
        y = np.asarray(y, dtype=int)
        self._features = _detect_features(X)

        X_train = self._prepare(X)

        n_pos = y.sum()
        n_neg = len(y) - n_pos
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        self._model = xgb.XGBClassifier(
            **self._params,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            verbosity=0,
            enable_categorical=True,
            tree_method="hist",
        )

        fit_kwargs: dict = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = np.asarray(sample_weight, dtype=float)

        self._model.fit(X_train, y, **fit_kwargs)

        LOGGER.info(
            "XGBoost fitted on %d rows x %d features",
            len(y), len(self._features),
        )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(ATS) for each row."""
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_pred = self._prepare(X)
        return self._model.predict_proba(X_pred)[:, 1]

    def feature_names(self) -> list[str]:
        """Return list of feature names the model uses."""
        return list(self._features)

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select and encode features for XGBoost."""
        missing = [f for f in self._features if f not in X.columns]
        if missing:
            LOGGER.warning(
                "%d/%d features missing — filling with NaN: %s",
                len(missing), len(self._features), missing[:10],
            )
            df = X.reindex(columns=self._features).copy()
        else:
            df = X[self._features].copy()

        # XGBoost with enable_categorical=True needs category dtype
        for col in df.columns:
            if col in CATEGORICAL_COLS:
                df[col] = df[col].astype("category")
            elif df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df
