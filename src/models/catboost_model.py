"""CatBoost model for ATS prediction.

CatBoost handles categorical features natively via ordered target encoding,
which reduces overfitting compared to one-hot encoding. Different tree-building
algorithm from LightGBM provides prediction diversity for ensembling.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.models.baseline import BaseModel
from src.models.gbm import CATEGORICAL_COLS, EXCLUDE_COLS, _detect_features

LOGGER = logging.getLogger(__name__)


class CatBoostModel(BaseModel):
    """CatBoost model with native categorical feature handling.

    Parameters
    ----------
    iterations : int
        Number of boosting iterations.
    depth : int
        Maximum tree depth.
    learning_rate : float
        Boosting learning rate.
    l2_leaf_reg : float
        L2 regularization coefficient.
    subsample : float
        Row subsampling ratio.
    random_strength : float
        Random noise added to scores (reduces overfitting).
    """

    def __init__(
        self,
        iterations: int = 200,
        depth: int = 4,
        learning_rate: float = 0.05,
        l2_leaf_reg: float = 7.0,
        subsample: float = 0.8,
        random_strength: float = 1.0,
    ) -> None:
        self._params = {
            "iterations": iterations,
            "depth": depth,
            "learning_rate": learning_rate,
            "l2_leaf_reg": l2_leaf_reg,
            "subsample": subsample,
            "random_strength": random_strength,
        }
        self._model: CatBoostClassifier | None = None
        self._features: list[str] = []
        self._cat_indices: list[int] = []

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        **kwargs,
    ) -> None:
        """Fit CatBoost on training data."""
        y = np.asarray(y, dtype=int)
        self._features = _detect_features(X)

        X_train = self._prepare(X)

        # Identify categorical column indices for CatBoost
        self._cat_indices = [
            i for i, col in enumerate(self._features) if col in CATEGORICAL_COLS
        ]

        n_pos = y.sum()
        n_neg = len(y) - n_pos
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        self._model = CatBoostClassifier(
            **self._params,
            scale_pos_weight=scale_pos_weight,
            random_seed=42,
            verbose=0,
            cat_features=self._cat_indices if self._cat_indices else None,
            allow_writing_files=False,
        )

        fit_kwargs: dict = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = np.asarray(sample_weight, dtype=float)

        self._model.fit(X_train, y, **fit_kwargs)

        LOGGER.info(
            "CatBoost fitted on %d rows x %d features (%d categorical)",
            len(y), len(self._features), len(self._cat_indices),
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
        """Select and encode features for CatBoost."""
        missing = [f for f in self._features if f not in X.columns]
        if missing:
            LOGGER.warning(
                "%d/%d features missing — filling with NaN: %s",
                len(missing), len(self._features), missing[:10],
            )
            df = X.reindex(columns=self._features).copy()
        else:
            df = X[self._features].copy()

        # CatBoost handles categoricals natively — convert to string
        for col in df.columns:
            if col in CATEGORICAL_COLS:
                df[col] = df[col].fillna("__missing__").astype(str)
            elif df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df
