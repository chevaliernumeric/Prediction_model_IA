"""Common interface of the score-distribution models."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol

import numpy as np
import pandas as pd


class ScoreModel(Protocol):
    """One league. fit() must only use results known at as_of (rule 1)."""

    def fit(self, as_of: datetime) -> Any: ...

    def predict_score_matrix(self, home: int, away: int, match_id: int | None = None) -> np.ndarray:
        """match_id lets a model use covariates of that match (known at its as_of)."""
        ...

    def diagnostics(self) -> dict[str, float]:
        """Fitted quantities worth keeping per prediction (home advantage...)."""
        ...


# (all matches, league code) -> a fresh model for that league
ModelFactory = Callable[[pd.DataFrame, str], ScoreModel]


def check_matrix(matrix: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """A score matrix: square, non-negative, summing to 1."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Score matrix must be square, got shape {matrix.shape}")
    if (matrix < 0).any() or not np.isfinite(matrix).all():
        raise ValueError("Score matrix has negative or non-finite probabilities")
    if abs(matrix.sum() - 1.0) > tol:
        raise ValueError(f"Score matrix sums to {matrix.sum()}, not 1")
    return matrix
