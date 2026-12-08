"""Implied probabilities from decimal odds (proportional margin removal)."""

from __future__ import annotations

import numpy as np


def implied_probabilities(odds: np.ndarray) -> np.ndarray:
    """Rows of decimal odds (e.g. home/draw/away) -> probabilities summing to 1.

    The bookmaker margin is removed proportionally: p_i = (1/o_i) / sum_j(1/o_j).
    A row with a missing or invalid price (NaN or <= 1) gives NaN: never guessed.
    """
    odds = np.atleast_2d(np.asarray(odds, dtype=float))
    valid = np.all(np.isfinite(odds) & (odds > 1), axis=1)
    inverse = np.where(valid[:, None], 1.0 / np.where(odds > 0, odds, np.nan), np.nan)
    return inverse / inverse.sum(axis=1, keepdims=True)


def bookmaker_margin(odds: np.ndarray) -> np.ndarray:
    """Overround: sum(1/o) - 1 per row (NaN if a price is missing)."""
    odds = np.atleast_2d(np.asarray(odds, dtype=float))
    valid = np.all(np.isfinite(odds) & (odds > 1), axis=1)
    return np.where(valid, (1.0 / np.where(valid[:, None], odds, 2.0)).sum(axis=1) - 1, np.nan)
