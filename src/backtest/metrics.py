"""Probability scoring rules (1X2 and other multi-outcome markets)."""

from __future__ import annotations

import numpy as np

OUTCOMES = ("H", "D", "A")
_EPS = 1e-15


def outcome_index(outcomes) -> np.ndarray:
    """'H'/'D'/'A' -> 0/1/2."""
    lookup = {o: i for i, o in enumerate(OUTCOMES)}
    return np.array([lookup[o] for o in outcomes], dtype=int)


def _check(probs: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs, y = np.asarray(probs, dtype=float), np.asarray(y, dtype=int)
    if probs.ndim != 2 or probs.shape[0] != y.shape[0]:
        raise ValueError("probs must be (n, k) and match the outcomes")
    if np.isnan(probs).any():
        raise ValueError("probabilities contain NaN: filter rows first")
    return probs, y


def log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-probability of the observed outcome (lower is better)."""
    probs, y = _check(probs, y)
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], _EPS, 1.0))))


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier: mean over matches of sum_k (p_k - 1{y=k})^2, in [0, 2]."""
    probs, y = _check(probs, y)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def calibration_curve(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Reliability table pooling every (match, outcome) pair one-vs-rest.

    One row per non-empty bin of width 1/n_bins: bin bounds, count, mean
    predicted probability and observed frequency."""
    probs, y = _check(probs, y)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    p, hit = probs.ravel(), onehot.ravel()
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            rows.append(
                {
                    "bin_low": b / n_bins,
                    "bin_high": (b + 1) / n_bins,
                    "n": int(mask.sum()),
                    "mean_predicted": float(p[mask].mean()),
                    "observed": float(hit[mask].mean()),
                }
            )
    return rows


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Count-weighted mean |observed - predicted| over the calibration bins."""
    rows = calibration_curve(probs, y, n_bins)
    total = sum(r["n"] for r in rows)
    return float(sum(r["n"] * abs(r["observed"] - r["mean_predicted"]) for r in rows) / total)


def score(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """n, log loss, Brier and ECE of one forecast set."""
    return {
        "n": int(len(y)),
        "log_loss": log_loss(probs, y),
        "brier": brier_score(probs, y),
        "ece": expected_calibration_error(probs, y, n_bins),
    }
