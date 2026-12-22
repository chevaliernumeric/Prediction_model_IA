"""Score matrix anchored on bookmaker prices (Pinnacle, margin removed).

The bookmakers' 1X2 and +/-2,5 prices predict better than Dixon-Coles
(backtest, CLAUDE.md), but they say nothing directly about exact scores, both
teams to score, team totals... The anchored matrix keeps the Dixon-Coles shape
(Poisson x Poisson with the low-score correction rho of the league fit) and
chooses the two expected goals so that the matrix reproduces the market:

    (lambda_home, lambda_away) = argmin  CE(q_1x2, p_1x2) + CE(q_over, p_over)

CE = cross-entropy -sum q log p (minimum when p = q), q = market probabilities
(proportional margin removal), p = the matrix's probabilities. Without a
+/-2,5 price, the 1X2 term alone is used. rho is the league's Dixon-Coles
value at the time of the forecast (never fitted on the prices).

Information only (forecast display): probabilities derived from the market
cannot beat the market, so this is never used for paper bets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

from src.models.dixon_coles import score_matrix

EPS = 1e-12
LOG_BOUNDS = (float(np.log(0.05)), float(np.log(8.0)))


@dataclass(frozen=True)
class Anchored:
    lambda_home: float
    lambda_away: float
    matrix: np.ndarray
    loss: float  # cross-entropy minus its minimum (entropy of q): 0 = exact fit


def _probs(matrix: np.ndarray, totals: np.ndarray) -> tuple[np.ndarray, float]:
    home = np.tril(matrix, -1).sum()
    draw = np.trace(matrix)
    return np.array([home, draw, 1.0 - home - draw]), float(matrix[totals >= 3].sum())


def _entropy(q: np.ndarray) -> float:
    q = q[q > 0]
    return float(-(q * np.log(q)).sum())


def anchor_matrix(
    p_1x2,
    p_over25: float | None,
    rho: float,
    max_goals: int = 10,
    start: tuple[float, float] = (1.5, 1.2),
) -> Anchored:
    """Matrix whose 1X2 (and +/-2,5 when p_over25 is given) is closest to the
    market. p_1x2 = (home, draw, away), margin removed, summing to 1."""
    q = np.asarray(p_1x2, dtype=float)
    if q.shape != (3,) or not np.all(np.isfinite(q)) or np.any(q <= 0):
        raise ValueError(f"Invalid 1X2 probabilities: {p_1x2}")
    if not np.isclose(q.sum(), 1.0, atol=1e-6):
        raise ValueError("1X2 probabilities must sum to 1 (margin removed)")
    use_ou = p_over25 is not None and np.isfinite(p_over25)
    if use_ou and not 0 < p_over25 < 1:
        raise ValueError(f"Invalid P(over 2,5): {p_over25}")
    goals = np.arange(max_goals + 1)
    totals = np.add.outer(goals, goals)
    floor = _entropy(q) + (_entropy(np.array([p_over25, 1 - p_over25])) if use_ou else 0.0)

    def loss(x: np.ndarray) -> float:
        m = score_matrix(float(np.exp(x[0])), float(np.exp(x[1])), rho, max_goals)
        p, over = _probs(m, totals)
        value = -float((q * np.log(np.clip(p, EPS, None))).sum())
        if use_ou:
            over = min(max(over, EPS), 1 - EPS)
            value -= p_over25 * np.log(over) + (1 - p_over25) * np.log(1 - over)
        return value

    x0 = np.clip(np.log(np.asarray(start, dtype=float)), *LOG_BOUNDS)
    res = minimize(
        loss,
        x0,
        method="L-BFGS-B",
        bounds=[LOG_BOUNDS, LOG_BOUNDS],
        options={"ftol": 1e-12, "gtol": 1e-9},
    )
    lam_h, lam_a = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    matrix = score_matrix(lam_h, lam_a, rho, max_goals)
    return Anchored(lam_h, lam_a, matrix, float(res.fun) - floor)


def poisson_start(p_1x2, p_over25: float | None) -> tuple[float, float]:
    """Rough starting point: total from P(over 2,5), split by the 1X2 gap."""
    total = 2.6
    if p_over25 is not None and np.isfinite(p_over25):
        grid = np.linspace(0.5, 6.0, 111)
        total = float(grid[np.argmin(np.abs(poisson.sf(2, grid) - p_over25))])
    gap = float(p_1x2[0] - p_1x2[2])
    home = total * (0.5 + 0.35 * gap)
    return max(home, 0.1), max(total - home, 0.1)
