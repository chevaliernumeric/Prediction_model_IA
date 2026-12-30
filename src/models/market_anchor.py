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

Any totals line L is accepted (default 2,5). A fair price pays back what it
costs, stakes returned when total = L being neutral, and a quarter line (2,25,
2,75...) is half a stake on each neighbouring line, so the margin-free
probability of "over L" is

    q_over = W / (W + F),  W = mean P(total > l), F = mean P(total < l)

over the one or two lines l of the stake. For a half line (2,5) it is simply
P(total > L).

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


def _probs(matrix: np.ndarray) -> np.ndarray:
    home = np.tril(matrix, -1).sum()
    draw = np.trace(matrix)
    return np.array([home, draw, 1.0 - home - draw])


def stake_lines(line: float) -> tuple[float, ...]:
    """Lines on which the stake of an over / under bet is placed."""
    quarters = line * 4
    if not np.isfinite(line) or line <= 0 or quarters != round(quarters):
        raise ValueError(f"Invalid totals line: {line}")
    return (line - 0.25, line + 0.25) if round(quarters) % 2 else (line,)


def over_weights(line: float, totals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share of the stake won by "over" and by "under" for each total."""
    lines = stake_lines(line)
    won = np.mean([totals > x for x in lines], axis=0)
    lost = np.mean([totals < x for x in lines], axis=0)
    return won, lost


def over_probability(matrix: np.ndarray, line: float = 2.5) -> float:
    """Margin-free probability of "over line" implied by a score matrix."""
    goals = np.arange(matrix.shape[0])
    won, lost = over_weights(line, np.add.outer(goals, goals))
    w, f = float((matrix * won).sum()), float((matrix * lost).sum())
    return w / (w + f)


def _entropy(q: np.ndarray) -> float:
    q = q[q > 0]
    return float(-(q * np.log(q)).sum())


def anchor_matrix(
    p_1x2,
    p_over: float | None,
    rho: float,
    max_goals: int = 10,
    start: tuple[float, float] = (1.5, 1.2),
    line: float = 2.5,
) -> Anchored:
    """Matrix whose 1X2 (and over / under `line` when p_over is given) is
    closest to the market. p_1x2 = (home, draw, away), margin removed, summing to 1."""
    q = np.asarray(p_1x2, dtype=float)
    if q.shape != (3,) or not np.all(np.isfinite(q)) or np.any(q <= 0):
        raise ValueError(f"Invalid 1X2 probabilities: {p_1x2}")
    if not np.isclose(q.sum(), 1.0, atol=1e-6):
        raise ValueError("1X2 probabilities must sum to 1 (margin removed)")
    use_ou = p_over is not None and np.isfinite(p_over)
    if use_ou and not 0 < p_over < 1:
        raise ValueError(f"Invalid P(over {line}): {p_over}")
    goals = np.arange(max_goals + 1)
    won, lost = over_weights(line, np.add.outer(goals, goals))
    floor = _entropy(q) + (_entropy(np.array([p_over, 1 - p_over])) if use_ou else 0.0)

    def loss(x: np.ndarray) -> float:
        m = score_matrix(float(np.exp(x[0])), float(np.exp(x[1])), rho, max_goals)
        p = _probs(m)
        value = -float((q * np.log(np.clip(p, EPS, None))).sum())
        if use_ou:
            w, f = float((m * won).sum()), float((m * lost).sum())
            over = min(max(w / (w + f), EPS), 1 - EPS)
            value -= p_over * np.log(over) + (1 - p_over) * np.log(1 - over)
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


def poisson_start(p_1x2, p_over: float | None, line: float = 2.5) -> tuple[float, float]:
    """Rough starting point: total from P(over line), split by the 1X2 gap."""
    total = 2.6
    if p_over is not None and np.isfinite(p_over):
        grid = np.linspace(0.5, 6.0, 111)
        counts = np.arange(31)
        pmf = poisson.pmf(counts[None, :], grid[:, None])
        won, lost = over_weights(line, counts)
        w, f = pmf @ won, pmf @ lost
        total = float(grid[np.argmin(np.abs(w / (w + f) - p_over))])
    gap = float(p_1x2[0] - p_1x2[2])
    home = total * (0.5 + 0.35 * gap)
    return max(home, 0.1), max(total - home, 0.1)
