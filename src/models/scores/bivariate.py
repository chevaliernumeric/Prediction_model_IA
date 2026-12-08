"""Challenger (a): bivariate Poisson (Karlis & Ntzoufras, 2003) in place of
the Dixon-Coles low-score correction.

    home = W1 + W3, away = W2 + W3, Wk ~ Poisson(lk) independent,
    P(x, y) = sum_{k <= min(x, y)} Pois(k; l3) Pois(x - k; l1) Pois(y - k; l2),
    cov(home, away) = l3 >= 0 (positive correlation only).

One modification of Dixon-Coles 0.2: the marginal means stay the 0.2 lambdas
(mu_home, mu_away, fitted on the goals_sot target), l1 = mu_home - l3 and
l2 = mu_away - l3, and the dependence is l3 instead of rho. Like rho in 0.2,
l3 is fitted on the actual scores of the known matches (time-weighted, means
held fixed), at every refit:
- form 'constant': l3 = c, one value per league;
- form 'gap': l3 = exp(g0 + g1 |log mu_home - log mu_away|), l3 depending on
  the strength gap.
l3 is capped at L3_CAP * min(mu_home, mu_away) so that l1, l2 stay > 0.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from src.models.dixon_coles import DixonColes, DixonColesParams
from src.models.scores.base import ModelFactory
from src.models.scores.shared_rho import known_matches

FORMS = ("constant", "gap")
L3_CAP = 0.9
L3_MAX = 0.6  # search bound of the constant form


def capped_l3(raw: np.ndarray, mu_h: np.ndarray, mu_a: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(raw, 0.0), L3_CAP * np.minimum(mu_h, mu_a))


def bp_pmf(x, y, mu_h, mu_a, l3) -> np.ndarray:
    """P(home = x, away = y) for arrays of scores and parameters."""
    x, y = np.asarray(x, int), np.asarray(y, int)
    mu_h, mu_a, l3 = (np.asarray(v, float) for v in (mu_h, mu_a, l3))
    l1, l2 = mu_h - l3, mu_a - l3
    low = np.minimum(x, y)
    total = np.zeros(np.broadcast(x, y, mu_h).shape)
    for k in range(int(low.max()) + 1 if low.size else 0):
        term = poisson.pmf(k, l3) * poisson.pmf(x - k, l1) * poisson.pmf(y - k, l2)
        total = total + np.where(k <= low, term, 0.0)
    return total


def bp_matrix(mu_h: float, mu_a: float, l3: float, max_goals: int = 10) -> np.ndarray:
    goals = np.arange(max_goals + 1)
    i, j = np.meshgrid(goals, goals, indexing="ij")
    matrix = bp_pmf(i, j, mu_h, mu_a, l3)
    return matrix / matrix.sum()  # truncation beyond max_goals is negligible


def l3_of(form: str, coef: tuple[float, ...], mu_h, mu_a) -> np.ndarray:
    mu_h, mu_a = np.asarray(mu_h, float), np.asarray(mu_a, float)
    if form == "constant":
        raw = np.full(np.broadcast(mu_h, mu_a).shape, coef[0])
    else:
        g0, g1 = coef
        raw = np.exp(g0 + g1 * np.abs(np.log(mu_h) - np.log(mu_a)))
    return capped_l3(raw, mu_h, mu_a)


def fit_l3(form: str, x, y, mu_h, mu_a, w, start: tuple[float, ...] | None = None):
    """Coefficients of l3 maximising the weighted likelihood of the actual
    scores, marginal means held fixed."""

    def nll(coef) -> float:
        p = bp_pmf(x, y, mu_h, mu_a, l3_of(form, tuple(np.atleast_1d(coef)), mu_h, mu_a))
        return -float(np.sum(w * np.log(np.maximum(p, 1e-300))))

    if form == "constant":
        return (float(minimize_scalar(nll, bounds=(0.0, L3_MAX), method="bounded").x),)
    start = start if start is not None and len(start) == 2 else (np.log(0.05), 0.0)
    best = minimize(nll, np.array(start), method="Nelder-Mead",
                    options={"xatol": 1e-4, "fatol": 1e-4})  # fmt: skip
    return tuple(float(v) for v in best.x)


class BivariatePoisson:
    name = "bivariate_poisson"

    def __init__(self, matches: pd.DataFrame, league: str, params: DixonColesParams, form: str):
        if form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}")
        self.dc = DixonColes(matches, league, params)
        self.form = form
        self.coef: tuple[float, ...] = (0.0,)

    def l3(self, mu_h, mu_a) -> np.ndarray:
        return l3_of(self.form, self.coef, mu_h, mu_a)

    def fit(self, as_of: datetime):
        state = self.dc.fit(as_of)
        x, y, mu_h, mu_a, w = known_matches(self.dc, state)
        self.coef = fit_l3(self.form, x, y, mu_h, mu_a, w, self.coef)  # warm start
        return state

    def predict_score_matrix(self, home: int, away: int, match_id: int | None = None):
        mu_h, mu_a = self.dc.lambdas(home, away)
        l3 = float(self.l3(mu_h, mu_a))
        return bp_matrix(mu_h, mu_a, l3, self.dc.params.max_goals)

    def diagnostics(self) -> dict[str, float]:
        s = self.dc.state
        if s is None:
            return {}
        out = {"home_adv": s.h, "mu": s.mu, "rho_dc": s.rho, "converged": float(s.converged)}
        return out | {f"l3_coef{i}": v for i, v in enumerate(self.coef)}


def bivariate_factory(
    settings, overrides: dict[str, Any] | None = None
) -> tuple[ModelFactory, dict[str, Any]]:
    """Dixon-Coles 0.2 settings for the means; form = 'constant' or 'gap'."""
    overrides = dict(overrides or {})
    form = overrides.pop("form", "constant")

    def params_for(league: str | None) -> DixonColesParams:
        base = DixonColesParams.from_settings(settings.models, settings.features, league)
        return replace(base, **overrides)

    def factory(matches: pd.DataFrame, league: str) -> BivariatePoisson:
        return BivariatePoisson(matches, league, params_for(league), form)

    used = asdict(params_for(None))
    used["base_version"] = settings.models["dixon_coles"]["version"]
    used["form"] = form
    return factory, used
