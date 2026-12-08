"""Reserve challenger: Dixon-Coles 0.2 with one rho shared by the leagues.

Each league keeps its own lambdas (mu, h, att, def fitted on its goals_sot
target, as Dixon-Coles 0.2). At every refit time T, rho is estimated once on
the actual scores of the known matches of all leagues (time-weighted, lambdas
held fixed), instead of one rho per league: less noise (the per-league rho
moved by 0.1 within two seasons), the same structure.

Only the target 'goals_sot' (or 'xg') makes sense here: with target 'goals'
rho is fitted jointly with the lambdas inside each league.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.features.data import to_ns
from src.models.dixon_coles import DixonColes, DixonColesParams, score_matrix
from src.models.scores.base import ModelFactory

_DAY_NS = 86_400 * 10**9


def _log_tau(x, y, lh, la, rho: float) -> np.ndarray:
    tau = np.ones_like(lh)
    for (i, j), value in {(0, 0): 1 - lh * la * rho, (0, 1): 1 + lh * rho,
                          (1, 0): 1 + la * rho, (1, 1): 1 - rho + 0 * lh}.items():  # fmt: skip
        cell = (x == i) & (y == j)
        tau[cell] = value[cell]
    return np.log(np.maximum(tau, 1e-10))


def known_matches(model: DixonColes, state) -> tuple[np.ndarray, ...]:
    """Actual scores, fitted lambdas and time weights of the matches known at
    state.as_of (the ones the fit used): goals home/away, lambda home/away, w."""
    m = model.matches
    as_of_ns = int(to_ns(state.as_of))
    delay = int(model.params.result_delay_hours * 3600 * 1e9)
    kickoff = to_ns(m["kickoff_utc"])
    train = m[m["home_goals"].notna() & m["away_goals"].notna() & (kickoff + delay <= as_of_ns)]
    att, dfn = state.attack, state.defence
    hi, ai = train["home_team_id"], train["away_team_id"]
    lh = np.exp(state.mu + state.h + hi.map(att).to_numpy(float) - ai.map(dfn).to_numpy(float))
    la = np.exp(state.mu + ai.map(att).to_numpy(float) - hi.map(dfn).to_numpy(float))
    age = (as_of_ns - to_ns(train["kickoff_utc"]).to_numpy()) / _DAY_NS
    w = np.exp(-model.params.xi * age)
    return (train["home_goals"].to_numpy(float), train["away_goals"].to_numpy(float),
            lh, la, w)  # fmt: skip


class RhoPool:
    """Fits every league at T (warm start) and returns the pooled rho at T."""

    def __init__(self, matches: pd.DataFrame, params_for):
        self.models = {lg: DixonColes(matches, lg, params_for(lg))
                       for lg in sorted(matches["league"].unique())}  # fmt: skip
        self.bounds = params_for(None).rho_bounds
        self.cache: dict[int, float] = {}

    def rho_at(self, as_of: datetime) -> float:
        key = int(to_ns(as_of))
        if key not in self.cache:
            parts = [known_matches(model, model.fit(as_of)) for model in self.models.values()]
            x, y, lh, la, w = (np.concatenate(p) for p in zip(*parts, strict=True))

            def nll(rho: float) -> float:
                return -float(np.sum(w * _log_tau(x, y, lh, la, rho)))

            self.cache[key] = float(minimize_scalar(nll, bounds=self.bounds, method="bounded").x)
        return self.cache[key]


class SharedRhoDixonColes:
    name = "dixon_coles_shared_rho"

    def __init__(self, matches: pd.DataFrame, league: str, params: DixonColesParams,
                 pool: RhoPool):  # fmt: skip
        self.model = DixonColes(matches, league, params)
        self.pool = pool
        self.rho: float | None = None

    def fit(self, as_of: datetime):
        self.rho = self.pool.rho_at(as_of)
        return self.model.fit(as_of)

    def predict_score_matrix(self, home: int, away: int, match_id: int | None = None):
        lam_h, lam_a = self.model.lambdas(home, away)
        return score_matrix(lam_h, lam_a, self.rho, self.model.params.max_goals)

    def diagnostics(self) -> dict[str, float]:
        s = self.model.state
        if s is None:
            return {}
        return {"home_adv": s.h, "mu": s.mu, "rho": float(self.rho),
                "rho_league": s.rho, "converged": float(s.converged)}  # fmt: skip


def shared_rho_factory(
    settings, overrides: dict[str, Any] | None = None
) -> tuple[ModelFactory, dict[str, Any]]:
    overrides = dict(overrides or {})
    pools: dict[int, RhoPool] = {}

    def params_for(league: str | None) -> DixonColesParams:
        base = DixonColesParams.from_settings(settings.models, settings.features, league)
        params = replace(base, **overrides)
        if params.target == "goals":
            raise ValueError("A shared rho needs target goals_sot or xg")
        return params

    def factory(matches: pd.DataFrame, league: str) -> SharedRhoDixonColes:
        pool = pools.setdefault(id(matches), RhoPool(matches, params_for))
        return SharedRhoDixonColes(matches, league, params_for(league), pool)

    used = asdict(params_for(None))
    used["base_version"] = settings.models["dixon_coles"]["version"]
    used["rho"] = "shared by the leagues"
    return factory, used
