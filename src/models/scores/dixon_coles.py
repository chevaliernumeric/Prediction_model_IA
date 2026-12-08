"""Dixon-Coles (src.models.dixon_coles) behind the score-model interface:
the reference every challenger is compared with."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.models.dixon_coles import DixonColes, DixonColesParams, FittedState
from src.models.scores.base import ModelFactory


class DixonColesScores:
    name = "dixon_coles"

    def __init__(self, matches: pd.DataFrame, league: str, params: DixonColesParams):
        self.model = DixonColes(matches, league, params)

    def fit(self, as_of: datetime) -> FittedState:
        return self.model.fit(as_of)  # warm start from the previous fit

    def predict_score_matrix(self, home: int, away: int, match_id: int | None = None) -> np.ndarray:
        return self.model.predict_score_matrix(home, away)  # no match covariates

    def diagnostics(self) -> dict[str, float]:
        s = self.model.state
        if s is None:
            return {}
        return {"home_adv": s.h, "mu": s.mu, "rho": s.rho, "converged": float(s.converged),
                "n_train": float(s.n_matches)}  # fmt: skip


def dixon_coles_factory(
    settings, overrides: dict[str, Any] | None = None
) -> tuple[ModelFactory, dict[str, Any]]:
    """Live settings (models.dixon_coles, per-league overrides included), then
    the experiment's overrides. Returns the factory and the parameters used."""
    overrides = dict(overrides or {})

    def params_for(league: str | None) -> DixonColesParams:
        base = DixonColesParams.from_settings(settings.models, settings.features, league)
        return replace(base, **overrides)

    def factory(matches: pd.DataFrame, league: str) -> DixonColesScores:
        return DixonColesScores(matches, league, params_for(league))

    used = asdict(params_for(None))
    used["version"] = settings.models["dixon_coles"]["version"]
    return factory, used
