"""Score-distribution models: one fit per league, a full score matrix per match.

Every model exposes fit(as_of) (only results known at as_of are used) and
predict_score_matrix(home, away) -> P(home = i, away = j), i, j in 0..max_goals,
summing to 1. They are compared by src.backtest.score_experiments with the same
walk-forward protocol.
"""

from __future__ import annotations

from src.models.scores.base import ModelFactory, ScoreModel, check_matrix
from src.models.scores.bivariate import bivariate_factory
from src.models.scores.dixon_coles import dixon_coles_factory
from src.models.scores.enriched import enriched_factory
from src.models.scores.shared_rho import shared_rho_factory
from src.models.scores.team_conversion import team_conversion_factory

# name -> builder(settings, overrides) -> (factory(matches, league), params used)
MODELS = {
    "dixon_coles": dixon_coles_factory,
    "dixon_coles_enriched": enriched_factory,
    "dixon_coles_shared_rho": shared_rho_factory,
    "bivariate_poisson": bivariate_factory,
    "dixon_coles_team_conversion": team_conversion_factory,
}

__all__ = ["MODELS", "ModelFactory", "ScoreModel", "check_matrix"]
