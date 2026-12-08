"""Challenger (f): Dixon-Coles 0.2 with each team's own conversion of shots on
target in the goals_sot target, shrunk toward the league rate.

One modification of 0.2: in x = (1 - w) goals + w c SOT, c becomes the shooting
team's rate (G_team + k c_league) / (S_team + k), time-weighted over the
matches known at the refit (src.models.dixon_coles, sot_team_shrink = k).
Motivation (selection diagnostic, 07/12/2026): strong teams convert 35 % of
their shots on target against 31.5 % for their league, so the single league
rate under-states their target and their home goals.
"""

from __future__ import annotations

from typing import Any

from src.models.scores.base import ModelFactory
from src.models.scores.dixon_coles import dixon_coles_factory


def team_conversion_factory(
    settings, overrides: dict[str, Any] | None = None
) -> tuple[ModelFactory, dict[str, Any]]:
    """Dixon-Coles 0.2 settings; sot_team_shrink (pseudo shots, > 0) required."""
    overrides = dict(overrides or {})
    if overrides.get("sot_team_shrink") is None:
        raise ValueError("dixon_coles_team_conversion needs sot_team_shrink=<k>")
    overrides["sot_team_shrink"] = float(overrides["sot_team_shrink"])
    factory, used = dixon_coles_factory(settings, overrides)
    if used["target"] != "goals_sot":
        raise ValueError("A team conversion rate needs target goals_sot")
    return factory, used
