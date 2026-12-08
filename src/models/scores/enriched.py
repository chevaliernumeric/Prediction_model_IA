"""Challenger (d): Dixon-Coles with an enriched log lambda.

    log lambda_home = mu + h + att[home] - def[away] + beta . f_home(match)
    log lambda_away = mu + att[away] - def[home] + beta . f_away(match)

Covariates, one at a time (params.features), ridge-penalised (feature_ridge):
- elo_gap: (Elo home - Elo away) / 400, without the Elo home bonus (h already
  carries it); +gap for the home team, -gap for the away team.
- sot_form: shots on target over the last SOT_WINDOW league matches, for the
  side's attack against the opponent's defence:
  f_home = (log sotf(home) + log sota(away)) / 2 - log 4, and the mirror for the
  away side (log 4 = fixed centring, about the mean shots on target per team).
- rest: (min(rest home, 14) - min(rest away, 14)) / 7 days, +home / -away.
  Rest counts league matches only (cups and European games are not in the
  data), so it is over-estimated for teams playing midweek elsewhere.
A covariate without enough history (promoted team's first matches, first
match of a season for rest) contributes 0 to that match: no information,
nothing imputed as data.

Every covariate of a match is computed by src.features.build_features_at (the
only entry point for features) at that match's own as_of = kick-off -
prediction_lead_hours: training matches use their pre-match values, the target
uses its as_of value, and nothing known after the as_of enters (rule 1).
Not available (no source, no history): xG, non-penalty xG, absences.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.features.build import FeatureParams, build_features_at
from src.models.dixon_coles import DixonColes, DixonColesParams, FittedState
from src.models.scores.base import ModelFactory

FEATURES = ("elo_gap", "sot_form", "rest")
SOT_WINDOW = 5
REST_CAP_DAYS = 14.0


def match_features(matches: pd.DataFrame, settings, names: tuple[str, ...]) -> pd.DataFrame:
    """Covariates <name>_h / <name>_a of every match of `matches` (one league),
    each computed at its own kick-off - prediction_lead_hours."""
    unknown = set(names) - set(FEATURES)
    if unknown:
        raise ValueError(f"Unknown features {sorted(unknown)}; available: {FEATURES}")
    lead = timedelta(hours=float(settings.models["prediction_lead_hours"]))
    as_of = {int(m): k.to_pydatetime() - lead
             for m, k in zip(matches["match_id"], matches["kickoff_utc"], strict=True)}  # fmt: skip
    cols = ["match_id", "league", "season", "kickoff_utc", "home_team_id", "away_team_id",
            "home_goals", "away_goals", "status", "shots_on_target_home",
            "shots_on_target_away"]  # fmt: skip
    base = matches[[c for c in cols if c in matches]]
    params = FeatureParams.from_settings(settings.features)
    params = replace(params, form=replace(params.form, sot_windows=(SOT_WINDOW,)))
    table = build_features_at(base, as_of, params)
    out = pd.DataFrame(index=table["match_id"].astype(int))
    if "elo_gap" in names:
        gap = ((table["elo_home"] - table["elo_away"]) / 400).to_numpy(float)
        out["elo_gap_h"], out["elo_gap_a"] = gap, -gap
    if "sot_form" in names:

        def log_sot(column: str) -> np.ndarray:
            return np.log(np.maximum(table[column].to_numpy(float), 0.5))

        w = SOT_WINDOW
        home = (log_sot(f"home_sotf{w}") + log_sot(f"away_sota{w}")) / 2 - np.log(4.0)
        away = (log_sot(f"away_sotf{w}") + log_sot(f"home_sota{w}")) / 2 - np.log(4.0)
        out["sot_form_h"], out["sot_form_a"] = np.nan_to_num(home), np.nan_to_num(away)
    if "rest" in names:
        rest_h = np.minimum(table["home_rest_days"].to_numpy(float), REST_CAP_DAYS)
        rest_a = np.minimum(table["away_rest_days"].to_numpy(float), REST_CAP_DAYS)
        diff = np.nan_to_num((rest_h - rest_a) / 7.0)
        out["rest_h"], out["rest_a"] = diff, -diff
    return out


class EnrichedDixonColes:
    name = "dixon_coles_enriched"

    def __init__(self, matches: pd.DataFrame, league: str, params: DixonColesParams, settings):
        league_matches = matches[matches["league"] == league]
        features = match_features(league_matches, settings, params.features)
        self.model = DixonColes(matches, league, params, features)

    def fit(self, as_of: datetime) -> FittedState:
        return self.model.fit(as_of)

    def predict_score_matrix(self, home: int, away: int, match_id: int | None = None):
        return self.model.predict_score_matrix(home, away, match_id)

    def diagnostics(self) -> dict[str, float]:
        s = self.model.state
        if s is None:
            return {}
        betas = {f"beta_{k}": v for k, v in s.beta.items()}
        return {"home_adv": s.h, "mu": s.mu, "rho": s.rho, "converged": float(s.converged),
                "n_train": float(s.n_matches), **betas}  # fmt: skip


def enriched_factory(
    settings, overrides: dict[str, Any] | None = None
) -> tuple[ModelFactory, dict[str, Any]]:
    """Dixon-Coles 0.2 settings + overrides; `features` is required (list)."""
    overrides = dict(overrides or {})
    if not overrides.get("features"):
        raise ValueError("dixon_coles_enriched needs features=[...]")
    overrides["features"] = tuple(overrides["features"])

    def params_for(league: str | None) -> DixonColesParams:
        base = DixonColesParams.from_settings(settings.models, settings.features, league)
        return replace(base, **overrides)

    def factory(matches: pd.DataFrame, league: str) -> EnrichedDixonColes:
        return EnrichedDixonColes(matches, league, params_for(league), settings)

    used = asdict(params_for(None))
    used["features"] = list(used["features"])
    used["base_version"] = settings.models["dixon_coles"]["version"]
    return factory, used
