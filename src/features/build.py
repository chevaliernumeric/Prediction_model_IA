"""Feature table: one row per match, built only from data known before as_of.

For each target match the effective cutoff is min(as_of, kick-off). Outcomes
not known at the latest cutoff are blanked before any computation; within
that, Elo and form use time-stamped histories looked up at each cutoff.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from src.features.data import load_matches, prepare_matches, to_ns
from src.features.elo import EloParams, compute_elo_history
from src.features.form import FormParams, form_features


@dataclass(frozen=True)
class FeatureParams:
    elo: EloParams = EloParams()
    form: FormParams = FormParams()

    @classmethod
    def from_settings(cls, features: dict[str, Any]) -> FeatureParams:
        return cls(elo=EloParams.from_settings(features), form=FormParams.from_settings(features))


Source = Engine | Session | pd.DataFrame


def _matches(source: Source) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return prepare_matches(source)
    return load_matches(source)


def build_features(
    source: Source,
    as_of: datetime,
    match_ids: Iterable[int],
    params: FeatureParams | None = None,
) -> pd.DataFrame:
    """Features of match_ids using only data known before as_of."""
    return build_features_at(source, dict.fromkeys(match_ids, as_of), params)


def build_features_at(
    source: Source,
    as_of_by_match: Mapping[int, datetime],
    params: FeatureParams | None = None,
) -> pd.DataFrame:
    """Same as build_features with one as_of per match (backtests)."""
    params = params or FeatureParams()
    matches = _matches(source)
    if params.elo.result_delay_hours != params.form.result_delay_hours:
        raise ValueError("Elo and form must use the same result delay")

    ids = list(as_of_by_match)
    targets = matches.set_index("match_id").reindex(ids)
    missing = targets.index[targets["league"].isna()].tolist()
    if missing:
        raise KeyError(f"Unknown match ids: {missing[:10]}")
    targets = targets.reset_index()
    targets["kickoff_ns"] = to_ns(targets["kickoff_utc"])
    as_of_ns = np.array([to_ns(as_of_by_match[i]) for i in ids], dtype=np.int64)
    targets["cutoff_ns"] = np.minimum(as_of_ns, targets["kickoff_ns"].to_numpy())
    targets["cutoff_utc"] = pd.to_datetime(targets["cutoff_ns"], utc=True)

    # Never let an outcome unknown at the latest cutoff into the computation.
    known_until = int(targets["cutoff_ns"].max())
    unknown = to_ns(matches["kickoff_utc"]) + params.elo.result_delay_ns > known_until
    matches = matches.copy()
    matches.loc[unknown, ["home_goals", "away_goals"]] = pd.NA
    for column in ("shots_on_target_home", "shots_on_target_away", "xg_home", "xg_away"):
        if column in matches:
            matches.loc[unknown, column] = np.nan  # match statistics: same rule

    history = compute_elo_history(matches, params.elo, known_until_ns=known_until)
    elo_home, elo_away = [], []
    for t in targets.itertuples(index=False):
        elo_home.append(history.rating_at(t.league, int(t.home_team_id), int(t.cutoff_ns)))
        elo_away.append(history.rating_at(t.league, int(t.away_team_id), int(t.cutoff_ns)))
    targets["elo_home"] = elo_home
    targets["elo_away"] = elo_away
    targets["elo_diff"] = targets["elo_home"] + params.elo.home_advantage - targets["elo_away"]

    form = form_features(matches, targets, params.form)
    columns = [
        "match_id", "league", "season", "kickoff_utc", "cutoff_utc",
        "home_team_id", "away_team_id", "elo_home", "elo_away", "elo_diff",
    ]  # fmt: skip
    return targets[columns].merge(form, on="match_id", how="left", validate="one_to_one")
