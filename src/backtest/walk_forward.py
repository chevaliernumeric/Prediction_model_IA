"""Walk-forward backtest: refit with past data only, predict the next "journée".

A journée is the set of matches sharing the same odds snapshot: the last
Tuesday or Friday at snapshot_hour_utc (football-data collects pre-closing
odds on those afternoons) at least min_hours_before_kickoff before kick-off.
Each match is predicted with as_of = its snapshot, so the model never knows
more than the market snapshot it is compared with.

refit='snapshot' refits at every snapshot; refit='weekly' only uses Friday
snapshots (midweek matches are then predicted from the previous Friday).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol

import numpy as np
import pandas as pd

from src.features.build import FeatureParams, build_features_at
from src.features.data import season_start
from src.models.dixon_coles import DixonColes, DixonColesParams
from src.models.elo_model import EloLogitModel, match_outcome

PROB_COLUMNS = ["p_home", "p_draw", "p_away", "p_over25", "p_under25"]


@dataclass(frozen=True)
class Schedule:
    weekdays: tuple[int, ...] = (1, 4)  # Monday = 0
    hour_utc: int = 12
    min_hours_before_kickoff: float = 1.0

    @classmethod
    def from_settings(cls, backtest: dict[str, Any]) -> Schedule:
        weekdays = tuple(int(d) for d in backtest["snapshot_weekdays"])
        if backtest.get("refit", "snapshot") == "weekly":
            weekdays = (4,)
        elif backtest.get("refit", "snapshot") != "snapshot":
            raise ValueError("backtest.refit must be 'snapshot' or 'weekly'")
        return cls(
            weekdays=weekdays,
            hour_utc=int(backtest["snapshot_hour_utc"]),
            min_hours_before_kickoff=float(backtest["min_hours_before_kickoff"]),
        )

    def snapshot_before(self, kickoffs: pd.Series) -> pd.Series:
        """Latest snapshot at least min_hours_before_kickoff before each kick-off."""
        latest = kickoffs - pd.Timedelta(hours=self.min_hours_before_kickoff)
        day = latest.dt.floor("D") + pd.Timedelta(hours=self.hour_utc)
        result = pd.Series(pd.NaT, index=kickoffs.index, dtype=kickoffs.dtype)
        for back in range(8):
            candidate = day - pd.Timedelta(days=back)
            ok = (
                result.isna() & candidate.dt.day_of_week.isin(self.weekdays) & (candidate <= latest)
            )
            result[ok] = candidate[ok]
        return result


class ForecastModel(Protocol):
    name: str
    version: str

    def fit(self, as_of: datetime) -> None: ...

    def predict(self, targets: pd.DataFrame) -> pd.DataFrame: ...


class DixonColesForecaster:
    name = "dixon_coles"

    def __init__(
        self,
        matches: pd.DataFrame,
        params: DixonColesParams | dict[str, DixonColesParams],
        version: str,
    ):
        """params: one set for every league, or one per league."""
        self.version = version
        self.models = {
            lg: DixonColes(matches, lg, params[lg] if isinstance(params, dict) else params)
            for lg in matches["league"].unique()
        }
        self.fitted: set[str] = set()

    def fit(self, as_of: datetime) -> None:
        self.fitted = set()
        for league, model in self.models.items():
            try:
                model.fit(as_of)
                self.fitted.add(league)
            except ValueError:
                continue  # not enough history yet: no prediction rather than a guess

    def predict(self, targets: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(np.nan, index=targets.index, columns=PROB_COLUMNS)
        for idx, r in targets.iterrows():
            if r["league"] not in self.fitted:
                continue
            model = self.models[r["league"]]
            try:
                m = model.predict_markets(int(r["home_team_id"]), int(r["away_team_id"]))
            except KeyError:
                continue  # team unknown to this fit: left missing, never guessed
            out.loc[idx] = [m["p_home"], m["p_draw"], m["p_away"], m["p_over25"], m["p_under25"]]
        return out


class EloForecaster:
    """Elo features are time-stamped (anti-leak tested), so they are computed
    once with each match's own snapshot as as_of; only the logistic
    regression is refitted, on matches whose result is known at each fit."""

    name = "elo"

    def __init__(
        self,
        matches: pd.DataFrame,
        feature_params: FeatureParams,
        version: str,
        train_from: int,
        schedule: Schedule,
        min_train_rows: int = 300,
    ):
        self.version = version
        self.train_from = train_from
        self.min_train_rows = min_train_rows
        self.delay = pd.Timedelta(hours=feature_params.elo.result_delay_hours)
        scope = matches[matches["season"].map(season_start) >= train_from].copy()
        scope["as_of"] = schedule.snapshot_before(scope["kickoff_utc"])
        as_of = {int(r.match_id): r.as_of.to_pydatetime() for r in scope.itertuples()}
        self.features = build_features_at(matches, as_of, feature_params).set_index("match_id")
        results = matches.set_index("match_id")
        self.features["result"] = match_outcome(results["home_goals"], results["away_goals"])
        self.features["known_at"] = results["kickoff_utc"] + self.delay
        self.models: dict[str, EloLogitModel] = {}

    def fit(self, as_of: datetime) -> None:
        self.models = {}
        known = self.features[
            (self.features["known_at"] <= pd.Timestamp(as_of)) & self.features["result"].notna()
        ]
        for league, rows in known.groupby("league"):
            # Too few known matches early on: no prediction rather than a guess.
            if len(rows) >= self.min_train_rows and rows["result"].nunique() == 3:
                model = EloLogitModel(version=self.version)
                self.models[league] = model.fit(rows, rows["result"], predict_season=None)

    def predict(self, targets: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(np.nan, index=targets.index, columns=PROB_COLUMNS)
        for league, rows in targets.groupby("league"):
            if league in self.models:
                feats = self.features.loc[rows["match_id"]].set_index(rows.index)
                out.loc[rows.index, ["p_home", "p_draw", "p_away"]] = (
                    self.models[league].predict_proba(feats).to_numpy()
                )
        return out


def walk_forward(
    model: ForecastModel,
    matches: pd.DataFrame,
    start: datetime,
    end: datetime,
    schedule: Schedule,
    computed_at: datetime | None = None,
) -> pd.DataFrame:
    """Predict every match with kick-off in [start, end), journée by journée.

    For each snapshot: model.fit(snapshot) uses only results known then,
    then the matches of that journée are predicted."""
    targets = matches[
        (matches["kickoff_utc"] >= pd.Timestamp(start))
        & (matches["kickoff_utc"] < pd.Timestamp(end))
    ].copy()
    targets["as_of_utc"] = schedule.snapshot_before(targets["kickoff_utc"])
    computed_at = computed_at or datetime.now().astimezone()
    parts = []
    for as_of, group in targets.groupby("as_of_utc", sort=True):
        model.fit(as_of.to_pydatetime())
        probs = model.predict(group)
        parts.append(pd.concat([group, probs], axis=1))
    if not parts:
        return pd.DataFrame(columns=[*targets.columns, *PROB_COLUMNS])
    out = pd.concat(parts).sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    out["model"] = model.name
    out["model_version"] = model.version
    out["computed_at"] = computed_at.isoformat(timespec="seconds")
    return out


def make_forecaster(
    name: str, matches: pd.DataFrame, settings: Any, schedule: Schedule
) -> ForecastModel:
    if name == "dixon_coles":
        params = {
            lg: DixonColesParams.from_settings(settings.models, settings.features, lg)
            for lg in matches["league"].unique()
        }
        return DixonColesForecaster(matches, params, settings.models["dixon_coles"]["version"])
    if name == "elo":
        cfg = settings.models["elo_logit"]
        return EloForecaster(
            matches,
            FeatureParams.from_settings(settings.features),
            cfg["version"],
            int(cfg["train_from_season"]),
            schedule,
        )
    raise ValueError(f"Unknown model {name!r} (dixon_coles, elo)")


def season_bounds(start_year: int) -> tuple[datetime, datetime]:
    """1 July to 1 July (UTC)."""
    start = pd.Timestamp(f"{start_year}-07-01", tz="UTC").to_pydatetime()
    return start, start + timedelta(days=365 + (1 if (start_year + 1) % 4 == 0 else 0))
