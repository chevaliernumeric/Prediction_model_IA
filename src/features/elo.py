"""Elo ratings updated match by match, one rating scale per league.

- Expected home score: 1 / (1 + 10 ** (-(R_home + H - R_away) / 400)).
- Update: R += K * G * (score - expected), G = goal-difference multiplier
  (World Football Elo: 1 for 0-1 goal, 1.5 for 2, (11 + N) / 8 beyond).
- Between seasons: R = mean + (1 - r) * (R - mean) over last season's teams.
  Newcomers (promoted, or back after an absence) get the mean rating of the
  teams that left the league (relegated); the first season starts at 1500.

A result only counts once it is known: kick-off + result_delay_hours. The
rating history is time-stamped, so the rating "at" a cutoff only reflects
results known at that cutoff. Season participants and dates (the schedule)
are not outcomes and may be used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.features.data import season_start, to_ns

_BEFORE_EVERYTHING = np.iinfo(np.int64).min // 2
_RESULT, _SEASON_START = 0, 1  # processing order for events at the same instant


@dataclass(frozen=True)
class EloParams:
    initial_rating: float = 1500.0
    k: float = 20.0
    home_advantage: float = 60.0
    season_regression: float = 1 / 3
    result_delay_hours: float = 3.0

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ValueError("Elo k must be positive")
        if not 0 <= self.season_regression <= 1:
            raise ValueError("season_regression must be between 0 and 1")
        if self.result_delay_hours < 0:
            raise ValueError("result_delay_hours must be >= 0")

    @classmethod
    def from_settings(cls, features: dict[str, Any]) -> EloParams:
        elo = features["elo"]
        return cls(
            initial_rating=float(elo["initial_rating"]),
            k=float(elo["k"]),
            home_advantage=float(elo["home_advantage"]),
            season_regression=float(elo["season_regression"]),
            result_delay_hours=float(features["result_delay_hours"]),
        )

    @property
    def result_delay_ns(self) -> int:
        return int(self.result_delay_hours * 3600 * 1e9)


def goal_diff_multiplier(goal_diff: int) -> float:
    n = abs(goal_diff)
    if n <= 1:
        return 1.0
    if n == 2:
        return 1.5
    return (11 + n) / 8


def expected_home_score(r_home: float, r_away: float, home_advantage: float) -> float:
    return 1.0 / (1.0 + 10 ** (-(r_home + home_advantage - r_away) / 400))


@dataclass
class EloHistory:
    """Rating trajectory per (league, team): rating valid from each timestamp."""

    params: EloParams
    _points: dict[tuple[str, int], list[tuple[int, float]]] = field(default_factory=dict)
    _arrays: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def _record(self, league: str, team: int, time_ns: int, rating: float) -> None:
        self._points.setdefault((league, team), []).append((time_ns, rating))

    def _freeze(self) -> None:
        for key, points in self._points.items():
            times = np.array([t for t, _ in points], dtype=np.int64)
            ratings = np.array([r for _, r in points], dtype=float)
            self._arrays[key] = (times, ratings)

    def rating_at(self, league: str, team_id: int, cutoff_ns: int) -> float:
        """Rating using only results known at cutoff (NaN if none yet)."""
        arrays = self._arrays.get((league, team_id))
        if arrays is None:
            return float("nan")
        times, ratings = arrays
        index = int(np.searchsorted(times, cutoff_ns, side="right")) - 1
        return float(ratings[index]) if index >= 0 else float("nan")


def compute_elo_history(
    matches: pd.DataFrame, params: EloParams, known_until_ns: int
) -> EloHistory:
    """Process every result known at known_until_ns, in the order it became known."""
    history = EloHistory(params)
    kickoff_ns = to_ns(matches["kickoff_utc"])
    # (time, kind, kick-off, tie-break id, payload): sorted on the first four only.
    events: list[tuple[int, int, int, int, Any]] = []

    for league, league_matches in matches.groupby("league", sort=True):
        seasons = sorted(league_matches["season"].unique(), key=season_start)
        participants = {
            s: set(group["home_team_id"]) | set(group["away_team_id"])
            for s, group in league_matches.groupby("season")
        }
        for i, season in enumerate(seasons):
            previous = seasons[i - 1] if i else None
            if previous is None:
                start = _BEFORE_EVERYTHING
            else:
                previous_index = league_matches.index[league_matches["season"] == previous]
                start = int(kickoff_ns.loc[previous_index].max()) + params.result_delay_ns
            payload = (league, participants[season], participants.get(previous))
            events.append((start, _SEASON_START, 0, len(events), payload))

    played = matches["home_goals"].notna() & matches["away_goals"].notna()
    available_ns = kickoff_ns + params.result_delay_ns
    for idx in matches.index[played & (available_ns <= known_until_ns)]:
        row = matches.loc[idx]
        events.append(
            (
                int(available_ns.loc[idx]),
                _RESULT,
                int(kickoff_ns.loc[idx]),
                int(row["match_id"]),
                row,
            )
        )

    ratings: dict[tuple[str, int], float] = {}
    for time_ns, kind, _, _, payload in sorted(events, key=lambda e: e[:4]):
        if kind == _SEASON_START:
            _start_season(history, ratings, time_ns, *payload)
        else:
            _apply_result(history, ratings, time_ns, payload)
    history._freeze()
    return history


def _start_season(
    history: EloHistory,
    ratings: dict[tuple[str, int], float],
    time_ns: int,
    league: str,
    teams: set[int],
    previous_teams: set[int] | None,
) -> None:
    params = history.params
    if previous_teams is None:
        new = dict.fromkeys(teams, params.initial_rating)
    else:
        known = {t: ratings[(league, t)] for t in previous_teams if (league, t) in ratings}
        mean = float(np.mean(list(known.values()))) if known else params.initial_rating
        regressed = {
            t: mean + (1 - params.season_regression) * (r - mean) for t, r in known.items()
        }
        left = [regressed[t] for t in previous_teams - teams if t in regressed]
        newcomer = float(np.mean(left)) if left else mean
        new = {t: regressed.get(t, newcomer) if t in previous_teams else newcomer for t in teams}
    for team, rating in new.items():
        ratings[(league, team)] = rating
        history._record(league, team, time_ns, rating)


def _apply_result(
    history: EloHistory, ratings: dict[tuple[str, int], float], time_ns: int, row: pd.Series
) -> None:
    params = history.params
    league = row["league"]
    home, away = (league, int(row["home_team_id"])), (league, int(row["away_team_id"]))
    r_home = ratings.setdefault(home, params.initial_rating)
    r_away = ratings.setdefault(away, params.initial_rating)
    goal_diff = int(row["home_goals"]) - int(row["away_goals"])
    score = 1.0 if goal_diff > 0 else 0.5 if goal_diff == 0 else 0.0
    expected = expected_home_score(r_home, r_away, params.home_advantage)
    delta = params.k * goal_diff_multiplier(goal_diff) * (score - expected)
    ratings[home], ratings[away] = r_home + delta, r_away - delta
    history._record(*home, time_ns, ratings[home])
    history._record(*away, time_ns, ratings[away])


def elo_before(
    matches: pd.DataFrame, match_id: int, as_of: datetime, params: EloParams
) -> tuple[float, float]:
    """Ratings of both teams just before the match, using data known at
    min(as_of, kick-off)."""
    row = matches.loc[matches["match_id"] == match_id]
    if row.empty:
        raise KeyError(f"Unknown match_id {match_id}")
    row = row.iloc[0]
    cutoff = min(to_ns(as_of), int(to_ns(row["kickoff_utc"])))
    history = compute_elo_history(matches, params, known_until_ns=cutoff)
    return (
        history.rating_at(row["league"], int(row["home_team_id"]), cutoff),
        history.rating_at(row["league"], int(row["away_team_id"]), cutoff),
    )
