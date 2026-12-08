"""Recent form per team: weighted points, rolling goals, rest days and,
when sot_windows is set and the matches carry shots_on_target_home/away,
rolling shots on target for (sotf<w>) and against (sota<w>).

Only league matches of the same league are known (no cup or European games
in the data), so rest days are over-estimated for teams playing midweek in
other competitions. Windows span seasons within a league. A value needing
more history than available stays missing (NaN), never filled in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.features.data import to_ns

_DAY_NS = 86_400 * 10**9


@dataclass(frozen=True)
class FormParams:
    points_weights: tuple[float, ...] = (5, 4, 3, 2, 1)  # most recent first
    goals_windows: tuple[int, ...] = (5, 10)
    result_delay_hours: float = 3.0
    sot_windows: tuple[int, ...] = ()  # shots on target windows (none by default)

    def __post_init__(self) -> None:
        if not self.points_weights or any(w < 0 for w in self.points_weights):
            raise ValueError("points_weights must be non-negative and non-empty")
        if not self.goals_windows or any(w < 1 for w in self.goals_windows):
            raise ValueError("goals_windows must be positive")
        if any(w < 1 for w in self.sot_windows):
            raise ValueError("sot_windows must be positive")

    @classmethod
    def from_settings(cls, features: dict[str, Any]) -> FormParams:
        form = features["form"]
        return cls(
            points_weights=tuple(float(w) for w in form["points_weights"]),
            goals_windows=tuple(int(w) for w in form["goals_windows"]),
            result_delay_hours=float(features["result_delay_hours"]),
        )

    @property
    def result_delay_ns(self) -> int:
        return int(self.result_delay_hours * 3600 * 1e9)

    def columns(self) -> list[str]:
        goals = [f"{kind}{w}" for w in self.goals_windows for kind in ("gf", "ga")]
        sot = [f"{kind}{w}" for w in self.sot_windows for kind in ("sotf", "sota")]
        return [f"form_points{len(self.points_weights)}", *goals, *sot, "rest_days", "n_hist"]


@dataclass(frozen=True)
class _TeamLog:
    kickoff: np.ndarray  # all matches, sorted by kick-off (ns)
    season: np.ndarray
    played_kickoff: np.ndarray  # played matches only
    points: np.ndarray
    goals_for: np.ndarray
    goals_against: np.ndarray
    sot_for: np.ndarray  # NaN where the match has no shot data
    sot_against: np.ndarray


def _team_logs(matches: pd.DataFrame) -> dict[tuple[str, int], _TeamLog]:
    kickoff = to_ns(matches["kickoff_utc"]).to_numpy()
    hg = matches["home_goals"].to_numpy(dtype=float, na_value=np.nan)
    ag = matches["away_goals"].to_numpy(dtype=float, na_value=np.nan)
    nan = np.full(len(matches), np.nan)
    sh = (
        matches["shots_on_target_home"].to_numpy(float)
        if "shots_on_target_home" in matches
        else nan
    )
    sa = (
        matches["shots_on_target_away"].to_numpy(float)
        if "shots_on_target_away" in matches
        else nan
    )
    sides = []
    for team_col, gf, ga, sf, sg in (
        ("home_team_id", hg, ag, sh, sa),
        ("away_team_id", ag, hg, sa, sh),
    ):
        sides.append(
            pd.DataFrame(
                {
                    "league": matches["league"].to_numpy(),
                    "team": matches[team_col].to_numpy(),
                    "season": matches["season"].to_numpy(),
                    "kickoff": kickoff,
                    "gf": gf,
                    "ga": ga,
                    "sf": sf,
                    "sa": sg,
                }
            )
        )
    long = pd.concat(sides, ignore_index=True).sort_values("kickoff", kind="stable")
    long["points"] = np.select(
        [long["gf"] > long["ga"], long["gf"] == long["ga"]], [3.0, 1.0], default=0.0
    )
    logs = {}
    for (league, team), group in long.groupby(["league", "team"], sort=False):
        played = group[group["gf"].notna() & group["ga"].notna()]
        logs[(league, int(team))] = _TeamLog(
            kickoff=group["kickoff"].to_numpy(),
            season=group["season"].to_numpy(),
            played_kickoff=played["kickoff"].to_numpy(),
            points=played["points"].to_numpy(),
            goals_for=played["gf"].to_numpy(),
            goals_against=played["ga"].to_numpy(),
            sot_for=played["sf"].to_numpy(),
            sot_against=played["sa"].to_numpy(),
        )
    return logs


def _team_form(
    log: _TeamLog | None, kickoff: int, cutoff: int, season: str, params: FormParams
) -> dict[str, float]:
    values = dict.fromkeys(params.columns(), np.nan)
    values["n_hist"] = 0.0
    if log is None:
        return values
    # Results: earlier matches whose result is known at the cutoff.
    result_limit = min(kickoff - 1, cutoff - params.result_delay_ns)
    n = int(np.searchsorted(log.played_kickoff, result_limit, side="right"))
    values["n_hist"] = float(n)

    weights = np.asarray(params.points_weights, dtype=float)
    if n >= len(weights) and weights.sum() > 0:
        recent_first = log.points[n - len(weights) : n][::-1]
        values[f"form_points{len(weights)}"] = float(recent_first @ weights / weights.sum())
    for w in params.goals_windows:
        if n >= w:
            values[f"gf{w}"] = float(log.goals_for[n - w : n].mean())
            values[f"ga{w}"] = float(log.goals_against[n - w : n].mean())
    for w in params.sot_windows:  # NaN if a match of the window has no shot data
        if n >= w:
            values[f"sotf{w}"] = float(log.sot_for[n - w : n].mean())
            values[f"sota{w}"] = float(log.sot_against[n - w : n].mean())

    # Rest: last match already started at the cutoff, in the same season
    # (the gap across a summer break is not "rest").
    m = int(np.searchsorted(log.kickoff, min(kickoff - 1, cutoff), side="right"))
    if m > 0 and log.season[m - 1] == season:
        values["rest_days"] = (kickoff - int(log.kickoff[m - 1])) / _DAY_NS
    return values


def form_features(matches: pd.DataFrame, targets: pd.DataFrame, params: FormParams) -> pd.DataFrame:
    """targets: match_id, league, season, home_team_id, away_team_id,
    kickoff_ns, cutoff_ns. Returns one row per target, home_/away_ prefixed."""
    logs = _team_logs(matches)
    rows = []
    for target in targets.itertuples(index=False):
        row: dict[str, float] = {"match_id": target.match_id}
        for side, team in (("home", target.home_team_id), ("away", target.away_team_id)):
            values = _team_form(
                logs.get((target.league, int(team))),
                int(target.kickoff_ns),
                int(target.cutoff_ns),
                target.season,
                params,
            )
            row.update({f"{side}_{k}": v for k, v in values.items()})
        rows.append(row)
    return pd.DataFrame(rows)
