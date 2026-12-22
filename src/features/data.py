"""Load matches from the database into the DataFrame used by feature code."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import pandas as pd
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from src.db import Match, MatchStats

MATCH_COLUMNS = [
    "match_id",
    "league",
    "season",
    "kickoff_utc",
    "home_team_id",
    "away_team_id",
    "home_goals",
    "away_goals",
    "status",
]
# Per-match statistics added by load_matches(with_stats=True). Outcome data:
# usable only for matches whose result is known at as_of. Missing = NaN.
STATS_COLUMNS = [
    "shots_on_target_home",
    "shots_on_target_away",
    "corners_home",
    "corners_away",
    "yellow_home",
    "yellow_away",
    "red_home",
    "red_away",
    "ht_goals_home",
    "ht_goals_away",
    "xg_home",
    "xg_away",
]

_EPOCH = pd.Timestamp(0, tz="UTC")


def to_ns(values: pd.Series | pd.Timestamp | datetime) -> pd.Series | int:
    """Timezone-aware datetimes -> int64 nanoseconds since epoch (UTC)."""
    if isinstance(values, pd.Series):
        return ((values - _EPOCH) // pd.Timedelta(1, "ns")).astype("int64")
    stamp = pd.Timestamp(values)
    if stamp.tzinfo is None:
        raise ValueError(f"Naive datetime refused (timezone required): {values!r}")
    return (stamp - _EPOCH) // pd.Timedelta(1, "ns")


def season_start(season: str) -> int:
    """'2024-2025' -> 2024."""
    return int(season[:4])


def load_matches(
    source: Engine | Session,
    leagues: Sequence[str] | None = None,
    with_stats: bool = False,
) -> pd.DataFrame:
    """All matches (played and scheduled), sorted by kick-off.

    Scheduled matches carry no outcome; feature code decides what is usable
    at a given as_of. with_stats adds STATS_COLUMNS (NaN when not available).
    """
    stats = [getattr(MatchStats, c) for c in STATS_COLUMNS] if with_stats else []
    query = select(
        Match.id.label("match_id"),
        Match.league,
        Match.season,
        Match.kickoff_utc,
        Match.home_team_id,
        Match.away_team_id,
        Match.home_goals,
        Match.away_goals,
        Match.status,
        *stats,
    ).order_by(Match.kickoff_utc, Match.id)
    if with_stats:
        query = query.outerjoin(MatchStats, MatchStats.match_id == Match.id)
    if leagues:
        query = query.where(Match.league.in_(list(leagues)))
    if isinstance(source, Session):
        rows = source.execute(query).all()
    else:
        with source.connect() as conn:
            rows = conn.execute(query).all()
    columns = MATCH_COLUMNS + (STATS_COLUMNS if with_stats else [])
    return prepare_matches(pd.DataFrame(rows, columns=columns))


def prepare_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise dtypes (UTC timestamps, nullable goals) and sort."""
    df = df.copy()
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    for column in ("home_goals", "away_goals"):
        df[column] = df[column].astype("Float64")
    for column in STATS_COLUMNS:
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return df.sort_values(["kickoff_utc", "match_id"], kind="stable").reset_index(drop=True)
