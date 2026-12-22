"""Upcoming matches (next 48 h) for E0 and F1 from The Odds API /events
(free: no credit used), stored in `matches` as SCHEDULED.

An event is tied to a match by league, season, home team and away team
(unique per season), so football-data later completes the same row. Team
names go through team_aliases (source odds_api); an unknown name is
reported, never guessed. A changed kick-off time is updated and logged.

Lineups: API-Football's free plan does not cover the current season and the
models do not use lineups yet, so no lineup source is configured. The
LineupSource interface is the place to plug one in; until then lineups are
reported as "non disponibles".

    python -m src.collect.fixtures              # next 48 h
    python -m src.collect.fixtures --all        # every listed event (alias check)
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

import pandas as pd
from sqlalchemy import Engine, select

from src.collect import meetings
from src.collect.football_data import season_label, season_start_for
from src.collect.odds_api import OddsApiClient, SourceError
from src.collect.team_aliases import alias_map, load_team_specs, sync_team_aliases
from src.config import get_secret, load_settings
from src.db import Match, get_engine, session_scope

log = logging.getLogger(__name__)
SOURCE = "odds_api"


def parse_time(value: str) -> datetime:
    return pd.Timestamp(value).tz_convert(UTC).to_pydatetime()


@dataclass
class FixtureReport:
    events: int = 0
    created: list[int] = field(default_factory=list)
    rescheduled: list[str] = field(default_factory=list)
    started: int = 0  # events already under way: ignored
    unknown_teams: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    event_to_match: dict[str, int] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)  # league -> source error

    @property
    def problems(self) -> list[str]:
        return [
            f"Calendrier {code} indisponible : {error}"
            for code, error in sorted(self.failed.items())
        ] + [
            f"Équipe inconnue pour The Odds API : « {name} » ({', '.join(sorted(leagues))}) — "
            "à ajouter dans config/team_aliases.yaml (source odds_api)"
            for name, leagues in sorted(self.unknown_teams.items())
        ]


def match_events(
    engine: Engine,
    league: str,
    events: list[dict[str, Any]],
    now: datetime,
    report: FixtureReport,
    create: bool = True,
) -> None:
    """Tie events to matches (creating the missing ones when create=True)."""
    with session_scope(engine) as s:
        aliases = alias_map(s, SOURCE)
        for event in events:
            report.events += 1
            kickoff = parse_time(event["commence_time"])
            unknown = [t for t in (event["home_team"], event["away_team"]) if t not in aliases]
            if unknown:
                for name in unknown:
                    report.unknown_teams[name].add(league)
                continue
            home, away = aliases[event["home_team"]], aliases[event["away_team"]]
            season = season_label(season_start_for(kickoff.date()))
            every = s.scalars(
                select(Match).where(
                    Match.league == league,
                    Match.season == season,
                    Match.home_team_id == home,
                    Match.away_team_id == away,
                )
            ).all()
            # Repeated meetings (src/collect/meetings.py): an event still to come
            # never goes to a finished meeting (a play-off is not the regular match).
            open_ = [m for m in every if m.status != "FINISHED"] if kickoff > now else every
            match = meetings.assign([kickoff], open_)[0]
            if kickoff <= now:
                report.started += 1
                if match is not None:
                    report.event_to_match[event["id"]] = match.id
                continue
            if match is None:
                if not create:
                    continue
                match = Match(
                    league=league,
                    season=season,
                    kickoff_utc=kickoff,
                    home_team_id=home,
                    away_team_id=away,
                    meeting=meetings.next_meeting(every),
                    status="SCHEDULED",
                )
                s.add(match)
                s.flush()
                report.created.append(match.id)
            elif match.status == "SCHEDULED" and match.kickoff_utc != kickoff:
                report.rescheduled.append(
                    f"match {match.id} : {match.kickoff_utc:%d/%m %H:%M} -> "
                    f"{kickoff:%d/%m %H:%M} UTC"
                )
                match.kickoff_utc = kickoff
            report.event_to_match[event["id"]] = match.id


def sync_fixtures(
    client: OddsApiClient,
    engine: Engine,
    settings,
    now: datetime,
    hours: float | None = None,
    leagues: Sequence[str] | None = None,
) -> FixtureReport:
    """Matches of the next `hours` hours (default live.fixtures_window_hours).

    A league whose request fails is reported in report.failed and skipped: the
    other leagues are still synchronised. If every league fails, the source is
    down and SourceError is raised."""
    hours = float(hours if hours is not None else settings.live["fixtures_window_hours"])
    with session_scope(engine) as s:
        sync_team_aliases(s, load_team_specs())
    report = FixtureReport()
    codes = list(leagues or settings.live_leagues)
    for code in codes:
        sport = settings.leagues[code].odds_api_sport_key
        try:
            events = client.events(sport, now, now + timedelta(hours=hours)).data
        except SourceError as exc:
            report.failed[code] = str(exc)
            log.warning("Calendrier %s non synchronisé : %s", code, exc)
            continue
        match_events(engine, code, events, now, report)
    if codes and len(report.failed) == len(codes):
        raise SourceError("; ".join(f"{c} : {e}" for c, e in report.failed.items()))
    for line in report.rescheduled:
        log.info("Horaire modifié : %s", line)
    return report


# --- Lineups ------------------------------------------------------------------------------


class LineupSource(Protocol):
    def lineups(self, match_ids: Sequence[int]) -> dict[int, dict[str, list[str]]]: ...


class NoLineupSource:
    """No lineup provider configured (see module docstring)."""

    note = "compositions non disponibles (aucune source configurée)"

    def lineups(self, match_ids: Sequence[int]) -> dict[int, dict[str, list[str]]]:
        return {}


# --- CLI ----------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Matchs à venir (The Odds API, gratuit)")
    parser.add_argument("--hours", type=float, default=None)
    parser.add_argument(
        "--all",
        action="store_true",
        help="tous les matchs listés, sans en créer (contrôle des noms)",
    )
    parser.add_argument("--db-url")
    args = parser.parse_args(argv)
    engine = get_engine(args.db_url)
    now = datetime.now(UTC)
    try:
        client = OddsApiClient(get_secret("ODDS_API_KEY"), settings.source("odds_api"))
        if args.all:
            report = FixtureReport()
            with session_scope(engine) as s:
                sync_team_aliases(s, load_team_specs())
            for code in settings.live_leagues:
                events = client.events(settings.leagues[code].odds_api_sport_key).data
                match_events(engine, code, events, now, report, create=False)
        else:
            report = sync_fixtures(client, engine, settings, now, args.hours)
    except (SourceError, Exception) as exc:  # noqa: BLE001 - reported to the user
        print(f"Échec : {exc}")
        return 1
    print(
        f"Matchs listés : {report.events}, créés : {len(report.created)}, "
        f"déjà commencés : {report.started}"
    )
    for line in report.rescheduled:
        print(f"Horaire modifié : {line}")
    for line in report.problems:
        print(line)
    return 0 if not report.unknown_teams else 2


if __name__ == "__main__":
    sys.exit(main())
