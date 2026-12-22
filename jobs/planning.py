"""When each task should run: shared by the scheduler (future runs) and the
watchdog (past runs that should have happened).

Match tasks of the pinnacle_gap and research leagues (odds where they move
most, just before kick-off; decision of 07/12/2026):
- first: one per (league, local day), live.snapshots.first_minutes before its
  first kick-off (odds of all its matches, paper bets);
- per (league, kick-off) slot: pre_match at H - live.pre_match_minutes (extra
  snapshot, only when the budget allows), late at H - live.snapshots.late_minutes
  (last snapshot, counts as a live closing price), closing at
  H - live.closing_minutes (flags the closing prices, no credit); no
  pre_match for the research and light leagues (settings.light_leagues);
- settle: one per local day after its last kick-off + live.settle_after_minutes,
  only when live.scores_from_odds_api (otherwise football-data settles at 6 h).
Fixed tasks: backup, results and morning every day, retrain and the market
decision once a week (live.jobs).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from sqlalchemy import Engine, select

from src.db import Match, session_scope

WEEKDAY_CODES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


@dataclass(frozen=True)
class PlannedJob:
    id: str
    run_at: datetime
    kind: str  # first | pre_match | late | closing | settle | backup | results | morning
    # | retrain | decision
    args: tuple = ()


def match_jobs(settings, slots: Iterable[tuple[str, datetime]]) -> list[PlannedJob]:
    """Every match task of these (league, kick-off) slots, past or future."""
    live = settings.live
    pre = timedelta(minutes=float(live["pre_match_minutes"]))
    close = timedelta(minutes=float(live["closing_minutes"]))
    first = timedelta(minutes=float(live["snapshots"]["first_minutes"]))
    late = timedelta(minutes=float(live["snapshots"]["late_minutes"]))
    settle = timedelta(minutes=float(live["settle_after_minutes"]))
    tz = settings.timezone
    plan: list[PlannedJob] = []
    last_by_day: dict = defaultdict(lambda: (None, set()))
    first_by_league_day: dict = {}
    light = set(getattr(settings, "light_leagues", []))
    forecast_only = set(getattr(settings, "forecast_only_leagues", []))
    for league, kickoff in sorted(set(slots)):
        stamp = f"{league}:{kickoff:%Y%m%dT%H%M}"
        day = kickoff.astimezone(tz).date()
        first_by_league_day.setdefault((league, day), kickoff)  # slots are sorted
        if league in forecast_only:  # no bet: the first snapshot of the day only
            continue
        if league not in light:  # research and light leagues: first and late snapshots only
            plan.append(PlannedJob(f"pre:{stamp}", kickoff - pre, "pre_match", (league, kickoff)))
        plan.append(PlannedJob(f"late:{stamp}", kickoff - late, "late", (league, kickoff)))
        plan.append(PlannedJob(f"close:{stamp}", kickoff - close, "closing", (league, kickoff)))
        last, leagues = last_by_day[day]
        last_by_day[day] = (kickoff if last is None or kickoff > last else last, leagues | {league})
    for (league, day), kickoff in first_by_league_day.items():
        plan.append(PlannedJob(f"first:{league}:{day:%Y%m%d}", kickoff - first, "first",
                               (league, kickoff)))  # fmt: skip
    if scores_from_odds_api(settings):
        for day, (last, leagues) in sorted(last_by_day.items()):
            plan.append(
                PlannedJob(f"settle:{day:%Y%m%d}", last + settle, "settle", (sorted(leagues),))
            )
    return sorted(plan, key=lambda j: (j.run_at, j.id))


def scores_from_odds_api(settings) -> bool:
    """Results from The Odds API /scores (credits) or only from football-data."""
    return bool(settings.live.get("scores_from_odds_api", False))


def lead_time(settings) -> timedelta:
    """Longest time between a match task and its kick-off."""
    live = settings.live
    minutes = [live["pre_match_minutes"], live["closing_minutes"],
               live["snapshots"]["first_minutes"], live["snapshots"]["late_minutes"]]  # fmt: skip
    return timedelta(minutes=max(float(m) for m in minutes))


def played_slots(engine: Engine, settings, start: datetime, end: datetime
                 ) -> list[tuple[str, datetime]]:  # fmt: skip
    """(league, kick-off) of the matches with tasks (pinnacle_gap, research and
    forecast-only leagues) kicking off in
    (start, end], whatever their status except postponed / cancelled."""
    with session_scope(engine) as s:
        rows = s.execute(
            select(Match.league, Match.kickoff_utc).where(
                Match.kickoff_utc > start, Match.kickoff_utc <= end,
                Match.status.in_(("SCHEDULED", "FINISHED")),
                Match.league.in_(settings.snapshot_leagues + settings.forecast_only_leagues),
            )
        ).all()  # fmt: skip
    return [(league, kickoff) for league, kickoff in rows]


def fixed_jobs(settings, start: datetime, end: datetime) -> list[PlannedJob]:
    """Fixed tasks planned in [start, end] (local time of settings.timezone)."""
    jobs = settings.live["jobs"]
    tz = settings.timezone

    def at(day: date, text: str) -> datetime:
        hour, minute = (int(x) for x in text.split(":"))
        return datetime.combine(day, time(hour, minute), tzinfo=tz)

    out = []
    day = start.astimezone(tz).date() - timedelta(days=1)
    while day <= end.astimezone(tz).date():
        planned = [(kind, at(day, jobs[kind])) for kind in ("backup", "results", "morning")]
        if WEEKDAY_CODES[day.weekday()] == str(jobs["retrain_day"]).lower():
            planned.append(("retrain", at(day, jobs["retrain"])))
        if WEEKDAY_CODES[day.weekday()] == str(jobs["decision_day"]).lower():
            planned.append(("decision", at(day, jobs["decision"])))
        for kind, when in planned:
            if start <= when <= end:
                out.append(PlannedJob(f"{kind}:{when:%Y%m%dT%H%M}", when, kind))
        day += timedelta(days=1)
    return sorted(out, key=lambda j: (j.run_at, j.id))
