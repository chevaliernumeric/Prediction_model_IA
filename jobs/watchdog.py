"""Watchdog: every live.jobs.watchdog_minutes (and at start-up), compare the
tasks that should have run with the runs recorded in job_runs.

A planned run is missed when nothing started for it within
live.jobs.watchdog_grace_minutes: for a fixed task (backup, results, morning, retrain,
decision)
no run of that task started in [planned - 1 min, planned + grace]; for a match
task no run with its job id. Each missed run is written once (status
'missed') and reported in one alert (sent even when Telegram is paused).
Only runs planned after the watchdog's first start (app_state
'watchdog_since') and within live.jobs.watchdog_lookback_hours are checked.

The bot runs on the same machine: while the computer sleeps nothing is sent;
the alert leaves when it wakes up.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from sqlalchemy import select

from jobs.planning import PlannedJob, fixed_jobs, lead_time, match_jobs, played_slots
from src.alerts.job_runs import local_label
from src.db import AppState, JobRun, session_scope

log = logging.getLogger("jobs")

SINCE_KEY = "watchdog_since"
FIXED = ("backup", "results", "morning", "retrain", "decision")
MAX_LINES = 20
MATCH_KINDS = ("first", "pre_match", "late", "closing")
LABELS = {"backup": "sauvegarde de la base", "results": "résultats et rattrapage",
          "morning": "relevé du matin", "retrain": "réentraînement",
          "decision": "décision hebdomadaire des marchés",
          "first": "premier relevé H - 1 h 30", "pre_match": "relevé H - 45 min",
          "late": "relevé tardif H - 12 min", "closing": "clôture H - 5 min",
          "settle": "règlement"}  # fmt: skip


def watchdog_since(engine, now: datetime) -> datetime:
    """First start of the watchdog (stored on its first call)."""
    with session_scope(engine) as s:
        row = s.get(AppState, SINCE_KEY)
        if row is None:
            s.add(AppState(key=SINCE_KEY, value=now.isoformat(), updated_at=now))
            return now
        return datetime.fromisoformat(row.value)


def expected_runs(ctx, start: datetime, end: datetime) -> list[PlannedJob]:
    """Fixed and match tasks planned in [start, end]."""
    settings = ctx.settings
    settle = timedelta(minutes=float(settings.live["settle_after_minutes"]))
    slots = played_slots(ctx.engine, settings, start - settle, end + lead_time(settings))
    matches = [j for j in match_jobs(settings, slots) if start <= j.run_at <= end]
    return sorted(fixed_jobs(settings, start, end) + matches, key=lambda j: (j.run_at, j.id))


def _describe(job: PlannedJob, tz) -> str:
    league = f" {job.args[0]}" if job.kind in MATCH_KINDS else ""
    return f"{LABELS.get(job.kind, job.kind)}{league} prévu {local_label(job.run_at, tz)}"


def check_missed(ctx, now: datetime) -> list[PlannedJob]:
    """Record and report the planned runs that did not happen."""
    cfg = ctx.settings.live["jobs"]
    grace = timedelta(minutes=float(cfg["watchdog_grace_minutes"]))
    lookback = timedelta(hours=float(cfg["watchdog_lookback_hours"]))
    since = watchdog_since(ctx.engine, now)
    start, end = max(since, now - lookback), now - grace
    if end <= start:
        return []
    expected = expected_runs(ctx, start, end)
    if not expected:
        return []
    with session_scope(ctx.engine) as s:
        runs = s.execute(
            select(JobRun.job, JobRun.key, JobRun.started_at, JobRun.status).where(
                (JobRun.started_at >= start - timedelta(minutes=1))
                | JobRun.key.in_([j.id for j in expected])
            )
        ).all()
    missed_keys = {key for _, key, _, status in runs if status == "missed"}
    done_keys = {key for _, key, _, status in runs if status != "missed"}
    missed = []
    for job in expected:
        if job.id in missed_keys:
            continue  # already reported
        if job.kind in FIXED:
            ran = any(
                j == job.kind and status != "missed" and started is not None
                and job.run_at - timedelta(minutes=1) <= started <= job.run_at + grace
                for j, _, started, status in runs
            )  # fmt: skip
        else:
            ran = job.id in done_keys
        if not ran:
            missed.append(job)
    if missed:
        with session_scope(ctx.engine) as s:
            for job in missed:
                s.add(JobRun(job=job.kind, key=job.id, scheduled_for=job.run_at, status="missed",
                             detail="aucun passage enregistré"))  # fmt: skip
        tz = ctx.settings.timezone
        lines = [_describe(j, tz) for j in missed[:MAX_LINES]]
        if len(missed) > MAX_LINES:
            lines.append(f"... et {len(missed) - MAX_LINES} autre(s)")
        ctx.notifier.alert(
            "Tâches prévues qui n'ont pas tourné (ordinateur en veille ou planificateur "
            "arrêté ?) :\n- " + "\n- ".join(lines)
        )
        log.warning("%d tâche(s) manquée(s)", len(missed))
    return missed
