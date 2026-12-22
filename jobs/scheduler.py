"""APScheduler process, Africa/Dakar time (UTC+0, no daylight saving).

    python -m jobs.scheduler                  # run forever (Docker service)
    python -m jobs.scheduler --run morning    # run one task now, then exit

Fixed tasks: backup 05:30, results 06:00, morning 07:00, retrain Monday 03:00,
market decision Monday 06:30 (src.betting.alert_gate).
Match tasks (jobs.planning: H - 1 h 30 per league and day, H - 45 min, H - 12 min,
H - 5 min) are planned from the matches in the database at start-up and after
each morning task, so a restart never loses them (ids are deterministic and
replaced).

Each run is recorded in job_runs (/bilan shows the last successful one). At
start-up the results task runs once as a catch-up (settlement and closing
prices of everything missed while the scheduler was down), and a watchdog
checks every live.jobs.watchdog_minutes that no planned task was missed
(jobs.watchdog); a missed backup, results, decision or morning task is
caught up at once.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from collections.abc import Callable
from datetime import UTC, datetime, time, timedelta

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

from jobs import tasks
from jobs.backup import backup_due
from jobs.planning import PlannedJob, match_jobs, played_slots
from jobs.watchdog import check_missed
from src.alerts.job_runs import finish_run, start_run, started_since
from src.alerts.notify import Notifier
from src.alerts.state import Outbox, is_paused
from src.betting.alert_gate import decision_due
from src.config import PROJECT_ROOT, load_settings
from src.db import get_engine
from src.logging_setup import setup_logging

log = logging.getLogger("jobs")


def match_job_plan(ctx: tasks.Context, now: datetime) -> list[PlannedJob]:
    """Future jobs for the matches of the next fixtures window. Matches of
    today already kicked off are included so that the day's first snapshot
    keeps its time (and id) after a restart. Minimums-only leagues: no paper
    bets, so no match task (played_slots keeps the pinnacle_gap leagues)."""
    window = timedelta(hours=float(ctx.settings.live["fixtures_window_hours"]))
    tz = ctx.settings.timezone
    today = datetime.combine(now.astimezone(tz).date(), time(0, 0), tzinfo=tz)
    slots = played_slots(ctx.engine, ctx.settings, today - timedelta(seconds=1), now + window)
    return [j for j in match_jobs(ctx.settings, slots) if j.run_at > now]


def guarded(ctx: tasks.Context, name: str, fn: Callable, *args,
            key: str | None = None, scheduled_for: datetime | None = None):  # fmt: skip
    """Run a task, recorded in job_runs; any failure is logged and sent as an alert."""
    log.info("Début de la tâche %s %s", name, args or "")
    run_id = start_run(ctx.engine, name, key or name, scheduled_for, ctx.now())
    try:
        result = fn(ctx, *args)
    except Exception as exc:  # noqa: BLE001 - a job must never kill the scheduler
        log.exception("Tâche %s en échec", name)
        finish_run(ctx.engine, run_id, "failed", ctx.now(), f"{type(exc).__name__}: {exc}")
        ctx.notifier.alert(f"Tâche {name} en échec : {type(exc).__name__}: {exc}")
        return None
    finish_run(ctx.engine, run_id, "ok", ctx.now())
    log.info("Fin de la tâche %s", name)
    return result


KINDS = {
    "first": tasks.job_first,
    "pre_match": tasks.job_pre_match,
    "late": tasks.job_late,
    "closing": tasks.job_closing,
    "settle": tasks.job_settle,
    "followup": tasks.job_followup,
}


def one_off(scheduler, ctx: tasks.Context) -> Callable:
    """ctx.schedule: plan a one-off task (follow-up snapshots), recorded in job_runs."""

    def add(job_id: str, run_at: datetime, kind: str, args: tuple) -> None:
        scheduler.add_job(guarded, DateTrigger(run_date=run_at), id=job_id, replace_existing=True,
                          args=(ctx, kind, KINDS[kind], *args),
                          kwargs={"key": job_id, "scheduled_for": run_at})  # fmt: skip

    return add


def plan_jobs(scheduler, ctx: tasks.Context, now: datetime | None = None) -> list[PlannedJob]:
    plan = match_job_plan(ctx, now or ctx.now())
    for job in plan:
        scheduler.add_job(
            guarded,
            DateTrigger(run_date=job.run_at),
            id=job.id,
            replace_existing=True,
            args=(ctx, job.kind, KINDS[job.kind], *job.args),
            kwargs={"key": job.id, "scheduled_for": job.run_at},
        )
    log.info("%d tâche(s) de match planifiée(s)", len(plan))
    return plan


def morning_and_plan(ctx: tasks.Context, scheduler) -> None:
    guarded(ctx, "morning", tasks.job_morning)
    plan_jobs(scheduler, ctx)


def watchdog_tick(ctx: tasks.Context, scheduler) -> list[PlannedJob]:
    """Report missed runs; catch up a missed backup, results, decision or
    morning task (fixtures refresh; minimum prices only if active), re-plan.
    First, Telegram messages that failed earlier are sent again."""
    sent = ctx.notifier.flush()
    if sent:
        log.info("%d message(s) Telegram différé(s) envoyé(s)", sent)
    try:
        missed = check_missed(ctx, ctx.now())
    except Exception as exc:  # noqa: BLE001
        log.exception("Contrôle des tâches en échec")
        ctx.notifier.alert(f"Contrôle des tâches en échec : {type(exc).__name__}: {exc}")
        return []
    catch_up = (("backup", tasks.job_backup), ("results", tasks.job_results),
                ("decision", tasks.job_decision), ("morning", tasks.job_morning))  # fmt: skip
    for kind, fn in catch_up:
        recent = started_since(ctx.engine, kind, ctx.now() - timedelta(hours=1))
        if any(j.kind == kind for j in missed) and not recent:
            guarded(ctx, kind, fn)
    if missed:
        plan_jobs(scheduler, ctx)
    return missed


def build_scheduler(ctx: tasks.Context) -> BlockingScheduler:
    live = ctx.settings.live
    tz = ctx.settings.timezone
    scheduler = BlockingScheduler(
        timezone=tz,
        job_defaults={
            "coalesce": True,
            "max_instances": 1,
            "misfire_grace_time": int(live["jobs"]["misfire_grace_seconds"]),
        },
    )

    def cron(time_text: str, **extra) -> CronTrigger:
        hour, minute = (int(x) for x in time_text.split(":"))
        return CronTrigger(hour=hour, minute=minute, timezone=tz, **extra)

    ctx.schedule = one_off(scheduler, ctx)
    jobs = live["jobs"]
    scheduler.add_job(
        guarded, cron(jobs["backup"]), id="backup", args=(ctx, "backup", tasks.job_backup)
    )
    scheduler.add_job(
        guarded, cron(jobs["results"]), id="results", args=(ctx, "results", tasks.job_results)
    )
    scheduler.add_job(morning_and_plan, cron(jobs["morning"]), id="morning", args=(ctx, scheduler))
    scheduler.add_job(
        guarded,
        cron(jobs["retrain"], day_of_week=jobs["retrain_day"]),
        id="retrain",
        args=(ctx, "retrain", tasks.job_retrain),
    )
    scheduler.add_job(
        guarded,
        cron(jobs["decision"], day_of_week=jobs["decision_day"]),
        id="decision",
        args=(ctx, "decision", tasks.job_decision),
    )
    scheduler.add_job(
        watchdog_tick,
        IntervalTrigger(minutes=float(jobs["watchdog_minutes"]), timezone=tz),
        id="watchdog",
        args=(ctx, scheduler),
    )
    return scheduler


def start_up_jobs(scheduler, ctx: tasks.Context, now: datetime) -> None:
    """At start-up: today's backup if its run was missed, catch-up (results
    task) in a few seconds, this week's market decision if it was missed (2 min
    later, after the results), then a first watchdog check."""
    if backup_due(ctx.engine, ctx.settings, now):
        scheduler.add_job(guarded, DateTrigger(run_date=now + timedelta(seconds=5)),
                          id="backup_catch_up", replace_existing=True,
                          args=(ctx, "backup", tasks.job_backup))  # fmt: skip
    scheduler.add_job(guarded, DateTrigger(run_date=now + timedelta(seconds=10)),
                      id="catch_up", replace_existing=True,
                      args=(ctx, "results", tasks.job_results))  # fmt: skip
    if decision_due(ctx.engine, ctx.settings, now):  # after the catch-up's results
        scheduler.add_job(guarded, DateTrigger(run_date=now + timedelta(minutes=2)),
                          id="decision_catch_up", replace_existing=True,
                          args=(ctx, "decision", tasks.job_decision))  # fmt: skip
    first_check = DateTrigger(run_date=now + timedelta(minutes=5))
    scheduler.add_job(watchdog_tick, first_check, id="watchdog_start", replace_existing=True,
                      args=(ctx, scheduler))  # fmt: skip


def make_context(db_url: str | None = None) -> tasks.Context:
    settings = load_settings()
    notifier = Notifier.from_env(float(settings.alerts["telegram_timeout_seconds"]))
    engine = get_engine(db_url)
    notifier.paused = lambda: is_paused(engine)
    alerts = settings.alerts
    notifier.retries = int(alerts["telegram_retries"])
    notifier.retry_seconds = float(alerts["telegram_retry_seconds"])
    notifier.outbox = Outbox(engine, int(alerts["telegram_outbox_max"]),
                             float(alerts["telegram_outbox_hours"]))  # fmt: skip
    return tasks.Context(engine=engine, settings=settings, notifier=notifier)


ONE_SHOT = {
    "backup": lambda ctx: tasks.job_backup(ctx),
    "results": lambda ctx: tasks.job_results(ctx),
    "morning": lambda ctx: tasks.job_morning(ctx),
    "retrain": lambda ctx: tasks.job_retrain(ctx),
    "decision": lambda ctx: tasks.job_decision(ctx),
    "settle": lambda ctx: tasks.job_settle(ctx, ctx.settings.snapshot_leagues),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tâches planifiées (heure de Dakar)")
    parser.add_argument("--run", choices=sorted(ONE_SHOT), help="exécute une tâche puis s'arrête")
    parser.add_argument("--db-url")
    args = parser.parse_args(argv)
    ctx = make_context(args.db_url)
    alerts = ctx.settings.alerts
    setup_logging(PROJECT_ROOT / alerts["logs_dir"], int(alerts["keep_days"]))
    if args.run:
        try:
            ONE_SHOT[args.run](ctx)
        except Exception as exc:  # noqa: BLE001 - reported, exit code 1
            log.exception("Tâche %s en échec", args.run)
            ctx.notifier.alert(f"Tâche {args.run} en échec : {type(exc).__name__}: {exc}")
            return 1
        return 0
    scheduler = build_scheduler(ctx)
    now = datetime.now(UTC)
    plan_jobs(scheduler, ctx, now)
    start_up_jobs(scheduler, ctx, now)
    # docker stop sends SIGTERM: stop cleanly instead of being killed.
    signal.signal(signal.SIGTERM, lambda *_: scheduler.shutdown(wait=False))
    log.info("Planificateur démarré (fuseau %s)", ctx.settings.timezone.key)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Planificateur arrêté")
    return 0


if __name__ == "__main__":
    sys.exit(main())
