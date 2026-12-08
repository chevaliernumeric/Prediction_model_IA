"""Runs of the scheduled tasks (table job_runs): written by the scheduler
around each task, read by /bilan (last successful run of each task) and by the
watchdog (jobs.watchdog: planned runs that never happened)."""

from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy import Engine, select

from src.db import JobRun, session_scope

log = logging.getLogger(__name__)

# Tasks shown by /bilan, in this order.
JOB_LABELS = {
    "results": "Résultats, règlement et rattrapage (6 h)",
    "morning": "Relevé du matin (7 h)",
    "first": "Premier relevé (H - 1 h 30)",
    "pre_match": "Relevé supplémentaire (H - 45 min)",
    "late": "Relevé tardif (H - 12 min)",
    "closing": "Clôture (H - 5 min)",
    "retrain": "Réentraînement (lundi 3 h)",
    "decision": "Décision hebdomadaire des marchés (lundi 6 h 30)",
    "backup": "Sauvegarde de la base (5 h 30)",
    "followup": "Relevés de suivi des écarts (+ 5 / + 15 min)",
}
WEEKDAYS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]


def start_run(engine: Engine, job: str, key: str, scheduled_for: datetime | None,
              now: datetime) -> int | None:  # fmt: skip
    """Row 'running'; None if the database is unavailable (the task still runs)."""
    try:
        with session_scope(engine) as s:
            run = JobRun(job=job, key=key[:60], scheduled_for=scheduled_for, started_at=now,
                         status="running")  # fmt: skip
            s.add(run)
            s.flush()
            return run.id
    except Exception:  # noqa: BLE001 - monitoring must never stop a task
        log.exception("Passage de la tâche %s non enregistré", job)
        return None


def finish_run(engine: Engine, run_id: int | None, status: str, now: datetime,
               detail: str | None = None) -> None:  # fmt: skip
    if run_id is None:
        return
    try:
        with session_scope(engine) as s:
            run = s.get(JobRun, run_id)
            run.status, run.finished_at, run.detail = status, now, detail
    except Exception:  # noqa: BLE001
        log.exception("Fin de la tâche %s non enregistrée", run_id)


def last_successes(engine: Engine) -> dict[str, datetime]:
    """job -> end of its last successful run."""
    with session_scope(engine) as s:
        rows = s.execute(
            select(JobRun.job, JobRun.finished_at).where(
                JobRun.status == "ok", JobRun.finished_at.is_not(None)
            )
        ).all()
    out: dict[str, datetime] = {}
    for job, when in rows:
        if job not in out or when > out[job]:
            out[job] = when
    return out


def started_since(engine: Engine, job: str, since: datetime) -> bool:
    """A run of `job` (running, ok or failed) started at or after `since`."""
    with session_scope(engine) as s:
        return (
            s.scalars(
                select(JobRun.id).where(
                    JobRun.job == job, JobRun.status != "missed", JobRun.started_at >= since
                )
            ).first()
            is not None
        )


def local_label(when: datetime, tz) -> str:
    local = when.astimezone(tz)
    return f"{WEEKDAYS[local.weekday()]} {local:%d/%m %H:%M}"


def run_lines(engine: Engine, tz) -> list[str]:
    """/bilan block: last successful run of each task (Dakar time)."""
    last = last_successes(engine)
    lines = ["Dernier passage réussi des tâches"]
    for job, label in JOB_LABELS.items():
        when = last.get(job)
        lines.append(f"- {label} : {local_label(when, tz) if when else 'jamais'}")
    return lines
