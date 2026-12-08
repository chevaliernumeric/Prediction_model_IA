"""Daily database backup (jobs.backup, jobs.tasks.job_backup) and its place in
the scheduler, the planning and the watchdog."""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
from datetime import UTC, datetime, time, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.engine import make_url

import jobs.scheduler as sched
from jobs import tasks
from jobs.backup import (
    BackupError,
    BackupRules,
    backup_due,
    backup_files,
    pg_env,
    prune,
    run_backup,
)
from jobs.planning import fixed_jobs
from jobs.watchdog import SINCE_KEY
from src.db import AppState, JobRun, session_scope
from tests.test_live import SETTINGS, _ctx

URL = make_url("postgresql+psycopg://alice:s3cret@db:5432/prediction")
NOW = datetime(2026, 12, 7, 5, 30, tzinfo=UTC)
LISTING = "3630; 0 31779 TABLE DATA public bets prediction\n"


class FakeRunner:
    def __init__(self, dump=b"PGDMP data", listing=LISTING, fail=None):
        self.dump, self.listing, self.fail, self.calls = dump, listing, fail, []

    def __call__(self, args, env, **kw):
        self.calls.append((args, env))
        if args[0] == self.fail:
            return subprocess.CompletedProcess(args, 1, "", "connexion refusée")
        if args[0] == "pg_dump":
            path = args[args.index("--file") + 1]
            with open(path, "wb") as f:
                f.write(self.dump)
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 0, self.listing, "")


def _rules(tmp_path, keep=7):
    return BackupRules(tmp_path / "backups", keep, time(5, 30))


def test_rules_from_settings():
    rules = BackupRules.from_settings(SETTINGS)
    assert rules.keep == 7 and rules.at == time(5, 30)
    assert rules.directory.name == "backups" and rules.directory.is_absolute()


def test_pg_env_keeps_the_password_out_of_the_command_line():
    env = pg_env(URL)
    assert env == {"PGHOST": "db", "PGPORT": "5432", "PGUSER": "alice",
                   "PGDATABASE": "prediction", "PGPASSWORD": "s3cret"}  # fmt: skip
    with pytest.raises(BackupError, match="PostgreSQL seulement"):
        pg_env(make_url("sqlite://"))


def test_run_backup_writes_checks_and_names_the_file(tmp_path):
    runner = FakeRunner()
    path = run_backup(URL, _rules(tmp_path), NOW, runner)
    assert path.name == "prediction_auto_20261207_0530UTC.dump"
    assert path.read_bytes() == b"PGDMP data"
    assert [a[0] for a, _ in runner.calls] == ["pg_dump", "pg_restore"]
    assert all("s3cret" not in " ".join(args) for args, _ in runner.calls)
    assert runner.calls[0][1]["PGPASSWORD"] == "s3cret"
    assert not list(path.parent.glob("*.partial"))


@pytest.mark.parametrize(
    ("runner", "message"),
    [
        (FakeRunner(dump=b""), "fichier vide"),
        (FakeRunner(listing="3616; 0 1 TABLE DATA public teams x\n"), "illisible"),
        (FakeRunner(fail="pg_dump"), "pg_dump a échoué : connexion refusée"),
        (FakeRunner(fail="pg_restore"), "pg_restore a échoué"),
    ],
)
def test_failed_backup_keeps_older_files(tmp_path, runner, message):
    rules = _rules(tmp_path, keep=1)
    rules.directory.mkdir()
    old = rules.directory / "prediction_auto_20261206_0530UTC.dump"
    old.write_bytes(b"old")
    with pytest.raises(BackupError, match=message):
        run_backup(URL, rules, NOW, runner)
    assert sorted(p.name for p in rules.directory.iterdir()) == [old.name]  # nothing removed


def test_prune_keeps_the_most_recent_automatic_backups_only(tmp_path):
    folder = tmp_path / "backups"
    folder.mkdir()
    for day in range(1, 10):
        (folder / f"prediction_auto_202612{day:02d}_0530UTC.dump").write_bytes(b"x")
    manual = folder / "prediction_20261207_1747UTC.dump"
    manual.write_bytes(b"manual")
    (folder / ".gitkeep").write_bytes(b"")
    removed = prune(folder, 7)
    assert [p.name[16:24] for p in removed] == ["20261201", "20261202"]
    assert [p.name[16:24] for p in backup_files(folder)] == [f"202612{d:02d}" for d in range(3, 10)]
    assert manual.exists() and (folder / ".gitkeep").exists()


def test_backup_due(engine):
    assert not backup_due(engine, SETTINGS, NOW - timedelta(minutes=1))  # before 5:30
    assert backup_due(engine, SETTINGS, NOW + timedelta(hours=5))  # missed today
    with session_scope(engine) as s:
        s.add(JobRun(job="backup", key="backup", started_at=NOW - timedelta(days=1),
                     finished_at=NOW - timedelta(days=1), status="ok"))  # fmt: skip
        s.add(JobRun(job="backup", key="backup", started_at=NOW + timedelta(hours=1),
                     finished_at=NOW + timedelta(hours=1), status="failed"))  # fmt: skip
    assert backup_due(engine, SETTINGS, NOW + timedelta(hours=5))  # yesterday / failed: due
    with session_scope(engine) as s:
        s.add(JobRun(job="backup", key="backup", started_at=NOW + timedelta(hours=2),
                     finished_at=NOW + timedelta(hours=2), status="ok"))  # fmt: skip
    assert not backup_due(engine, SETTINGS, NOW + timedelta(hours=5))


def test_planning_scheduler_and_start_up(engine, tmp_path, monkeypatch):
    jobs = fixed_jobs(SETTINGS, NOW - timedelta(minutes=1), NOW + timedelta(minutes=1))
    assert [j.id for j in jobs] == ["backup:20261207T0530"]
    ctx = dataclasses.replace(_ctx(engine, tmp_path), now=lambda: NOW + timedelta(hours=5))
    scheduler = sched.build_scheduler(ctx)
    backup = scheduler.get_job("backup")
    fields = {f.name: str(f) for f in backup.trigger.fields}
    assert (fields["hour"], fields["minute"]) == ("5", "30")
    assert backup.args[1:] == ("backup", tasks.job_backup)
    sched.start_up_jobs(scheduler, ctx, ctx.now())
    catch_up = scheduler.get_job("backup_catch_up")
    assert catch_up.trigger.run_date == ctx.now() + timedelta(seconds=5)
    # Today's backup done: no start-up backup.
    with session_scope(engine) as s:
        s.add(JobRun(job="backup", key="backup", started_at=NOW, finished_at=NOW, status="ok"))
    scheduler = sched.build_scheduler(ctx)
    sched.start_up_jobs(scheduler, ctx, ctx.now())
    assert scheduler.get_job("backup_catch_up") is None


def test_job_backup_is_recorded_and_caught_up_by_the_watchdog(engine, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(tasks, "job_backup", lambda ctx: calls.append("backup") or "f.dump")
    monkeypatch.setattr(tasks, "job_results", lambda ctx: calls.append("results"))
    since = datetime(2026, 12, 7, 5, 0, tzinfo=UTC)
    with session_scope(engine) as s:
        s.add(AppState(key=SINCE_KEY, value=since.isoformat(), updated_at=since))
        s.add(JobRun(job="results", key="results", started_at=datetime(2026, 12, 7, 6, 0, 5,
                     tzinfo=UTC), status="ok"))  # fmt: skip
    ctx = dataclasses.replace(_ctx(engine, tmp_path), now=lambda: NOW + timedelta(hours=1))
    missed = sched.watchdog_tick(ctx, sched.build_scheduler(ctx))
    assert [j.id for j in missed] == ["backup:20261207T0530"]
    assert calls == ["backup"]  # results ran on time: no results catch-up
    assert "sauvegarde de la base prévu lun. 07/12 05:30" in ctx.notifier.sent[0]
    with session_scope(engine) as s:
        statuses = s.scalars(select(JobRun.status).where(JobRun.job == "backup")).all()
    assert sorted(statuses) == ["missed", "ok"]


def test_job_backup_failure_is_alerted(engine, tmp_path, monkeypatch):
    def broken(url, rules, now):
        raise BackupError("pg_dump a échoué : disque plein")

    monkeypatch.setattr("jobs.backup.run_backup", broken)
    ctx = _ctx(engine, tmp_path)
    assert sched.guarded(ctx, "backup", tasks.job_backup) is None
    assert (
        "Tâche backup en échec : BackupError: pg_dump a échoué : disque plein"
        in (ctx.notifier.sent[0])
    )


def test_real_pg_dump_of_the_test_database(engine, tmp_path):
    """Integration: real pg_dump / pg_restore on the PostgreSQL test database."""
    if engine.dialect.name != "postgresql" or shutil.which("pg_dump") is None:
        pytest.skip("PostgreSQL et pg_dump nécessaires")
    path = run_backup(engine.url, _rules(tmp_path), NOW)
    assert path.stat().st_size > 0
    listing = subprocess.run(["pg_restore", "--list", str(path)], capture_output=True,
                             text=True, check=True).stdout  # fmt: skip
    assert "TABLE DATA public bets" in listing and "TABLE DATA public job_runs" in listing


def test_job_backup_never_touches_the_real_folder(engine, tmp_path):
    """The autouse fixture of conftest redirects backups/ to a temporary folder."""
    if engine.dialect.name != "postgresql" or shutil.which("pg_dump") is None:
        pytest.skip("PostgreSQL et pg_dump nécessaires")
    ctx = dataclasses.replace(_ctx(engine, tmp_path), now=lambda: NOW)
    assert tasks.job_backup(ctx) == "prediction_auto_20261207_0530UTC.dump"
    assert (tmp_path / "project" / "backups" / "prediction_auto_20261207_0530UTC.dump").exists()
