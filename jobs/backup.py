"""Daily database backup (pg_dump, custom format) in live.jobs.backup_dir.

The dump is written to a temporary file, checked (not empty, readable by
pg_restore --list, contains the data of the bets table), then renamed
prediction_auto_YYYYMMDD_HHMMUTC.dump. Only the live.jobs.backup_keep most
recent automatic backups are kept; other files of the folder (manual backups)
are never deleted. A failed backup deletes nothing.

The password goes to pg_dump through the PGPASSWORD environment variable,
never on the command line. Restore:
docker compose exec -T db sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB"
--clean --if-exists --no-owner' < backups/<file>.dump
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path

from sqlalchemy import Engine, select
from sqlalchemy.engine import URL

from src.config import PROJECT_ROOT
from src.db import JobRun, session_scope

log = logging.getLogger("jobs")

PREFIX = "prediction_auto_"
PATTERN = re.compile(r"^prediction_auto_\d{8}_\d{4}UTC\.dump$")
REQUIRED_TABLE = "bets"


class BackupError(RuntimeError):
    pass


@dataclass(frozen=True)
class BackupRules:
    directory: Path
    keep: int
    at: time  # local time of the daily run

    @classmethod
    def from_settings(cls, settings) -> BackupRules:
        jobs = settings.live["jobs"]
        keep = int(jobs["backup_keep"])
        if keep < 1:
            raise ValueError("live.jobs.backup_keep must be >= 1")
        hour, minute = (int(x) for x in str(jobs["backup"]).split(":"))
        directory = Path(jobs["backup_dir"])
        return cls(directory if directory.is_absolute() else PROJECT_ROOT / directory, keep,
                   time(hour, minute))  # fmt: skip


def pg_env(url: URL) -> dict[str, str]:
    """libpq environment of a PostgreSQL SQLAlchemy URL."""
    if not url.drivername.startswith("postgresql"):
        raise BackupError(f"Sauvegarde possible pour PostgreSQL seulement ({url.drivername})")
    env = {"PGHOST": url.host or "localhost", "PGPORT": str(url.port or 5432),
           "PGUSER": url.username or "", "PGDATABASE": url.database or ""}  # fmt: skip
    if url.password:
        env["PGPASSWORD"] = str(url.password)
    return env


def backup_files(directory: Path) -> list[Path]:
    """Automatic backups, oldest first (the name carries the UTC time)."""
    if not directory.exists():
        return []
    return sorted(p for p in directory.iterdir() if PATTERN.match(p.name))


def prune(directory: Path, keep: int) -> list[Path]:
    """Delete all but the `keep` most recent automatic backups."""
    files = backup_files(directory)
    removed = files[: max(len(files) - keep, 0)]
    for path in removed:
        path.unlink()
    return removed


Runner = Callable[..., subprocess.CompletedProcess]


def _run(runner: Runner, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    try:
        done = runner(args, env={**os.environ, **env}, capture_output=True, text=True,
                      timeout=1800, check=False)  # fmt: skip
    except FileNotFoundError as exc:
        raise BackupError(f"{args[0]} introuvable dans l'image") from exc
    if done.returncode != 0:
        raise BackupError(f"{args[0]} a échoué : {(done.stderr or '').strip()[:300]}")
    return done


def run_backup(url: URL, rules: BackupRules, now: datetime, runner: Runner = subprocess.run
               ) -> Path:  # fmt: skip
    """Dump, check, rename, prune. Returns the new backup file."""
    env = pg_env(url)
    rules.directory.mkdir(parents=True, exist_ok=True)
    final = rules.directory / f"{PREFIX}{now:%Y%m%d_%H%M}UTC.dump"
    partial = final.with_name(final.name + ".partial")
    try:
        _run(runner, ["pg_dump", "--format=custom", "--file", str(partial)], env)
        if not partial.exists() or partial.stat().st_size == 0:
            raise BackupError("pg_dump a produit un fichier vide")
        listing = _run(runner, ["pg_restore", "--list", str(partial)], env).stdout
        if f"TABLE DATA public {REQUIRED_TABLE} " not in listing:
            raise BackupError(
                f"sauvegarde illisible : données de la table {REQUIRED_TABLE} absentes"
            )
        partial.replace(final)
    finally:
        if partial.exists():
            partial.unlink()
    removed = prune(rules.directory, rules.keep)
    log.info("Sauvegarde %s (%d octets), %d ancienne(s) supprimée(s)", final.name,
             final.stat().st_size, len(removed))  # fmt: skip
    return final


def planned_today(rules: BackupRules, now: datetime, tz) -> datetime:
    return datetime.combine(now.astimezone(tz).date(), rules.at, tzinfo=tz)


def backup_due(engine: Engine, settings, now: datetime) -> bool:
    """Today's run time has passed and no backup has succeeded since then."""
    rules = BackupRules.from_settings(settings)
    planned = planned_today(rules, now, settings.timezone)
    if now < planned:
        return False
    with session_scope(engine) as s:
        done = s.scalars(
            select(JobRun.id).where(
                JobRun.job == "backup", JobRun.status == "ok",
                JobRun.started_at >= planned - timedelta(minutes=1),
            )
        ).first()  # fmt: skip
    return done is None
