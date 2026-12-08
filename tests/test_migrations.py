"""Alembic migrations must produce exactly the schema declared in src.db."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import inspect, text
from sqlalchemy.engine import make_url

from src.db import Base, get_engine

ROOT = Path(__file__).resolve().parent.parent


def _alembic_config(url: str) -> Config:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


def _postgres_test_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not url:
        pytest.skip("TEST_DATABASE_URL not set (run inside Docker to test PostgreSQL)")
    if not (make_url(url).database or "").endswith("_test"):
        pytest.fail(f"TEST_DATABASE_URL must point to a '*_test' database, got {url!r}")
    return url


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db_url(request, tmp_path):
    if request.param == "sqlite":
        yield f"sqlite:///{(tmp_path / 'migrations.db').as_posix()}"
        return
    url = _postgres_test_url()
    engine = get_engine(url)
    Base.metadata.drop_all(engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
    yield url
    Base.metadata.drop_all(engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS alembic_version"))
    engine.dispose()


def test_upgrade_matches_models_and_downgrade_cleans_up(db_url):
    cfg = _alembic_config(db_url)
    command.upgrade(cfg, "head")

    engine = get_engine(db_url)
    with engine.connect() as conn, warnings.catch_warnings():
        # SQLite cannot reflect the expression index; checked separately below.
        warnings.filterwarnings("ignore", message=".*expression-based index.*")
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []

    query = {
        "sqlite": "SELECT name FROM sqlite_master WHERE name = 'uq_odds_snapshot'",
        "postgresql": "SELECT indexname FROM pg_indexes WHERE indexname = 'uq_odds_snapshot'",
    }[engine.dialect.name]
    with engine.connect() as conn:
        assert conn.execute(text(query)).scalar() == "uq_odds_snapshot"

    command.downgrade(cfg, "base")
    assert set(inspect(engine).get_table_names()) <= {"alembic_version"}
    engine.dispose()
