"""Shared fixtures: database engines for SQLite and the PostgreSQL test database."""

from __future__ import annotations

import os

import pytest
from sqlalchemy import Engine
from sqlalchemy.engine import make_url

from src.db import Base, create_schema, get_engine


def _postgres_test_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not url:
        pytest.skip("TEST_DATABASE_URL not set (run inside Docker to test PostgreSQL)")
    # Tests drop all tables: refuse anything that is not a dedicated test database.
    if not (make_url(url).database or "").endswith("_test"):
        pytest.fail(f"TEST_DATABASE_URL must point to a '*_test' database, got {url!r}")
    return url


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def engine(request) -> Engine:
    eng = get_engine("sqlite://" if request.param == "sqlite" else _postgres_test_url())
    Base.metadata.drop_all(eng)
    create_schema(eng)
    yield eng
    Base.metadata.drop_all(eng)
    eng.dispose()


@pytest.fixture(autouse=True)
def _isolated_backups(tmp_path, monkeypatch):
    """No test may write to (or prune) the real backups/ folder."""
    monkeypatch.setattr("jobs.backup.PROJECT_ROOT", tmp_path / "project")
