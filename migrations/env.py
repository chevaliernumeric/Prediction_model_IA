"""Alembic environment: uses the project's engine settings and metadata."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context

from src.config import load_settings
from src.db import Base, UtcDateTime, get_engine

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)
target_metadata = Base.metadata


def _database_url() -> str:
    # Tests pass an explicit URL; otherwise use DATABASE_URL / settings.yaml.
    return config.get_main_option("sqlalchemy.url") or load_settings().database_url


def _render_item(type_, obj, autogen_context):
    # Render the custom UTC type as a plain DateTime so migrations do not
    # depend on application code (UTC handling happens in the ORM layer).
    if type_ == "type" and isinstance(obj, UtcDateTime):
        return "sa.DateTime()"
    return False


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        render_item=_render_item,
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = get_engine(_database_url())
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_item=_render_item,
            # SQLite cannot ALTER most things: batch mode recreates tables.
            render_as_batch=connection.dialect.name == "sqlite",
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
