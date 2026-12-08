"""Run-time state shared by the scheduler and the Telegram bot (table app_state)."""

from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from src.db import AppState, session_scope

PAUSE_KEY = "telegram_paused"

log = logging.getLogger(__name__)


def is_paused(engine: Engine) -> bool:
    """True when /pause was sent. A database error never silences alerts:
    it is logged and the pause is considered off."""
    try:
        with session_scope(engine) as s:
            row = s.get(AppState, PAUSE_KEY)
            return row is not None and row.value == "1"
    except SQLAlchemyError as exc:
        log.warning("État de pause illisible (%s) : envoi maintenu", type(exc).__name__)
        return False


def set_paused(engine: Engine, paused: bool, now: datetime) -> None:
    with session_scope(engine) as s:
        row = s.get(AppState, PAUSE_KEY)
        value = "1" if paused else "0"
        if row is None:
            s.add(AppState(key=PAUSE_KEY, value=value, updated_at=now))
        else:
            row.value, row.updated_at = value, now
