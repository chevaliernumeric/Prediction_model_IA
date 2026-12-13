"""Run-time state shared by the scheduler and the Telegram bot (table app_state)."""

from __future__ import annotations

import json
import logging
import threading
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


OUTBOX_KEY = "telegram_outbox"
_OUTBOX_LOCK = threading.Lock()  # scheduler jobs run in several threads


class Outbox:
    """Telegram messages that could not be sent (app_state, JSON list, oldest
    first). At most max_items are kept (the oldest are dropped, logged);
    take() empties it and drops the messages older than max_age_hours."""

    def __init__(self, engine: Engine, max_items: int = 50, max_age_hours: float = 24.0):
        self.engine, self.max_items, self.max_age_hours = engine, max_items, max_age_hours

    def _read(self, s) -> list[dict]:
        row = s.get(AppState, OUTBOX_KEY)
        return json.loads(row.value) if row is not None and row.value else []

    def _write(self, s, items: list[dict], now: datetime) -> None:
        row = s.get(AppState, OUTBOX_KEY)
        value = json.dumps(items, ensure_ascii=False)
        if row is None:
            s.add(AppState(key=OUTBOX_KEY, value=value, updated_at=now))
        else:
            row.value, row.updated_at = value, now

    def push(self, text: str, pausable: bool, at: datetime) -> None:
        with _OUTBOX_LOCK, session_scope(self.engine) as s:
            items = self._read(s)
            items.append({"text": text, "pausable": pausable, "at": at.isoformat()})
            if len(items) > self.max_items:
                log.warning("File d'attente Telegram pleine : %d ancien(s) message(s) abandonné(s)",
                            len(items) - self.max_items)  # fmt: skip
                items = items[-self.max_items :]
            self._write(s, items, at)

    def take(self, now: datetime) -> list[tuple[str, bool, datetime]]:
        with _OUTBOX_LOCK, session_scope(self.engine) as s:
            items = self._read(s)
            if items:
                self._write(s, [], now)
        out, too_old = [], 0
        for item in items:
            at = datetime.fromisoformat(item["at"])
            if (now - at).total_seconds() > self.max_age_hours * 3600:
                too_old += 1
                continue
            out.append((item["text"], bool(item["pausable"]), at))
        if too_old:
            log.warning("File d'attente Telegram : %d message(s) de plus de %.0f h abandonné(s)",
                        too_old, self.max_age_hours)  # fmt: skip
        return out

    def size(self) -> int:
        with session_scope(self.engine) as s:
            return len(self._read(s))
