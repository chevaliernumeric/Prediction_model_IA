"""Alerts: always written to logs/alerts.log, and sent to Telegram when
TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set in .env. Messages are in
French (shown to the user). A Telegram failure never stops a job.

When `paused` returns True (/pause sent to the bot), normal reports (bets,
summaries) are only logged; incident alerts are always sent.

A message is tried `retries` times (only once while Telegram has just
failed). If it still fails it goes to the outbox (app_state, see
src.alerts.state.Outbox) and is sent again, marked "envoi différé", after the
next successful message or by the watchdog (flush). The outbox drops messages
older than its maximum age and info messages while paused."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

import requests
from dotenv import load_dotenv

from src.config import DEFAULT_ENV_PATH
from src.logging_setup import ALERTS_LOGGER

TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
MAX_LENGTH = 4000  # Telegram limit is 4096 characters

log = logging.getLogger(ALERTS_LOGGER)


class OutboxStore(Protocol):
    def push(self, text: str, pausable: bool, at: datetime) -> None: ...

    def take(self, now: datetime) -> list[tuple[str, bool, datetime]]: ...


@dataclass
class Notifier:
    token: str | None = None
    chat_id: str | None = None
    timeout: float = 10.0
    session: requests.Session | None = None
    sent: list[str] = field(default_factory=list)  # messages of this run (tests, summaries)
    paused: Callable[[], bool] | None = None  # /pause state, read at each report
    retries: int = 3  # attempts per message
    retry_seconds: float = 3.0
    outbox: OutboxStore | None = None  # failed messages, sent again later
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    # last failure: then a single attempt per message for a minute
    _failed_at: datetime | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_env(cls, timeout: float = 10.0) -> Notifier:
        load_dotenv(DEFAULT_ENV_PATH, override=False)
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() or None
        chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip() or None
        return cls(token, chat, timeout)

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def alert(self, message: str) -> None:
        """Something is wrong: a source is down or returned incoherent data."""
        self._send(f"⚠️ {message}", logging.WARNING)

    def info(self, message: str) -> None:
        """Normal report (recommendations, daily summary): not sent while paused."""
        self._send(message, logging.INFO, pausable=True)

    def _is_paused(self) -> bool:
        return self.paused is not None and self.paused()

    def _send(self, text: str, level: int, pausable: bool = False) -> None:
        self.sent.append(text)
        log.log(level, text)
        if not self.telegram_enabled:
            return
        if pausable and self._is_paused():
            log.info("(Telegram en pause : message non envoyé)")
            return
        now = self.clock()
        failed = self._failed_at
        recent_failure = failed is not None and (now - failed).total_seconds() < 60
        if self._deliver(text, 1 if recent_failure else max(1, self.retries)):
            self.flush()
        elif self.outbox is not None:
            self._safe_push(text, pausable, now)

    def flush(self) -> int:
        """Send the messages waiting in the outbox (oldest first); the first
        failure puts it and the rest back. Returns the number sent."""
        if self.outbox is None or not self.telegram_enabled:
            return 0
        try:
            pending = self.outbox.take(self.clock())
        except Exception as exc:  # noqa: BLE001 - never breaks a job
            logging.getLogger(__name__).warning("File d'attente Telegram illisible (%s)",
                                                type(exc).__name__)  # fmt: skip
            return 0
        sent = 0
        for k, (text, pausable, at) in enumerate(pending):
            if pausable and self._is_paused():
                continue  # same rule as a live message during /pause
            late = f"(envoi différé : message du {at:%d/%m à %H:%M} UTC)\n{text}"
            if not self._deliver(late, 1):
                for rest_text, rest_pausable, rest_at in pending[k:]:
                    self._safe_push(rest_text, rest_pausable, rest_at)
                break
            sent += 1
        return sent

    def _safe_push(self, text: str, pausable: bool, at: datetime) -> None:
        try:
            self.outbox.push(text, pausable, at)
        except Exception as exc:  # noqa: BLE001 - never breaks a job
            logging.getLogger(__name__).warning("Message Telegram perdu (file d'attente : %s)",
                                                type(exc).__name__)  # fmt: skip

    def _deliver(self, text: str, attempts: int) -> bool:
        session = self.session or requests.Session()
        for attempt in range(attempts):
            if attempt:
                self.sleep(self.retry_seconds)
            try:
                response = session.post(
                    TELEGRAM_URL.format(token=self.token),
                    data={"chat_id": self.chat_id, "text": text[:MAX_LENGTH]},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                self._failed_at = None
                return True
            except requests.RequestException as exc:
                # The token is part of the URL: log the error type only.
                logging.getLogger(__name__).warning(
                    "Telegram injoignable (%s), essai %d/%d",
                    type(exc).__name__,
                    attempt + 1,
                    attempts,
                )
        self._failed_at = self.clock()
        return False
