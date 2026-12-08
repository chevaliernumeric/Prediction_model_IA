"""Alerts: always written to logs/alerts.log, and sent to Telegram when
TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set in .env. Messages are in
French (shown to the user). A Telegram failure never stops a job.

When `paused` returns True (/pause sent to the bot), normal reports (bets,
summaries) are only logged; incident alerts are always sent."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field

import requests
from dotenv import load_dotenv

from src.config import DEFAULT_ENV_PATH
from src.logging_setup import ALERTS_LOGGER

TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
MAX_LENGTH = 4000  # Telegram limit is 4096 characters

log = logging.getLogger(ALERTS_LOGGER)


@dataclass
class Notifier:
    token: str | None = None
    chat_id: str | None = None
    timeout: float = 10.0
    session: requests.Session | None = None
    sent: list[str] = field(default_factory=list)  # messages of this run (tests, summaries)
    paused: Callable[[], bool] | None = None  # /pause state, read at each report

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

    def _send(self, text: str, level: int, pausable: bool = False) -> None:
        self.sent.append(text)
        log.log(level, text)
        if not self.telegram_enabled:
            return
        if pausable and self.paused is not None and self.paused():
            log.info("(Telegram en pause : message non envoyé)")
            return
        session = self.session or requests.Session()
        try:
            response = session.post(
                TELEGRAM_URL.format(token=self.token),
                data={"chat_id": self.chat_id, "text": text[:MAX_LENGTH]},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            # The token is part of the URL: log the error type only.
            logging.getLogger(__name__).warning("Telegram injoignable (%s)", type(exc).__name__)
