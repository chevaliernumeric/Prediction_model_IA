"""Logging to logs/: app.log (everything) and alerts.log (alerts only),
rotated every day at midnight UTC (= Africa/Dakar), kept keep_days days."""

from __future__ import annotations

import logging
import sys
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
ALERTS_LOGGER = "alerts"


def setup_logging(logs_dir: Path, keep_days: int = 30, console: bool = True) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    formatter = logging.Formatter(FORMAT)

    def rotating(name: str) -> TimedRotatingFileHandler:
        handler = TimedRotatingFileHandler(
            logs_dir / name, when="midnight", backupCount=keep_days, utc=True, encoding="utf-8"
        )
        handler.setFormatter(formatter)
        return handler

    root.addHandler(rotating("app.log"))
    if console:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(formatter)
        root.addHandler(stream)
    alerts = logging.getLogger(ALERTS_LOGGER)
    for handler in list(alerts.handlers):
        alerts.removeHandler(handler)
    alerts.addHandler(rotating("alerts.log"))
    # Never log request URLs with their query string (API keys).
    logging.getLogger("urllib3").setLevel(logging.WARNING)
