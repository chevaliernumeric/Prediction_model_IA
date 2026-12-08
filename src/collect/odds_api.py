"""The Odds API v4 client: throttling, retries, response cache, quota tracking.

Facts from the official documentation (read 04/12/2026):
    /sports/{sport}/events : free (no odds)
    /sports/{sport}/odds   : markets x regions credits; up to 10 bookmakers
                             count as one region; an empty response is free
    /sports/{sport}/scores : 2 credits with daysFrom (1 to 3), else 1
    headers x-requests-remaining / x-requests-used / x-requests-last
The key travels as the apiKey query parameter: it is never logged nor
written to the cache (file names use a hash of the other parameters).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from calendar import monthrange
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from src.config import PROJECT_ROOT

log = logging.getLogger(__name__)

ESSENTIAL, PRE_MATCH, SCORES = "essential", "pre_match", "scores"
FOLLOWUP = "followup"  # + 5 / + 15 min after a gap paper bet (src.betting.followups)
BUDGET_KEYS = {PRE_MATCH: "pre_match_min_daily_budget", SCORES: "scores_min_daily_budget",
               FOLLOWUP: "followup_min_daily_budget"}  # fmt: skip
API_MARKETS = {"1X2": "h2h", "OU25": "totals"}  # our market -> The Odds API key


class SourceError(RuntimeError):
    """The source did not answer (after retries) or answered an error."""


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Quota:
    remaining: int | None = None
    used: int | None = None
    last: int | None = None
    updated_at: str | None = None


@dataclass(frozen=True)
class Response:
    data: Any
    cost: int  # credits charged (0 when served from cache or free)
    from_cache: bool
    path: Path


class OddsApiClient:
    def __init__(
        self,
        api_key: str,
        config: dict[str, Any],
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        root: Path = PROJECT_ROOT,
    ):
        if not api_key:
            raise SourceError("ODDS_API_KEY absente de .env")
        self.api_key = api_key
        self.config = config
        self.session = session or requests.Session()
        self.sleep, self.now = sleep, now
        self.cache_dir = root / config["cache_dir"]
        self._last_request: float | None = None
        self.quota = self._load_quota()

    # --- quota ---------------------------------------------------------------------------
    @property
    def _quota_path(self) -> Path:
        return self.cache_dir / "quota.json"

    def _load_quota(self) -> Quota:
        if self._quota_path.exists():
            return Quota(**json.loads(self._quota_path.read_text(encoding="utf-8")))
        return Quota()

    def _save_quota(self, headers) -> None:
        def num(name):
            value = headers.get(name)
            try:
                return int(float(value)) if value is not None else None
            except ValueError:
                return None

        remaining = num("x-requests-remaining")
        if remaining is None:
            return
        self.quota = Quota(
            remaining,
            num("x-requests-used"),
            num("x-requests-last"),
            self.now().isoformat(timespec="seconds"),
        )
        self._quota_path.parent.mkdir(parents=True, exist_ok=True)
        self._quota_path.write_text(json.dumps(self.quota.__dict__), encoding="utf-8")

    # --- HTTP ------------------------------------------------------------------------------
    def _key(self, path: str, params: dict[str, Any]) -> str:
        text = json.dumps({"path": path, **params}, sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def _cached(self, endpoint_dir: Path, key: str) -> Path | None:
        minutes = float(self.config.get("cache_minutes", 0))
        if minutes <= 0 or not endpoint_dir.exists():
            return None
        limit = self.now() - timedelta(minutes=minutes)
        recent = sorted(endpoint_dir.glob(f"*_{key}.json"), reverse=True)
        for path in recent:
            stamp = datetime.strptime(path.name.split("_")[0], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
            if stamp >= limit:
                return path
        return None

    def _throttle(self) -> None:
        delay = float(self.config.get("request_delay_seconds", 2))
        if self._last_request is not None:
            wait = delay - (time.monotonic() - self._last_request)
            if wait > 0:
                self.sleep(wait)
        self._last_request = time.monotonic()

    def get(self, path: str, params: dict[str, Any], endpoint: str, fresh: bool = False
            ) -> Response:  # fmt: skip
        """fresh: never reuse a cached response (follow-up snapshots)."""
        endpoint_dir = self.cache_dir / endpoint
        key = self._key(path, params)
        cached = None if fresh else self._cached(endpoint_dir, key)
        if cached is not None:
            log.info("The Odds API %s : réponse en cache (%s)", endpoint, cached.name)
            return Response(json.loads(cached.read_text(encoding="utf-8")), 0, True, cached)

        url = self.config["base_url"].rstrip("/") + path
        retries = int(self.config.get("retries", 3))
        backoff = float(self.config.get("retry_backoff_seconds", 10))
        timeout = float(self.config.get("request_timeout_seconds", 30))
        error = ""
        for attempt in range(1, retries + 1):
            self._throttle()
            try:
                r = self.session.get(
                    url, params={**params, "apiKey": self.api_key}, timeout=timeout
                )
            except requests.RequestException as exc:
                error = type(exc).__name__
            else:
                if r.status_code == 200:
                    self._save_quota(r.headers)
                    data = r.json()
                    stamp = self.now().strftime("%Y%m%dT%H%M%S")
                    out = endpoint_dir / f"{stamp}_{key}.json"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                    cost = int(float(r.headers.get("x-requests-last", 0) or 0))
                    log.info(
                        "The Odds API %s : %s crédit(s), reste %s",
                        endpoint,
                        cost,
                        self.quota.remaining,
                    )
                    return Response(data, cost, False, out)
                error = f"HTTP {r.status_code}"
                if r.status_code in (401, 403, 404, 422):
                    break  # client error: retrying would not help
            if attempt < retries:
                self.sleep(backoff * attempt)
        raise SourceError(f"The Odds API ne répond pas correctement ({path} : {error})")

    # --- endpoints -------------------------------------------------------------------------
    def events(self, sport: str, start: datetime | None = None, end: datetime | None = None):
        params: dict[str, Any] = {"dateFormat": "iso"}
        if start is not None:
            params["commenceTimeFrom"] = iso(start)
        if end is not None:
            params["commenceTimeTo"] = iso(end)
        return self.get(f"/sports/{sport}/events", params, "events")

    def odds(self, sport: str, start: datetime, end: datetime,
             markets: Sequence[str] | None = None, fresh: bool = False) -> Response:  # fmt: skip
        """markets: The Odds API keys (h2h, totals); None = settings markets."""
        params = {
            "bookmakers": ",".join(self.config["bookmakers"]),
            "markets": ",".join(self.markets(markets)),
            "oddsFormat": self.config.get("odds_format", "decimal"),
            "dateFormat": "iso",
            "commenceTimeFrom": iso(start),
            "commenceTimeTo": iso(end),
        }
        return self.get(f"/sports/{sport}/odds", params, "odds", fresh=fresh)

    def scores(self, sport: str, days_from: int = 1) -> Response:
        return self.get(
            f"/sports/{sport}/scores", {"daysFrom": days_from, "dateFormat": "iso"}, "scores"
        )

    def markets(self, markets: Sequence[str] | None = None) -> list[str]:
        """Requested markets, in the settings order; unknown keys are refused."""
        allowed = list(self.config["markets"])
        if markets is None:
            return allowed
        unknown = set(markets) - set(allowed)
        if unknown or not markets:
            raise ValueError(f"Marchés The Odds API invalides : {sorted(unknown) or 'aucun'}")
        return [m for m in allowed if m in set(markets)]

    def odds_cost(self, markets: Sequence[str] | None = None) -> int:
        """Credits of one /odds call: markets x regions (10 bookmakers = 1 region)."""
        regions = -(-len(self.config["bookmakers"]) // 10)
        return len(self.markets(markets)) * regions


def next_reset(today: date, reset_day: int) -> date:
    day = min(reset_day, monthrange(today.year, today.month)[1])
    candidate = today.replace(day=day)
    if candidate > today:
        return candidate
    year, month = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
    return date(year, month, min(reset_day, monthrange(year, month)[1]))


def budget_allows(
    config: dict[str, Any], quota: Quota, priority: str, cost: int, today: date
) -> tuple[bool, str]:
    """Spend credits by priority: essential calls (morning and closing
    snapshots) whenever the quota covers them; optional ones (1 h snapshot,
    results) only while the remaining credits per day left stay above their
    threshold and above min_remaining_requests."""
    remaining = quota.remaining
    if remaining is None:
        return True, "quota inconnu (premier appel)"
    if remaining < cost:
        return False, f"quota épuisé ({remaining} crédits restants)"
    if priority == ESSENTIAL:
        return True, ""
    if remaining - cost < int(config["min_remaining_requests"]):
        return False, f"réserve minimale atteinte ({remaining} crédits restants)"
    days_left = max(1, (next_reset(today, int(config["quota_reset_day"])) - today).days)
    per_day = remaining / days_left
    key = BUDGET_KEYS[priority]
    if per_day < float(config[key]):
        return False, (
            f"budget insuffisant ({per_day:.1f} crédits/jour sur {days_left} jours, "
            f"seuil {config[key]})"
        )
    return True, ""
