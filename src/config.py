"""Load project settings (config/settings.yaml) and secrets (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


class ConfigError(ValueError):
    """Raised when settings or secrets are missing or invalid."""


@dataclass(frozen=True)
class League:
    code: str
    name: str
    country: str
    odds_api_sport_key: str
    # False: history and backtests only, no live odds (no The Odds API credits).
    live: bool = True
    # False: no football-data.co.uk file (no history, no model, no backtest).
    football_data: bool = True
    # What the live tasks do for this league (see LIVE_MODES).
    live_mode: str = "full"
    # True (live_mode gap only): 1X2 only at every snapshot (live.snapshots.
    # research_markets, the 7 h one included), no H - 45 min snapshot, no goal
    # forecasts. Added 22/12/2026 for B1, N1, T1 (backtest: no edge on +/-2,5).
    light: bool = False


# full = model + pinnacle_gap paper bets + minimum prices; gap = pinnacle_gap
# paper bets + minimum prices (no model); minimums = 7 h minimum prices only;
# research = pinnacle_gap rules as a separate strategy (gap_research, own
# bankroll), 1X2 only, no minimum prices (added 07/12/2026 for Serie B);
# forecasts = goal forecasts deduced from the odds of one snapshot a day, no
# bet, no minimum prices (added 17/12/2026 for the Conference League).
LIVE_MODES = ("full", "gap", "minimums", "research", "forecasts")


STAKING_METHODS = ("flat", "kelly")
STOP_LOSS_REFERENCES = ("initial", "peak")
# Settings that must be a fraction strictly between 0 and 1.
_BETTING_FRACTIONS = (
    "edge_threshold",
    "flat_stake_fraction",
    "kelly_fraction",
    "kelly_cap",
    "max_daily_loss",
    "max_weekly_loss",
    "stop_loss_drawdown",
    "review_edge",
)


@dataclass(frozen=True)
class BettingSettings:
    initial_bankroll: float
    staking_method: str
    edge_threshold: float
    flat_stake_fraction: float
    kelly_fraction: float
    kelly_cap: float
    max_daily_loss: float
    max_weekly_loss: float
    stop_loss_drawdown: float
    stop_loss_reference: str
    min_odds: float
    max_odds: float
    review_edge: float  # edge above this is "à vérifier", never staked
    paper_start: date  # paper bankroll counts bets created from this date
    bin_min_count: int  # calibration bins: minimum backtest predictions
    bin_max_gap: float  # ... and maximum |observed - predicted|
    bin_z: float  # ... and at most bin_z standard errors


@dataclass(frozen=True)
class Settings:
    timezone: ZoneInfo
    leagues: dict[str, League]
    complete_seasons: int
    database_url: str
    betting: BettingSettings
    sources: dict[str, dict[str, Any]]
    # Validated by the modules that use them (src.features, src.models).
    features: dict[str, Any]
    models: dict[str, Any]
    backtest: dict[str, Any]
    live: dict[str, Any]
    alerts: dict[str, Any]

    @property
    def live_leagues(self) -> list[str]:
        """Codes of the leagues followed live (fixtures, odds, settlement)."""
        return sorted(code for code, league in self.leagues.items() if league.live)

    @property
    def history_leagues(self) -> list[str]:
        """Leagues with football-data.co.uk files (history, models, backtests)."""
        return sorted(code for code, league in self.leagues.items() if league.football_data)

    @property
    def model_leagues(self) -> list[str]:
        """Live leagues where the model predicts and places paper bets."""
        return [c for c in self.live_leagues if self.leagues[c].live_mode == "full"]

    @property
    def gap_leagues(self) -> list[str]:
        """Live leagues with pinnacle_gap paper bets (pre-match, closing and
        settlement tasks). The others only get the 7 h minimum prices."""
        return [c for c in self.live_leagues if self.leagues[c].live_mode in ("full", "gap")]

    @property
    def light_leagues(self) -> list[str]:
        """Live leagues with 1X2-only snapshots (research leagues and light: true):
        no +/-2,5, no H - 45 min snapshot."""
        return [c for c in self.live_leagues
                if self.leagues[c].light or self.leagues[c].live_mode == "research"]  # fmt: skip

    @property
    def research_leagues(self) -> list[str]:
        """Live leagues with gap_research paper bets (research only)."""
        return [c for c in self.live_leagues if self.leagues[c].live_mode == "research"]

    @property
    def snapshot_leagues(self) -> list[str]:
        """Live leagues with match tasks (snapshots before kick-off, closing)."""
        return sorted(self.gap_leagues + self.research_leagues)

    @property
    def minimums_leagues(self) -> list[str]:
        """Live leagues that get the 7 h minimum prices (not the research nor
        the forecast-only ones)."""
        return [c for c in self.live_leagues
                if self.leagues[c].live_mode not in ("research", "forecasts")]  # fmt: skip

    @property
    def forecast_only_leagues(self) -> list[str]:
        """Competitions with goal forecasts deduced from the odds only: one
        snapshot per match day, never a bet nor a minimum price."""
        return [c for c in self.live_leagues if self.leagues[c].live_mode == "forecasts"]

    def source(self, name: str) -> dict[str, Any]:
        try:
            return self.sources[name]
        except KeyError as exc:
            raise ConfigError(f"Unknown source '{name}' in settings") from exc


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping or mapping[key] in (None, ""):
        raise ConfigError(f"Missing required setting '{where}{key}'")
    return mapping[key]


def _parse_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ConfigError(f"Unknown timezone '{name}'") from exc


def _number(value: Any, where: str) -> float:
    # bool is a subclass of int: reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"Setting '{where}' must be a number, got {value!r}")
    return float(value)


def parse_betting(raw: dict[str, Any]) -> BettingSettings:
    """Validate the betting section (stakes, limits, odds range)."""
    where = "betting."
    values: dict[str, Any] = {}
    for key in (*_BETTING_FRACTIONS, "initial_bankroll", "min_odds", "max_odds"):
        values[key] = _number(_require(raw, key, where), where + key)
    for key in _BETTING_FRACTIONS:
        if not 0 < values[key] < 1:
            raise ConfigError(f"Setting '{where}{key}' must be between 0 and 1 (exclusive)")
    if values["initial_bankroll"] <= 0:
        raise ConfigError("Setting 'betting.initial_bankroll' must be positive")
    if values["max_daily_loss"] > values["max_weekly_loss"]:
        raise ConfigError("betting.max_daily_loss cannot exceed betting.max_weekly_loss")
    if not 1 < values["min_odds"] < values["max_odds"]:
        raise ConfigError("Odds range must satisfy 1 < betting.min_odds < betting.max_odds")

    if values["review_edge"] <= values["edge_threshold"]:
        raise ConfigError("betting.review_edge must exceed betting.edge_threshold")

    start = _require(raw, "paper_start", where)
    try:
        values["paper_start"] = start if isinstance(start, date) else date.fromisoformat(start)
    except (TypeError, ValueError) as exc:
        raise ConfigError("betting.paper_start must be a date (YYYY-MM-DD)") from exc

    bins = _require(raw, "calibration_bins", where)
    sub = where + "calibration_bins."
    count = _require(bins, "min_count", sub)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ConfigError(f"{sub}min_count must be a positive integer")
    values["bin_min_count"] = count
    values["bin_max_gap"] = _number(_require(bins, "max_gap", sub), sub + "max_gap")
    values["bin_z"] = _number(_require(bins, "z", sub), sub + "z")
    if not 0 < values["bin_max_gap"] < 1 or values["bin_z"] <= 0:
        raise ConfigError(f"{sub}max_gap must be in (0, 1) and z positive")

    values["staking_method"] = _require(raw, "staking_method", where)
    if values["staking_method"] not in STAKING_METHODS:
        raise ConfigError(f"betting.staking_method must be one of {STAKING_METHODS}")
    values["stop_loss_reference"] = _require(raw, "stop_loss_reference", where)
    if values["stop_loss_reference"] not in STOP_LOSS_REFERENCES:
        raise ConfigError(f"betting.stop_loss_reference must be one of {STOP_LOSS_REFERENCES}")
    return BettingSettings(**values)


def parse_settings(raw: dict[str, Any]) -> Settings:
    """Validate a raw settings mapping and build a Settings object."""
    if not isinstance(raw, dict):
        raise ConfigError("Settings file must contain a mapping at top level")

    timezone = _parse_timezone(_require(raw, "timezone", ""))

    raw_leagues = _require(raw, "leagues", "")
    leagues = {
        code: League(
            code=code,
            name=_require(spec, "name", f"leagues.{code}."),
            country=_require(spec, "country", f"leagues.{code}."),
            odds_api_sport_key=_require(spec, "odds_api_sport_key", f"leagues.{code}."),
            live=spec.get("live", True),
            football_data=spec.get("football_data", True),
            live_mode=spec.get("live_mode", "full"),
            light=spec.get("light", False),
        )
        for code, spec in raw_leagues.items()
    }
    for league in leagues.values():
        for flag in ("live", "football_data", "light"):
            if not isinstance(getattr(league, flag), bool):
                raise ConfigError(f"leagues.{league.code}.{flag} must be true or false")
        if league.live_mode not in LIVE_MODES:
            raise ConfigError(f"leagues.{league.code}.live_mode must be one of {LIVE_MODES}")
        if league.live_mode == "full" and not league.football_data:
            raise ConfigError(f"leagues.{league.code}: the model needs football-data history")
        if league.live_mode == "research" and not league.football_data:
            raise ConfigError(f"leagues.{league.code}: research needs football-data closing "
                              "prices and results")  # fmt: skip
        if league.light and league.live_mode != "gap":
            raise ConfigError(f"leagues.{league.code}.light needs live_mode gap")

    complete_seasons = _require(_require(raw, "history", ""), "complete_seasons", "history.")
    if isinstance(complete_seasons, bool) or not isinstance(complete_seasons, int):
        raise ConfigError("history.complete_seasons must be an integer")
    if complete_seasons < 1:
        raise ConfigError("history.complete_seasons must be at least 1")

    database_url = os.environ.get("DATABASE_URL") or _require(
        _require(raw, "database", ""), "url", "database."
    )

    sources = _require(raw, "sources", "")
    for name, spec in sources.items():
        if "source_timezone" in spec:
            _parse_timezone(spec["source_timezone"])
        _require(spec, "request_delay_seconds", f"sources.{name}.")

    return Settings(
        timezone=timezone,
        leagues=leagues,
        complete_seasons=complete_seasons,
        database_url=database_url,
        betting=parse_betting(_require(raw, "betting", "")),
        sources=sources,
        features=_require(raw, "features", ""),
        models=_require(raw, "models", ""),
        backtest=_require(raw, "backtest", ""),
        live=_require(raw, "live", ""),
        alerts=_require(raw, "alerts", ""),
    )


def load_settings(
    path: Path = DEFAULT_SETTINGS_PATH, env_path: Path = DEFAULT_ENV_PATH
) -> Settings:
    """Load .env (if present) then parse the YAML settings file."""
    load_dotenv(env_path, override=False)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return parse_settings(raw)


def get_secret(name: str) -> str:
    """Return a secret from the environment; fail loudly if it is missing."""
    load_dotenv(DEFAULT_ENV_PATH, override=False)
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(f"Secret '{name}' is not set. Add it to .env (see .env.example).")
    return value
