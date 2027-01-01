"""Tests for src.config."""

from __future__ import annotations

import copy

import pytest

from src.config import (
    DEFAULT_SETTINGS_PATH,
    ConfigError,
    get_secret,
    load_settings,
    parse_settings,
)

VALID_RAW = {
    "timezone": "Africa/Dakar",
    "leagues": {
        "E0": {"name": "Premier League", "country": "England", "odds_api_sport_key": "soccer_epl"},
    },
    "history": {"complete_seasons": 6},
    "database": {"url": "sqlite:///data/test.db"},
    "betting": {
        "initial_bankroll": 100.0,
        "staking_method": "flat",
        "edge_threshold": 0.04,
        "flat_stake_fraction": 0.01,
        "kelly_fraction": 0.25,
        "kelly_cap": 0.02,
        "max_daily_loss": 0.05,
        "max_weekly_loss": 0.10,
        "stop_loss_drawdown": 0.20,
        "stop_loss_reference": "initial",
        "min_odds": 1.50,
        "max_odds": 2.50,
        "review_edge": 0.25,
        "paper_start": "2026-12-04",
        "calibration_bins": {"min_count": 100, "max_gap": 0.05, "z": 2.0},
    },
    "sources": {
        "football_data": {"source_timezone": "Europe/London", "request_delay_seconds": 3},
    },
    "features": {"result_delay_hours": 3},
    "models": {"prediction_lead_hours": 24},
    "backtest": {"refit": "snapshot"},
    "live": {"model": "dixon_coles"},
    "alerts": {"logs_dir": "logs"},
}


@pytest.fixture(autouse=True)
def _no_database_url_override(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_project_settings_file_is_valid():
    settings = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
    assert settings.timezone.key == "Africa/Dakar"
    assert set(settings.leagues) == {
        "E0", "F1", "D1", "I1", "SP1", "E1", "E2", "E3", "D2", "I2", "SP2", "F2", "P1", "SA",
        "UECL", "N1", "B1", "SC0", "T1", "G1",
    }  # fmt: skip
    # Added 22/12/2026: SC0 and G1 history and backtests only; B1, N1, T1 live
    # pinnacle_gap leagues, 1X2 only (light).
    assert {"N1", "B1", "SC0", "T1", "G1"} <= set(settings.history_leagues)
    assert not {"SC0", "G1"} & set(settings.live_leagues)
    assert settings.live_leagues == [
        "B1", "D1", "E0", "E1", "F1", "I1", "I2", "N1", "P1", "SA", "SP1", "T1", "UECL",
    ]  # fmt: skip
    top5 = ["D1", "E0", "F1", "I1", "SP1"]
    light = ["B1", "N1", "T1"]
    # P1: pinnacle_gap backtest not passed (07/12/2026); SA: no history at all.
    assert settings.model_leagues == top5
    assert settings.gap_leagues == sorted(top5 + light)
    # Serie B (07/12/2026) and Championship (01/01/2027): research mode
    # (gap_research), no minimum prices.
    assert settings.research_leagues == ["E1", "I2"]
    assert settings.light_leagues == sorted(light + ["E1", "I2"])
    assert settings.snapshot_leagues == sorted(top5 + light + ["E1", "I2"])
    assert settings.minimums_leagues == sorted(top5 + light + ["P1"])
    # Conference League (17/12/2026) and Saudi Arabia (01/01/2027): forecasts
    # from the odds only, no bet.
    assert settings.forecast_only_leagues == ["SA", "UECL"]
    assert "UECL" not in settings.history_leagues
    assert "SA" not in settings.history_leagues and "P1" in settings.history_leagues
    assert settings.complete_seasons == 7
    for name in ("football_data", "odds_api"):
        assert settings.source(name)["request_delay_seconds"] > 0


def test_project_betting_settings_match_specification():
    betting = load_settings(
        DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none"
    ).betting
    assert betting.edge_threshold == 0.04
    assert betting.flat_stake_fraction == 0.01
    assert betting.kelly_cap == 0.02
    assert betting.kelly_fraction == 0.25
    assert betting.max_daily_loss == 0.05
    assert betting.max_weekly_loss == 0.10
    assert betting.stop_loss_drawdown == 0.20
    assert (betting.min_odds, betting.max_odds) == (1.50, 2.50)
    assert betting.review_edge == 0.25
    assert (betting.bin_min_count, betting.bin_max_gap, betting.bin_z) == (100, 0.05, 2.0)


def test_parse_valid_settings():
    settings = parse_settings(VALID_RAW)
    assert settings.leagues["E0"].name == "Premier League"
    assert settings.database_url == "sqlite:///data/test.db"


def test_league_modes():
    raw = copy.deepcopy(VALID_RAW)
    spec = {"country": "X", "odds_api_sport_key": "k"}
    raw["leagues"] |= {
        "P1": {**spec, "name": "P", "live_mode": "gap"},
        "SA": {**spec, "name": "S", "live_mode": "minimums", "football_data": False},
        "E1": {**spec, "name": "C", "live": False},
    }
    s = parse_settings(raw)
    assert s.live_leagues == ["E0", "P1", "SA"]
    assert (s.model_leagues, s.gap_leagues) == (["E0"], ["E0", "P1"])
    assert s.history_leagues == ["E0", "E1", "P1"]
    raw["leagues"]["SA"]["live_mode"] = "full"  # the model needs history
    with pytest.raises(ConfigError):
        parse_settings(raw)


def test_light_league_needs_gap_mode():
    raw = copy.deepcopy(VALID_RAW)
    spec = {"country": "X", "odds_api_sport_key": "k"}
    raw["leagues"]["B1"] = {**spec, "name": "B", "live_mode": "gap", "light": True}
    s = parse_settings(raw)
    assert s.gap_leagues == ["B1", "E0"] and s.light_leagues == ["B1"]
    assert s.leagues["E0"].light is False
    for bad in ({"live_mode": "full"}, {"light": "oui"}):
        broken = copy.deepcopy(raw)
        broken["leagues"]["B1"] |= bad
        with pytest.raises(ConfigError):
            parse_settings(broken)


def test_database_url_env_override(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:///other.db")
    assert parse_settings(VALID_RAW).database_url == "sqlite:///other.db"


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("timezone",), "Mars/Olympus"),
        (("leagues", "E0", "name"), ""),
        (("leagues", "E0", "live"), "non"),
        (("leagues", "E0", "football_data"), "non"),
        (("leagues", "E0", "live_mode"), "tout"),
        (("history", "complete_seasons"), "6"),
        (("history", "complete_seasons"), 0),
        (("sources", "football_data", "source_timezone"), "Nowhere/Town"),
        (("betting", "edge_threshold"), 0),
        (("betting", "kelly_cap"), 1.5),
        (("betting", "flat_stake_fraction"), "0.01"),
        (("betting", "max_daily_loss"), True),
        (("betting", "max_daily_loss"), 0.2),  # above weekly limit
        (("betting", "min_odds"), 1.0),
        (("betting", "min_odds"), 3.0),  # above max_odds
        (("betting", "staking_method"), "martingale"),
        (("betting", "stop_loss_reference"), "yesterday"),
        (("betting", "initial_bankroll"), -5),
        (("betting", "review_edge"), 0.03),  # below edge_threshold
        (("betting", "paper_start"), "demain"),
        (("betting", "calibration_bins", "min_count"), 0),
        (("betting", "calibration_bins", "max_gap"), 1.5),
        (("betting", "calibration_bins", "z"), -1),
    ],
)
def test_invalid_settings_raise(path, value):
    raw = copy.deepcopy(VALID_RAW)
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ConfigError):
        parse_settings(raw)


def test_missing_section_raises():
    raw = copy.deepcopy(VALID_RAW)
    del raw["sources"]
    with pytest.raises(ConfigError):
        parse_settings(raw)


def test_missing_betting_key_raises():
    raw = copy.deepcopy(VALID_RAW)
    del raw["betting"]["kelly_cap"]
    with pytest.raises(ConfigError):
        parse_settings(raw)


def test_unknown_source_raises():
    with pytest.raises(ConfigError):
        parse_settings(VALID_RAW).source("unknown")


def test_get_secret(monkeypatch):
    monkeypatch.setenv("SOME_TEST_SECRET", "abc")
    assert get_secret("SOME_TEST_SECRET") == "abc"
    monkeypatch.setenv("SOME_TEST_SECRET", "  ")
    with pytest.raises(ConfigError):
        get_secret("SOME_TEST_SECRET")
