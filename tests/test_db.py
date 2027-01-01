"""Tests for src.db: schema, constraints and datetime handling.

Every test runs on in-memory SQLite and, when TEST_DATABASE_URL is set (inside
Docker: docker compose run --rm app pytest), on the PostgreSQL test database.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from sqlalchemy import Engine, inspect, select, text
from sqlalchemy.exc import IntegrityError, StatementError

from src.db import (
    Bet,
    Match,
    MatchStats,
    Odds,
    Prediction,
    Team,
    TeamAlias,
    create_schema,
    get_engine,
    session_scope,
)

KICKOFF = datetime(2025, 8, 16, 14, 0, tzinfo=UTC)

EXPECTED_COLUMNS = {
    "teams": {"id", "name", "country"},
    "team_aliases": {"id", "source", "alias", "team_id"},
    "matches": {
        "id", "league", "season", "kickoff_utc", "home_team_id", "away_team_id",
        "meeting", "home_goals", "away_goals", "status",
    },
    "odds": {
        "id", "match_id", "source", "bookmaker", "market", "selection", "price",
        "captured_at", "is_closing",
    },
    "match_stats": {
        "id", "match_id", "source", "xg_home", "xg_away", "shots_home", "shots_away",
        "shots_on_target_home", "shots_on_target_away", "corners_home", "corners_away",
        "yellow_home", "yellow_away", "red_home", "red_away",
        "ht_goals_home", "ht_goals_away",
    },
    "predictions": {
        "id", "match_id", "model_version", "computed_at", "p_home", "p_draw", "p_away",
        "p_over25", "odds_bookmaker", "odds_captured_at", "odds_home", "odds_draw",
        "odds_away", "odds_over25", "odds_under25",
    },
    "bets": {
        "id", "match_id", "prediction_id", "market", "selection", "price_taken",
        "closing_price", "stake", "edge", "result", "pnl", "created_at", "bookmaker",
        "odds_source", "odds_captured_at", "p_model", "p_source", "staking_method", "strategy",
        "closing_source",
    },
    "bet_closings": {"id", "bet_id", "kind", "price", "source", "captured_at", "recorded_at"},
    "job_runs": {"id", "job", "key", "scheduled_for", "started_at", "finished_at", "status",
                 "detail"},
    "final_test_views": {
        "id", "season", "model", "first_viewed_at", "params_hash", "params_json",
    },
    "app_state": {"key", "value", "updated_at"},
    "market_decisions": {"id", "strategy", "market", "week", "decided_at", "n_bets", "mean_clv",
                         "ci_low", "ci_high", "state"},
    "gap_followups": {"id", "bet_id", "delay_minutes", "planned_at", "captured_at", "price",
                      "fair_p", "value", "status", "detail"},
    "combos": {"id", "day", "kind", "computed_at", "probability", "odds", "legs"},
    "total_lines": {"id", "match_id", "source", "bookmaker", "line", "over", "under",
                    "captured_at"},
    "score_forecasts": {"id", "match_id", "kind", "model_version", "computed_at", "lambda_home",
                        "lambda_away", "rho", "matrix"},
}  # fmt: skip


def _index_names(engine: Engine, table: str) -> set[str]:
    # Read the catalog directly: SQLAlchemy cannot reflect expression indexes
    # (uq_odds_snapshot) on SQLite.
    query = {
        "sqlite": "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = :t",
        "postgresql": "SELECT indexname FROM pg_indexes WHERE tablename = :t",
    }[engine.dialect.name]
    with engine.connect() as conn:
        return set(conn.execute(text(query), {"t": table}).scalars())


@pytest.fixture
def ids(engine) -> dict[str, int]:
    """Two teams, one match and one prediction, committed."""
    with session_scope(engine) as s:
        home, away = Team(name="Arsenal", country="England"), Team(name="Chelsea")
        s.add_all([home, away])
        s.flush()
        match = Match(
            league="E0", season="2025-2026", kickoff_utc=KICKOFF,
            home_team_id=home.id, away_team_id=away.id,
        )  # fmt: skip
        s.add(match)
        s.flush()
        pred = _prediction(match.id)
        s.add(pred)
        s.flush()
        return {"home": home.id, "away": away.id, "match": match.id, "prediction": pred.id}


def _prediction(match_id: int, **overrides) -> Prediction:
    values = {
        "match_id": match_id, "model_version": "dixon_coles-0.1", "computed_at": KICKOFF
        - timedelta(days=1), "p_home": 0.5, "p_draw": 0.3, "p_away": 0.2, "p_over25": 0.55,
    }  # fmt: skip
    values.update(overrides)
    return Prediction(**values)


def _bet(ids: dict[str, int], **overrides) -> Bet:
    values = {
        "match_id": ids["match"], "prediction_id": ids["prediction"], "market": "1X2",
        "selection": "H", "price_taken": 2.10, "stake": 1.0, "edge": 0.05,
        "created_at": KICKOFF - timedelta(hours=20),
    }  # fmt: skip
    values.update(overrides)
    return Bet(**values)


def _add(engine: Engine, *objects) -> None:
    with session_scope(engine) as s:
        s.add_all(objects)


# --- Schema ---------------------------------------------------------------


def test_all_tables_and_columns_exist(engine):
    insp = inspect(engine)
    assert set(insp.get_table_names()) == set(EXPECTED_COLUMNS)
    for table, columns in EXPECTED_COLUMNS.items():
        assert {c["name"] for c in insp.get_columns(table)} == columns, table


@pytest.mark.parametrize(
    ("table", "columns"),
    [
        ("team_aliases", ["source", "alias"]),
        ("matches", ["league", "season", "home_team_id", "away_team_id", "meeting"]),
        ("predictions", ["match_id", "model_version", "computed_at"]),
        ("bets", ["match_id", "market", "selection", "strategy"]),
    ],
)
def test_unique_constraints_declared(engine, table, columns):
    uniques = [u["column_names"] for u in inspect(engine).get_unique_constraints(table)]
    assert columns in uniques


@pytest.mark.parametrize(
    ("table", "index"),
    [
        ("matches", "ix_matches_league_kickoff"),
        ("matches", "ix_matches_kickoff_utc"),
        ("odds", "uq_odds_snapshot"),
        ("odds", "ix_odds_match_market"),
        ("predictions", "ix_predictions_model_computed"),
        ("bets", "ix_bets_created_at"),
        ("bets", "ix_bets_prediction_id"),
    ],
)
def test_indexes_declared(engine, table, index):
    assert index in _index_names(engine, table)


def test_foreign_keys_are_enforced(engine):
    if engine.dialect.name == "sqlite":
        with engine.connect() as conn:
            assert conn.execute(text("PRAGMA foreign_keys")).scalar() == 1
    with pytest.raises(IntegrityError):
        _add(engine, TeamAlias(source="football_data", alias="Man United", team_id=999))


def test_create_schema_is_idempotent(engine):
    create_schema(engine)
    assert len(inspect(engine).get_table_names()) == len(EXPECTED_COLUMNS)


# --- Uniqueness -------------------------------------------------------------


def test_duplicate_alias_rejected(engine, ids):
    _add(engine, TeamAlias(source="football_data", alias="Arsenal", team_id=ids["home"]))
    with pytest.raises(IntegrityError):
        _add(engine, TeamAlias(source="football_data", alias="Arsenal", team_id=ids["away"]))
    # Same alias from another source is allowed.
    _add(engine, TeamAlias(source="odds_api", alias="Arsenal", team_id=ids["home"]))


def test_duplicate_fixture_rejected(engine, ids):
    with pytest.raises(IntegrityError):
        _add(
            engine,
            Match(
                league="E0", season="2025-2026", kickoff_utc=KICKOFF + timedelta(days=7),
                home_team_id=ids["home"], away_team_id=ids["away"],
            ),
        )  # fmt: skip


def test_duplicate_odds_rejected_even_without_captured_at(engine, ids):
    def odds(**kw):
        values = {
            "match_id": ids["match"], "source": "football_data", "bookmaker": "B365",
            "market": "1X2", "selection": "H", "price": 2.0,
        }  # fmt: skip
        values.update(kw)
        return Odds(**values)

    _add(engine, odds())
    with pytest.raises(IntegrityError):
        _add(engine, odds(price=2.05))  # captured_at NULL twice
    _add(engine, odds(is_closing=True))  # closing price is a different snapshot
    _add(engine, odds(captured_at=KICKOFF - timedelta(hours=2)))
    with pytest.raises(IntegrityError):
        _add(engine, odds(captured_at=KICKOFF - timedelta(hours=2)))
    # Same bookmaker quoted by another source is a different row.
    _add(engine, odds(source="odds_api"))


def test_duplicate_prediction_run_rejected(engine, ids):
    with pytest.raises(IntegrityError):
        _add(engine, _prediction(ids["match"]))
    _add(engine, _prediction(ids["match"], model_version="elo-0.1"))


def test_duplicate_bet_rejected(engine, ids):
    _add(engine, _bet(ids))
    with pytest.raises(IntegrityError):
        _add(engine, _bet(ids, price_taken=2.2))


def test_match_stats_one_row_per_match(engine, ids):
    _add(engine, MatchStats(match_id=ids["match"], source="football_data", shots_home=12))
    with pytest.raises(IntegrityError):
        _add(engine, MatchStats(match_id=ids["match"], source="other", shots_home=10))


# --- Check constraints ------------------------------------------------------


def _match(ids, **kw) -> Match:
    values = {
        "league": "E0", "season": "2024-2025", "kickoff_utc": KICKOFF,
        "home_team_id": ids["home"], "away_team_id": ids["away"],
    }  # fmt: skip
    values.update(kw)
    return Match(**values)


@pytest.mark.parametrize(
    "overrides",
    [
        {"away_team_id": "HOME"},  # same team on both sides
        {"home_goals": -1, "away_goals": 0},
        {"status": "PLAYED"},
        {"status": "FINISHED"},  # finished without a score
    ],
)
def test_invalid_match_rejected(engine, ids, overrides):
    if overrides.get("away_team_id") == "HOME":
        overrides = {"away_team_id": ids["home"]}
    with pytest.raises(IntegrityError):
        _add(engine, _match(ids, **overrides))


def test_valid_finished_match_accepted(engine, ids):
    _add(engine, _match(ids, status="FINISHED", home_goals=2, away_goals=1))


@pytest.mark.parametrize(
    ("market", "selection", "price"),
    [("1X2", "H", 1.0), ("1X2", "H", 0.5), ("1X2", "OVER", 2.0), ("OU25", "H", 2.0),
     ("BTTS", "YES", 2.0)],
)  # fmt: skip
def test_invalid_odds_rejected(engine, ids, market, selection, price):
    with pytest.raises(IntegrityError):
        _add(
            engine,
            Odds(match_id=ids["match"], source="football_data", bookmaker="B365", market=market,
                 selection=selection, price=price),
        )  # fmt: skip


@pytest.mark.parametrize(
    "overrides",
    [
        {"p_home": 0.6},  # 1X2 sums to 1.1
        {"p_home": 1.2, "p_draw": -0.1, "p_away": -0.1},
        {"p_over25": 1.5},
        {"odds_home": 1.0},
    ],
)
def test_invalid_prediction_rejected(engine, ids, overrides):
    with pytest.raises(IntegrityError):
        _add(engine, _prediction(ids["match"], model_version="bad", **overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"price_taken": 1.0},
        {"stake": 0},
        {"closing_price": 0.9},
        {"result": "LOST"},
        {"selection": "OVER"},  # not a 1X2 selection
        {"result": "WIN"},  # settled without pnl
        {"pnl": 1.1},  # pending with pnl
    ],
)
def test_invalid_bet_rejected(engine, ids, overrides):
    with pytest.raises(IntegrityError):
        _add(engine, _bet(ids, **overrides))


def test_settled_bet_accepted(engine, ids):
    _add(engine, _bet(ids, result="WIN", pnl=1.1, closing_price=2.0))
    with session_scope(engine) as s:
        assert s.scalars(select(Bet)).one().result == "WIN"


# --- Datetimes ----------------------------------------------------------------


def test_naive_datetime_rejected(engine, ids):
    with pytest.raises(StatementError, match="Naive datetime"):
        _add(engine, _match(ids, kickoff_utc=datetime(2025, 1, 1, 15, 0)))  # noqa: DTZ001


def test_datetimes_stored_and_returned_as_utc(engine, ids):
    paris_time = datetime(2025, 3, 1, 21, 0, tzinfo=timezone(timedelta(hours=1)))
    _add(engine, _match(ids, kickoff_utc=paris_time))
    with session_scope(engine) as s:
        stored = s.scalars(select(Match).where(Match.season == "2024-2025")).one().kickoff_utc
    assert stored.tzinfo is UTC
    assert stored == datetime(2025, 3, 1, 20, 0, tzinfo=UTC)


def test_session_scope_rolls_back_on_error(engine):
    with pytest.raises(RuntimeError), session_scope(engine) as s:
        s.add(Team(name="Lens"))
        s.flush()
        raise RuntimeError("boom")
    with session_scope(engine) as s:
        assert s.scalars(select(Team)).all() == []


def test_relative_sqlite_path_resolved_to_project_root(tmp_path, monkeypatch):
    from src import db

    monkeypatch.setattr(db, "PROJECT_ROOT", tmp_path)
    eng = get_engine("sqlite:///sub/test.db")
    create_schema(eng)
    eng.dispose()
    assert (tmp_path / "sub" / "test.db").exists()
