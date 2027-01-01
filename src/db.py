"""Database schema (SQLAlchemy 2.0) and engine/session helpers.

All datetimes are stored in UTC. Naive datetimes are rejected on write so that
as_of comparisons can never mix timezones silently.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    text,
)
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.types import TypeDecorator

from src.config import PROJECT_ROOT, load_settings

MATCH_STATUSES = ("SCHEDULED", "FINISHED", "POSTPONED", "CANCELLED")
BET_RESULTS = ("PENDING", "WIN", "LOSE", "VOID")
MARKET_SELECTIONS = {"1X2": ("H", "D", "A"), "OU25": ("OVER", "UNDER")}
# Paper betting strategies: the prediction model, soft-bookmaker prices above
# Pinnacle's fair price (src.betting.gap) in the live leagues, and the same
# rules in the research leagues (live_mode research, own bankroll).
STRATEGIES = ("model", "pinnacle_gap", "gap_research")
# Weekly decision per strategy x market (src.betting.alert_gate).
DECISION_STATES = ("observation", "active", "abandoned")
# Follow-up snapshot of a gap bet at + 5 / + 15 min (src.betting.followups).
FOLLOWUP_STATUSES = ("measured", "missing", "skipped")
# Closing prices kept for information next to the reference (bets.closing_price).
CLOSING_KINDS = ("same_bookmaker", "exchange", "live")
JOB_STATUSES = ("running", "ok", "failed", "missed")
FORECAST_KINDS = ("goals", "corners", "yellows", "reds", "goals_ht")


def _in_list(column: str, values: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{v}'" for v in values)
    return f"{column} IN ({quoted})"


# Valid (market, selection) pairs, shared by odds and bets.
_MARKET_SELECTION_CHECK = " OR ".join(
    f"(market = '{market}' AND {_in_list('selection', sels)})"
    for market, sels in MARKET_SELECTIONS.items()
)


class UtcDateTime(TypeDecorator):
    """Timezone-aware datetime stored as naive UTC; returned as aware UTC."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"Naive datetime refused (timezone required): {value!r}")
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC)


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    country: Mapped[str | None] = mapped_column(String(50))


class TeamAlias(Base):
    """Maps a team name as written by a source to the canonical team."""

    __tablename__ = "team_aliases"
    __table_args__ = (UniqueConstraint("source", "alias", name="uq_team_aliases_source_alias"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(50))
    alias: Mapped[str] = mapped_column(String(100))
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)


class Match(Base):
    __tablename__ = "matches"
    __table_args__ = (
        UniqueConstraint(
            "league",
            "season",
            "home_team_id",
            "away_team_id",
            "meeting",
            name="uq_matches_fixture",
        ),  # fmt: skip
        CheckConstraint("home_team_id != away_team_id", name="ck_matches_distinct_teams"),
        CheckConstraint(
            "(home_goals IS NULL OR home_goals >= 0) AND (away_goals IS NULL OR away_goals >= 0)",
            name="ck_matches_goals_non_negative",
        ),
        CheckConstraint(_in_list("status", MATCH_STATUSES), name="ck_matches_status"),
        CheckConstraint(
            "status != 'FINISHED' OR (home_goals IS NOT NULL AND away_goals IS NOT NULL)",
            name="ck_matches_finished_has_score",
        ),
        Index("ix_matches_league_kickoff", "league", "kickoff_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    league: Mapped[str] = mapped_column(String(10))
    season: Mapped[str] = mapped_column(String(9))  # e.g. "2019-2020"
    kickoff_utc: Mapped[datetime] = mapped_column(UtcDateTime(), index=True)
    home_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    away_team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), index=True)
    # 1, 2, 3...: repeated meetings of the same pair in one season (play-offs,
    # Scottish split), see src/collect/meetings.py (migration 0013).
    meeting: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    home_goals: Mapped[int | None] = mapped_column(Integer)
    away_goals: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(10), default="SCHEDULED")


class Odds(Base):
    """One quoted price. source is where it was collected (football_data,
    odds_api, ...); the same bookmaker can be quoted by several sources.
    captured_at is NULL when the source does not say when the price was taken
    (never guessed); closing prices have is_closing=True."""

    __tablename__ = "odds"
    __table_args__ = (
        CheckConstraint("price > 1", name="ck_odds_price"),
        CheckConstraint(_MARKET_SELECTION_CHECK, name="ck_odds_market_selection"),
        # Expression index: a plain UNIQUE would let duplicate rows through when
        # captured_at is NULL (NULLs are distinct in SQL).
        Index(
            "uq_odds_snapshot",
            "match_id",
            "source",
            "bookmaker",
            "market",
            "selection",
            "is_closing",
            text("coalesce(captured_at, '1970-01-01 00:00:00')"),
            unique=True,
        ),
        Index("ix_odds_match_market", "match_id", "market"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"))
    source: Mapped[str] = mapped_column(String(50))
    bookmaker: Mapped[str] = mapped_column(String(50))
    market: Mapped[str] = mapped_column(String(10))
    selection: Mapped[str] = mapped_column(String(10))
    price: Mapped[float] = mapped_column(Float)
    captured_at: Mapped[datetime | None] = mapped_column(UtcDateTime())
    is_closing: Mapped[bool] = mapped_column(Boolean, default=False)


class TotalLine(Base):
    """Over / under prices of a totals line other than 2,5 (The Odds API gives
    each bookmaker's main line only). Read only by the information-only
    anchored forecasts: kept out of `odds`, so paper bets, closing prices and
    the Pinnacle gap rules never see them."""

    __tablename__ = "total_lines"
    __table_args__ = (
        CheckConstraint("line > 0", name="ck_total_lines_line"),
        CheckConstraint('"over" > 1 AND under > 1', name="ck_total_lines_prices"),
        UniqueConstraint(
            "match_id", "source", "bookmaker", "line", "captured_at", name="uq_total_lines_snapshot"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"))
    source: Mapped[str] = mapped_column(String(50))
    bookmaker: Mapped[str] = mapped_column(String(50))
    line: Mapped[float] = mapped_column(Float)
    over: Mapped[float] = mapped_column(Float)
    under: Mapped[float] = mapped_column(Float)
    captured_at: Mapped[datetime] = mapped_column(UtcDateTime())


class MatchStats(Base):
    """Per-match statistics. Missing values stay NULL (e.g. no xG source yet)."""

    __tablename__ = "match_stats"
    __table_args__ = (
        CheckConstraint(
            "(xg_home IS NULL OR xg_home >= 0) AND (xg_away IS NULL OR xg_away >= 0)"
            " AND (shots_home IS NULL OR shots_home >= 0)"
            " AND (shots_away IS NULL OR shots_away >= 0)",
            name="ck_match_stats_non_negative",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), unique=True)
    source: Mapped[str] = mapped_column(String(50))
    xg_home: Mapped[float | None] = mapped_column(Float)
    xg_away: Mapped[float | None] = mapped_column(Float)
    shots_home: Mapped[int | None] = mapped_column(Integer)
    shots_away: Mapped[int | None] = mapped_column(Integer)
    shots_on_target_home: Mapped[int | None] = mapped_column(Integer)
    shots_on_target_away: Mapped[int | None] = mapped_column(Integer)
    corners_home: Mapped[int | None] = mapped_column(Integer)  # football-data HC / AC
    corners_away: Mapped[int | None] = mapped_column(Integer)
    yellow_home: Mapped[int | None] = mapped_column(Integer)  # football-data HY / AY
    yellow_away: Mapped[int | None] = mapped_column(Integer)
    red_home: Mapped[int | None] = mapped_column(Integer)  # football-data HR / AR
    red_away: Mapped[int | None] = mapped_column(Integer)
    ht_goals_home: Mapped[int | None] = mapped_column(Integer)  # football-data HTHG / HTAG
    ht_goals_away: Mapped[int | None] = mapped_column(Integer)


class Prediction(Base):
    """A model output, stored with model version, computation time and the
    odds used (CLAUDE.md rule 4)."""

    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("match_id", "model_version", "computed_at", name="uq_predictions_run"),
        CheckConstraint(
            "p_home BETWEEN 0 AND 1 AND p_draw BETWEEN 0 AND 1 AND p_away BETWEEN 0 AND 1"
            " AND (p_over25 IS NULL OR p_over25 BETWEEN 0 AND 1)",
            name="ck_predictions_probability_range",
        ),
        CheckConstraint("abs(p_home + p_draw + p_away - 1) < 1e-6", name="ck_predictions_1x2_sum"),
        CheckConstraint(
            " AND ".join(
                f"({c} IS NULL OR {c} > 1)"
                for c in ("odds_home", "odds_draw", "odds_away", "odds_over25", "odds_under25")
            ),
            name="ck_predictions_odds",
        ),
        Index("ix_predictions_model_computed", "model_version", "computed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"))
    model_version: Mapped[str] = mapped_column(String(50))
    computed_at: Mapped[datetime] = mapped_column(UtcDateTime())
    p_home: Mapped[float] = mapped_column(Float)
    p_draw: Mapped[float] = mapped_column(Float)
    p_away: Mapped[float] = mapped_column(Float)
    p_over25: Mapped[float | None] = mapped_column(Float)
    # Odds used when the prediction was made (NULL if none were available).
    odds_bookmaker: Mapped[str | None] = mapped_column(String(50))
    odds_captured_at: Mapped[datetime | None] = mapped_column(UtcDateTime())
    odds_home: Mapped[float | None] = mapped_column(Float)
    odds_draw: Mapped[float | None] = mapped_column(Float)
    odds_away: Mapped[float | None] = mapped_column(Float)
    odds_over25: Mapped[float | None] = mapped_column(Float)
    odds_under25: Mapped[float | None] = mapped_column(Float)


class Bet(Base):
    """Paper bet only: this project never places real bets (CLAUDE.md rule 7)."""

    __tablename__ = "bets"
    __table_args__ = (
        UniqueConstraint("match_id", "market", "selection", "strategy", name="uq_bets_selection"),
        CheckConstraint(_in_list("strategy", STRATEGIES), name="ck_bets_strategy"),
        CheckConstraint(_MARKET_SELECTION_CHECK, name="ck_bets_market_selection"),
        CheckConstraint("price_taken > 1", name="ck_bets_price_taken"),
        CheckConstraint("closing_price IS NULL OR closing_price > 1", name="ck_bets_closing"),
        CheckConstraint("stake > 0", name="ck_bets_stake"),
        CheckConstraint(_in_list("result", BET_RESULTS), name="ck_bets_result"),
        CheckConstraint(
            "(result = 'PENDING' AND pnl IS NULL) OR (result != 'PENDING' AND pnl IS NOT NULL)",
            name="ck_bets_pnl_when_settled",
        ),
        Index("ix_bets_created_at", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"))
    prediction_id: Mapped[int] = mapped_column(ForeignKey("predictions.id"), index=True)
    market: Mapped[str] = mapped_column(String(10))
    selection: Mapped[str] = mapped_column(String(10))
    price_taken: Mapped[float] = mapped_column(Float)
    closing_price: Mapped[float | None] = mapped_column(Float)
    stake: Mapped[float] = mapped_column(Float)
    edge: Mapped[float] = mapped_column(Float)
    result: Mapped[str] = mapped_column(String(10), default="PENDING")
    pnl: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime())
    # Where the price was taken and which probability justified the bet
    # (nullable only for rows created before migration 0003).
    bookmaker: Mapped[str | None] = mapped_column(String(50))
    odds_source: Mapped[str | None] = mapped_column(String(50))
    odds_captured_at: Mapped[datetime | None] = mapped_column(UtcDateTime())
    p_model: Mapped[float | None] = mapped_column(Float)
    p_source: Mapped[str | None] = mapped_column(String(10))  # calibrated | raw
    staking_method: Mapped[str | None] = mapped_column(String(10))  # flat | kelly
    # model | pinnacle_gap | gap_research.
    strategy: Mapped[str] = mapped_column(String(20), default="model", server_default="model")
    # Reference closing price (since migration 0007, both strategies): the
    # football-data closing average with the margin removed, as in the backtest;
    # NULL until football-data publishes it. closing_source says where it comes from.
    closing_source: Mapped[str | None] = mapped_column(String(50))


class BetClosing(Base):
    """Other closing prices of a paper bet, for information only (the CLV of
    the alert gate uses bets.closing_price): same bookmaker and Betfair Exchange
    from football-data, the live The Odds API snapshot."""

    __tablename__ = "bet_closings"
    __table_args__ = (
        UniqueConstraint("bet_id", "kind", name="uq_bet_closings"),
        CheckConstraint(_in_list("kind", CLOSING_KINDS), name="ck_bet_closings_kind"),
        CheckConstraint("price > 1", name="ck_bet_closings_price"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    bet_id: Mapped[int] = mapped_column(ForeignKey("bets.id"), index=True)
    kind: Mapped[str] = mapped_column(String(20))
    price: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(50))  # e.g. football_data:PP, odds_api:onexbet
    captured_at: Mapped[datetime | None] = mapped_column(UtcDateTime())  # unknown for football-data
    recorded_at: Mapped[datetime] = mapped_column(UtcDateTime())


class JobRun(Base):
    """One run of a scheduled task (or a planned run that never happened:
    status 'missed', written by the watchdog). key = the planned job id
    (e.g. close:E0:20261206T1355) or the fixed task name."""

    __tablename__ = "job_runs"
    __table_args__ = (
        CheckConstraint(_in_list("status", JOB_STATUSES), name="ck_job_runs_status"),
        Index("ix_job_runs_job_started", "job", "started_at"),
        Index("ix_job_runs_key", "key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job: Mapped[str] = mapped_column(String(20))
    key: Mapped[str] = mapped_column(String(60))
    scheduled_for: Mapped[datetime | None] = mapped_column(UtcDateTime())
    started_at: Mapped[datetime | None] = mapped_column(UtcDateTime())
    finished_at: Mapped[datetime | None] = mapped_column(UtcDateTime())
    status: Mapped[str] = mapped_column(String(10))
    detail: Mapped[str | None] = mapped_column(Text)


class MarketDecision(Base):
    """Weekly decision of the alert gate for one strategy x market: number of
    settled paper bets with a reference CLV, mean, bootstrap CI and state
    (observation | active | abandoned; abandoned is final)."""

    __tablename__ = "market_decisions"
    __table_args__ = (
        UniqueConstraint("strategy", "market", "week", name="uq_market_decisions"),
        CheckConstraint(_in_list("state", DECISION_STATES), name="ck_market_decisions_state"),
        CheckConstraint(_in_list("strategy", STRATEGIES), name="ck_market_decisions_strategy"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    strategy: Mapped[str] = mapped_column(String(20))
    market: Mapped[str] = mapped_column(String(10))
    week: Mapped[str] = mapped_column(String(8))  # ISO week, e.g. 2026-W51
    decided_at: Mapped[datetime] = mapped_column(UtcDateTime())
    n_bets: Mapped[int] = mapped_column(Integer)
    mean_clv: Mapped[float | None] = mapped_column(Float)
    ci_low: Mapped[float | None] = mapped_column(Float)
    ci_high: Mapped[float | None] = mapped_column(Float)
    state: Mapped[str] = mapped_column(String(12))


class GapFollowup(Base):
    """Price of a gap paper bet's bookmaker and Pinnacle's fair probability a
    few minutes after the bet (does the gap persist?). Never creates a bet."""

    __tablename__ = "gap_followups"
    __table_args__ = (
        UniqueConstraint("bet_id", "delay_minutes", name="uq_gap_followups"),
        CheckConstraint(_in_list("status", FOLLOWUP_STATUSES), name="ck_gap_followups_status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    bet_id: Mapped[int] = mapped_column(ForeignKey("bets.id"), index=True)
    delay_minutes: Mapped[int] = mapped_column(Integer)
    planned_at: Mapped[datetime] = mapped_column(UtcDateTime())
    captured_at: Mapped[datetime | None] = mapped_column(UtcDateTime())
    price: Mapped[float | None] = mapped_column(Float)  # same bookmaker, same selection
    fair_p: Mapped[float | None] = mapped_column(Float)  # Pinnacle, margin removed
    value: Mapped[float | None] = mapped_column(Float)  # price x fair_p - 1
    status: Mapped[str] = mapped_column(String(10))
    detail: Mapped[str | None] = mapped_column(Text)


class FinalTestView(Base):
    """First consultation of a held-out (final test) season, per model.

    params_hash fingerprints the model/feature/betting settings at that moment:
    any later change is reported as "modified after first consultation"."""

    __tablename__ = "final_test_views"
    __table_args__ = (UniqueConstraint("season", "model", name="uq_final_test_views"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    season: Mapped[str] = mapped_column(String(9))
    model: Mapped[str] = mapped_column(String(50))
    first_viewed_at: Mapped[datetime] = mapped_column(UtcDateTime())
    params_hash: Mapped[str] = mapped_column(String(64))
    params_json: Mapped[str] = mapped_column(Text)


class ScoreForecast(Base):
    """Information-only forecast of a match: the full score matrix
    P(home = i, away = j) of goals (or corners), with the model version and
    the computation time (rule 4). No odds are used to compute it; never used
    for paper bets."""

    __tablename__ = "score_forecasts"
    __table_args__ = (
        UniqueConstraint(
            "match_id", "kind", "model_version", "computed_at", name="uq_score_forecasts_run"
        ),  # fmt: skip
        CheckConstraint(_in_list("kind", FORECAST_KINDS), name="ck_score_forecasts_kind"),
        CheckConstraint("lambda_home > 0 AND lambda_away > 0", name="ck_score_forecasts_lambda"),
        Index("ix_score_forecasts_computed", "computed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.id"), index=True)
    kind: Mapped[str] = mapped_column(String(10))
    # Composed for the first half: "<goals_ht version>/<goal version>".
    model_version: Mapped[str] = mapped_column(String(100))
    computed_at: Mapped[datetime] = mapped_column(UtcDateTime())
    lambda_home: Mapped[float] = mapped_column(Float)  # expected count before rho
    lambda_away: Mapped[float] = mapped_column(Float)
    rho: Mapped[float | None] = mapped_column(Float)
    # JSON list of rows: matrix[i][j] = P(home = i, away = j), i, j = 0..max.
    matrix: Mapped[str] = mapped_column(Text)


class Combo(Base):
    """Fictitious combo (src.models.combos): study only, estimated
    odds, never read by the paper bets, their bankroll or the market gate."""

    __tablename__ = "combos"
    __table_args__ = (
        UniqueConstraint("day", "kind", name="uq_combos_day_kind"),
        CheckConstraint("kind IN ('draws', 'favourites', 'confidence')", name="ck_combos_kind"),
        CheckConstraint("probability > 0 AND probability < 1", name="ck_combos_probability"),
        CheckConstraint("odds > 1", name="ck_combos_odds"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    day: Mapped[date] = mapped_column(Date)  # local day of every match
    kind: Mapped[str] = mapped_column(String(20))
    computed_at: Mapped[datetime] = mapped_column(UtcDateTime())
    probability: Mapped[float] = mapped_column(Float)
    odds: Mapped[float] = mapped_column(Float)  # estimated, no bookmaker price
    # JSON list: match_id, selection (H, D, A or goal market), probability, model_version.
    legs: Mapped[str] = mapped_column(Text)


class AppState(Base):
    """Small key/value settings changed at run time (e.g. the Telegram pause)."""

    __tablename__ = "app_state"

    key: Mapped[str] = mapped_column(String(50), primary_key=True)
    value: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime())


def _resolve_sqlite_path(url: str) -> str:
    """Make relative SQLite file paths relative to the project root."""
    parsed = make_url(url)
    if parsed.get_backend_name() != "sqlite" or parsed.database in (None, "", ":memory:"):
        return url
    path = Path(parsed.database)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return parsed.set(database=str(path)).render_as_string(hide_password=False)


def get_engine(url: str | None = None, echo: bool = False) -> Engine:
    """Create an engine (settings database_url by default) with SQLite FKs on."""
    if url is None:
        url = load_settings().database_url
    engine = create_engine(_resolve_sqlite_path(url), echo=echo)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection, _record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_schema(engine: Engine) -> None:
    """Create all tables and indexes (no-op for those that already exist)."""
    Base.metadata.create_all(engine)


@contextmanager
def session_scope(engine: Engine) -> Iterator[Session]:
    """Transactional session: commit on success, rollback on error."""
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
