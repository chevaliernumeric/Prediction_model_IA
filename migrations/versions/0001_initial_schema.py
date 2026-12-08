"""Initial schema: teams, aliases, matches, odds, stats, predictions, paper bets.

Revision ID: 0001
Revises:
Create Date: 2026-12-04 00:01:47.915773
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "teams",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("country", sa.String(length=50), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )
    op.create_table(
        "matches",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("league", sa.String(length=10), nullable=False),
        sa.Column("season", sa.String(length=9), nullable=False),
        sa.Column("kickoff_utc", sa.DateTime(), nullable=False),
        sa.Column("home_team_id", sa.Integer(), nullable=False),
        sa.Column("away_team_id", sa.Integer(), nullable=False),
        sa.Column("home_goals", sa.Integer(), nullable=True),
        sa.Column("away_goals", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=10), nullable=False),
        sa.CheckConstraint(
            "status != 'FINISHED' OR (home_goals IS NOT NULL AND away_goals IS NOT NULL)",
            name="ck_matches_finished_has_score",
        ),
        sa.CheckConstraint(
            "status IN ('SCHEDULED', 'FINISHED', 'POSTPONED', 'CANCELLED')",
            name="ck_matches_status",
        ),
        sa.CheckConstraint(
            "(home_goals IS NULL OR home_goals >= 0) AND (away_goals IS NULL OR away_goals >= 0)",
            name="ck_matches_goals_non_negative",
        ),
        sa.CheckConstraint("home_team_id != away_team_id", name="ck_matches_distinct_teams"),
        sa.ForeignKeyConstraint(
            ["away_team_id"],
            ["teams.id"],
        ),
        sa.ForeignKeyConstraint(
            ["home_team_id"],
            ["teams.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "league", "season", "home_team_id", "away_team_id", name="uq_matches_fixture"
        ),
    )
    op.create_index("ix_matches_away_team_id", "matches", ["away_team_id"], unique=False)
    op.create_index("ix_matches_home_team_id", "matches", ["home_team_id"], unique=False)
    op.create_index("ix_matches_kickoff_utc", "matches", ["kickoff_utc"], unique=False)
    op.create_index("ix_matches_league_kickoff", "matches", ["league", "kickoff_utc"], unique=False)

    op.create_table(
        "team_aliases",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column("alias", sa.String(length=100), nullable=False),
        sa.Column("team_id", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["team_id"],
            ["teams.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("source", "alias", name="uq_team_aliases_source_alias"),
    )
    op.create_index("ix_team_aliases_team_id", "team_aliases", ["team_id"], unique=False)

    op.create_table(
        "match_stats",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("match_id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column("xg_home", sa.Float(), nullable=True),
        sa.Column("xg_away", sa.Float(), nullable=True),
        sa.Column("shots_home", sa.Integer(), nullable=True),
        sa.Column("shots_away", sa.Integer(), nullable=True),
        sa.CheckConstraint(
            "(xg_home IS NULL OR xg_home >= 0) AND (xg_away IS NULL OR xg_away >= 0) AND (shots_home IS NULL OR shots_home >= 0) AND (shots_away IS NULL OR shots_away >= 0)",
            name="ck_match_stats_non_negative",
        ),
        sa.ForeignKeyConstraint(
            ["match_id"],
            ["matches.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("match_id"),
    )
    op.create_table(
        "odds",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("match_id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=50), nullable=False),
        sa.Column("bookmaker", sa.String(length=50), nullable=False),
        sa.Column("market", sa.String(length=10), nullable=False),
        sa.Column("selection", sa.String(length=10), nullable=False),
        sa.Column("price", sa.Float(), nullable=False),
        sa.Column("captured_at", sa.DateTime(), nullable=True),
        sa.Column("is_closing", sa.Boolean(), nullable=False),
        sa.CheckConstraint(
            "(market = '1X2' AND selection IN ('H', 'D', 'A')) OR (market = 'OU25' AND selection IN ('OVER', 'UNDER'))",
            name="ck_odds_market_selection",
        ),
        sa.CheckConstraint("price > 1", name="ck_odds_price"),
        sa.ForeignKeyConstraint(
            ["match_id"],
            ["matches.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_odds_match_market", "odds", ["match_id", "market"], unique=False)
    # Expression index (added by hand: autogenerate skips it on SQLite).
    # A plain UNIQUE would let duplicates through when captured_at is NULL.
    op.create_index(
        "uq_odds_snapshot",
        "odds",
        [
            "match_id",
            "source",
            "bookmaker",
            "market",
            "selection",
            "is_closing",
            sa.text("coalesce(captured_at, '1970-01-01 00:00:00')"),
        ],
        unique=True,
    )

    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("match_id", sa.Integer(), nullable=False),
        sa.Column("model_version", sa.String(length=50), nullable=False),
        sa.Column("computed_at", sa.DateTime(), nullable=False),
        sa.Column("p_home", sa.Float(), nullable=False),
        sa.Column("p_draw", sa.Float(), nullable=False),
        sa.Column("p_away", sa.Float(), nullable=False),
        sa.Column("p_over25", sa.Float(), nullable=True),
        sa.Column("odds_bookmaker", sa.String(length=50), nullable=True),
        sa.Column("odds_captured_at", sa.DateTime(), nullable=True),
        sa.Column("odds_home", sa.Float(), nullable=True),
        sa.Column("odds_draw", sa.Float(), nullable=True),
        sa.Column("odds_away", sa.Float(), nullable=True),
        sa.Column("odds_over25", sa.Float(), nullable=True),
        sa.Column("odds_under25", sa.Float(), nullable=True),
        sa.CheckConstraint(
            "(odds_home IS NULL OR odds_home > 1) AND (odds_draw IS NULL OR odds_draw > 1) AND (odds_away IS NULL OR odds_away > 1) AND (odds_over25 IS NULL OR odds_over25 > 1) AND (odds_under25 IS NULL OR odds_under25 > 1)",
            name="ck_predictions_odds",
        ),
        sa.CheckConstraint(
            "abs(p_home + p_draw + p_away - 1) < 1e-6", name="ck_predictions_1x2_sum"
        ),
        sa.CheckConstraint(
            "p_home BETWEEN 0 AND 1 AND p_draw BETWEEN 0 AND 1 AND p_away BETWEEN 0 AND 1 AND (p_over25 IS NULL OR p_over25 BETWEEN 0 AND 1)",
            name="ck_predictions_probability_range",
        ),
        sa.ForeignKeyConstraint(
            ["match_id"],
            ["matches.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("match_id", "model_version", "computed_at", name="uq_predictions_run"),
    )
    op.create_index(
        "ix_predictions_model_computed",
        "predictions",
        ["model_version", "computed_at"],
        unique=False,
    )

    op.create_table(
        "bets",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("match_id", sa.Integer(), nullable=False),
        sa.Column("prediction_id", sa.Integer(), nullable=False),
        sa.Column("market", sa.String(length=10), nullable=False),
        sa.Column("selection", sa.String(length=10), nullable=False),
        sa.Column("price_taken", sa.Float(), nullable=False),
        sa.Column("closing_price", sa.Float(), nullable=True),
        sa.Column("stake", sa.Float(), nullable=False),
        sa.Column("edge", sa.Float(), nullable=False),
        sa.Column("result", sa.String(length=10), nullable=False),
        sa.Column("pnl", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint(
            "(market = '1X2' AND selection IN ('H', 'D', 'A')) OR (market = 'OU25' AND selection IN ('OVER', 'UNDER'))",
            name="ck_bets_market_selection",
        ),
        sa.CheckConstraint(
            "(result = 'PENDING' AND pnl IS NULL) OR (result != 'PENDING' AND pnl IS NOT NULL)",
            name="ck_bets_pnl_when_settled",
        ),
        sa.CheckConstraint("result IN ('PENDING', 'WIN', 'LOSE', 'VOID')", name="ck_bets_result"),
        sa.CheckConstraint("closing_price IS NULL OR closing_price > 1", name="ck_bets_closing"),
        sa.CheckConstraint("price_taken > 1", name="ck_bets_price_taken"),
        sa.CheckConstraint("stake > 0", name="ck_bets_stake"),
        sa.ForeignKeyConstraint(
            ["match_id"],
            ["matches.id"],
        ),
        sa.ForeignKeyConstraint(
            ["prediction_id"],
            ["predictions.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("match_id", "market", "selection", name="uq_bets_selection"),
    )
    op.create_index("ix_bets_created_at", "bets", ["created_at"], unique=False)
    op.create_index("ix_bets_prediction_id", "bets", ["prediction_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_bets_prediction_id", table_name="bets")
    op.drop_index("ix_bets_created_at", table_name="bets")

    op.drop_table("bets")
    op.drop_index("ix_predictions_model_computed", table_name="predictions")

    op.drop_table("predictions")
    op.drop_index("uq_odds_snapshot", table_name="odds")
    op.drop_index("ix_odds_match_market", table_name="odds")

    op.drop_table("odds")
    op.drop_table("match_stats")
    op.drop_index("ix_team_aliases_team_id", table_name="team_aliases")

    op.drop_table("team_aliases")
    op.drop_index("ix_matches_league_kickoff", table_name="matches")
    op.drop_index("ix_matches_kickoff_utc", table_name="matches")
    op.drop_index("ix_matches_home_team_id", table_name="matches")
    op.drop_index("ix_matches_away_team_id", table_name="matches")

    op.drop_table("matches")
    op.drop_table("teams")
