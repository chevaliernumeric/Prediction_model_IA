"""Paper bet journal and its statistics, shared by the Telegram /bilan command
and the dashboard.

CLV of a bet = price taken / reference closing price - 1, the reference being
the football-data closing average with the margin removed (src.betting.closing,
as in the backtest); missing until football-data publishes it (never guessed).
ROI = profit / stakes of settled bets.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select
from sqlalchemy.orm import aliased

from src.betting.paper import MODEL, paper_bankroll
from src.db import Bet, Match, Team

JOURNAL_COLUMNS = [
    "id", "created_at", "kickoff_utc", "league", "home", "away", "market", "selection",
    "price_taken", "closing_price", "bookmaker", "stake", "edge", "p_model", "result", "pnl",
    "clv",
]  # fmt: skip


def load_journal(engine: Engine, since: date, strategy: str = MODEL) -> pd.DataFrame:
    """Paper bets of one strategy created since `since` (normally
    betting.paper_start), oldest first."""
    home, away = aliased(Team), aliased(Team)
    query = (
        select(
            Bet.id, Bet.created_at, Match.kickoff_utc, Match.league, home.name, away.name,
            Bet.market, Bet.selection, Bet.price_taken, Bet.closing_price, Bet.bookmaker,
            Bet.stake, Bet.edge, Bet.p_model, Bet.result, Bet.pnl,
        )
        .join(Match, Match.id == Bet.match_id)
        .join(home, home.id == Match.home_team_id)
        .join(away, away.id == Match.away_team_id)
        .where(
            Bet.created_at >= datetime.combine(since, time(0, 0), tzinfo=UTC),
            Bet.strategy == strategy,
        )
        .order_by(Match.kickoff_utc, Bet.id)
    )  # fmt: skip
    with engine.connect() as conn:
        rows = conn.execute(query).all()
    df = pd.DataFrame(rows, columns=JOURNAL_COLUMNS[:-1])
    for col in ("price_taken", "closing_price", "stake", "edge", "p_model", "pnl"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in ("created_at", "kickoff_utc"):
        df[col] = pd.to_datetime(df[col], utc=True)
    df["clv"] = df["price_taken"] / df["closing_price"] - 1
    return df


@dataclass(frozen=True)
class JournalSummary:
    n_bets: int
    n_settled: int
    n_pending: int
    staked: float  # settled bets only
    pnl: float
    roi: float  # NaN without settled bets
    n_clv: int
    mean_clv: float  # NaN without closing prices
    bankroll: float
    stopped: bool
    stop_message: str


def summarize(
    engine: Engine, settings, journal: pd.DataFrame | None = None, strategy: str = MODEL
) -> JournalSummary:
    if journal is None:
        journal = load_journal(engine, settings.betting.paper_start, strategy)
    settled = journal[journal["result"] != "PENDING"]
    staked = float(settled["stake"].sum())
    pnl = float(settled["pnl"].sum())
    clv = journal["clv"].dropna()
    state = paper_bankroll(engine, settings, strategy)
    return JournalSummary(
        n_bets=len(journal),
        n_settled=len(settled),
        n_pending=int((journal["result"] == "PENDING").sum()),
        staked=staked,
        pnl=pnl,
        roi=pnl / staked if staked > 0 else float("nan"),
        n_clv=len(clv),
        mean_clv=float(clv.mean()) if len(clv) else float("nan"),
        bankroll=state.current,
        stopped=state.stopped,
        stop_message=state.message if state.stopped else "",
    )


def bankroll_curve(journal: pd.DataFrame, initial: float, start: date) -> pd.DataFrame:
    """Paper bankroll after each settled bet (ordered by kick-off), starting
    at `initial` on `start`. Columns: date (UTC), bankroll."""
    settled = journal[journal["result"] != "PENDING"].sort_values(["kickoff_utc", "id"])
    first = pd.DataFrame({"date": [pd.Timestamp(start, tz=UTC)], "bankroll": [float(initial)]})
    if settled.empty:
        return first
    steps = pd.DataFrame(
        {
            "date": settled["kickoff_utc"].to_numpy(),
            "bankroll": float(initial) + settled["pnl"].cumsum().to_numpy(),
        }
    )
    steps["date"] = pd.to_datetime(steps["date"], utc=True)
    return pd.concat([first, steps], ignore_index=True)


def weekly_clv(journal: pd.DataFrame, tz) -> pd.DataFrame:
    """Mean CLV per ISO week of kick-off (local time). Columns: week
    (e.g. "2026-S49"), monday (date), n, mean_clv."""
    data = journal.dropna(subset=["clv"])
    if data.empty:
        return pd.DataFrame(columns=["week", "monday", "n", "mean_clv"])
    local = data["kickoff_utc"].dt.tz_convert(tz)
    iso = local.dt.isocalendar()
    monday = (local.dt.normalize() - pd.to_timedelta(local.dt.day_of_week, unit="D")).dt.date
    grouped = (
        data.assign(
            week=iso["year"].astype(str) + "-S" + iso["week"].astype(str).str.zfill(2),
            monday=monday,
        )  # fmt: skip
        .groupby(["week", "monday"], as_index=False)
        .agg(n=("clv", "size"), mean_clv=("clv", "mean"))
    )
    return grouped.sort_values("monday").reset_index(drop=True)


def filter_journal(
    journal: pd.DataFrame,
    leagues: list[str] | None = None,
    markets: list[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    tz=UTC,
) -> pd.DataFrame:
    """Rows whose league / market are selected and whose local kick-off date
    lies in [start, end]. None means no filter."""
    keep = np.ones(len(journal), dtype=bool)
    if leagues is not None:
        keep &= journal["league"].isin(leagues).to_numpy()
    if markets is not None:
        keep &= journal["market"].isin(markets).to_numpy()
    day = journal["kickoff_utc"].dt.tz_convert(tz).dt.date
    if start is not None:
        keep &= (day >= start).to_numpy()
    if end is not None:
        keep &= (day <= end).to_numpy()
    return journal[keep]
