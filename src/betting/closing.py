"""Closing prices of paper bets (decision of 07/12/2026).

Reference (bets.closing_price, the CLV of the alert gate and of /bilan): the
football-data closing average (AvgC, settings live.closing.reference) with the
margin removed proportionally, for both strategies and every market, as in
the backtest, so the live CLV is comparable with the backtest's -2.99 %. It is
filled once football-data publishes it (a few days after the match), never
guessed: a market with a missing selection gives no reference.

Information only (bet_closings, each with its source):
- same_bookmaker: football-data closing of the bookmaker of the bet, when that
  bookmaker has a football-data column (live.closing.same_bookmaker);
- exchange: Betfair Exchange closing (BFEC), raw;
- live: the latest The Odds API price of the bet's bookmaker taken at most
  live.closing.live_max_age_minutes before kick-off (older snapshots are not
  closing prices).

fill_closings() is idempotent: it only adds what is still missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from src.betting.implied import implied_probabilities
from src.db import MARKET_SELECTIONS, Bet, BetClosing, Match, Odds, session_scope

FOOTBALL_DATA = "football_data"
ODDS_API = "odds_api"


@dataclass(frozen=True)
class ClosingRules:
    reference: str = "Avg"
    exchange: str = "BFE"
    live_max_age: timedelta = timedelta(minutes=15)
    same_bookmaker: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_settings(cls, settings) -> ClosingRules:
        cfg = settings.live["closing"]
        minutes = float(cfg["live_max_age_minutes"])
        if minutes <= 0:
            raise ValueError("live.closing.live_max_age_minutes must be > 0")
        return cls(
            reference=str(cfg["reference"]),
            exchange=str(cfg["exchange"]),
            live_max_age=timedelta(minutes=minutes),
            same_bookmaker={str(k): str(v) for k, v in (cfg.get("same_bookmaker") or {}).items()},
        )

    @property
    def reference_source(self) -> str:
        return f"{FOOTBALL_DATA}:{self.reference}C marge retirée"


def football_data_closing(session: Session, match_id: int, code: str, market: str
                          ) -> dict[str, float]:  # fmt: skip
    """selection -> football-data closing price of one bookmaker column."""
    rows = session.execute(
        select(Odds.selection, Odds.price).where(
            Odds.match_id == match_id, Odds.source == FOOTBALL_DATA, Odds.bookmaker == code,
            Odds.market == market, Odds.is_closing.is_(True),
        )
    ).all()  # fmt: skip
    return {sel: float(price) for sel, price in rows}


def fair_price(prices: dict[str, float], market: str, selection: str) -> float | None:
    """1 / probability with the margin removed proportionally; None when a
    selection of the market is missing or invalid."""
    sels = MARKET_SELECTIONS[market]
    if not set(sels) <= set(prices):
        return None
    p = float(
        implied_probabilities(np.array([[prices[s] for s in sels]]))[0][sels.index(selection)]
    )
    return 1 / p if np.isfinite(p) and p > 0 else None


def live_closing(
    session: Session, match_id: int, bookmaker: str, market: str, selection: str,
    kickoff: datetime, max_age: timedelta,
) -> tuple[float, datetime] | None:  # fmt: skip
    """Latest The Odds API price taken in [kick-off - max_age, kick-off)."""
    row = session.execute(
        select(Odds.price, Odds.captured_at)
        .where(
            Odds.match_id == match_id, Odds.source == ODDS_API, Odds.bookmaker == bookmaker,
            Odds.market == market, Odds.selection == selection,
            Odds.captured_at >= kickoff - max_age, Odds.captured_at < kickoff,
        )
        .order_by(Odds.captured_at.desc())
    ).first()  # fmt: skip
    if row is None or row[0] is None or float(row[0]) <= 1:
        return None
    return float(row[0]), row[1]


@dataclass
class FillReport:
    reference: list[int] = field(default_factory=list)  # bet ids given a reference
    info: int = 0  # informational closing prices added


def fill_closings(engine: Engine, settings, now: datetime) -> FillReport:
    """Reference and informational closing prices of the bets whose match has
    kicked off, where still missing."""
    rules = ClosingRules.from_settings(settings)
    report = FillReport()
    with session_scope(engine) as s:
        rows = s.execute(
            select(Bet, Match.kickoff_utc).join(Match, Match.id == Bet.match_id)
            .where(Match.kickoff_utc <= now)
        ).all()  # fmt: skip
        ids = [bet.id for bet, _ in rows]
        have = set()
        if ids:
            query = select(BetClosing.bet_id, BetClosing.kind).where(BetClosing.bet_id.in_(ids))
            have = set(s.execute(query).all())
        for bet, kickoff in rows:
            if bet.closing_price is None:
                avg = football_data_closing(s, bet.match_id, rules.reference, bet.market)
                price = fair_price(avg, bet.market, bet.selection)
                if price is not None:
                    bet.closing_price, bet.closing_source = price, rules.reference_source
                    report.reference.append(bet.id)
            found: dict[str, tuple[float, str, datetime | None]] = {}
            code = rules.same_bookmaker.get(bet.bookmaker or "")
            if code:
                price = football_data_closing(s, bet.match_id, code, bet.market).get(bet.selection)
                if price is not None and price > 1:
                    found["same_bookmaker"] = (price, f"{FOOTBALL_DATA}:{code}C", None)
            price = football_data_closing(s, bet.match_id, rules.exchange, bet.market).get(
                bet.selection
            )
            if price is not None and price > 1:
                found["exchange"] = (price, f"{FOOTBALL_DATA}:{rules.exchange}C", None)
            if bet.bookmaker:
                live = live_closing(s, bet.match_id, bet.bookmaker, bet.market, bet.selection,
                                    kickoff, rules.live_max_age)  # fmt: skip
                if live is not None:
                    found["live"] = (live[0], f"{ODDS_API}:{bet.bookmaker}", live[1])
            for kind, (price, source, captured) in found.items():
                if (bet.id, kind) in have:
                    continue
                s.add(BetClosing(bet_id=bet.id, kind=kind, price=price, source=source,
                                 captured_at=captured, recorded_at=now))  # fmt: skip
                report.info += 1
    return report


KIND_LABELS = {"same_bookmaker": "même bookmaker", "exchange": "Betfair Exchange",
               "live": "relevé en direct"}  # fmt: skip


def info_clv(engine: Engine, since: datetime, strategy: str) -> dict[str, tuple[int, float]]:
    """kind -> (number of bets, mean CLV = price taken / that closing - 1) for
    the paper bets of a strategy created since `since`."""
    with session_scope(engine) as s:
        rows = s.execute(
            select(BetClosing.kind, Bet.price_taken, BetClosing.price)
            .join(Bet, Bet.id == BetClosing.bet_id)
            .where(Bet.strategy == strategy, Bet.created_at >= since)
        ).all()
    out: dict[str, list[float]] = {}
    for kind, taken, closing in rows:
        out.setdefault(kind, []).append(float(taken) / float(closing) - 1)
    return {k: (len(v), float(np.mean(v))) for k, v in out.items()}
