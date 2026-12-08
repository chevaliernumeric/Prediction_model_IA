"""Closing prices of paper bets (src.betting.closing): reference = football-data
closing average with the margin removed; same bookmaker, Betfair Exchange and
live snapshot kept for information, each with its source."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import select

from src.betting.closing import ClosingRules, fair_price, fill_closings, info_clv
from src.collect.live_odds import mark_closing, store_odds
from src.config import load_settings
from src.db import Bet, BetClosing, Match, Odds, Prediction, Team, session_scope

SETTINGS = load_settings()
KICKOFF = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)
CREATED = datetime(2026, 12, 5, 7, 0, tzinfo=UTC)


def _fair(*prices):
    inv = np.array([1 / p for p in prices])
    return inv / inv.sum()


def test_rules_from_settings():
    rules = ClosingRules.from_settings(SETTINGS)
    assert (rules.reference, rules.exchange) == ("Avg", "BFE")
    assert rules.live_max_age == timedelta(minutes=15)
    assert rules.same_bookmaker["paddypower"] == "PP" and rules.same_bookmaker["pinnacle"] == "PS"
    assert rules.reference_source == "football_data:AvgC marge retirée"


def test_fair_price_by_hand():
    prices = {"H": 2.0, "D": 3.5, "A": 4.0}
    assert fair_price(prices, "1X2", "D") == pytest.approx(1 / _fair(2.0, 3.5, 4.0)[1])
    assert fair_price({"OVER": 1.9, "UNDER": 1.9}, "OU25", "OVER") == pytest.approx(2.0)
    assert fair_price({"H": 2.0, "A": 4.0}, "1X2", "H") is None  # draw missing: no guess
    assert fair_price({"H": 2.0, "D": 0.0, "A": 4.0}, "1X2", "H") is None  # invalid price


def _setup(engine):
    with session_scope(engine) as s:
        for name in ("A", "B", "C", "D"):
            s.add(Team(name=name))
        s.flush()
        for mid, kickoff in ((1, KICKOFF), (2, KICKOFF), (3, KICKOFF + timedelta(days=5))):
            s.add(Match(id=mid, league="E0", season="2026-2027", kickoff_utc=kickoff,
                        home_team_id={1: 1, 2: 3, 3: 2}[mid], away_team_id={1: 2, 2: 4, 3: 1}[mid],
                        status="SCHEDULED"))  # fmt: skip
        s.flush()
        bets = [
            (1, "1X2", "H", "paddypower", 2.2),
            (1, "OU25", "OVER", "sport888", 2.1),
            (2, "1X2", "A", "williamhill", 3.4),
            (3, "1X2", "H", "paddypower", 2.0),
        ]
        for i, (mid, market, sel, book, price) in enumerate(bets, 1):
            pred = Prediction(match_id=mid, model_version=f"v{i}", computed_at=CREATED,
                              p_home=0.5, p_draw=0.25, p_away=0.25)  # fmt: skip
            s.add(pred)
            s.flush()
            s.add(Bet(id=i, match_id=mid, prediction_id=pred.id, market=market, selection=sel,
                      price_taken=price, stake=1.0, edge=0.05, result="PENDING",
                      created_at=CREATED, bookmaker=book, odds_source="odds_api"))  # fmt: skip

        def fd(mid, book, market, prices):
            for sel, price in prices.items():
                s.add(Odds(match_id=mid, source="football_data", bookmaker=book,
                           market=market, selection=sel, price=price, captured_at=None,
                           is_closing=True))  # fmt: skip

        fd(1, "Avg", "1X2", {"H": 2.0, "D": 3.5, "A": 4.0})
        fd(1, "PP", "1X2", {"H": 2.05, "D": 3.4, "A": 3.9})
        fd(1, "BFE", "1X2", {"H": 2.1, "D": 3.7, "A": 4.3})
        fd(1, "Avg", "OU25", {"OVER": 1.95, "UNDER": 1.90})
        fd(2, "Avg", "1X2", {"H": 1.5, "A": 6.0})  # draw missing: no reference
        fd(3, "Avg", "1X2", {"H": 2.0, "D": 3.5, "A": 4.0})  # match not started yet
    store_odds(engine, [
        # paddypower H on match 1: one snapshot 30 min before (too old), one 8 min before
        _live(1, "paddypower", "H", 2.15, KICKOFF - timedelta(minutes=30)),
        _live(1, "paddypower", "H", 2.12, KICKOFF - timedelta(minutes=8)),
        # williamhill A on match 2: only 40 min before -> no live closing
        _live(2, "williamhill", "A", 3.3, KICKOFF - timedelta(minutes=40)),
        # after kick-off: in-play, never a closing price
        _live(1, "sport888", "OVER", 1.5, KICKOFF + timedelta(minutes=1), market="OU25"),
    ])  # fmt: skip


def _live(mid, book, sel, price, at, market="1X2"):
    return {"match_id": mid, "source": "odds_api", "bookmaker": book, "market": market,
            "selection": sel, "price": price, "captured_at": at, "is_closing": False}  # fmt: skip


def test_fill_closings_reference_and_information(engine):
    _setup(engine)
    now = KICKOFF + timedelta(days=3)
    report = fill_closings(engine, SETTINGS, now)
    assert sorted(report.reference) == [1, 2] and report.info == 3
    with session_scope(engine) as s:
        bets = {b.id: b for b in s.scalars(select(Bet))}
        assert bets[1].closing_price == pytest.approx(1 / _fair(2.0, 3.5, 4.0)[0])
        assert bets[2].closing_price == pytest.approx(1 / _fair(1.95, 1.90)[0])
        assert bets[1].closing_source == "football_data:AvgC marge retirée"
        assert bets[3].closing_price is None  # draw missing in AvgC: never guessed
        assert bets[4].closing_price is None  # match not started
        rows = {(c.bet_id, c.kind): c for c in s.scalars(select(BetClosing))}
    assert set(rows) == {(1, "same_bookmaker"), (1, "exchange"), (1, "live")}
    assert (rows[(1, "same_bookmaker")].price, rows[(1, "same_bookmaker")].source) == (
        2.05, "football_data:PPC")  # fmt: skip
    assert (rows[(1, "exchange")].price, rows[(1, "exchange")].source) == (
        2.1,
        "football_data:BFEC",
    )
    live = rows[(1, "live")]
    assert (live.price, live.source) == (2.12, "odds_api:paddypower")
    assert live.captured_at == KICKOFF - timedelta(minutes=8)
    # Idempotent: nothing added the second time.
    again = fill_closings(engine, SETTINGS, now)
    assert again.reference == [] and again.info == 0
    # Information CLV per kind (only bet 1 has them).
    info = info_clv(engine, CREATED - timedelta(days=1), "model")
    assert info["exchange"] == (1, pytest.approx(2.2 / 2.1 - 1))
    assert info["live"] == (1, pytest.approx(2.2 / 2.12 - 1))
    assert info_clv(engine, CREATED - timedelta(days=1), "pinnacle_gap") == {}


def test_mark_closing_ignores_snapshots_older_than_max_age(engine):
    _setup(engine)
    assert mark_closing(engine, [1, 2], timedelta(minutes=15)) == 1  # paddypower H at H - 8 min
    with session_scope(engine) as s:
        flagged = s.scalars(select(Odds).where(Odds.source == "odds_api",
                                               Odds.is_closing.is_(True))).all()  # fmt: skip
        assert [(o.bookmaker, o.price) for o in flagged] == [("paddypower", 2.12)]
    assert mark_closing(engine, [1, 2]) == 2  # without a limit: the old behaviour
