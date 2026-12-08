"""Tests for the pinnacle_gap strategy (src.betting.gap) and its settlement.
Fictitious prices only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from jobs import tasks
from src.alerts.notify import Notifier
from src.alerts.telegram_bot import format_gap, gap_messages, minimum_messages
from src.backtest.pinnacle_gap import candidates, select_bets
from src.betting.gap import (
    STRATEGY,
    GapRules,
    find_gaps,
    minimum_prices,
    propose_gaps,
    record_gaps,
)
from src.betting.paper import load_paper_bets, paper_bankroll
from src.betting.settle import daily_summary, settle_bets
from src.config import load_settings
from src.db import Bet, Match, Odds, Prediction, session_scope
from tests.test_telegram_bot import _add_match

SETTINGS = load_settings()
NOW = datetime(2026, 12, 5, 7, 0, tzinfo=UTC)
KICKOFF = datetime(2026, 12, 6, 14, 0, tzinfo=UTC)
RULES = GapRules()


def _prices(match_id, book, h, d, a, over=None, under=None, at=NOW):
    rows = [(match_id, book, "1X2", s, p) for s, p in zip("HDA", (h, d, a), strict=True)]
    if over is not None:
        rows += [(match_id, book, "OU25", "OVER", over), (match_id, book, "OU25", "UNDER", under)]
    return [dict(match_id=m, bookmaker=b, market=k, selection=s, price=p, source="odds_api",
                 captured_at=at, is_closing=False) for m, b, k, s, p in rows]  # fmt: skip


def _fair(*prices):
    inv = np.array([1 / p for p in prices])
    return inv / inv.sum()


def test_settings_rules():
    rules = GapRules.from_settings(SETTINGS)
    assert rules.sharp == "pinnacle" and rules.bookmakers == ("onexbet",)
    assert (rules.min_value, rules.min_odds, rules.max_odds) == (0.02, 1.30, 4.00)
    books = SETTINGS.source("odds_api")["bookmakers"]
    assert "pinnacle" in books and "onexbet" in books and len(books) <= 10


def test_find_gaps_by_hand():
    odds = pd.DataFrame(
        _prices(1, "pinnacle", 2.0, 3.6, 4.2, 1.95, 1.95)
        + _prices(1, "onexbet", 2.15, 3.5, 4.0, 2.10, 1.80)
        + _prices(1, "betclic_fr", 2.6, 3.6, 4.2)  # not the user's bookmaker: ignored
    )
    gaps = find_gaps(odds, RULES)
    picked = set(zip(gaps["market"], gaps["selection"], strict=True))
    assert picked == {("1X2", "H"), ("OU25", "OVER")}
    home = gaps[gaps["market"] == "1X2"].iloc[0]
    fair = _fair(2.0, 3.6, 4.2)[0]
    assert home["bookmaker"] == "onexbet"
    assert home["value"] == pytest.approx(2.15 * fair - 1)
    assert home["min_price"] == pytest.approx(1.02 / fair)
    assert find_gaps(odds[odds["bookmaker"] != "pinnacle"], RULES).empty


def test_live_and_backtest_pick_the_same_bets():
    """Same prices through the backtest (football-data codes) and the live
    detector (odds_api keys): identical selections."""
    live = pd.DataFrame(
        _prices(1, "pinnacle", 2.0, 3.5, 4.0) + _prices(1, "onexbet", 2.1, 3.9, 4.0)
        + _prices(2, "pinnacle", 1.5, 4.5, 7.0, 2.0, 1.85)
        + _prices(2, "onexbet", 1.6, 4.4, 6.5, 2.15, 1.75)
    )  # fmt: skip
    gaps = find_gaps(live, RULES)
    hist = live.assign(
        bookmaker=live["bookmaker"].map({"pinnacle": "PS", "onexbet": "1XB"}),
        league="E0", season="2024-2025", home_goals=1, away_goals=0,
    )  # fmt: skip
    closing = hist.assign(is_closing=True)
    bets = select_bets(candidates(pd.concat([hist, closing], ignore_index=True)))
    key = ["match_id", "market", "selection"]
    live_picks = gaps[key].sort_values(key).to_numpy().tolist()
    assert live_picks == bets[key].sort_values(key).to_numpy().tolist()


def _setup(engine):
    _add_match(engine, 1, KICKOFF, league="E0", home="Lens", away="Nantes")
    odds = pd.DataFrame(
        _prices(1, "pinnacle", 2.0, 3.6, 4.2, 1.95, 1.95)
        + _prices(1, "onexbet", 2.15, 3.5, 4.0, 2.10, 1.80)
    )
    return odds, pd.Series({1: KICKOFF}, dtype=object)


def test_propose_record_and_idempotence(engine):
    odds, kickoffs = _setup(engine)
    run = propose_gaps(engine, odds, kickoffs, SETTINGS)
    assert len(run.staked) == 2 and (run.staked["stake"] == 1.0).all()  # flat 1 % of 100
    ids = record_gaps(engine, run, NOW)
    assert len(ids) == 2
    with session_scope(engine) as s:
        bets = s.scalars(select(Bet)).all()
        assert {b.strategy for b in bets} == {STRATEGY}
        assert {b.bookmaker for b in bets} == {"onexbet"}
        pred = s.scalars(select(Prediction)).one()
        assert pred.model_version == "pinnacle_gap-0.1" and pred.computed_at == NOW
        assert pred.p_home == pytest.approx(_fair(2.0, 3.6, 4.2)[0])
        assert pred.odds_home == 2.15 and pred.odds_bookmaker == "onexbet"
    # Never twice on the same match and market; the model strategy is separate.
    again = propose_gaps(engine, odds, kickoffs, SETTINGS)
    assert again.staked.empty
    assert len(load_paper_bets(engine, NOW.date(), STRATEGY)) == 2
    assert load_paper_bets(engine, NOW.date()).empty  # model strategy: nothing

    messages = gap_messages(engine, run, SETTINGS)
    assert messages[0].startswith("Premier League · Lens - Nantes · dimanche 14 h\n")
    assert "Pari : victoire Lens à 2,15 chez 1xBet / Linebet" in messages[0]
    assert "Cote minimum à vérifier :" in messages[0]


def test_format_gap():
    text = format_gap("Serie A", "Genoa", "Torino", KICKOFF, SETTINGS.timezone, "1X2", "A",
                      "onexbet", 3.6, 0.29, 3.6 * 0.29 - 1, 1.02 / 0.29, 0.01)  # fmt: skip
    assert text == (
        "Serie A · Genoa - Torino · dimanche 14 h\n"
        "Pari : victoire Torino à 3,60 chez 1xBet / Linebet\n"
        "Pinnacle (juste) : 29 % · Avantage : +4 %\n"
        "Cote minimum à vérifier : 3,52\n"
        "Mise conseillée : 1 % de la bankroll fictive"
    )


def test_gap_settlement_then_reference_closing(engine):
    """Settlement no longer sets a closing price; the reference (football-data
    closing average, margin removed) comes later, as for the model's bets."""
    from src.betting.closing import fill_closings

    odds, kickoffs = _setup(engine)
    record_gaps(engine, propose_gaps(engine, odds, kickoffs, SETTINGS), NOW)
    with session_scope(engine) as s:
        match = s.get(Match, 1)
        match.home_goals, match.away_goals, match.status = 2, 0, "FINISHED"
    settled = settle_bets(engine, KICKOFF + timedelta(hours=4))
    by_market = {b["market"]: b for b in settled}
    home = by_market["1X2"]
    assert home["strategy"] == STRATEGY and home["result"] == "WIN"
    assert home["closing_price"] is None and by_market["OU25"]["result"] == "LOSE"
    with session_scope(engine) as s:
        for sel, price in zip("HDA", (1.9, 3.8, 4.4), strict=True):
            s.add(Odds(match_id=1, source="football_data", bookmaker="Avg", market="1X2",
                       selection=sel, price=price, captured_at=None, is_closing=True))  # fmt: skip
    report = fill_closings(engine, SETTINGS, KICKOFF + timedelta(days=3))
    assert len(report.reference) == 1  # OU25: no football-data closing yet
    with session_scope(engine) as s:
        bet = s.scalars(select(Bet).where(Bet.market == "1X2")).one()
        assert bet.price_taken / bet.closing_price - 1 == pytest.approx(
            2.15 * _fair(1.9, 3.8, 4.4)[0] - 1)  # fmt: skip
        assert bet.closing_source == "football_data:AvgC marge retirée"
    assert paper_bankroll(engine, SETTINGS, STRATEGY).current == pytest.approx(100.15)
    assert paper_bankroll(engine, SETTINGS).current == pytest.approx(100.0)
    text = daily_summary(engine, SETTINGS, settled, "06/12/2026")
    assert "Cotes en retard sur Pinnacle : 2 pari(s) réglé(s), 1 gagné(s)" in text
    assert "  Bankroll fictive : 100,15" in text and "Modèle" not in text


def test_minimum_prices_by_hand():
    odds = pd.DataFrame(
        _prices(1, "pinnacle", 1.25, 6.5, 11.0, 1.95, 1.95) + _prices(1, "onexbet", 2.0, 3.0, 4.0)
    )
    table = minimum_prices(odds, RULES)
    fair = _fair(1.25, 6.5, 11.0)
    got = {(r.market, r.selection): r.min_price for r in table.itertuples()}
    # Draw and away need more than 4.00: outside the backtest's range, not listed.
    assert set(got) == {("1X2", "H"), ("OU25", "OVER"), ("OU25", "UNDER")}
    assert got[("1X2", "H")] == pytest.approx(1.02 / fair[0])
    assert got[("OU25", "OVER")] == pytest.approx(1.02 / 0.5)
    assert minimum_prices(odds[odds["bookmaker"] != "pinnacle"], RULES).empty
    closing = odds.assign(is_closing=True)
    assert minimum_prices(closing, RULES).empty  # closing prices are never used


def test_minimum_messages_one_per_league(engine):
    _add_match(engine, 1, KICKOFF, league="F1", home="Marseille", away="Nice")
    _add_match(engine, 2, KICKOFF, league="E0", home="Everton", away="Fulham")
    odds = pd.DataFrame(_prices(1, "pinnacle", 2.0, 3.6, 4.2, 1.95, 1.95)
                        + _prices(2, "pinnacle", 2.4, 3.4, 3.1))  # fmt: skip
    messages = minimum_messages(engine, minimum_prices(odds, RULES), SETTINGS, 0.02)
    assert len(messages) == 2
    marseille = next(m for m in messages if "Ligue 1" in m)
    fair = _fair(2.0, 3.6, 4.2)
    assert marseille.startswith("Cotes minimum · Ligue 1\n(Pinnacle juste + 2 %")
    assert "Marseille - Nice · dimanche 14 h" in marseille
    line = (f"1 ≥ {1.02 / fair[0]:.2f} · N ≥ {1.02 / fair[1]:.2f}").replace(".", ",")
    assert line in marseille and "+2,5 buts ≥ 2,04 · -2,5 buts ≥ 2,04" in marseille
    assert minimum_messages(engine, minimum_prices(pd.DataFrame(), RULES), SETTINGS, 0.02) == []


def test_send_minimums_next_24_hours_only(engine, monkeypatch):
    _add_match(engine, 1, NOW + timedelta(hours=10), league="F1", home="Marseille", away="Nice")
    _add_match(engine, 2, NOW + timedelta(hours=30), league="F1", home="Lens", away="Brest")
    with session_scope(engine) as s:
        rows = _prices(1, "pinnacle", 2.0, 3.6, 4.2, 1.95, 1.95)
        for row in rows + _prices(2, "pinnacle", 2.0, 3.6, 4.2):
            s.add(Odds(**row))
    ctx = tasks.Context(engine=engine, settings=SETTINGS, notifier=Notifier(), now=lambda: NOW)
    # Markets in observation (no proven paper bets): nothing sent.
    assert tasks.send_minimums(ctx, [1, 2], NOW) == 0 and ctx.notifier.sent == []
    # 1X2 active only: 1X2 minimums, no +/-2,5 line.
    monkeypatch.setattr(tasks, "active_markets", lambda *a, **k: {"1X2"})
    assert tasks.send_minimums(ctx, [1, 2], NOW) == 1
    (text,) = ctx.notifier.sent
    assert "Marseille - Nice" in text and "Lens" not in text
    assert "1 ≥" in text and "2,5 buts" not in text
    assert tasks.send_minimums(ctx, [], NOW) == 0
