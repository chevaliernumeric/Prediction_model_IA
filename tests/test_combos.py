"""Fictitious high-odds combos: selection rules, storage, results, Telegram
texts and the 7 h task. Fictitious data."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import select

from jobs import tasks
from src.alerts.combo_messages import combos_text
from src.alerts.telegram_bot import COMMANDS, HELP, handle_command
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.db import Bet, Combo, Match, Team, session_scope
from src.models import combos as cb
from src.models import forecasts as fc

SETTINGS = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
RULES = cb.ComboRules.from_settings(SETTINGS)
NOW = datetime(2026, 12, 12, 7, 0, tzinfo=UTC)
DAY = date(2026, 12, 12)


def forecast(mid: int, home: float, draw: float) -> fc.Forecast:
    """2x2 matrix with the given 1X2 probabilities."""
    matrix = np.array([[draw / 2, 1 - home - draw], [home, draw / 2]])
    return fc.Forecast(mid, "dixon_coles-0.2", NOW, 1.2, 1.0, -0.05, matrix)


def add_matches(engine, n: int, league: str = "E0", kickoff=NOW + timedelta(hours=8)):
    with session_scope(engine) as s:
        for i in range(1, n + 1):
            s.add_all([Team(id=2 * i - 1, name=f"Dom {i}"), Team(id=2 * i, name=f"Ext {i}")])
            s.flush()
            s.add(Match(id=i, league=league, season="2026-2027", kickoff_utc=kickoff,
                        home_team_id=2 * i - 1, away_team_id=2 * i,
                        status="SCHEDULED"))  # fmt: skip


def finish(engine, mid: int, home: int, away: int):
    with session_scope(engine) as s:
        m = s.get(Match, mid)
        m.home_goals, m.away_goals, m.status = home, away, "FINISHED"


def test_draws_most_probable_set_reaching_the_target():
    # 0.33^4 and the sets close to it pay less than 100: a less probable one is taken.
    fs = [forecast(i, 0.40, p) for i, p in enumerate((0.33, 0.33, 0.33, 0.33, 0.25, 0.20), 1)]
    legs = cb.build(fs, RULES)[cb.DRAWS]
    assert sorted(x.probability for x in legs) == pytest.approx([0.20, 0.33, 0.33, 0.33])
    assert all(x.selection == "D" for x in legs)
    assert cb.estimated_odds(legs, RULES.leg_margin) >= 100
    assert cb.DRAWS not in cb.build(fs[:3], RULES)  # fewer than 4 matches


def test_favourites_stop_at_the_target_and_respect_the_range():
    fs = [forecast(1, 0.80, 0.12)] + [forecast(i, 0.60 - i / 100, 0.25) for i in range(2, 13)]
    legs = cb.build(fs, RULES)[cb.FAVOURITES]
    assert 1 not in {x.match_id for x in legs}  # 80 %: outside the range
    assert [x.match_id for x in legs] == list(range(2, 2 + len(legs)))
    assert cb.estimated_odds(legs, RULES.leg_margin) >= 100
    assert cb.estimated_odds(legs[:-1], RULES.leg_margin) < 100
    assert cb.FAVOURITES not in cb.build(fs[:5], RULES)


def test_estimated_odds_pay_less_than_fair_odds():
    legs = [cb.Leg(i, "D", 0.3, "v") for i in range(4)]
    assert cb.estimated_odds(legs, 0.05) == pytest.approx(1 / 0.3**4 / 1.05**4)


def test_stored_once_a_day_only_eligible_matches_and_no_bet(engine):
    add_matches(engine, 12)
    with session_scope(engine) as s:
        s.get(Match, 1).league = "SP2"  # league not listed
        s.get(Match, 2).kickoff_utc = NOW - timedelta(hours=1)  # already started
        s.get(Match, 3).kickoff_utc = NOW + timedelta(days=1)  # another day
    fs = [forecast(i, 0.50, 0.29) for i in range(1, 13)]
    ids = cb.create(engine, SETTINGS, fs, DAY, NOW)
    assert len(ids) == 2 and cb.create(engine, SETTINGS, fs, DAY, NOW) == []
    used = {x.leg.match_id for v in cb.load(engine, SETTINGS) for x in v.legs}
    assert used and not used & {1, 2, 3}
    with session_scope(engine) as s:
        assert s.scalars(select(Bet)).first() is None
        assert {c.kind for c in s.scalars(select(Combo))} == set(cb.KINDS)


def test_results_near_miss_void_and_stats(engine):
    add_matches(engine, 4)
    cb.create(engine, SETTINGS, [forecast(i, 0.40, 0.28) for i in range(1, 5)], DAY, NOW)
    view = cb.load(engine, SETTINGS)[0]
    assert (view.kind, view.state) == (cb.DRAWS, "pending")
    for i in (1, 2, 3):
        finish(engine, i, 1, 1)
    assert cb.load(engine, SETTINGS)[0].state == "pending"
    finish(engine, 4, 2, 1)
    views = cb.load(engine, SETTINGS)
    assert views[0].state == "lost" and views[0].near_miss
    s = cb.stats(views)
    assert (s.combos, s.won, s.near_misses, s.legs, s.legs_won) == (1, 0, 1, 4, 3)
    assert s.balance == -1 and s.legs_expected == pytest.approx(4 * 0.28)
    finish(engine, 4, 0, 0)
    views = cb.load(engine, SETTINGS)
    assert views[0].state == "won" and cb.stats(views).balance == pytest.approx(views[0].odds - 1)
    with session_scope(engine) as s:  # moved to another day: the bookmaker voids it
        s.get(Match, 4).kickoff_utc = NOW + timedelta(days=3)
    views = cb.load(engine, SETTINGS)
    assert views[0].state == "void" and cb.stats(views).combos == 0


def test_combines_command(engine):
    assert "Aucun combiné" in handle_command("combines", engine, SETTINGS, NOW)
    add_matches(engine, 4)
    cb.create(engine, SETTINGS, [forecast(i, 0.40, 0.28) for i in range(1, 5)], DAY, NOW)
    text = handle_command("combines", engine, SETTINGS, NOW)
    assert "Combinés fictifs du 12/12/2026" in text and "en cours" in text
    assert "15 h · Dom 1 - Ext 1 : match nul (28 %)" in text
    finish(engine, 1, 0, 0)
    finish(engine, 2, 3, 0)
    text = "\n".join(combos_text(engine, SETTINGS, NOW))
    assert "✅" in text and "❌" in text and "0 gagné(s) sur 1" in text
    assert "1 sur 2 (50 %, prévu 28 %)" in text
    assert "combines" in COMMANDS and "/combines" in HELP


class Recorder:
    def __init__(self):
        self.sent, self.alerts = [], []

    def info(self, text):
        self.sent.append(text)

    def alert(self, text):
        self.alerts.append(text)


def test_morning_message_sent_once_and_failure_reported(engine, tmp_path, monkeypatch):
    ctx = tasks.Context(engine=engine, settings=SETTINGS, notifier=Recorder(), now=lambda: NOW,
                        reports_dir=tmp_path)  # fmt: skip
    assert tasks.send_combos(ctx, NOW) == 0 and ctx.notifier.sent == []  # no match
    add_matches(engine, 4)
    fc.store(engine, [forecast(i, 0.40, 0.28) for i in range(1, 5)])
    assert tasks.send_combos(ctx, NOW) == 1
    assert tasks.send_combos(ctx, NOW) == 0  # catch-up of the morning task
    assert len(ctx.notifier.sent) == 1 and "4 matchs nuls" in ctx.notifier.sent[0]

    def broken(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(cb, "create_from_stored", broken)
    assert tasks.send_combos(ctx, NOW) == 0
    assert ctx.notifier.alerts == ["Combinés fictifs en échec : RuntimeError: boom"]
