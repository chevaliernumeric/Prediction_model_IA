"""Alert gate per strategy x market (src.betting.alert_gate): paper bets are
always recorded; weekly decision (block bootstrap CI of the reference CLV,
>= 50 settled bets); bet messages only for "active" markets turned on with
/activer. Fictitious bets only."""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from jobs import tasks
from src.alerts.notify import Notifier
from src.alerts.telegram_bot import bet_messages, bilan_text, gap_messages, handle_command
from src.betting import alert_gate as ag
from src.betting import gap
from src.config import ConfigError, load_settings
from src.db import Bet, MarketDecision, Prediction, session_scope
from tests.test_gap import KICKOFF, NOW, _prices
from tests.test_telegram_bot import _add_match

SETTINGS = load_settings()
RULES = ag.GateRules(min_bets=50, confidence=0.999, samples=20000)
# Small thresholds for the database tests.
SMALL = dataclasses.replace(SETTINGS, alerts={**SETTINGS.alerts, "market_gate": {
    "min_bets": 4, "confidence": 0.999, "bootstrap_samples": 1000}})  # fmt: skip
CREATED = datetime(2026, 12, 5, 7, 0, tzinfo=UTC)
MONDAY = datetime(2026, 12, 14, 6, 30, tzinfo=UTC)  # decision time (Dakar = UTC)


def test_settings_and_validation():
    assert ag.GateRules.from_settings(SETTINGS) == RULES
    assert ag.GAP == gap.STRATEGY and ag.RESEARCH == gap.RESEARCH_STRATEGY
    good = {"min_bets": 50, "confidence": 0.999, "bootstrap_samples": 20000}
    bad_configs = [
        {},
        {"min_bets": 50, "confidence": 0.999},
        {**good, "min_bets": 1},
        {**good, "min_bets": True},
        {**good, "confidence": 1.0},
        {**good, "confidence": "x"},
        {**good, "bootstrap_samples": 10},
    ]
    for bad in bad_configs:
        settings = SimpleNamespace(alerts={"market_gate": bad})
        with pytest.raises(ConfigError):
            ag.GateRules.from_settings(settings)


def test_batch_day_follows_football_data_snapshots():
    # Tuesday batch = Tuesday-Thursday kick-offs, Friday batch = Friday-Monday.
    tue, fri = date(2026, 12, 8), date(2026, 12, 11)
    for day, batch in [(8, tue), (9, tue), (10, tue), (11, fri), (12, fri), (13, fri), (14, fri)]:
        assert ag.batch_day(datetime(2026, 12, day, 20, 0, tzinfo=UTC)) == batch


def test_bootstrap_ci_and_evaluate():
    clv = np.array([0.03, 0.01, 0.05, -0.01] * 15)
    blocks = [f"E0:{i // 3}" for i in range(60)]  # block means differ
    lo, hi = ag.bootstrap_ci(clv, blocks, 0.999, 4000, 1)
    assert lo < clv.mean() < hi
    assert (lo, hi) == ag.bootstrap_ci(clv, blocks, 0.999, 4000, 1)  # reproducible
    # Every block has the same mean: no variation at all between resamples.
    same = [f"E0:{i // 4}" for i in range(60)]
    assert ag.bootstrap_ci(clv, same, 0.99, 500, 2) == pytest.approx((0.02, 0.02))

    def sample(values):
        return pd.DataFrame({"clv": values, "block": [f"E0:{i}" for i in range(len(values))]})

    small = ag.evaluate(sample([0.05] * 49), RULES)  # below 50: no interval, no decision
    assert (small.n, small.ci_low, small.verdict) == (49, None, "observation")
    assert ag.evaluate(sample([0.05, 0.03] * 25), RULES).verdict == "active"
    assert ag.evaluate(sample([-0.05, -0.03] * 25), RULES).verdict == "abandoned"
    mixed = ag.evaluate(sample([0.10, -0.10] * 25), RULES)
    assert mixed.ci_low < 0 < mixed.ci_high and mixed.verdict == "observation"
    one_block = pd.DataFrame({"clv": [0.05] * 60, "block": "E0:1"})
    assert ag.evaluate(one_block, RULES).verdict == "observation"
    empty = ag.evaluate(sample([]), RULES)
    assert empty.n == 0 and np.isnan(empty.mean)


def _bet(engine, mid, strategy, market, selection, price, closing, result="WIN",
         created=CREATED):  # fmt: skip
    with session_scope(engine) as s:
        pred = Prediction(match_id=mid, model_version=f"{strategy}{market}{selection}",
                          computed_at=created, p_home=0.5, p_draw=0.25, p_away=0.25,
                          p_over25=0.5)  # fmt: skip
        s.add(pred)
        s.flush()
        s.add(Bet(match_id=mid, prediction_id=pred.id, market=market, selection=selection,
                  price_taken=price, closing_price=closing, stake=1.0, edge=0.05,
                  result=result, pnl=None if result == "PENDING" else 1.0, created_at=created,
                  bookmaker="onexbet", p_model=0.55, strategy=strategy))  # fmt: skip


def _matches(engine, first, count):
    """One E0 match a week (each in its own football-data batch)."""
    for i in range(count):
        kickoff = datetime(2026, 12, 8, 20, 0, tzinfo=UTC) + timedelta(weeks=i)
        _add_match(engine, first + i, kickoff, league="E0", home=f"H{first + i}",
                   away=f"A{first + i}")  # fmt: skip


def _seed(engine):
    _matches(engine, 1, 6)
    for mid in range(1, 7):
        _bet(engine, mid, gap.STRATEGY, "1X2", "H", 2.1, 2.0)  # CLV +5 %
        _bet(engine, mid, "model", "OU25", "OVER", 1.9, 2.0)  # CLV -5 %
        _bet(engine, mid, "model", "1X2", "H", 2.2 if mid % 2 else 1.8, 2.0)  # +10 / -10 %
    _bet(engine, 1, gap.STRATEGY, "OU25", "OVER", 2.1, 2.0)
    _bet(engine, 2, gap.STRATEGY, "OU25", "OVER", 2.1, None)  # no reference yet
    _bet(engine, 3, gap.STRATEGY, "OU25", "OVER", 2.1, 2.0, result="PENDING")  # not settled
    # Before betting.paper_start: ignored.
    _bet(
        engine,
        4,
        gap.STRATEGY,
        "OU25",
        "UNDER",
        3.0,
        1.5,
        created=datetime(2026, 12, 1, tzinfo=UTC),
    )


def test_weekly_decision_activation_and_bilan(engine):
    _seed(engine)
    assert ag.decision_planned(SMALL, datetime(2026, 12, 16, 10, tzinfo=UTC)) == MONDAY
    assert not ag.decision_due(engine, SMALL, MONDAY - timedelta(minutes=1))
    assert ag.decision_due(engine, SMALL, MONDAY)

    changes = {(t.strategy, t.market): t for t in ag.decide(engine, SMALL, MONDAY)}
    assert {k: (t.before, t.after) for k, t in changes.items()} == {
        (gap.STRATEGY, "1X2"): ("observation", "active"),
        ("model", "OU25"): ("observation", "abandoned"),
    }
    up = changes[(gap.STRATEGY, "1X2")].evaluation
    assert up.n == 6 and up.mean == pytest.approx(0.05) and up.ci_low == pytest.approx(0.05)
    with session_scope(engine) as s:
        rows = s.scalars(select(MarketDecision)).all()
        assert {(r.strategy, r.market) for r in rows} == set(ag.gated(SMALL))
        assert {r.week for r in rows} == {"2026-W51"}
        gap_ou = next(r for r in rows if (r.strategy, r.market) == (gap.STRATEGY, "OU25"))
        assert (gap_ou.n_bets, gap_ou.ci_low, gap_ou.state) == (1, None, "observation")
    assert ag.decide(engine, SMALL, MONDAY + timedelta(hours=3)) == []  # once a week
    assert not ag.decision_due(engine, SMALL, MONDAY + timedelta(days=2))
    assert ag.decision_due(engine, SMALL, MONDAY + timedelta(days=7))

    # Active but not turned on: no alert yet.
    assert ag.active_markets(engine, SMALL, gap.STRATEGY) == set()
    assert "Marché inconnu" in handle_command("activer", engine, SMALL, MONDAY, ("x",))
    assert "Marché inconnu" in handle_command("activer", engine, SMALL, MONDAY)
    assert "refusée, marché en observation" in handle_command(
        "activer", engine, SMALL, MONDAY, ("modele-1x2",)
    )
    assert "refusée, marché abandonné (définitif)" in handle_command(
        "activer", engine, SMALL, MONDAY, ("modele-ou25",)
    )
    assert ag.active_markets(engine, SMALL, "model") == set()
    answer = handle_command("activer", engine, SMALL, MONDAY, ("GAP-1X2",))
    assert answer.startswith("Cotes en retard sur Pinnacle · 1X2 : alertes activées")
    assert ag.active_markets(engine, SMALL, gap.STRATEGY) == {"1X2"}

    block = bilan_text(engine, SMALL)
    block = block[block.index("Alertes par marché") :]
    assert "IC 99,9 % du CLV de référence, au moins 4 paris réglés" in block
    assert ("- 1X2 : actif (décision du 14/12), alertes activées (/desactiver gap-1x2) · 6 "
            "pari(s) réglé(s) avec CLV de référence / 4 · CLV moyen +5,00 % · IC 99,9 % "
            "[+5,00 ; +5,00] · 6 enregistré(s)") in block  # fmt: skip
    assert ("- +/-2,5 buts : en observation (décision du 14/12) · 1 pari(s) réglé(s) avec CLV "
            "de référence / 4 · CLV moyen +5,00 % · IC 99,9 % : à partir de 4 paris · "
            "3 enregistré(s)") in block  # fmt: skip
    assert "- +/-2,5 buts : abandonné (décision du 14/12, définitif)" in block
    assert "Recherche : cotes en retard sur Pinnacle\n- 1X2 : en observation (décision" in block

    answer = handle_command("desactiver", engine, SMALL, MONDAY, ("gap-1x2",))
    assert "alertes coupées" in answer
    assert ag.active_markets(engine, SMALL, gap.STRATEGY) == set()
    handle_command("activer", engine, SMALL, MONDAY, ("gap-1x2",))

    # Next week: losing gaps -> back to observation, alerts off; the abandoned
    # market stays abandoned whatever its new bets.
    _matches(engine, 7, 6)
    for mid in range(7, 13):
        _bet(engine, mid, gap.STRATEGY, "1X2", "H", 1.9, 2.0)  # CLV -5 %
        _bet(engine, mid, "model", "OU25", "OVER", 2.4, 2.0)  # CLV +20 %
    changes = {(t.strategy, t.market): t for t in ag.decide(engine, SMALL, MONDAY + timedelta(
        days=7))}  # fmt: skip
    assert {k: (t.before, t.after) for k, t in changes.items()} == {
        (gap.STRATEGY, "1X2"): ("active", "observation")
    }
    assert ag.current_state(engine, "model", "OU25") == "abandoned"
    assert not ag.is_enabled(engine, gap.STRATEGY, "1X2")
    text = ag.transition_message(changes[(gap.STRATEGY, "1X2")], RULES, [])
    assert "Cotes en retard sur Pinnacle · 1X2 : actif -> en observation" in text
    assert "alertes coupées" in text


def test_job_decision_sends_one_message_per_change(engine, tmp_path):
    _seed(engine)
    ctx = tasks.Context(engine=engine, settings=SMALL, notifier=Recorder(),
                        now=lambda: MONDAY, reports_dir=tmp_path)  # fmt: skip
    assert len(tasks.job_decision(ctx)) == 2
    active, abandoned = sorted(ctx.notifier.sent, key=lambda m: "abandonné" in m)
    assert active.startswith("Cotes en retard sur Pinnacle · 1X2 : en observation -> actif")
    assert ("6 pari(s) réglé(s) avec CLV de référence / 4 · CLV moyen +5,00 % · IC 99,9 % "
            "[+5,00 ; +5,00]") in active  # fmt: skip
    assert ("Persistance de l'écart (relevés de suivi) : + 5 min : non mesurée ; + 15 min : "
            "non mesurée") in active  # fmt: skip
    assert "Les alertes ne partent pas encore. Pour les démarrer : /activer gap-1x2" in active
    assert abandoned.startswith("Modèle Dixon-Coles · +/-2,5 buts : en observation -> abandonné")
    assert "Persistance" not in abandoned  # the model has no follow-up snapshot
    assert "Décision définitive" in abandoned
    assert tasks.job_decision(ctx) == [] and len(ctx.notifier.sent) == 2


def test_real_settings_nothing_active(engine):
    _seed(engine)
    assert all(ev.verdict == "observation" for ev, _ in ag.evaluations(engine, SETTINGS).values())
    assert ag.active_markets(engine, SETTINGS, gap.STRATEGY) == set()
    text = bilan_text(engine, SETTINGS)
    block = text[text.index("Alertes par marché") :]
    assert block.count("en observation (aucune décision encore)") == 5
    assert "6 pari(s) réglé(s) avec CLV de référence / 50 · CLV moyen +5,00 % · IC 99,9 % : " \
           "à partir de 50 paris" in block  # fmt: skip


def test_messages_only_for_active_markets(engine):
    _add_match(engine, 1, KICKOFF)
    staked = pd.DataFrame({
        "match_id": [1, 1], "market": ["1X2", "OU25"], "selection": ["H", "OVER"],
        "price": [1.85, 2.0], "p_model": [0.59, 0.55], "edge": [0.09, 0.1], "stake": [1.0, 1.0],
        "kickoff_utc": [KICKOFF, KICKOFF], "bookmaker": ["onexbet"] * 2, "fair_p": [0.56, 0.52],
        "value": [0.04, 0.04], "min_price": [1.82, 1.96],
    })  # fmt: skip
    run = SimpleNamespace(staked=staked, bankroll=SimpleNamespace(current=100.0))
    odds = pd.DataFrame(columns=["match_id", "bookmaker", "market", "selection", "price",
                                 "is_closing"])  # fmt: skip
    assert len(bet_messages(engine, run, odds, SETTINGS)) == 2  # default: all markets
    assert bet_messages(engine, run, odds, SETTINGS, markets=set()) == []
    (only,) = bet_messages(engine, run, odds, SETTINGS, markets={"OU25"})
    assert "plus de 2,5 buts" in only
    assert gap_messages(engine, run, SETTINGS, markets=set()) == []
    (one,) = gap_messages(engine, run, SETTINGS, markets={"1X2"})
    assert "victoire" in one
    assert ag.observed_line(staked, {"1X2"}) == (
        "1 pari(s) fictif(s) enregistré(s) sans alerte (alertes non activées : +/-2,5 buts)."
    )
    assert ag.observed_line(staked, {"1X2", "OU25"}) is None
    assert ag.observed_line(staked.iloc[:0], set()) is None


class Recorder(Notifier):
    pass


def test_recommend_gaps_records_but_sends_no_bet_message(engine, monkeypatch, tmp_path):
    """Markets not activated (current data): paper bets recorded, summary
    sent, no bet message."""
    _add_match(engine, 1, KICKOFF, league="E0", home="Lens", away="Nantes")
    odds = pd.DataFrame(_prices(1, "pinnacle", 2.0, 3.6, 4.2, 1.95, 1.95)
                        + _prices(1, "onexbet", 2.15, 3.5, 4.0, 2.10, 1.80))  # fmt: skip
    monkeypatch.setattr(tasks, "latest_prices", lambda *a, **k: odds)
    ctx = tasks.Context(engine=engine, settings=SETTINGS, notifier=Recorder(),
                        now=lambda: NOW, reports_dir=tmp_path)  # fmt: skip
    ids = tasks.recommend_gaps(ctx, [1], NOW, "Cotes en retard")
    assert len(ids) == 2
    with session_scope(engine) as s:
        assert len(s.scalars(select(Bet).where(Bet.strategy == gap.STRATEGY)).all()) == 2
    (summary,) = ctx.notifier.sent
    assert "2 cote(s) en retard, 0 message(s) de pari." in summary
    assert "2 pari(s) fictif(s) enregistré(s) sans alerte (alertes non activées : 1X2, " \
           "+/-2,5 buts)." in summary  # fmt: skip

    # Once a market is active and turned on, its bets are sent (here: 1X2 only).
    monkeypatch.setattr(tasks, "active_markets", lambda *a, **k: {"1X2"})
    _add_match(engine, 2, KICKOFF, league="E0", home="Lens2", away="Nantes2")
    odds2 = odds.assign(match_id=2)
    monkeypatch.setattr(tasks, "latest_prices", lambda *a, **k: odds2)
    ctx2 = dataclasses.replace(ctx, notifier=Recorder())
    tasks.recommend_gaps(ctx2, [2], NOW, "Cotes en retard")
    summary, message = ctx2.notifier.sent
    assert "2 cote(s) en retard, 1 message(s) de pari." in summary
    assert "(alertes non activées : +/-2,5 buts)" in summary
    assert message.startswith("Premier League · Lens2 - Nantes2")
