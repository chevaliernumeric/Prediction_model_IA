"""Tests for the Telegram bot (src.alerts.telegram_bot, src.alerts.state).
No network: messages are formatted and commands answered locally."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from src.alerts.notify import Notifier
from src.alerts.state import is_paused, set_paused
from src.alerts.telegram_bot import (
    bet_messages,
    bilan_text,
    build_application,
    format_bet,
    handle_command,
    is_authorized,
    kickoff_label,
    market_probabilities,
    parse_chat_id,
    polling_options,
    selection_label,
)
from src.config import load_settings
from src.db import Bet, Match, Prediction, Team, session_scope

SETTINGS = load_settings()
TZ = SETTINGS.timezone
SAT_17 = datetime(2026, 12, 5, 17, 0, tzinfo=UTC)  # Saturday, Dakar = UTC


def test_format_bet_matches_the_specification():
    text = format_bet(
        "Ligue 1", "Lens", "Nantes", SAT_17, TZ, "1X2", "H", 1.85, 0.59, 0.52, 0.59 * 1.85 - 1, 0.02
    )
    assert text == (
        "Ligue 1 · Lens - Nantes · samedi 17 h\n"
        "Pari : victoire Lens à 1,85 (meilleure cote)\n"
        "Modèle : 59 % · Marché : 52 % · Avantage : +9 %\n"
        "Mise conseillée : 2 % de la bankroll fictive"
    )


def test_labels():
    assert kickoff_label(datetime(2026, 12, 6, 19, 45, tzinfo=UTC), TZ) == "dimanche 19 h 45"
    assert selection_label("1X2", "D", "A", "B") == "match nul"
    assert selection_label("1X2", "A", "A", "B") == "victoire B"
    assert selection_label("OU25", "OVER", "A", "B") == "plus de 2,5 buts"
    assert selection_label("OU25", "UNDER", "A", "B") == "moins de 2,5 buts"
    text = format_bet("L", "A", "B", SAT_17, TZ, "OU25", "UNDER", 2.0, 0.55, float("nan"), 0.1,
                      0.013)  # fmt: skip
    assert "Marché : indisponible" in text and "Mise conseillée : 1,3 %" in text


def _odds(rows):
    return pd.DataFrame(rows, columns=["match_id", "bookmaker", "market", "selection", "price",
                                       "is_closing"])  # fmt: skip


def test_market_probabilities_consensus_without_margin():
    rows = []
    for book, prices in {"a": (2.0, 3.6, 4.0), "b": (2.2, 3.4, 3.4), "Avg": (9, 9, 9)}.items():
        rows += [(1, book, "1X2", s, p, False) for s, p in zip("HDA", prices, strict=True)]
    rows += [(1, "a", "1X2", "H", 5.0, True)]  # closing price: ignored
    rows += [(1, "a", "OU25", "OVER", 1.9, False)]  # under missing: no OU probability
    probs = market_probabilities(_odds(rows))

    def fair(prices):
        inv = [1 / p for p in prices]
        return [x / sum(inv) for x in inv]

    expected = (fair((2.0, 3.6, 4.0))[0] + fair((2.2, 3.4, 3.4))[0]) / 2
    assert probs[(1, "1X2", "H")] == pytest.approx(expected)
    assert sum(probs[(1, "1X2", s)] for s in "HDA") == pytest.approx(1.0)
    assert (1, "OU25", "OVER") not in probs


def _add_match(engine, mid, kickoff, goals=None, league="F1", home="Lens", away="Nantes"):
    with session_scope(engine) as s:
        for name in (home, away):
            if s.query(Team).filter_by(name=name).one_or_none() is None:
                s.add(Team(name=name, country="France"))
        s.flush()
        ids = {t.name: t.id for t in s.query(Team).all()}
        s.add(
            Match(
                id=mid, league=league, season="2026-2027", kickoff_utc=kickoff,
                home_team_id=ids[home], away_team_id=ids[away],
                home_goals=None if goals is None else goals[0],
                away_goals=None if goals is None else goals[1],
                status="SCHEDULED" if goals is None else "FINISHED",
            )
        )  # fmt: skip


def _add_bet(engine, mid, created, result="PENDING", pnl=None, price=2.0, closing=None,
             stake=1.0, market="1X2", selection="H"):  # fmt: skip
    with session_scope(engine) as s:
        pred = Prediction(match_id=mid, model_version="v", computed_at=created,
                          p_home=0.5, p_draw=0.25, p_away=0.25, p_over25=0.5)  # fmt: skip
        s.add(pred)
        s.flush()
        s.add(
            Bet(
                match_id=mid, prediction_id=pred.id, market=market, selection=selection,
                price_taken=price, closing_price=closing, stake=stake, edge=0.05, result=result,
                pnl=pnl, created_at=created, bookmaker="book", p_model=0.55,
            )
        )  # fmt: skip


def test_bet_messages_from_a_paper_run(engine):
    _add_match(engine, 1, SAT_17)
    staked = pd.DataFrame(
        {"match_id": [1], "market": ["1X2"], "selection": ["H"], "price": [1.85],
         "p_model": [0.59], "edge": [0.0915], "stake": [1.0], "kickoff_utc": [SAT_17]}
    )  # fmt: skip
    run = SimpleNamespace(staked=staked, bankroll=SimpleNamespace(current=100.0))
    odds = _odds([(1, "a", "1X2", s, p, False) for s, p in zip("HDA", (1.8, 3.8, 4.5),
                                                              strict=True)])  # fmt: skip
    (message,) = bet_messages(engine, run, odds, SETTINGS)
    assert message.startswith("Ligue 1 · Lens - Nantes · samedi 17 h\n")
    assert "Mise conseillée : 1 % de la bankroll fictive" in message
    assert "Marché : 53 %" in message  # (1/1.8) / (1/1.8 + 1/3.8 + 1/4.5) = 0.53


def test_pause_and_resume(engine):
    now = SAT_17
    assert not is_paused(engine)
    assert "pause" in handle_command("pause", engine, SETTINGS, now)
    assert is_paused(engine)
    assert "relancé" in handle_command("reprise", engine, SETTINGS, now)
    assert not is_paused(engine)
    set_paused(engine, True, now)
    assert is_paused(engine)
    assert handle_command("aide", engine, SETTINGS, now).startswith("Commandes")


class FakePost:
    def __init__(self):
        self.posts = []

    def post(self, url, data=None, timeout=None):
        self.posts.append(data["text"])
        return SimpleNamespace(raise_for_status=lambda: None)


def test_paused_notifier_keeps_alerts_only():
    post = FakePost()
    paused = {"on": True}
    n = Notifier("TOKEN", "42", session=post, paused=lambda: paused["on"])
    n.info("pari")
    n.alert("panne")
    assert post.posts == ["⚠️ panne"]
    assert n.sent == ["pari", "⚠️ panne"]  # still logged
    paused["on"] = False
    n.info("pari 2")
    assert post.posts[-1] == "pari 2"


def test_bilan(engine):
    created = datetime(2026, 12, 4, 7, 0, tzinfo=UTC)
    for mid in (1, 2, 3):
        _add_match(engine, mid, SAT_17 + timedelta(hours=mid), goals=None if mid == 3 else (1, 0),
                   home=f"H{mid}", away=f"A{mid}")  # fmt: skip
    _add_bet(engine, 1, created, "WIN", 1.0, price=2.0, closing=1.9)
    _add_bet(engine, 2, created, "LOSE", -1.0, price=2.0, closing=2.1)
    _add_bet(engine, 3, created)
    text = bilan_text(engine, SETTINGS)
    assert "Paris : 2 réglé(s), 1 en attente" in text
    assert "ROI : 0,0 % (misé 2,00, résultat +0,00)" in text
    clv = 100 * ((2.0 / 1.9 - 1) + (2.0 / 2.1 - 1)) / 2
    label = "CLV de référence (clôture moyenne football-data, marge retirée) : "
    assert f"{label}{clv:.1f}".replace(".", ",") in text
    assert "Autres clôtures (information) : aucune" in text
    assert "Dernier passage réussi des tâches" in text and "Relevé du matin (7 h) : jamais" in text
    assert "Bankroll fictive : 100,00" in text
    assert "2 / 200" in text and "Envoi des paris : actif" in text


def test_bilan_without_bets(engine):
    text = bilan_text(engine, SETTINGS)
    assert "ROI : aucun pari réglé" in text
    assert "0 pari(s) réglé(s) avec CLV de référence / 50 · CLV moyen aucun" in text
    assert "sans remise à zéro par saison" in text


def test_authorization_and_application_filters(engine):
    assert parse_chat_id(" 42 ") == 42 and parse_chat_id("-100123") == -100123
    with pytest.raises(ValueError):
        parse_chat_id("abc")
    assert is_authorized(42, 42) and not is_authorized(43, 42) and not is_authorized(None, 42)

    app = build_application("123456:TEST-TOKEN", 42, engine, SETTINGS)
    handlers = app.handlers[0]
    assert {next(iter(h.commands)) for h in handlers} == {
        "bilan", "pronos", "combines", "fiabilite", "pause", "reprise", "activer", "desactiver",
        "aide", "start"}  # fmt: skip
    assert all(h.filters.chat_ids == frozenset({42}) for h in handlers)

    # Defence in depth: even if the filter let it through, a stranger gets nothing.
    replies = []

    async def reply_text(text):
        replies.append(text)

    def update(chat_id):
        return SimpleNamespace(
            effective_chat=SimpleNamespace(id=chat_id),
            effective_message=SimpleNamespace(reply_text=reply_text),
        )

    pause = next(h for h in handlers if "pause" in h.commands)
    asyncio.run(pause.callback(update(999), None))
    assert replies == [] and not is_paused(engine)
    asyncio.run(pause.callback(update(42), None))
    assert len(replies) == 1 and is_paused(engine)


def test_startup_retries_network_failures():
    options = polling_options(SETTINGS)
    # Finite and positive: one time-out on getMe no longer stops the bot.
    assert 0 < options["bootstrap_retries"] == SETTINGS.alerts["telegram_bootstrap_retries"]
    assert options["allowed_updates"] == ["message"] and options["drop_pending_updates"]


def test_main_passes_the_polling_options(monkeypatch, engine):
    import src.alerts.telegram_bot as bot
    import src.db
    import src.logging_setup

    calls = []

    class FakeApp:
        def run_polling(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:TEST-TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(src.logging_setup, "setup_logging", lambda *a, **k: None)
    monkeypatch.setattr(src.db, "get_engine", lambda *a, **k: engine)
    monkeypatch.setattr(bot, "build_application", lambda *a, **k: FakeApp())
    assert bot.main() == 0
    assert calls == [polling_options(SETTINGS)]
