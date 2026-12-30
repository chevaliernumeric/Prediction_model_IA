"""Live reliability of the forecasts (src.models.forecast_review), its text, the
/fiabilite command, the Monday message and the dashboard page. Fictitious data."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jobs import tasks
from src.alerts.forecast_messages import review_text
from src.alerts.telegram_bot import COMMANDS, HELP, handle_command
from src.config import ConfigError, load_settings
from src.db import MatchStats, Odds, ScoreForecast, create_schema, get_engine, session_scope
from src.models import forecast_review as fr
from src.models.dixon_coles import score_matrix
from tests.test_telegram_bot import _add_match

SETTINGS = load_settings()
KICK = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)
NOW = KICK + timedelta(days=10)
DC, ANCHORED = "dixon_coles-0.2", "dixon_coles-0.2+pinnacle-0.1"
ROOT = Path(__file__).resolve().parents[1]


def _settings(min_matches=2, watch_z=3.0):
    forecasts = {**SETTINGS.live["forecasts"],
                 "review": {"min_matches": min_matches, "watch_z": watch_z}}  # fmt: skip
    return dataclasses.replace(SETTINGS, live={**SETTINGS.live, "forecasts": forecasts})


def _forecast(engine, mid, at, matrix, version=DC, kind="goals"):
    with session_scope(engine) as s:
        s.add(ScoreForecast(match_id=mid, kind=kind, model_version=version, computed_at=at,
                            lambda_home=1.0, lambda_away=1.0, rho=None,
                            matrix=json.dumps(np.asarray(matrix).tolist())))  # fmt: skip


def _closing(engine, mid, market, prices):
    with session_scope(engine) as s:
        for selection, price in prices.items():
            s.add(Odds(match_id=mid, source="football_data", bookmaker="Avg", market=market,
                       selection=selection, price=price, is_closing=True))  # fmt: skip


def _fill(engine):
    """1: Dixon-Coles then anchored (2-1); 2: Dixon-Coles only (0-0); 3: no
    result yet; 4: Conference League; 5: kicked off less than 3 h ago."""
    _add_match(engine, 1, KICK, (2, 1), "F1", "H1", "A1")
    _add_match(engine, 2, KICK + timedelta(hours=2), (0, 0), "E0", "H2", "A2")
    _add_match(engine, 3, KICK + timedelta(days=1), None, "E0", "H3", "A3")
    _add_match(engine, 4, KICK, None, "UECL", "H4", "A4")
    _add_match(engine, 5, NOW - timedelta(hours=2), (1, 0), "E0", "H5", "A5")
    dc, better = score_matrix(1.2, 1.2, 0.0), score_matrix(2.0, 1.0, 0.0)
    for mid in (1, 2, 3, 4, 5):
        _forecast(engine, mid, KICK - timedelta(hours=8), dc)
    _forecast(engine, 1, KICK - timedelta(minutes=90), better, ANCHORED)
    _forecast(engine, 1, KICK + timedelta(minutes=1), score_matrix(5.0, 0.1, 0.0))  # too late
    _forecast(engine, 1, KICK - timedelta(hours=8), score_matrix(5.0, 5.0, 0.0, 25),
              "corners-0.1", "corners")  # fmt: skip
    with session_scope(engine) as s:
        s.add(MatchStats(match_id=2, source="football_data", corners_home=4, corners_away=5))
    _closing(engine, 1, "1X2", {"H": 2.0, "D": 4.0, "A": 4.0})  # no margin: 50 / 25 / 25 %
    _closing(engine, 1, "OU25", {"OVER": 2.0})  # incomplete: not compared
    _closing(engine, 2, "OU25", {"OVER": 1.9, "UNDER": 1.9})


def test_review_uses_the_last_forecast_before_kickoff(engine):
    _fill(engine)
    r = fr.review(engine, _settings(), NOW)
    kinds = {k.kind.key: k for k in r.kinds}
    goals = kinds["goals"]
    assert (goals.n, goals.missing, goals.enough) == (2, 1, True)  # match 3 missing, 5 too recent
    assert r.unmeasured == 1 and r.since == KICK
    # Mean P(home) of the anchored forecast (match 1) and Dixon-Coles (match 2).
    expected = [np.tril(score_matrix(*lam, 0.0), -1).sum() for lam in ((2.0, 1.0), (1.2, 1.2))]
    home = goals.table.set_index("cle").loc["home"]
    assert home["predit"] == pytest.approx(np.mean(expected)) and home["observe"] == 0.5
    corners = kinds["corners"]  # forecast on match 1, statistics on match 2 only
    assert (corners.n, corners.missing, corners.enough) == (0, 1, False)
    assert kinds["yellows"].n == kinds["yellows"].missing == 0


def test_comparisons_on_the_same_matches(engine):
    _fill(engine)
    r = fr.review(engine, _settings(), NOW)
    x12, ou = r.closing
    assert (x12.label, x12.n) == ("1X2", 1)
    p_home = np.tril(score_matrix(2.0, 1.0, 0.0), -1).sum()
    assert x12.first == pytest.approx(-np.log(p_home))
    assert x12.second == pytest.approx(np.log(2)) and np.isnan(x12.half_width)
    assert (ou.n, ou.second) == (1, pytest.approx(np.log(2)))  # match 1: incomplete prices
    assert r.other_lines == []
    assert [c.n for c in r.anchored] == [1, 1, 1]  # match 2 has no anchored forecast
    m, dc = score_matrix(2.0, 1.0, 0.0), score_matrix(1.2, 1.2, 0.0)
    assert r.anchored[2].diff == pytest.approx(np.log(dc[2, 1] / m[2, 1]))


def test_other_lines_are_compared_apart(engine):
    _fill(engine)
    _forecast(engine, 2, KICK, score_matrix(0.8, 0.8, 0.0), DC + "+pinnacle-0.1+ligne")
    r = fr.review(engine, _settings(), NOW)
    assert [c.n for c in r.anchored] == [2, 2, 2] and [c.n for c in r.other_lines] == [1, 1, 1]
    assert r.other_lines[2].diff < 0  # 0-0, fewer goals expected
    assert "autre ligne de Pinnacle" in review_text(r, SETTINGS.timezone)


def test_results_unknown_at_now_are_not_used(engine):
    _fill(engine)
    r = fr.review(engine, _settings(), KICK + timedelta(hours=3))
    assert {k.kind.key: k.n for k in r.kinds}["goals"] == 1  # match 2 ends later


def _rows(n, goals, matrix):
    return pd.DataFrame({"matrix": [json.dumps(matrix.tolist())] * n,
                         "home_goals": [float(goals[0])] * n,
                         "away_goals": [float(goals[1])] * n})  # fmt: skip


def test_verdicts_and_opposite_markets():
    kind = fr.KINDS[0]
    rules = fr.ReviewRules(100, 3.0)
    rows = _rows(99, (3, 0), score_matrix(1.2, 1.2, 0.0))
    early = fr.review_kind(rows, kind, rules)
    assert not early.enough and early.watched.empty and set(early.table["verdict"]) == {"trop tôt"}
    full = fr.review_kind(pd.concat([rows, rows.iloc[:1]]), kind, rules)
    keys = set(full.watched["cle"])
    assert full.enough and "home" in keys and "x2" not in keys  # opposite of "home"
    assert "over_25" in keys and "under_25" not in keys
    assert set(full.table.set_index("cle").loc[["home", "x2"], "verdict"]) == {"à surveiller"}


def test_stack_pads_smaller_matrices():
    out = fr.stack([json.dumps([[0.5, 0.5], [0, 0]]), json.dumps(np.full((3, 3), 1.0).tolist())])
    assert out.shape == (2, 3, 3) and out.sum(axis=(1, 2)) == pytest.approx([1, 1])
    assert out[0, 0, 1] == 0.5 and out[0, 2].sum() == 0


def test_settings():
    assert fr.ReviewRules.from_settings(SETTINGS) == fr.ReviewRules(100, 3.0)
    for bad in ({"min_matches": 0, "watch_z": 3}, {"min_matches": 10}, {"min_matches": 1,
                "watch_z": "x"}):  # fmt: skip
        live = {"forecasts": {"review": bad}}
        with pytest.raises(ConfigError):
            fr.ReviewRules.from_settings(dataclasses.replace(SETTINGS, live=live))


def test_text_and_command(engine):
    assert "aucun match joué" in handle_command("fiabilite", engine, SETTINGS, NOW)
    _fill(engine)
    text = handle_command("fiabilite", engine, SETTINGS, NOW)
    assert "matchs depuis le 12/12/2026" in text
    assert "Buts : 2 match(s), 1 sans résultat publié · trop tôt (2 / 100)" in text
    assert "1 match(s) non mesuré(s)" in text and "trop tôt pour conclure" in text
    assert "nan" not in text and "{" not in text
    assert "fiabilite" in COMMANDS and "/fiabilite" in HELP
    watched = review_text(fr.review(engine, _settings(watch_z=0.01), NOW), SETTINGS.timezone)
    assert "à surveiller" in watched and "- Résultat, Victoire domicile : " in watched


class Recorder:
    def __init__(self):
        self.sent, self.alerts = [], []

    def info(self, text):
        self.sent.append(text)

    def alert(self, text):
        self.alerts.append(text)


def test_monday_message_never_blocks_the_decision(engine, tmp_path, monkeypatch):
    ctx = tasks.Context(engine=engine, settings=SETTINGS, notifier=Recorder(), now=lambda: NOW,
                        reports_dir=tmp_path)  # fmt: skip
    assert tasks.job_decision(ctx) == [] and ctx.notifier.sent == []  # nothing measured
    _fill(engine)
    tasks.job_decision(ctx)
    assert len(ctx.notifier.sent) == 1 and ctx.notifier.sent[0].startswith("Fiabilité")

    def broken(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(fr, "review", broken)
    assert tasks.job_decision(ctx) == []
    assert ctx.notifier.alerts == ["Fiabilité des pronostics en échec : RuntimeError: boom"]


@pytest.mark.parametrize("filled", [False, True])
def test_dashboard_page(tmp_path, monkeypatch, filled):
    from streamlit.testing.v1 import AppTest

    url = f"sqlite:///{(tmp_path / 'review.db').as_posix()}"
    engine = get_engine(url)
    create_schema(engine)
    if filled:
        _fill(engine)
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", url)
    page = str(ROOT / "dashboard" / "pages" / "2_Fiabilite.py")
    at = AppTest.from_file(page, default_timeout=60).run()
    assert not at.exception
    if filled:
        assert len(at.dataframe) == 3  # closing, anchored, goals
        # The page uses the real clock: match 5 is over too.
        assert any("3 / 100" in w.value for w in at.warning)
    else:
        assert any("Aucun match joué" in i.value for i in at.info)
