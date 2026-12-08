"""Tests for the dashboard data (src.dashboard.data, src.betting.journal) and a
render test of dashboard/app.py (fictitious data)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.backtest.pipeline import Criterion
from src.backtest.report import criteria_path, write_criteria
from src.betting.journal import (
    bankroll_curve,
    filter_journal,
    load_journal,
    summarize,
    weekly_clv,
)
from src.config import load_settings
from src.dashboard.data import (
    all_passed,
    backtest_criteria,
    backtest_predictions,
    calibration_table,
    latest_predictions_csv,
    live_calibration,
    live_predictions,
    paper_criteria,
)
from src.db import Prediction, create_schema, get_engine, session_scope
from tests.test_telegram_bot import _add_bet, _add_match

SETTINGS = load_settings()
TZ = SETTINGS.timezone
CREATED = datetime(2026, 12, 4, 7, 0, tzinfo=UTC)
SAT = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[1]


def _fill(engine):
    """Three settled bets over two ISO weeks and one pending bet."""
    kick = [SAT, SAT + timedelta(hours=3), SAT + timedelta(days=3), SAT + timedelta(days=4)]
    leagues = ["F1", "E0", "F1", "E0"]
    for mid, (k, lg) in enumerate(zip(kick, leagues, strict=True), 1):
        _add_match(engine, mid, k, goals=None if mid == 4 else (1, 0), league=lg,
                   home=f"H{mid}", away=f"A{mid}")  # fmt: skip
    _add_bet(engine, 1, CREATED, "WIN", 1.0, price=2.0, closing=1.8)
    _add_bet(engine, 2, CREATED, "LOSE", -1.0, price=2.0, closing=2.2, market="OU25",
             selection="OVER")  # fmt: skip
    _add_bet(engine, 3, CREATED, "WIN", 1.5, price=2.5, closing=2.5)
    _add_bet(engine, 4, CREATED)


def test_journal_summary_curve_and_weeks(engine):
    _fill(engine)
    journal = load_journal(engine, date(2026, 12, 4))
    assert len(journal) == 4 and list(journal["home"]) == ["H1", "H2", "H3", "H4"]
    assert journal["clv"].iloc[0] == pytest.approx(2.0 / 1.8 - 1)
    assert np.isnan(journal["clv"].iloc[3])

    s = summarize(engine, SETTINGS, journal)
    assert (s.n_bets, s.n_settled, s.n_pending) == (4, 3, 1)
    assert s.roi == pytest.approx(1.5 / 3.0) and s.bankroll == pytest.approx(101.5)
    assert s.n_clv == 3

    curve = bankroll_curve(journal, 100.0, date(2026, 12, 4))
    assert list(curve["bankroll"]) == pytest.approx([100.0, 101.0, 100.0, 101.5])

    weeks = weekly_clv(journal, TZ)
    assert list(weeks["week"]) == ["2026-S49", "2026-S50"]
    assert list(weeks["n"]) == [2, 1]
    assert weeks["mean_clv"].iloc[0] == pytest.approx(((2 / 1.8 - 1) + (2 / 2.2 - 1)) / 2)

    assert len(filter_journal(journal, leagues=["F1"])) == 2
    assert len(filter_journal(journal, markets=["OU25"])) == 1
    assert len(filter_journal(journal, start=date(2026, 12, 6), tz=TZ)) == 2
    assert len(filter_journal(journal, end=date(2026, 12, 5), tz=TZ)) == 2


def test_empty_journal(engine):
    journal = load_journal(engine, date(2026, 12, 4))
    assert journal.empty
    assert len(bankroll_curve(journal, 100.0, date(2026, 12, 4))) == 1
    assert weekly_clv(journal, TZ).empty
    s = summarize(engine, SETTINGS, journal)
    assert s.n_bets == 0 and np.isnan(s.roi) and np.isnan(s.mean_clv)


def test_calibration_table_by_hand():
    p = np.array([0.05, 0.08, 0.55, 0.95, 1.0, np.nan])
    y = np.array([0, 1, 1, 1, 1, 0])
    t = calibration_table(p, y)
    assert list(t["bin"]) == [0, 5, 9]
    assert list(t["n"]) == [2, 1, 2]
    assert t["predicted"].iloc[0] == pytest.approx(0.065) and t["observed"].iloc[0] == 0.5


def test_live_calibration_uses_latest_pre_kickoff_prediction(engine):
    _add_match(engine, 1, SAT, goals=(2, 1))
    with session_scope(engine) as s:
        for hours, p_home in ((-5, 0.2), (-1, 0.6), (1, 0.9)):  # the last one is after kick-off
            at = SAT + timedelta(hours=hours)
            s.add(Prediction(match_id=1, model_version="v1", computed_at=at, p_home=p_home,
                             p_draw=0.1, p_away=0.9 - p_home, p_over25=0.7))  # fmt: skip
    df = live_predictions(engine, "v1")
    assert len(df) == 1 and df["p_home"].iloc[0] == pytest.approx(0.6)
    assert live_predictions(engine, "other").empty
    t = live_calibration(engine, "v1", "1X2")
    assert t["n"].sum() == 3
    assert live_calibration(engine, "v1", "OU25")["observed"].tolist() == [1.0]


def test_backtest_predictions_never_read_the_held_out_season(tmp_path):
    path = tmp_path / "dixon_coles_2021-08-01_predictions.csv"
    pd.DataFrame(
        {
            "season": ["2023-2024", "2024-2025", "2025-2026", "2024-2025"],
            "home_goals": [1, 0, 2, np.nan], "away_goals": [0, 0, 1, np.nan],
            "used_p_home": [0.5] * 4, "used_p_draw": [0.3] * 4, "used_p_away": [0.2] * 4,
            "used_p_over25": [0.5] * 4, "other": [1] * 4,
        }
    ).to_csv(path, index=False)  # fmt: skip
    (tmp_path / "dixon_coles_2021-08-01_final_test_predictions.csv").write_text("x")
    df = backtest_predictions(path, date(2026, 12, 5))  # held-out season: 2025-2026
    assert sorted(df["season"]) == ["2023-2024", "2024-2025"]
    assert latest_predictions_csv(tmp_path, "dixon_coles") == path
    assert backtest_predictions(tmp_path / "absent.csv", date(2026, 12, 5)).empty


def test_criteria(tmp_path):
    cfg = SETTINGS.backtest["go_live_criteria"]
    assert cfg["min_paper_bets"] == 200
    s = SimpleNamespace(n_settled=0, n_clv=0, mean_clv=float("nan"), roi=float("nan"))
    paper = paper_criteria(s, cfg)
    assert [c["passed"] for c in paper] == [False, None, None]
    assert paper[0]["measure"] == "0 / 200"
    s = SimpleNamespace(n_settled=250, n_clv=240, mean_clv=0.012, roi=0.03)
    assert all_passed(paper_criteria(s, cfg))

    missing, note = backtest_criteria(tmp_path / "none.json", "v")
    assert missing[0]["passed"] is None and "src.backtest.report" in note

    result = SimpleNamespace(
        model="dixon_coles", model_version="dixon_coles-0.1",
        validation_seasons=["2021-2022", "2022-2023"],
        criteria=[Criterion("CLV moyen positif", "CLV moyen = -2,99 %", "> +0,0 %", False)],
    )  # fmt: skip
    path = write_criteria(result, tmp_path)
    assert path == criteria_path(tmp_path, "dixon_coles")
    assert json.loads(path.read_text(encoding="utf-8"))["criteria"][0]["passed"] is False
    criteria, note = backtest_criteria(path, "dixon_coles-0.2")
    assert criteria[0]["name"] == "CLV moyen positif"
    assert "différente" in note and not all_passed(criteria)


def test_dashboard_page_renders(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db = tmp_path / "dash.db"
    engine = get_engine(f"sqlite:///{db.as_posix()}")
    create_schema(engine)
    _fill(engine)
    engine.dispose()
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db.as_posix()}")
    monkeypatch.setenv("DASHBOARD_REPORTS_DIR", str(tmp_path / "reports"))

    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("0 / 100" in e.value for e in at.error)  # gap strategy shown first: no bet
    assert any("Cette stratégie n'utilise pas de modèle" in i.value for i in at.info)
    at.radio[0].set_value("model").run()
    assert not at.exception
    headers = [h.value for h in at.header]
    assert headers == [
        "Critères de passage à l'argent réel", "Bankroll fictive", "Journal des paris",
        "CLV moyen par semaine", "Calibration du modèle",
    ]  # fmt: skip
    assert any("3 / 200" in e.value for e in at.error)
    assert at.dataframe[0].value.shape[0] == 4

    at.multiselect[1].set_value(["OU25"]).run()  # market filter
    assert not at.exception and at.dataframe[0].value.shape[0] == 1
    at.radio[1].set_value("Backtest (validation)").run()
    assert not at.exception
