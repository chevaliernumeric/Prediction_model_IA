"""Every goal market from a score matrix, live goal forecasts (storage,
Telegram text, /pronos), dashboard tables and the reliability check."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from jobs import tasks
from src.alerts.forecast_messages import UNTESTED, forecast_messages, match_block
from src.alerts.notify import Notifier
from src.alerts.telegram_bot import handle_command, split_message
from src.backtest.goal_markets_check import check_run, verdict
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.dashboard.forecasts import calibration_view, matrix_long, shown_table
from src.db import Match, Team, session_scope
from src.models import forecasts as fc
from src.models.dixon_coles import DixonColesParams, markets, score_matrix
from src.models.goal_markets import (
    BY_KEY,
    MARKETS,
    calibration,
    check,
    match_probabilities,
    outcomes,
    probabilities,
    top_scores,
)
from tests.synthetic import make_league

SETTINGS = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
NOW = datetime(2026, 12, 9, 7, 0, tzinfo=UTC)
M = score_matrix(1.6, 1.1, -0.08)


# --- markets --------------------------------------------------------------------------------


def test_markets_agree_with_dixon_coles_and_add_up():
    p = probabilities(M)
    ref = markets(M)
    assert p["home"] == pytest.approx(ref["p_home"])
    assert p["draw"] == pytest.approx(ref["p_draw"])
    assert p["over_25"] == pytest.approx(ref["p_over25"])
    assert p["btts"] == pytest.approx(ref["p_btts_yes"])
    assert p["home"] + p["draw"] + p["away"] == pytest.approx(1)
    assert p["1x"] == pytest.approx(p["home"] + p["draw"])
    assert sum(p[f"total_{k}"] for k in range(6)) + p["total_6plus"] == pytest.approx(1)
    for tag in ("05", "15", "25", "35", "45"):
        assert p[f"over_{tag}"] + p[f"under_{tag}"] == pytest.approx(1)
    assert p["draw_00"] + p["draw_goals"] == pytest.approx(p["draw"])
    assert p["home_clean"] == pytest.approx(1 - p["away_over_05"])
    assert p["exp_home"] == pytest.approx(1.6, abs=0.05)  # rho moves a little mass


def test_events_on_actual_scores():
    y = outcomes([0, 2, 1, 3], [0, 1, 1, 0])
    assert y["draw_00"].tolist() == [1, 0, 0, 0]
    assert y["draw_goals"].tolist() == [0, 0, 1, 0]
    assert y["over_25"].tolist() == [0, 1, 0, 1]
    assert y["btts"].tolist() == [0, 1, 1, 0]
    assert y["home_by2"].tolist() == [0, 0, 0, 1]
    assert y["total_3"].tolist() == [0, 1, 0, 1]
    assert set(y.columns) == set(BY_KEY)


def test_top_scores_and_checks():
    top = top_scores(M, 3)
    assert [q for _, _, q in top] == sorted((q for _, _, q in top), reverse=True)
    assert top[0][2] == pytest.approx(M.max())
    with pytest.raises(ValueError):
        check(M * 2)
    with pytest.raises(ValueError):
        check(np.ones((3, 4)) / 12)


def test_match_probabilities_equal_single_matrix():
    mats = np.stack([M, score_matrix(0.8, 2.0, 0.0)])
    rows = match_probabilities(mats)
    for k, mat in enumerate(mats):
        single = probabilities(mat)
        assert rows.iloc[k].to_dict() == pytest.approx({mk.key: single[mk.key] for mk in MARKETS})


def test_calibration_of_a_true_model_is_conforming():
    rng = np.random.default_rng(1)
    lams = rng.uniform(0.6, 2.2, size=(3000, 2))
    mats = np.stack([score_matrix(a, b, 0.0) for a, b in lams])
    hg, ag = rng.poisson(lams[:, 0]), rng.poisson(lams[:, 1])
    table = calibration(mats, hg, ag)
    assert (table["z"].abs() < 4).all()
    assert (table["log_loss"] <= table["log_loss_constante"] + 0.01).all()
    meta = pd.DataFrame({"home_goals": hg, "away_goals": ag,
                         "season": np.where(np.arange(3000) < 1500, "A", "B")})  # fmt: skip
    checked = check_run(meta, mats)
    assert {"ecart_A", "ecart_B", "verdict"} <= set(checked.columns)


def test_verdict_rules():
    row = {"z": 0.5, "pire_tranche": 0.02, "log_loss": 0.6, "log_loss_constante": 0.65}
    assert verdict(pd.Series(row)) == "conforme"
    assert verdict(pd.Series({**row, "z": -2.5})) == "écart moyen"
    assert "tranche" in verdict(pd.Series({**row, "pire_tranche": 0.08}))
    assert "fréquence fixe" in verdict(pd.Series({**row, "log_loss": 0.7}))


# --- live forecasts ---------------------------------------------------------------------------


def _league():
    m = make_league({2024: [1, 2, 3, 4, 5, 6], 2025: [1, 2, 3, 4, 5, 6]})
    return m


def test_forecast_uses_only_known_results():
    matches = _league()
    now = matches["kickoff_utc"].iloc[len(matches) // 2]
    later = matches[matches["kickoff_utc"] > now]
    targets = later.head(3)
    run = fc.forecast(matches, targets, lambda lg: DixonColesParams(xi=0.0), "dc-test", now)
    assert len(run.forecasts) == 3 and not run.problems
    altered = matches.copy()
    future = altered["kickoff_utc"] > now
    altered.loc[future, "home_goals"] = 9  # results after now must not matter
    again = fc.forecast(altered, targets, lambda lg: DixonColesParams(xi=0.0), "dc-test", now)
    for a, b in zip(run.forecasts, again.forecasts, strict=True):
        np.testing.assert_allclose(a.matrix, b.matrix)


def test_forecast_reports_league_without_history():
    matches = _league()
    now = matches["kickoff_utc"].max() + timedelta(days=1)
    new = matches.iloc[[0]].assign(match_id=9999, league="YY", kickoff_utc=now,
                                   home_goals=pd.NA, away_goals=pd.NA)  # fmt: skip
    run = fc.forecast(pd.concat([matches, new]), new, lambda lg: DixonColesParams(), "v", now)
    assert not run.forecasts and run.problems[0].startswith("YY : modèle non ajusté")


def _add_match(engine, mid, kickoff, league="E0"):
    home, away = 2 * mid - 1, 2 * mid
    with session_scope(engine) as s:
        for tid in (home, away):
            s.add(Team(id=tid, name=f"Equipe {tid}"))
        s.flush()
        s.add(Match(id=mid, league=league, season="2026-2027", kickoff_utc=kickoff,
                    home_team_id=home, away_team_id=away, status="SCHEDULED"))  # fmt: skip


def _forecast(mid, at, lam=1.5):
    return fc.Forecast(mid, "dixon_coles-0.2", at, lam, 1.0, -0.05, score_matrix(lam, 1.0, -0.05))


def test_store_and_latest(engine):
    _add_match(engine, 1, NOW + timedelta(hours=10))
    _add_match(engine, 2, NOW + timedelta(hours=40))
    fc.store(engine, [_forecast(1, NOW - timedelta(hours=1), 1.2), _forecast(2, NOW)])
    fc.store(engine, [_forecast(1, NOW, 1.8)])
    found = fc.latest(engine, NOW, NOW + timedelta(hours=24))
    assert [f.match_id for f in found] == [1]
    assert found[0].lambda_home == pytest.approx(1.8)
    np.testing.assert_allclose(found[0].matrix, score_matrix(1.8, 1.0, -0.05), atol=1e-7)


def test_messages_and_pronos_command(engine):
    assert "Aucun pronostic" in handle_command("pronos", engine, SETTINGS, NOW)
    _add_match(engine, 1, NOW + timedelta(hours=10), "E0")
    _add_match(engine, 2, NOW + timedelta(hours=11), "I2")
    fc.store(engine, [_forecast(1, NOW), _forecast(2, NOW)])
    found = fc.latest(engine, NOW, NOW + timedelta(hours=24))
    msgs = forecast_messages(engine, SETTINGS, found, ["XX : modèle non ajusté"])
    assert len(msgs) == 3
    assert msgs[0].startswith("Pronostics · Premier League") and UNTESTED not in msgs[0]
    assert "Serie B" in msgs[1] and UNTESTED in msgs[1]
    assert "Equipe 1 - Equipe 2" in msgs[0] and "Nombre de buts" in msgs[0]
    assert msgs[2].startswith("Pronostics impossibles")
    answer = handle_command("pronos", engine, SETTINGS, NOW)
    assert "Premier League" in answer and "Serie B" in answer


def test_match_block_numbers():
    text = match_block(M, "A", "B", "mercredi 20 h")
    p = probabilities(M)
    assert f"X {100 * p['draw']:.0f} %" in text
    assert "Scores probables" in text


def test_split_message():
    assert split_message("court") == ["court"]
    parts = split_message("\n\n".join(["x" * 1500] * 5), limit=4000)
    assert all(len(p) <= 4000 for p in parts) and len(parts) == 3
    assert [len(p) for p in split_message("y" * 9000, limit=4000)] == [4000, 4000, 1000]


def _ctx(engine, tmp_path):
    return tasks.Context(engine=engine, settings=SETTINGS, notifier=Notifier(),
                         client_factory=None, now=lambda: NOW,
                         reports_dir=tmp_path / "reports")  # fmt: skip


def test_send_forecasts_without_matches_and_on_failure(engine, tmp_path, monkeypatch):
    ctx = _ctx(engine, tmp_path)
    assert tasks.send_forecasts(ctx, NOW) == 0 and ctx.notifier.sent == []

    def boom(*a, **k):
        raise RuntimeError("fit impossible")

    monkeypatch.setattr(fc, "forecast_upcoming", boom)
    assert tasks.send_forecasts(ctx, NOW) == 0
    assert ctx.notifier.sent[0].startswith("⚠️") and "fit impossible" in ctx.notifier.sent[0]


def test_send_forecasts_stores_and_sends(engine, tmp_path, monkeypatch):
    _add_match(engine, 1, NOW + timedelta(hours=10))
    monkeypatch.setattr(fc, "forecast_upcoming",
                        lambda *a, **k: fc.ForecastRun([_forecast(1, NOW)], []))  # fmt: skip
    ctx = _ctx(engine, tmp_path)
    assert tasks.send_forecasts(ctx, NOW) == 1
    assert ctx.notifier.sent[0].startswith("Pronostics · Premier League")
    assert len(fc.latest(engine, NOW, NOW + timedelta(hours=24))) == 1


# --- dashboard --------------------------------------------------------------------------------


def test_dashboard_tables(tmp_path):
    grid = matrix_long(M, 5)
    assert len(grid) == 36 and grid["pct"].sum() == pytest.approx(100)
    table = shown_table(M, "A", "B")
    assert len(table) == len(MARKETS) and "Victoire A" in table["Issue"].tolist()
    assert calibration_view(tmp_path / "absent.csv") is None
