"""Tests for implied probabilities, scoring rules, the Elo model and its evaluation."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from src.backtest.elo_baseline import compute_metrics, format_summary, main, run_baseline
from src.backtest.metrics import brier_score, log_loss, outcome_index
from src.betting.implied import bookmaker_margin, implied_probabilities
from src.collect.football_data import season_start_for
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.features.build import build_features
from src.models.elo_model import EloLogitModel, match_outcome
from tests.synthetic import league_engine, make_league

# --- Implied probabilities --------------------------------------------------------


def test_proportional_margin_removal():
    odds = np.array([[2.0, 3.5, 4.0]])
    inverse = np.array([0.5, 1 / 3.5, 0.25])
    np.testing.assert_allclose(implied_probabilities(odds)[0], inverse / inverse.sum())
    assert implied_probabilities(odds).sum() == pytest.approx(1.0)
    assert bookmaker_margin(odds)[0] == pytest.approx(inverse.sum() - 1)


def test_missing_or_invalid_odds_give_nan():
    odds = np.array([[2.0, np.nan, 4.0], [1.0, 3.0, 3.0], [2.0, 3.0, 4.0]])
    probs = implied_probabilities(odds)
    assert np.isnan(probs[0]).all() and np.isnan(probs[1]).all()
    assert not np.isnan(probs[2]).any()
    assert np.isnan(bookmaker_margin(odds)[:2]).all()


# --- Metrics ------------------------------------------------------------------------


def test_scores_by_hand():
    probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    y = outcome_index(["H", "D"])
    assert log_loss(probs, y) == pytest.approx(-(np.log(0.5) + np.log(0.3)) / 2)
    assert brier_score(probs, y) == pytest.approx(
        ((0.5**2 + 0.3**2 + 0.2**2) + (0.2**2 + 0.7**2 + 0.5**2)) / 2
    )
    perfect = np.array([[1.0, 0, 0]])
    assert brier_score(perfect, outcome_index(["H"])) == 0
    with pytest.raises(ValueError):
        log_loss(np.array([[np.nan, 0.5, 0.5]]), np.array([0]))


# --- Elo model ------------------------------------------------------------------------


def test_match_outcome():
    out = match_outcome(pd.Series([2, 1, 0, None]), pd.Series([0, 1, 3, None]))
    assert out.tolist()[:3] == ["H", "D", "A"] and pd.isna(out.iloc[3])


def _features():
    m = make_league({2019: list(range(1, 9)), 2020: list(range(1, 9)), 2021: list(range(1, 9))})
    f = build_features(m, datetime(2030, 1, 1, tzinfo=UTC), m["match_id"].tolist())
    f["result"] = match_outcome(m["home_goals"], m["away_goals"]).to_numpy()
    return f


def test_model_refuses_training_on_predicted_or_later_seasons():
    f = _features()
    with pytest.raises(ValueError, match="no leakage"):
        EloLogitModel("t").fit(f, f["result"], predict_season="2021-2022")


def test_model_probabilities_are_valid_and_monotonic():
    f = _features()
    train = f[f["season"] != "2021-2022"]
    model = EloLogitModel("t").fit(train, train["result"], predict_season="2021-2022")
    assert model.trained_seasons == ("2019-2020", "2020-2021")
    grid = pd.DataFrame({"elo_diff": [-300.0, 0.0, 300.0, np.nan]})
    probs = model.predict_proba(grid)
    np.testing.assert_allclose(probs.iloc[:3].sum(axis=1), 1.0)
    assert probs["p_home"].iloc[0] < probs["p_home"].iloc[1] < probs["p_home"].iloc[2]
    assert probs.iloc[3].isna().all()


# --- Evaluation (end to end on a fictitious league) --------------------------------------


@pytest.fixture
def engine_with_league():
    engine = league_engine([2019, 2020, 2021, 2022], odds_season="2022-2023")
    yield engine
    engine.dispose()


def test_run_baseline_end_to_end(engine_with_league):
    settings = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
    pred, metrics = run_baseline(
        engine_with_league, settings, predict_start=2022, train_from=2020, leagues=["E0"]
    )
    assert set(pred["season"]) == {"2022-2023"}
    assert len(pred) == 56  # 8 teams, double round robin
    assert (pred["trained_seasons"] == "2020-2021,2021-2022").all()
    # as_of = kick-off - 24 h for every prediction.
    assert ((pred["kickoff_utc"] - pred["as_of_utc"]) == pd.Timedelta(hours=24)).all()
    np.testing.assert_allclose(pred[["p_home", "p_draw", "p_away"]].sum(axis=1), 1.0)
    total = metrics.set_index("league").loc["Tout"]
    assert total["n"] == 56 and total["avgc_n"] == 56 and total["psc_n"] == 0
    assert 0 < total["model_logloss"] < 2 and 0 <= total["model_brier"] <= 2
    text = format_summary(metrics, 2022, 2020, "elo_logit-test", 24)
    assert "saison prédite 2022-2023" in text and "LL AvgC" in text


def test_run_baseline_requires_training_before_prediction(engine_with_league):
    settings = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
    with pytest.raises(ValueError):
        run_baseline(engine_with_league, settings, predict_start=2020, train_from=2020,
                     leagues=["E0"])  # fmt: skip


def test_compute_metrics_uses_common_matches_for_market():
    pred = pd.DataFrame(
        {
            "league": ["E0", "E0"],
            "result": ["H", "A"],
            "p_home": [0.5, 0.5], "p_draw": [0.3, 0.3], "p_away": [0.2, 0.2],
            "naive_home": [0.45] * 2, "naive_draw": [0.25] * 2, "naive_away": [0.3] * 2,
            "avgc_p_home": [0.6, np.nan], "avgc_p_draw": [0.2, np.nan],
            "avgc_p_away": [0.2, np.nan],
            "psc_p_home": [np.nan] * 2, "psc_p_draw": [np.nan] * 2, "psc_p_away": [np.nan] * 2,
        }
    )  # fmt: skip
    row = compute_metrics(pred).set_index("league").loc["E0"]
    assert row["avgc_n"] == 1
    assert row["avgc_logloss"] == pytest.approx(-np.log(0.6))
    assert row["avgc_model_logloss"] == pytest.approx(-np.log(0.5))
    assert row["psc_n"] == 0


def test_cli_refuses_the_held_out_season():
    settings = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
    held_out = season_start_for(datetime.now(settings.timezone).date()) - 1
    with pytest.raises(SystemExit):
        main(["--predict-season", str(held_out)])
