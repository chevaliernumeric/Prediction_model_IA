"""Tests for src.models.dixon_coles."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime
from scipy.stats import poisson

from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.models.dixon_coles import (
    DixonColes,
    DixonColesParams,
    _Data,
    _goals_sot_target,
    _neg_log_likelihood,
    markets,
    score_matrix,
)
from tests.synthetic import make_league, simulate_dixon_coles, two_season_league

FAR_FUTURE = datetime(2100, 1, 1, tzinfo=UTC)


# --- Score matrix and markets ---------------------------------------------------------


@pytest.mark.parametrize(
    ("lam_h", "lam_a", "rho"),
    [(1.4, 1.1, -0.1), (0.2, 0.3, 0.2), (3.5, 0.4, -0.2), (4.0, 3.0, 0.0), (1.0, 1.0, 0.1)],
)
def test_score_matrix_sums_to_one(lam_h, lam_a, rho):
    matrix = score_matrix(lam_h, lam_a, rho)
    assert matrix.shape == (11, 11)
    assert abs(matrix.sum() - 1) < 1e-6
    assert (matrix >= 0).all()


def test_low_score_correction():
    base = np.outer(poisson.pmf(np.arange(11), 1.3), poisson.pmf(np.arange(11), 0.9))
    plain = score_matrix(1.3, 0.9, 0.0)
    np.testing.assert_allclose(plain, base / base.sum())
    corrected = score_matrix(1.3, 0.9, -0.1)
    # The tau factors keep the total mass: only the 4 low scores change shape.
    ratio = corrected / base
    assert ratio[0, 0] == pytest.approx(1 + 1.3 * 0.9 * 0.1, rel=1e-6)
    assert ratio[1, 1] == pytest.approx(1.1, rel=1e-6)
    assert ratio[0, 1] == pytest.approx(1 - 1.3 * 0.1, rel=1e-6)
    assert ratio[1, 0] == pytest.approx(1 - 0.9 * 0.1, rel=1e-6)
    assert ratio[2, 3] == pytest.approx(1.0, rel=1e-6)


def test_markets_by_hand():
    m = np.zeros((4, 4))
    m[0, 0], m[1, 0], m[2, 1], m[0, 2], m[1, 1], m[3, 0] = 0.1, 0.2, 0.15, 0.25, 0.2, 0.1
    out = markets(m)
    assert out["p_home"] == pytest.approx(0.2 + 0.15 + 0.1)
    assert out["p_draw"] == pytest.approx(0.1 + 0.2)
    assert out["p_away"] == pytest.approx(0.25)
    assert out["p_1x"] == pytest.approx(0.75) and out["p_x2"] == pytest.approx(0.55)
    assert out["p_12"] == pytest.approx(0.7)
    assert out["p_over25"] == pytest.approx(0.15 + 0.1)  # 2-1 and 3-0
    assert out["p_btts_yes"] == pytest.approx(0.15 + 0.2)  # 2-1 and 1-1
    assert out["p_under25"] + out["p_over25"] == pytest.approx(1)


# --- Likelihood ----------------------------------------------------------------------------


def test_analytic_gradient_matches_numeric():
    rng = np.random.default_rng(0)
    n, size = 6, 300
    data = _Data(
        home=rng.integers(0, n, size), away=rng.integers(0, n, size),
        x=rng.poisson(1.4, size).astype(float), y=rng.poisson(1.1, size).astype(float),
        weight=rng.uniform(0.2, 1, size), n_teams=n, newcomers=np.array([4]),
        relegated=np.array([1, 2]), prior_sd=0.3, use_tau=True,
    )  # fmt: skip
    theta = rng.normal(0, 0.2, 3 + 2 * (n - 1))
    theta[2] = -0.08
    _, grad = _neg_log_likelihood(theta, data)
    numeric = approx_fprime(theta, lambda t: _neg_log_likelihood(t, data)[0], 1e-7)
    np.testing.assert_allclose(grad, numeric, rtol=1e-4, atol=1e-4)


# --- Fit -------------------------------------------------------------------------------------


def test_recovers_known_parameters():
    # 3600 fictitious matches from the exact Dixon-Coles distribution. rho has a
    # large sampling variance (draw counts), hence a fixed seed and tolerances.
    matches, attack, defence = simulate_dixon_coles(
        10, list(range(1980, 2020)), mu=0.1, h=0.3, rho=-0.1, seed=4
    )
    state = DixonColes(matches, "XX", DixonColesParams(xi=0.0)).fit(FAR_FUTURE)
    assert state.converged and state.n_matches == 3600
    assert state.mu == pytest.approx(0.1, abs=0.05)
    assert state.h == pytest.approx(0.3, abs=0.05)
    assert state.rho == pytest.approx(-0.1, abs=0.05)
    fitted_att = np.array([state.attack[t] for t in range(1, 11)])
    fitted_def = np.array([state.defence[t] for t in range(1, 11)])
    assert np.abs(fitted_att - attack).max() < 0.1
    assert np.abs(fitted_def - defence).max() < 0.1


def test_identifiability_constraints():
    state = DixonColes(two_season_league(), "XX").fit(FAR_FUTURE)
    assert sum(state.attack.values()) == pytest.approx(0, abs=1e-9)
    assert sum(state.defence.values()) == pytest.approx(0, abs=1e-9)


def test_time_decay_changes_the_fit():
    m = two_season_league()
    a = DixonColes(m, "XX", DixonColesParams(xi=0.0)).fit(FAR_FUTURE)
    b = DixonColes(m, "XX", DixonColesParams(xi=0.01)).fit(datetime(2022, 7, 1, tzinfo=UTC))
    assert a.attack != pytest.approx(b.attack)


def test_promoted_team_without_matches_gets_relegated_mean():
    m = two_season_league()  # team 6 relegated after 2020, team 7 promoted
    first_2021 = m[m["season"] == "2021-2022"]["kickoff_utc"].min()
    model = DixonColes(m, "XX")
    state = model.fit(first_2021 - timedelta(days=1))
    assert state.season == "2021-2022"
    assert state.newcomers == [7] and state.relegated == [6]
    assert state.attack[7] == pytest.approx(state.attack[6], abs=1e-4)
    assert state.defence[7] == pytest.approx(state.defence[6], abs=1e-4)
    # Predictions for the promoted team are available before it has played.
    assert abs(model.predict_score_matrix(7, 1).sum() - 1) < 1e-6


# --- Anti-leak -------------------------------------------------------------------------------


def _fit_params(matches, as_of):
    state = DixonColes(matches, "XX").fit(as_of)
    return np.r_[state.mu, state.h, state.rho, list(state.attack.values()),
                 list(state.defence.values())]  # fmt: skip


def test_fit_ignores_results_not_known_at_as_of():
    m = two_season_league()
    target = m.iloc[40]
    as_of = target["kickoff_utc"] + timedelta(hours=2, minutes=59)  # result not yet known
    before = _fit_params(m, as_of)

    changed = m.copy()
    later = changed["kickoff_utc"] >= target["kickoff_utc"]
    changed.loc[later, ["home_goals", "away_goals"]] = (9, 0)
    np.testing.assert_array_equal(_fit_params(changed, as_of), before)

    # Sanity: changing a result known at as_of does change the fit.
    known = m.iloc[10]["match_id"]
    changed.loc[changed["match_id"] == known, ["home_goals", "away_goals"]] = (9, 0)
    assert not np.allclose(_fit_params(changed, as_of), before)


def test_prediction_unchanged_by_future_results():
    m = two_season_league()
    as_of = m.iloc[45]["kickoff_utc"] - timedelta(hours=24)
    model = DixonColes(m, "XX")
    model.fit(as_of)
    before = model.predict_score_matrix(1, 2)
    changed = m.copy()
    changed.loc[changed["kickoff_utc"] > as_of - timedelta(hours=3), "home_goals"] = 8
    other = DixonColes(changed, "XX")
    other.fit(as_of)
    np.testing.assert_array_equal(other.predict_score_matrix(1, 2), before)


# --- xG target -------------------------------------------------------------------------------


def test_xg_target_fits_on_xg_and_skips_missing():
    matches, attack, defence = simulate_dixon_coles(
        8, list(range(2000, 2010)), mu=0.1, h=0.3, rho=-0.1, seed=2
    )
    hi = matches["home_team_id"].to_numpy() - 1
    ai = matches["away_team_id"].to_numpy() - 1
    # Fictitious xG equal to the true expected goals.
    matches["xg_home"] = np.exp(0.1 + 0.3 + attack[hi] - defence[ai])
    matches["xg_away"] = np.exp(0.1 + attack[ai] - defence[hi])
    matches.loc[:9, ["xg_home", "xg_away"]] = np.nan  # missing xG: excluded
    state = DixonColes(matches, "XX", DixonColesParams(xi=0.0, target="xg")).fit(FAR_FUTURE)
    assert state.n_matches == len(matches) - 10
    assert state.h == pytest.approx(0.3, abs=1e-3)
    fitted_att = np.array([state.attack[t] for t in range(1, 9)])
    assert np.abs(fitted_att - attack).max() < 1e-3
    assert -0.2 <= state.rho <= 0.2


def test_xg_target_requires_xg_columns():
    with pytest.raises(ValueError, match="xg"):
        DixonColes(two_season_league(), "XX", DixonColesParams(target="xg"))


# --- Errors and settings ---------------------------------------------------------------------


def test_errors():
    model = DixonColes(two_season_league(), "XX")
    with pytest.raises(RuntimeError):
        model.predict_score_matrix(1, 2)
    with pytest.raises(ValueError, match="Not enough"):
        model.fit(datetime(2000, 1, 1, tzinfo=UTC))
    model.fit(FAR_FUTURE)
    with pytest.raises(KeyError):
        model.predict_score_matrix(1, 99)
    for bad in ({"xi": -1}, {"target": "shots"}, {"max_goals": 0}, {"rho_bounds": (0.1, 0.2)}):
        with pytest.raises(ValueError):
            DixonColesParams(**bad)


def test_params_from_settings():
    settings = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
    params = DixonColesParams.from_settings(settings.models, settings.features)
    assert params.target == "goals_sot" and params.sot_weight == 0.5 and params.max_goals == 10
    assert params.result_delay_hours == 3


def test_leagues_are_fitted_separately():
    a = make_league({2020: [1, 2, 3, 4]}, league="AA", seed=1)
    b = make_league({2020: [1, 2, 3, 4]}, league="BB", seed=2, first_id=1000)
    both = pd.concat([a, b], ignore_index=True)
    alone = DixonColes(a, "AA").fit(FAR_FUTURE)
    mixed = DixonColes(both, "AA").fit(FAR_FUTURE)
    assert alone.attack == pytest.approx(mixed.attack)


# --- goals_sot target ------------------------------------------------------------------------


def test_goals_sot_target_by_hand():
    train = pd.DataFrame(
        {
            "home_goals": [2.0, 0.0, 1.0],
            "away_goals": [1.0, 1.0, 3.0],
            "shots_on_target_home": [6.0, 3.0, np.nan],
            "shots_on_target_away": [2.0, 4.0, 5.0],
        }
    )
    weight = np.array([1.0, 0.5, 1.0])
    x, y = _goals_sot_target(train, weight, 0.5)
    # Conversion on matches with both values: (1*3 + 0.5*1) / (1*8 + 0.5*7) = 3.5 / 11.5
    c = 3.5 / 11.5
    np.testing.assert_allclose(x[:2], [0.5 * 2 + 0.5 * c * 6, 0.5 * 0 + 0.5 * c * 3])
    np.testing.assert_allclose(y[:2], [0.5 * 1 + 0.5 * c * 2, 0.5 * 1 + 0.5 * c * 4])
    assert (x[2], y[2]) == (1.0, 3.0)  # missing shots on target: goals only, nothing imputed
    x0, y0 = _goals_sot_target(train, weight, 0.0)
    np.testing.assert_array_equal(x0, train["home_goals"])
    np.testing.assert_array_equal(y0, train["away_goals"])


def _with_sot(matches: pd.DataFrame, factor: float) -> pd.DataFrame:
    out = matches.copy()
    out["shots_on_target_home"] = out["home_goals"].astype(float) * factor
    out["shots_on_target_away"] = out["away_goals"].astype(float) * factor
    return out


def test_goals_sot_with_shots_proportional_to_goals_equals_goals_only():
    m = _with_sot(two_season_league(), 3.0)  # conversion = 1/3, so c * sot = goals
    only_goals = DixonColes(m, "XX", DixonColesParams(target="goals_sot", sot_weight=0.0))
    only_shots = DixonColes(m, "XX", DixonColesParams(target="goals_sot", sot_weight=1.0))
    a, b = only_goals.fit(FAR_FUTURE), only_shots.fit(FAR_FUTURE)
    assert a.attack == pytest.approx(b.attack, abs=1e-6)
    assert a.rho == pytest.approx(b.rho, abs=1e-6)
    assert -0.2 <= a.rho <= 0.2


def test_goals_sot_ignores_statistics_not_known_at_as_of():
    m = _with_sot(two_season_league(), 3.0)
    target = m.iloc[40]
    as_of = target["kickoff_utc"] + timedelta(hours=2, minutes=59)
    params = DixonColesParams(target="goals_sot", sot_weight=0.7)
    before = DixonColes(m, "XX", params).fit(as_of).theta
    changed = m.copy()
    later = changed["kickoff_utc"] >= target["kickoff_utc"]
    changed.loc[later, ["shots_on_target_home", "shots_on_target_away"]] = (30.0, 0.0)
    np.testing.assert_array_equal(DixonColes(changed, "XX", params).fit(as_of).theta, before)
    known = m.iloc[10]["match_id"]
    changed.loc[changed["match_id"] == known, "shots_on_target_home"] = 30.0
    assert not np.allclose(DixonColes(changed, "XX", params).fit(as_of).theta, before)


def test_goals_sot_requires_columns_and_valid_weight():
    with pytest.raises(ValueError, match="goals_sot"):
        DixonColes(two_season_league(), "XX", DixonColesParams(target="goals_sot"))
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="sot_weight"):
            DixonColesParams(sot_weight=bad)


def test_params_from_settings_per_league_override():
    models = {
        "dixon_coles": {
            "xi": 0.004, "max_goals": 10, "newcomer_prior_sd": 0.3, "rho_bounds": [-0.2, 0.2],
            "leagues": {"E0": {"target": "goals_sot", "sot_weight": 0.75, "xi": 0.002}},
        }
    }  # fmt: skip
    features = {"result_delay_hours": 3}
    base = DixonColesParams.from_settings(models, features)
    e0 = DixonColesParams.from_settings(models, features, "E0")
    f1 = DixonColesParams.from_settings(models, features, "F1")
    assert (base.target, base.xi) == ("goals", 0.004)
    assert (e0.target, e0.xi, e0.sot_weight) == ("goals_sot", 0.002, 0.75)
    assert f1 == base
