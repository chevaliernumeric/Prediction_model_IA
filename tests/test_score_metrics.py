"""Tests for score-distribution measures (src.backtest.score_metrics), the
score-model interface (src.models.scores) and the experiment runner
(src.backtest.score_experiments). Fictitious data only."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.backtest import score_experiments as se
from src.backtest.score_metrics import (
    block_bootstrap,
    calibration,
    per_match,
    summarise,
    total_distribution,
)
from src.config import load_settings
from src.db import Match, Team, session_scope
from src.models.dixon_coles import DixonColes, DixonColesParams
from src.models.scores import MODELS, check_matrix
from tests.synthetic import make_league

SETTINGS = load_settings()
# 3 x 3 matrix (0..2 goals each), rows = home goals, columns = away goals.
M = np.array([[0.20, 0.10, 0.05], [0.15, 0.20, 0.05], [0.10, 0.10, 0.05]])


def test_per_match_by_hand():
    t = per_match(M[None], [1], [1]).iloc[0]  # actual score 1-1, total 2
    assert t["ls_exact"] == pytest.approx(-np.log(0.20))
    # totals: 0 -> .20, 1 -> .25, 2 -> .35, 3 -> .15, 4 -> .05, 5+ -> 0
    assert total_distribution(M[None])[0] == pytest.approx([0.2, 0.25, 0.35, 0.15, 0.05, 0])
    assert t["ll_total"] == pytest.approx(-np.log(0.35))
    assert t["ll_ou15"] == pytest.approx(-np.log(0.55))  # over 1.5 happened
    assert t["ll_ou25"] == pytest.approx(-np.log(0.80))  # under 2.5 happened
    assert t["ll_ou35"] == pytest.approx(-np.log(0.95))
    assert t["ll_btts"] == pytest.approx(-np.log(0.40))
    # 1X2 = (.35, .45, .20), draw: ((.35 - 0)^2 + (.80 - 1)^2) / 2
    assert t["rps_1x2"] == pytest.approx((0.35**2 + 0.2**2) / 2)
    # cumulative totals .2 .45 .8 .95 1 vs 0 0 1 1 1
    assert t["rps_total"] == pytest.approx((0.04 + 0.2025 + 0.04 + 0.0025) / 5)
    assert t["top1"] == 1 and t["top3"] == 1  # tied with 0-0 at 20 %: no cell above
    assert not t["clipped"]
    far = per_match(M[None], [0], [2]).iloc[0]  # 0-2 at 5 %: four cells above
    assert far["top1"] == 0 and far["top3"] == 0


def test_per_match_flags_scores_beyond_the_matrix_and_bad_input():
    t = per_match(M[None], [4], [0])
    assert t["clipped"].iloc[0] and summarise(t)["n_clipped"] == 1
    assert t["ll_total"].iloc[0] == pytest.approx(-np.log(0.05))  # total 4 is still in range
    with pytest.raises(ValueError):
        per_match((M * 0.5)[None], [0], [0])
    with pytest.raises(ValueError):
        check_matrix(-M)


def test_calibration_and_bootstrap():
    table = per_match(np.stack([M, M]), [0, 1], [0, 1])
    cal = calibration(table).set_index("item")
    assert cal.loc["Nul", "predicted"] == pytest.approx(0.45)
    assert cal.loc["Nul", "observed"] == 1.0
    assert cal.loc["Score 0-0", "observed"] == 0.5
    assert cal.loc["0 but(s)", "predicted"] == pytest.approx(0.2)
    mean, low, high = block_bootstrap(np.full(10, -0.01), list("aabbccddee"), 200)
    assert (mean, low, high) == pytest.approx((-0.01, -0.01, -0.01))
    diff = np.array([-1.0, -1.0, 1.0, 1.0])
    mean, low, high = block_bootstrap(diff, ["a", "a", "b", "b"], 500)
    assert mean == 0 and low == -1 and high == 1  # whole blocks are resampled


def _league():
    teams = [1, 2, 3, 4, 5, 6]
    return make_league({2019: teams, 2020: teams, 2021: teams, 2022: teams}, league="E0", seed=4)


def test_dixon_coles_wrapper_and_no_leak():
    matches = _league()
    factory, used = MODELS["dixon_coles"](SETTINGS, {"target": "goals"})
    assert used["target"] == "goals" and used["version"] == "dixon_coles-0.2"
    model = factory(matches, "E0")
    as_of = datetime(2021, 10, 1, tzinfo=UTC)
    model.fit(as_of)
    matrix = check_matrix(model.predict_score_matrix(1, 2))
    params = replace(DixonColesParams.from_settings(SETTINGS.models, SETTINGS.features, "E0"),
                     target="goals")  # fmt: skip
    direct = DixonColes(matches, "E0", params)
    direct.fit(as_of, warm_start=False)
    assert matrix == pytest.approx(direct.predict_score_matrix(1, 2), abs=1e-5)
    assert set(model.diagnostics()) >= {"home_adv", "rho", "converged"}
    # Results after as_of changed: the fitted distribution is the same.
    later = matches["kickoff_utc"] > as_of
    altered = matches.assign(home_goals=np.where(later, 9, matches["home_goals"]))
    other = factory(altered, "E0")
    other.fit(as_of)
    assert other.predict_score_matrix(1, 2) == pytest.approx(matrix, abs=1e-5)


@pytest.mark.parametrize("refit", ["daily", "weekly"])
def test_walk_forward_fits_before_as_of(refit):
    matches = _league()
    factory, _ = MODELS["dixon_coles"](SETTINGS, {"target": "goals"})
    meta, mats = se.walk_forward_scores(matches, ["E0"], ["2021-2022"], factory,
                                        timedelta(hours=24), refit)  # fmt: skip
    assert len(meta) == len(mats) == (matches["season"] == "2021-2022").sum()
    assert (meta["fit_at_utc"] <= meta["as_of_utc"]).all()
    if refit == "weekly":
        assert (meta["fit_at_utc"].dt.day_of_week == 0).all()
        assert meta["fit_at_utc"].nunique() < meta["as_of_utc"].dt.floor("D").nunique() + 1
    assert np.allclose(mats.sum(axis=(1, 2)), 1.0)


def test_final_test_season_and_trial_budget(tmp_path):
    se.check_seasons(se.ROLES["validation"], date(2026, 12, 7))  # 2025/26 is held out
    with pytest.raises(ValueError):
        se.check_seasons(se.ROLES["validation"], date(2025, 1, 10))  # 2023/24 held out then
    log = tmp_path / "experiments.csv"
    se.append_log({"trial": se.MAX_TRIALS, "experiment_id": "x"}, log)
    with pytest.raises(RuntimeError):
        se.next_trial(log)


def _store(engine, matches):
    with session_scope(engine) as s:
        for t in sorted(set(matches["home_team_id"])):
            s.add(Team(id=int(t), name=f"Equipe {t}"))
        s.flush()
        for r in matches.itertuples():
            s.add(Match(id=int(r.match_id), league=r.league, season=r.season,
                        kickoff_utc=r.kickoff_utc.to_pydatetime(),
                        home_team_id=int(r.home_team_id), away_team_id=int(r.away_team_id),
                        home_goals=int(r.home_goals), away_goals=int(r.away_goals),
                        status="FINISHED"))  # fmt: skip


def test_run_trial_log_files_comparison_and_report(engine, tmp_path):
    _store(engine, _league())
    kw = dict(log_path=tmp_path / "experiments.csv", runs_dir=tmp_path / "runs",
              today=date(2026, 12, 7))  # fmt: skip
    ref = se.run_trial(engine, SETTINGS, "dixon_coles", "selection", {"target": "goals"},
                       note="référence", **kw)  # fmt: skip
    assert ref["experiment_id"] == "E01_dixon_coles_selection" and ref["n"] == 60
    assert set(json.loads(ref["by_season"])) == {"2021-2022", "2022-2023"}
    other = se.run_trial(engine, SETTINGS, "dixon_coles", "selection",
                         {"target": "goals", "xi": 0.0}, **kw)  # fmt: skip
    log = se.read_log(kw["log_path"])
    assert list(log["trial"]) == [1, 2] and json.loads(log["params"][1])["xi"] == 0.0
    tables = {e: se.measures(*se.load_run(e, kw["runs_dir"])) for e in log["experiment_id"]}
    c = se.compare_runs(tables[ref["experiment_id"]], tables[other["experiment_id"]], SETTINGS,
                        200)  # fmt: skip
    assert c["n"] == 60 and c["status"] in ("retenu", "prometteur", "non retenu")
    page = se.render_report(engine, SETTINGS, log, kw["runs_dir"])
    assert "Distribution des scores" in page and "E02_dixon_coles_selection" in page
    assert "Avantage du terrain" in page


def test_compare_runs_status():
    n = 40
    kick = pd.Series(pd.date_range("2023-09-01", periods=n, freq="3D", tz="UTC"))
    base = pd.DataFrame({"match_id": range(n), "league": "E0", "kickoff_utc": kick,
                         "season": ["2023-2024"] * 20 + ["2024-2025"] * 20,
                         "ls_exact": 2.0, "ll_total": 1.5})  # fmt: skip
    better = base.assign(ls_exact=1.9, ll_total=1.45)
    assert se.compare_runs(base, better, SETTINGS, 200)["status"] == "retenu"
    noisy = base.assign(ls_exact=np.where(np.arange(n) % 2, 1.5, 2.45), ll_total=1.49)
    assert se.compare_runs(base, noisy, SETTINGS, 200)["status"] == "prometteur"
    worse = base.assign(ls_exact=2.1)
    assert se.compare_runs(base, worse, SETTINGS, 200)["status"] == "non retenu"


# --- diagnostics (src.backtest.score_diagnostics) -------------------------------------------


def _simulated(rho: float, n: int = 6000, seed: int = 1):
    """Scores drawn from known Dixon-Coles matrices (lambdas vary by match)."""
    from src.models.dixon_coles import score_matrix

    rng = np.random.default_rng(seed)
    lh, la = rng.uniform(0.8, 2.2, n), rng.uniform(0.6, 1.6, n)
    mats = np.stack([score_matrix(h, a, rho) for h, a in zip(lh, la, strict=True)])
    flat = np.array([rng.choice(121, p=m.ravel() / m.sum()) for m in mats])
    meta = pd.DataFrame({"league": np.where(np.arange(n) % 2, "E0", "F1"),
                         "home_goals": flat // 11, "away_goals": flat % 11})  # fmt: skip
    return meta, mats, lh, la


def test_diagnostics_recover_known_parameters():
    from src.backtest import score_diagnostics as d

    meta, mats, lh, la = _simulated(-0.10)
    got_h, got_a = d.lambdas_from_matrix(mats)
    assert got_h == pytest.approx(lh, rel=1e-6) and got_a == pytest.approx(la, rel=1e-6)
    rho = d.best_rho(meta["home_goals"], meta["away_goals"], lh, la)
    assert rho == pytest.approx(-0.10, abs=0.05)
    disp = d.dispersion(meta, mats).set_index("league")
    assert disp.loc["ensemble", "total_ratio"] == pytest.approx(1.0, abs=0.06)
    assert abs(disp.loc["ensemble", "total_z"]) < 3
    corr = d.residual_correlation(meta, mats).set_index("league")
    assert abs(corr.loc["ensemble", "corr"]) < 3 * corr.loc["ensemble", "half_ci"]
    low = d.low_score_check(meta, mats, {"E0": 0.0, "F1": 0.0}).set_index("score")
    # rho = 0 gives back the independent Poisson probabilities.
    assert low.loc["1-1", "rho_zero"] == pytest.approx(low.loc["1-1", "best_rho"])
    assert low.loc["0-0", "fitted_rho"] > low.loc["0-0", "rho_zero"]  # rho < 0 inflates 0-0


def test_rho_over_time_one_value_per_refit():
    from src.backtest import score_diagnostics as d

    fit = pd.to_datetime(["2021-08-02", "2021-08-02", "2021-11-01"], utc=True)
    meta = pd.DataFrame({"league": "E0", "fit_at_utc": fit, "rho": [-0.1, -0.1, -0.05]})
    table = d.rho_over_time(meta)
    assert table.loc[("E0", "2021Q3"), "size"] == 1
    assert table.loc[("E0", "2021Q4"), "mean"] == pytest.approx(-0.05)


# --- challenger (d): enriched lambda (src.models.scores.enriched) ---------------------------


def test_likelihood_gradient_with_features():
    from scipy.optimize import approx_fprime

    from src.models.dixon_coles import _Data, _neg_log_likelihood

    rng = np.random.default_rng(3)
    n, teams = 60, 4
    home = rng.integers(0, teams, n)
    away = (home + rng.integers(1, teams, n)) % teams
    data = _Data(home=home, away=away, x=rng.poisson(1.4, n).astype(float),
                 y=rng.poisson(1.1, n).astype(float), weight=rng.uniform(0.5, 1, n),
                 n_teams=teams, newcomers=np.array([], int), relegated=np.array([], int),
                 prior_sd=0.3, use_tau=True, feat_h=rng.normal(size=(n, 2)),
                 feat_a=rng.normal(size=(n, 2)), ridge=0.7)  # fmt: skip
    theta = rng.normal(0, 0.1, 3 + 2 * (teams - 1) + 2)
    theta[2] = -0.05
    _, grad = _neg_log_likelihood(theta, data)
    numeric = approx_fprime(theta, lambda t: _neg_log_likelihood(t, data)[0], 1e-7)
    assert grad == pytest.approx(numeric, rel=1e-4, abs=1e-4)


def test_enriched_model_no_leak_and_ridge_limit():
    matches = _league()
    factory, used = MODELS["dixon_coles_enriched"](
        SETTINGS, {"target": "goals", "features": ["elo_gap"]}
    )
    assert used["features"] == ["elo_gap"] and used["feature_ridge"] == 1.0
    as_of = datetime(2021, 10, 1, tzinfo=UTC)
    target = matches[matches["kickoff_utc"] > as_of + timedelta(days=1)].iloc[0]
    args = (int(target["home_team_id"]), int(target["away_team_id"]), int(target["match_id"]))
    model = factory(matches, "E0")
    model.fit(as_of)
    matrix = check_matrix(model.predict_score_matrix(*args))
    assert "beta_elo_gap" in model.diagnostics()
    with pytest.raises(ValueError):
        model.predict_score_matrix(*args[:2])  # covariates need the match
    later = matches["kickoff_utc"] > as_of
    altered = matches.assign(home_goals=np.where(later, 9, matches["home_goals"]))
    other = factory(altered, "E0")
    other.fit(as_of)
    assert other.predict_score_matrix(*args) == pytest.approx(matrix, abs=1e-5)
    # A strong ridge pins beta at 0: plain Dixon-Coles again (1e9 is too ill-conditioned).
    pinned, _ = MODELS["dixon_coles_enriched"](
        SETTINGS, {"target": "goals", "features": ["elo_gap"], "feature_ridge": 1e4}
    )
    plain, _ = MODELS["dixon_coles"](SETTINGS, {"target": "goals"})
    a, b = pinned(matches, "E0"), plain(matches, "E0")
    a.fit(as_of)
    b.fit(as_of)
    assert a.predict_score_matrix(*args) == pytest.approx(b.predict_score_matrix(*args), abs=1e-4)


def _league_with_sot(seed: int = 5):
    matches = _league()
    rng = np.random.default_rng(seed)
    return matches.assign(
        shots_on_target_home=rng.integers(1, 9, len(matches)).astype(float),
        shots_on_target_away=rng.integers(1, 9, len(matches)).astype(float),
    )


def test_sot_form_by_hand_and_no_leak():
    from src.features.build import FeatureParams, build_features_at

    matches = _league_with_sot()
    params = FeatureParams.from_settings(SETTINGS.features)
    params = replace(params, form=replace(params.form, sot_windows=(5,)))
    target = matches.iloc[100]
    as_of = target["kickoff_utc"].to_pydatetime() - timedelta(hours=24)
    row = build_features_at(matches, {int(target["match_id"]): as_of}, params).iloc[0]
    team = int(target["home_team_id"])
    known = matches[
        (matches["kickoff_utc"] + pd.Timedelta(hours=3) <= as_of)
        & ((matches["home_team_id"] == team) | (matches["away_team_id"] == team))
    ]
    last = known.tail(5)
    sot_for = np.where(last["home_team_id"] == team, last["shots_on_target_home"],
                       last["shots_on_target_away"])  # fmt: skip
    assert row["home_sotf5"] == pytest.approx(sot_for.mean())
    # Shot data after the as_of changed: same features.
    later = matches["kickoff_utc"] > as_of
    altered = matches.assign(
        shots_on_target_home=np.where(later, 99.0, matches["shots_on_target_home"])
    )
    again = build_features_at(altered, {int(target["match_id"]): as_of}, params).iloc[0]
    assert again["home_sotf5"] == row["home_sotf5"]


def test_enriched_all_features_no_leak():
    matches = _league_with_sot()
    factory, _ = MODELS["dixon_coles_enriched"](
        SETTINGS, {"target": "goals_sot", "features": ["elo_gap", "sot_form", "rest"]}
    )
    as_of = datetime(2021, 10, 1, tzinfo=UTC)
    target = matches[matches["kickoff_utc"] > as_of + timedelta(days=1)].iloc[0]
    args = (int(target["home_team_id"]), int(target["away_team_id"]), int(target["match_id"]))
    model = factory(matches, "E0")
    model.fit(as_of)
    matrix = check_matrix(model.predict_score_matrix(*args))
    assert {"beta_elo_gap", "beta_sot_form", "beta_rest"} <= set(model.diagnostics())
    later = (matches["kickoff_utc"] > as_of).to_numpy()
    altered = matches.assign(
        home_goals=np.where(later, 9, matches["home_goals"]),
        shots_on_target_away=np.where(later, 40.0, matches["shots_on_target_away"]),
    )
    other = factory(altered, "E0")
    other.fit(as_of)
    assert other.predict_score_matrix(*args) == pytest.approx(matrix, abs=1e-5)


# --- reserve challenger: rho shared by the leagues (src.models.scores.shared_rho) ----------


def _two_leagues():
    teams = [1, 2, 3, 4, 5, 6]
    seasons = {2019: teams, 2020: teams, 2021: teams}
    e0 = make_league(seasons, league="E0", seed=4)
    f1 = make_league({y: [t + 10 for t in ts] for y, ts in seasons.items()}, league="F1",
                     seed=9, first_id=1000)  # fmt: skip
    both = pd.concat([e0, f1], ignore_index=True)
    rng = np.random.default_rng(2)
    return both.assign(
        shots_on_target_home=rng.integers(1, 9, len(both)).astype(float),
        shots_on_target_away=rng.integers(1, 9, len(both)).astype(float),
    )


def test_shared_rho_is_pooled_and_leak_free():
    matches = _two_leagues()
    as_of = datetime(2021, 9, 20, tzinfo=UTC)
    factory, used = MODELS["dixon_coles_shared_rho"](SETTINGS, {})
    assert used["target"] == "goals_sot"
    e0, f1 = factory(matches, "E0"), factory(matches, "F1")
    e0.fit(as_of)
    f1.fit(as_of)
    assert e0.rho == f1.rho  # one rho for both leagues
    low, high = SETTINGS.models["dixon_coles"]["rho_bounds"]
    assert low <= e0.rho <= high
    target = matches[(matches["league"] == "E0") & (matches["kickoff_utc"] > as_of)].iloc[0]
    args = (int(target["home_team_id"]), int(target["away_team_id"]))
    matrix = check_matrix(e0.predict_score_matrix(*args))
    # Alone, the pool gives the league's own rho (same data, same estimator).
    alone, _ = MODELS["dixon_coles_shared_rho"](SETTINGS, {})
    solo = alone(matches[matches["league"] == "E0"], "E0")
    solo.fit(as_of)
    assert solo.rho == pytest.approx(solo.model.state.rho, abs=1e-4)
    # Results after as_of changed in both leagues: same prediction.
    later = (matches["kickoff_utc"] > as_of).to_numpy()
    altered = matches.assign(home_goals=np.where(later, 7, matches["home_goals"]))
    other, _ = MODELS["dixon_coles_shared_rho"](SETTINGS, {})
    again = other(altered, "E0")
    again.fit(as_of)
    assert again.predict_score_matrix(*args) == pytest.approx(matrix, abs=1e-6)


# --- challenger (a): bivariate Poisson (src.models.scores.bivariate) -------------------------


def test_bivariate_pmf_and_moments():
    from scipy.stats import poisson

    from src.models.scores.bivariate import bp_matrix, bp_pmf

    i, j = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
    independent = poisson.pmf(i, 1.5) * poisson.pmf(j, 1.1)
    assert bp_pmf(i, j, 1.5, 1.1, 0.0) == pytest.approx(independent)
    # P(0, 0) = exp(-(l1 + l2 + l3)) with l1 = mu_h - l3, l2 = mu_a - l3
    assert bp_pmf(0, 0, 1.5, 1.1, 0.2) == pytest.approx(np.exp(-(1.3 + 0.9 + 0.2)))
    m = check_matrix(bp_matrix(1.5, 1.1, 0.2, 15))
    g = np.arange(16)
    mean_h, mean_a = (m * g[:, None]).sum(), (m * g[None, :]).sum()
    cov = (m * np.outer(g, g)).sum() - mean_h * mean_a
    assert (mean_h, mean_a, cov) == pytest.approx((1.5, 1.1, 0.2), abs=1e-6)


def test_fit_l3_recovers_simulated_covariance():
    from src.models.scores.bivariate import fit_l3, l3_of

    rng = np.random.default_rng(7)
    n = 8000
    mu_h, mu_a = rng.uniform(1.0, 2.0, n), rng.uniform(0.8, 1.5, n)
    w3 = rng.poisson(0.15, n)
    x = rng.poisson(mu_h - 0.15) + w3
    y = rng.poisson(mu_a - 0.15) + w3
    (c,) = fit_l3("constant", x, y, mu_h, mu_a, np.ones(n))
    assert c == pytest.approx(0.15, abs=0.04)
    g0, g1 = fit_l3("gap", x, y, mu_h, mu_a, np.ones(n))
    assert l3_of("gap", (g0, g1), 1.5, 1.2) == pytest.approx(0.15, abs=0.05)
    (zero,) = fit_l3("constant", rng.poisson(mu_h), rng.poisson(mu_a), mu_h, mu_a, np.ones(n))
    assert zero < 0.05  # independent scores: no common component


@pytest.mark.parametrize("form", ["constant", "gap"])
def test_bivariate_model_no_leak(form):
    matches = _league_with_sot()
    factory, used = MODELS["bivariate_poisson"](SETTINGS, {"form": form})
    assert used["form"] == form and used["target"] == "goals_sot"
    as_of = datetime(2021, 10, 1, tzinfo=UTC)
    target = matches[matches["kickoff_utc"] > as_of + timedelta(days=1)].iloc[0]
    args = (int(target["home_team_id"]), int(target["away_team_id"]))
    model = factory(matches, "E0")
    model.fit(as_of)
    matrix = check_matrix(model.predict_score_matrix(*args), 1e-9)
    later = (matches["kickoff_utc"] > as_of).to_numpy()
    other = factory(matches.assign(away_goals=np.where(later, 8, matches["away_goals"])), "E0")
    other.fit(as_of)
    assert other.predict_score_matrix(*args) == pytest.approx(matrix, abs=1e-6)


def test_selection_gate(tmp_path):
    n = 40
    kick = pd.Series(pd.date_range("2021-09-01", periods=n, freq="3D", tz="UTC"))
    base = pd.DataFrame({"match_id": range(n), "league": "E0", "kickoff_utc": kick,
                         "season": ["2021-2022"] * 20 + ["2022-2023"] * 20,
                         "ls_exact": 2.0, "ll_total": 1.5})  # fmt: skip
    assert se.passes_gate(base, base.assign(ls_exact=1.99, ll_total=1.49))
    mixed = base.assign(ls_exact=np.where(base["season"] == "2021-2022", 1.9, 2.01))
    assert not se.passes_gate(base, mixed.assign(ll_total=1.4))  # pooled gain, one season worse
    with pytest.raises(RuntimeError):
        se.check_gate("bivariate_poisson", "{}", se.read_log(tmp_path / "none.csv"), tmp_path)


# --- challenger (f): per-team conversion of shots on target ------------------------------


def test_team_conversion_target_by_hand():
    from src.models.dixon_coles import _goals_sot_target

    train = pd.DataFrame({
        "home_team_id": [1, 2, 1], "away_team_id": [2, 1, 3],
        "home_goals": [2.0, 0.0, 1.0], "away_goals": [1.0, 1.0, 0.0],
        "shots_on_target_home": [4.0, 3.0, np.nan], "shots_on_target_away": [5.0, 2.0, 2.0],
    })  # fmt: skip
    w = np.array([1.0, 0.5, 1.0])
    # League rate over matches with shots: (1*(2+1) + 0.5*(0+1)) / (1*9 + 0.5*5) = 3.5 / 11.5
    c = 3.5 / 11.5
    k = 10.0
    # Team 1: goals 2 (w 1) + 1 (w 0.5) = 2.5 ; shots 4 + 0.5 * 2 = 5
    # Team 2: goals 1 (w 1) + 0 (w 0.5) = 1 ; shots 5 + 0.5 * 3 = 6.5
    c1, c2 = (2.5 + k * c) / (5 + k), (1.0 + k * c) / (6.5 + k)
    x, y = _goals_sot_target(train, w, 0.5, team_shrink=k)
    assert x[:2] == pytest.approx([0.5 * 2 + 0.5 * c1 * 4, 0.5 * 0 + 0.5 * c2 * 3])
    assert y[:2] == pytest.approx([0.5 * 1 + 0.5 * c2 * 5, 0.5 * 1 + 0.5 * c1 * 2])
    assert (x[2], y[2]) == (1.0, 0.0)  # no shots on target: goals only, nothing imputed
    # k -> infinity: the league rate of Dixon-Coles 0.2
    big = _goals_sot_target(train, w, 0.5, team_shrink=1e12)
    assert np.concatenate(big) == pytest.approx(np.concatenate(_goals_sot_target(train, w, 0.5)))
    with pytest.raises(ValueError):
        DixonColesParams(target="goals_sot", sot_team_shrink=0.0)


def test_team_conversion_model_no_leak():
    matches = _league_with_sot()
    with pytest.raises(ValueError):
        MODELS["dixon_coles_team_conversion"](SETTINGS, {})
    factory, used = MODELS["dixon_coles_team_conversion"](SETTINGS, {"sot_team_shrink": 300})
    assert used["sot_team_shrink"] == 300.0 and used["target"] == "goals_sot"
    as_of = datetime(2021, 10, 1, tzinfo=UTC)
    target = matches[matches["kickoff_utc"] > as_of + timedelta(days=1)].iloc[0]
    args = (int(target["home_team_id"]), int(target["away_team_id"]))
    model = factory(matches, "E0")
    model.fit(as_of)
    matrix = check_matrix(model.predict_score_matrix(*args))
    later = (matches["kickoff_utc"] > as_of).to_numpy()
    altered = matches.assign(
        home_goals=np.where(later, 9, matches["home_goals"]),
        shots_on_target_home=np.where(later, 1.0, matches["shots_on_target_home"]),
    )
    other = factory(altered, "E0")
    other.fit(as_of)
    assert other.predict_score_matrix(*args) == pytest.approx(matrix, abs=1e-6)
    # Different from the league rate alone (the modification has an effect).
    base, _ = MODELS["dixon_coles"](SETTINGS, {})
    ref = base(matches, "E0")
    ref.fit(as_of)
    assert not np.allclose(ref.predict_score_matrix(*args), matrix, atol=1e-6)
