"""Corners model (src/models/corners.py), corner markets and backtest helpers."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.backtest.corners_eval import per_match
from src.models.corner_markets import CORNER_MARKETS, total_distribution
from src.models.corners import (
    CornersModel,
    CornersParams,
    corner_matrix,
    marginal,
    split_matrix,
)
from src.models.goal_markets import outcomes, probabilities

START = datetime(2021, 8, 1, 15, 0, tzinfo=UTC)


def synthetic(seed: int = 0, rounds: int = 6, teams: int = 8, strong: int = 0) -> pd.DataFrame:
    """Double round robins played weekly; team `strong` wins many corners."""
    rng = np.random.default_rng(seed)
    rows, day, match_id = [], 0, 1
    for _ in range(rounds):
        for h in range(teams):
            for a in range(teams):
                if h == a:
                    continue
                lam_h = 5.2 * (1.6 if h == strong else 1.0)
                lam_a = 4.3 * (1.6 if a == strong else 1.0)
                rows.append({"match_id": match_id, "league": "E0", "season": "2021-2022",
                             "kickoff_utc": START + timedelta(days=day),
                             "home_team_id": h + 1, "away_team_id": a + 1,
                             "corners_home": float(rng.poisson(lam_h)),
                             "corners_away": float(rng.poisson(lam_a))})  # fmt: skip
                match_id += 1
                day += 1
    return pd.DataFrame(rows)


def as_of_after(df: pd.DataFrame) -> datetime:
    return (df["kickoff_utc"].max() + timedelta(days=1)).to_pydatetime()


# --- parameters --------------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs", [{"xi": -1}, {"prior_sd": 0}, {"dispersion": "zip"},
                                    {"max_corners": 3}, {"total_weight": 1.5},
                                    {"total_weight": -0.1}])  # fmt: skip
def test_params_validation(kwargs):
    with pytest.raises(ValueError):
        CornersParams(**kwargs)


def test_params_from_settings():
    p = CornersParams.from_settings(
        {"corners": {"xi": 0.004, "prior_sd": 0.2, "newcomer_prior_sd": 0.3,
                     "dispersion": "split", "max_corners": 25, "team_effects": False}},
        {"result_delay_hours": 3},
    )  # fmt: skip
    assert (p.xi, p.dispersion, p.result_delay_hours) == (0.004, "split", 3.0)
    assert p.team_effects is False and p.total_weight is None
    p = CornersParams.from_settings(
        {"corners": {"xi": 0.002, "prior_sd": 0.2, "newcomer_prior_sd": 0.3,
                     "dispersion": "split", "max_corners": 25, "team_effects": True,
                     "total_weight": 0.25}},
        {"result_delay_hours": 3},
    )  # fmt: skip
    assert p.total_weight == 0.25


# --- distributions -----------------------------------------------------------------------------


def test_marginal_poisson_and_negbin():
    for phi in (1.0, 1.4):
        m = marginal(5.0, phi, 40)
        k = np.arange(41)
        assert m.sum() == pytest.approx(1.0)
        mean = (m * k).sum()
        assert mean == pytest.approx(5.0, abs=1e-3)
        assert ((m * k**2).sum() - mean**2) / mean == pytest.approx(phi, abs=1e-2)


def test_corner_matrix_independent():
    m = corner_matrix(5.5, 4.4, 1.0, 30)
    i, j = np.indices(m.shape)
    assert m.sum() == pytest.approx(1.0)
    assert (m * i).sum() == pytest.approx(5.5, abs=1e-3)
    assert (m * j).sum() == pytest.approx(4.4, abs=1e-3)


def _corr(m):
    i, j = np.indices(m.shape)
    eh, ea = (m * i).sum(), (m * j).sum()
    vh, va = (m * i**2).sum() - eh**2, (m * j**2).sum() - ea**2
    return ((m * i * j).sum() - eh * ea) / np.sqrt(vh * va)


def test_split_matrix_moments_and_negative_correlation():
    m = split_matrix(5.5, 4.4, 1.15, 0.07, 30)
    i, j = np.indices(m.shape)
    assert m.sum() == pytest.approx(1.0)
    assert (m * i).sum() == pytest.approx(5.5, abs=1e-2)
    assert (m * j).sum() == pytest.approx(4.4, abs=1e-2)
    total = total_distribution(m)
    t = np.arange(len(total))
    mean_t = (total * t).sum()
    assert ((total * t**2).sum() - mean_t**2) / mean_t == pytest.approx(1.15, abs=0.02)
    assert _corr(m) < 0
    assert _corr(split_matrix(5.5, 4.4, 1.15, 0.0, 30)) > _corr(m)  # icc lowers it


def test_matrix_tail_in_last_cell():
    m = corner_matrix(5.0, 4.0, 1.0, 5)
    assert m.shape == (6, 6)
    below = np.exp(-5) * sum(5**k / math.factorial(k) for k in range(5))
    assert m[5, :].sum() == pytest.approx(1 - below, abs=1e-9)


# --- model -------------------------------------------------------------------------------------


@pytest.mark.parametrize("dispersion", ["poisson", "negbin", "split"])
def test_fit_recovers_home_advantage_and_strong_team(dispersion):
    df = synthetic()
    model = CornersModel(df, "E0", CornersParams(dispersion=dispersion, xi=0.0))
    state = model.fit(as_of_after(df))
    assert state.n_matches == len(df)
    assert state.h == pytest.approx(np.log(5.2 / 4.3), abs=0.08)
    assert max(state.attack, key=state.attack.get) == 1
    m = model.predict_matrix(1, 2)
    assert m.sum() == pytest.approx(1.0)
    lam_h, lam_a = model.lambdas(1, 2)
    i, _ = np.indices(m.shape)
    assert (m * i).sum() == pytest.approx(lam_h, rel=0.02)
    assert lam_h > model.lambdas(2, 1)[1]  # strong team wins more corners home or away


def test_league_only_baseline_has_no_team_effects():
    df = synthetic()
    model = CornersModel(df, "E0", CornersParams(team_effects=False))
    state = model.fit(as_of_after(df))
    assert set(state.attack.values()) == {0.0}
    assert model.lambdas(1, 2) == pytest.approx(model.lambdas(3, 4))


def test_fit_uses_only_results_known_at_as_of():
    """Anti-leak: corners of matches not finished + result_delay_hours before
    as_of must not change the fit."""
    df = synthetic()
    as_of = df["kickoff_utc"].iloc[300].to_pydatetime() + timedelta(hours=2)  # match 300: +2 h
    a = CornersModel(df, "E0").fit(as_of)
    changed = df.copy()
    changed.loc[changed.index >= 300, ["corners_home", "corners_away"]] = 30.0
    b = CornersModel(changed, "E0").fit(as_of)
    assert a.n_matches == b.n_matches == 300
    assert a.mu == pytest.approx(b.mu) and a.attack == pytest.approx(b.attack)


def test_total_weight_one_changes_nothing():
    df = synthetic(strong=0)
    ref = CornersModel(df, "E0", CornersParams(dispersion="split"))
    one = CornersModel(df, "E0", CornersParams(dispersion="split", total_weight=1.0))
    a, b = ref.fit(as_of_after(df)), one.fit(as_of_after(df))
    assert (a.phi, a.phi_total, a.split_icc) == pytest.approx((b.phi, b.phi_total, b.split_icc))
    assert one.predict_matrix(1, 2) == pytest.approx(ref.predict_matrix(1, 2))


def test_total_weight_pulls_the_total_and_keeps_the_share():
    df = synthetic(strong=0)
    as_of = as_of_after(df)
    ref = CornersModel(df, "E0", CornersParams(dispersion="split", xi=0.002))
    ref.fit(as_of)
    zero = CornersModel(df, "E0", CornersParams(dispersion="split", xi=0.002, total_weight=0.0))
    state = zero.fit(as_of)
    age = (as_of - df["kickoff_utc"]).dt.total_seconds() / 86_400
    w = np.exp(-0.002 * age)
    level = float((w * (df["corners_home"] + df["corners_away"])).sum() / w.sum())
    assert state.total_level == pytest.approx(level)
    base = CornersModel(df, "E0", CornersParams(dispersion="split", xi=0.002, team_effects=False))
    base.fit(as_of)
    assert sum(base.lambdas(1, 2)) == pytest.approx(level, rel=1e-3)  # = baseline total
    half = CornersModel(df, "E0", CornersParams(dispersion="split", xi=0.002, total_weight=0.5))
    half.fit(as_of)
    for home, away in ((1, 2), (2, 1), (3, 4)):
        rh, ra = ref.lambdas(home, away)
        zh, za = zero.lambdas(home, away)
        hh, ha = half.lambdas(home, away)
        assert zh + za == pytest.approx(level)  # every match: the league level
        assert hh + ha == pytest.approx(np.sqrt(level * (rh + ra)))
        assert zh / (zh + za) == pytest.approx(rh / (rh + ra))  # share unchanged
        assert hh / (hh + ha) == pytest.approx(rh / (rh + ra))
        m = zero.predict_matrix(home, away)
        assert total_distribution(m) @ np.arange(len(total_distribution(m))) == pytest.approx(
            level, rel=1e-3)  # fmt: skip


def test_total_level_uses_only_results_known_at_as_of():
    df = synthetic()
    as_of = df["kickoff_utc"].iloc[300].to_pydatetime() + timedelta(hours=2)
    params = CornersParams(dispersion="split", total_weight=0.25)
    a = CornersModel(df, "E0", params).fit(as_of)
    changed = df.copy()
    changed.loc[changed.index >= 300, ["corners_home", "corners_away"]] = 30.0
    b = CornersModel(changed, "E0", params).fit(as_of)
    assert a.total_level == pytest.approx(b.total_level)
    assert a.phi_total == pytest.approx(b.phi_total)


def test_missing_corners_are_ignored_not_guessed():
    df = synthetic()
    df.loc[:9, "corners_home"] = np.nan
    state = CornersModel(df, "E0").fit(as_of_after(df))
    assert state.n_matches == len(df) - 10


def test_errors():
    df = synthetic()
    model = CornersModel(df, "E0")
    with pytest.raises(RuntimeError):
        model.lambdas(1, 2)
    with pytest.raises(ValueError):
        model.fit(START + timedelta(days=10))  # fewer than min_matches
    model.fit(as_of_after(df))
    with pytest.raises(KeyError):
        model.lambdas(1, 99)
    with pytest.raises(ValueError):
        CornersModel(df.drop(columns=["corners_home"]), "E0")


def test_newcomer_pulled_towards_relegated_teams():
    old = synthetic(rounds=4, strong=0)
    new = synthetic(seed=1, rounds=1).assign(season="2022-2023")
    new["kickoff_utc"] = new["kickoff_utc"] + timedelta(days=400)
    new["match_id"] += 10_000
    new = new.replace({"home_team_id": {1: 50}, "away_team_id": {1: 50}})  # 1 relegated, 50 up
    new.loc[:, ["corners_home", "corners_away"]] = np.nan  # no result yet in the new season
    df = pd.concat([old, new], ignore_index=True)
    as_of = new["kickoff_utc"].min().to_pydatetime() - timedelta(hours=1)
    state = CornersModel(df, "E0", CornersParams(xi=0.0)).fit(as_of)
    assert state.newcomers == [50]
    assert state.attack[50] == pytest.approx(state.attack[1], abs=0.05)  # mean of relegated (1)


# --- markets and backtest metrics ---------------------------------------------------------------


def test_corner_markets_are_consistent():
    m = split_matrix(5.6, 4.4, 1.15, 0.05, 25)
    p = probabilities(m, CORNER_MARKETS)
    assert p["c_home_more"] + p["c_equal"] + p["c_away_more"] == pytest.approx(1.0)
    for key in [k for k in p if k.startswith("c_over_")]:
        assert p[key] + p[key.replace("over", "under")] == pytest.approx(1.0)
    total = total_distribution(m)
    assert total.sum() == pytest.approx(1.0)
    assert p["c_over_095"] == pytest.approx(total[10:].sum())
    assert p["c_over_075"] > p["c_over_095"] > p["c_over_125"]


def test_corner_outcomes():
    y = outcomes([6, 3], [4, 3], CORNER_MARKETS).iloc
    assert (y[0]["c_home_more"], y[0]["c_over_095"], y[0]["c_under_105"]) == (1, 1, 1)
    assert (y[1]["c_equal"], y[1]["c_over_075"], y[1]["c_away_over_025"]) == (1, 0, 1)


def test_per_match_metrics():
    m = corner_matrix(5.0, 4.0, 1.0, 25)
    meta = pd.DataFrame({"match_id": [1, 2], "league": "E0", "season": "2023-2024",
                         "kickoff_utc": [START, START], "corners_home": [5, 2],
                         "corners_away": [4, 9]})  # fmt: skip
    table = per_match(meta, np.stack([m, m]))
    assert table["ls_exact"].iloc[0] == pytest.approx(-np.log(m[5, 4]))
    total = total_distribution(m)
    assert table["ll_total"].iloc[1] == pytest.approx(-np.log(total[11]))
    assert table["ll_more"].iloc[1] == pytest.approx(-np.log(m[np.triu_indices(26, 1)].sum()))


# --- live forecasts (storage, Telegram text, /pronos, dashboard) ---------------------------------


def test_forecast_corners_uses_only_known_corners():
    from src.models import forecasts as fc

    df = synthetic()
    now = df["kickoff_utc"].iloc[300].to_pydatetime() - timedelta(hours=1)
    targets = df.iloc[300:303]
    run = fc.forecast_corners(df, targets, CornersParams(), "corners-test", now)
    assert len(run.forecasts) == 3 and not run.problems
    assert {f.kind for f in run.forecasts} == {"corners"} and run.forecasts[0].rho is None
    altered = df.copy()
    altered.loc[altered.index >= 300, "corners_home"] = 25.0
    again = fc.forecast_corners(altered, targets, CornersParams(), "corners-test", now)
    for a, b in zip(run.forecasts, again.forecasts, strict=True):
        np.testing.assert_allclose(a.matrix, b.matrix)


def test_forecast_corners_reports_problems():
    from src.models import forecasts as fc

    df = synthetic()
    now = as_of_after(df)
    unknown = df.iloc[[0]].assign(match_id=99_999, home_team_id=77, kickoff_utc=now)
    other = df.iloc[[0]].assign(match_id=99_998, league="YY", kickoff_utc=now)
    run = fc.forecast_corners(pd.concat([df, other]), pd.concat([unknown, other]),
                              CornersParams(), "v", now)  # fmt: skip
    assert not run.forecasts
    assert any(p.startswith("YY : modèle de corners non ajusté") for p in run.problems)
    assert any("équipe inconnue du modèle de corners" in p for p in run.problems)


def _corner_forecast(mid, at):
    from src.models import forecasts as fc

    return fc.Forecast(mid, "corners-0.1", at, 5.6, 4.4, None,
                       split_matrix(5.6, 4.4, 1.15, 0.05, 25), fc.CORNERS)  # fmt: skip


def test_corner_forecasts_stored_messages_and_pronos(engine):
    from src.alerts.forecast_messages import forecast_messages
    from src.alerts.telegram_bot import handle_command
    from src.config import DEFAULT_SETTINGS_PATH, load_settings
    from src.models import forecasts as fc
    from src.models.dixon_coles import score_matrix
    from tests.test_goal_markets import NOW, _add_match

    settings = load_settings(DEFAULT_SETTINGS_PATH,
                             env_path=DEFAULT_SETTINGS_PATH.parent / "none")  # fmt: skip
    _add_match(engine, 1, NOW + timedelta(hours=10))
    _add_match(engine, 2, NOW + timedelta(hours=12))
    goals = fc.Forecast(1, "dixon_coles-0.2", NOW, 1.5, 1.0, -0.05, score_matrix(1.5, 1.0, -0.05))
    fc.store(engine, [goals, _corner_forecast(1, NOW), _corner_forecast(2, NOW)])
    end = NOW + timedelta(hours=24)
    assert [f.match_id for f in fc.latest(engine, NOW, end)] == [1]  # goals only by default
    corners = fc.latest(engine, NOW, end, fc.CORNERS)
    assert [f.match_id for f in corners] == [1, 2] and corners[0].kind == "corners"
    np.testing.assert_allclose(corners[0].matrix, split_matrix(5.6, 4.4, 1.15, 0.05, 25),
                               atol=1e-7)  # fmt: skip
    msgs = forecast_messages(engine, settings, fc.latest(engine, NOW, end) + corners)
    assert len(msgs) == 1 and "(dixon_coles-0.2 · corners-0.1)" in msgs[0]
    first, second = msgs[0].split("\n\n")[1:]
    assert "Nombre de buts" in first and "Corners attendus : 5,6 - 4,4" in first
    assert "Nombre de buts" not in second and "Plus de corners : Equipe 3" in second
    answer = handle_command("pronos", engine, settings, NOW)
    assert "Corners attendus" in answer and "Nombre de buts" in answer


def test_corner_lines_numbers():
    from src.alerts.forecast_messages import corner_lines

    m = split_matrix(5.6, 4.4, 1.15, 0.05, 25)
    p = probabilities(m, CORNER_MARKETS)
    text = "\n".join(corner_lines(m, "A", "B"))
    assert f"+9,5 {100 * p['c_over_095']:.0f} %" in text
    assert f"A {100 * p['c_home_more']:.0f} %" in text


def test_dashboard_corner_tables():
    from src.dashboard.forecasts import corner_table, total_corners

    m = split_matrix(5.6, 4.4, 1.15, 0.05, 25)
    table = corner_table(m, "A", "B")
    assert len(table) == len(CORNER_MARKETS) and "A plus de 4,5" in table["Issue"].tolist()
    totals = total_corners(m)
    assert totals["pct"].sum() == pytest.approx(100)
    assert totals["total"].iloc[0] == "4 ou moins" and totals["total"].iloc[-1] == "16 ou plus"
