"""Cards (src/models/cards.py): count model options (closeness, league level),
card markets, closeness covariate and backtest helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.backtest.cards_eval import better_each_season
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.models.cards import RED_MARKETS, YELLOW_COLUMNS, YELLOW_MARKETS, closeness
from src.models.corners import CornersParams, CountModel, corner_matrix, split_matrix
from src.models.goal_markets import outcomes, probabilities
from tests.test_corners import as_of_after, synthetic

SETTINGS = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
START = datetime(2021, 8, 1, 15, 0, tzinfo=UTC)


def yellow_league(seed: int = 0, beta: float = 0.0, late_factor: float = 1.0) -> tuple:
    """Synthetic league with yellow cards; closeness g in [0, 1]; the counts of
    the last 100 matches are multiplied by late_factor (league-wide change)."""
    df = synthetic(seed=seed).rename(columns={"corners_home": "yellow_home",
                                              "corners_away": "yellow_away"})  # fmt: skip
    rng = np.random.default_rng(seed + 1)
    g = pd.Series(rng.uniform(0, 1, len(df)), index=df["match_id"].astype("int64"))
    factor = np.where(df.index >= len(df) - 100, late_factor, 1.0)
    lam_h = 1.9 * np.exp(beta * g.to_numpy()) * factor
    lam_a = 2.2 * np.exp(beta * g.to_numpy()) * factor
    df["yellow_home"] = rng.poisson(lam_h).astype(float)
    df["yellow_away"] = rng.poisson(lam_a).astype(float)
    return df, g


def test_params_validation_and_settings():
    with pytest.raises(ValueError):
        CornersParams(xi_level=0)
    p = CornersParams.from_settings(
        {"yellows": {"xi": 0.002, "prior_sd": 0.2, "newcomer_prior_sd": 0.3,
                     "dispersion": "negbin", "max_corners": 15, "team_effects": True,
                     "xi_level": 0.01, "closeness": True}},
        {"result_delay_hours": 3}, "yellows",
    )  # fmt: skip
    assert (p.xi_level, p.closeness, p.max_corners) == (0.01, True, 15)
    q = CornersParams.from_settings(
        {"corners": {"xi": 0.002, "prior_sd": 0.2, "newcomer_prior_sd": 0.3,
                     "dispersion": "split", "max_corners": 25, "team_effects": True}},
        {"result_delay_hours": 3},
    )  # fmt: skip
    assert (q.xi_level, q.closeness) == (None, False)


def test_count_model_on_other_columns():
    df, _ = yellow_league()
    model = CountModel(df, "E0", CornersParams(xi=0.0), YELLOW_COLUMNS)
    state = model.fit(as_of_after(df))
    assert state.n_matches == len(df)
    assert np.exp(state.mu + state.h) == pytest.approx(1.9, rel=0.1)
    with pytest.raises(ValueError):
        CountModel(df.drop(columns=["yellow_home"]), "E0", None, YELLOW_COLUMNS)


def test_closeness_coefficient_recovered_and_required():
    df, g = yellow_league(beta=-0.6)
    params = CornersParams(xi=0.0, closeness=True, team_effects=False)
    with pytest.raises(ValueError):
        CountModel(df, "E0", params, YELLOW_COLUMNS)  # covariate missing
    model = CountModel(df, "E0", params, YELLOW_COLUMNS, g)
    state = model.fit(as_of_after(df))
    assert state.beta == pytest.approx(-0.6, abs=0.15)
    assert model.lambdas(1, 2, 0.0)[0] > model.lambdas(1, 2, 1.0)[0]
    with pytest.raises(ValueError):
        model.predict_matrix(1, 2)  # closeness of the match never guessed
    with pytest.raises(ValueError):
        CountModel(df, "E0", params, YELLOW_COLUMNS, g.iloc[:-5]).fit(as_of_after(df))


def test_league_level_follows_recent_change():
    df, _ = yellow_league(late_factor=1.5)
    as_of = as_of_after(df)
    slow = CountModel(df, "E0", CornersParams(xi=0.0), YELLOW_COLUMNS).fit(as_of)
    fast = CountModel(df, "E0", CornersParams(xi=0.0, xi_level=0.02), YELLOW_COLUMNS).fit(as_of)
    assert slow.level_shift == 0.0 and fast.level_shift > 0.15
    assert fast.mu - slow.mu == pytest.approx(fast.level_shift)
    recent = df.iloc[-100:]
    observed = float((recent["yellow_home"] + recent["yellow_away"]).mean())
    assert np.exp(fast.mu) > np.exp(slow.mu)
    assert abs(np.exp(fast.mu) * (1 + np.exp(fast.h)) - observed) < abs(
        np.exp(slow.mu) * (1 + np.exp(slow.h)) - observed
    )


def test_level_and_closeness_use_only_known_results():
    df, g = yellow_league(beta=-0.4)
    as_of = df["kickoff_utc"].iloc[300].to_pydatetime() + timedelta(hours=2)
    params = CornersParams(xi=0.002, xi_level=0.01, closeness=True)
    a = CountModel(df, "E0", params, YELLOW_COLUMNS, g).fit(as_of)
    changed = df.copy()
    changed.loc[changed.index >= 300, ["yellow_home", "yellow_away"]] = 12.0
    b = CountModel(changed, "E0", params, YELLOW_COLUMNS, g).fit(as_of)
    assert a.n_matches == b.n_matches == 300
    assert (a.mu, a.beta, a.level_shift) == pytest.approx((b.mu, b.beta, b.level_shift))


def test_yellow_and_red_markets():
    m = split_matrix(1.9, 2.3, 1.1, 0.0, 15)
    p = probabilities(m, YELLOW_MARKETS)
    assert p["y_home_more"] + p["y_equal"] + p["y_away_more"] == pytest.approx(1.0)
    for x in ("025", "035", "045", "055", "065"):
        assert p[f"y_over_{x}"] + p[f"y_under_{x}"] == pytest.approx(1.0)
    assert p["y_over_025"] > p["y_over_045"] > p["y_over_065"]
    r = probabilities(corner_matrix(0.1, 0.12, 1.0, 8), RED_MARKETS)
    assert r["r_any"] == pytest.approx(1 - np.exp(-0.22), abs=1e-6)
    assert r["r_home"] == pytest.approx(1 - np.exp(-0.1), abs=1e-6)
    y = outcomes([2, 0], [3, 0], YELLOW_MARKETS).iloc
    assert (y[0]["y_away_more"], y[0]["y_over_045"], y[0]["y_home_over_015"]) == (1, 1, 1)
    assert (y[1]["y_equal"], y[1]["y_under_025"], y[1]["y_away_over_005"]) == (1, 1, 0)
    z = outcomes([0, 1], [0, 0], RED_MARKETS).iloc
    assert (z[0]["r_any"], z[1]["r_any"], z[1]["r_home"], z[1]["r_away"]) == (0, 1, 1, 0)


def test_closeness_covariate_is_known_before_the_match():
    from tests.synthetic import make_league

    matches = make_league({2024: [1, 2, 3, 4, 5, 6], 2025: [1, 2, 3, 4, 5, 6]})
    ids = matches["match_id"].astype(int).tolist()
    as_of = {i: k.to_pydatetime() - timedelta(hours=24)
             for i, k in zip(ids, matches["kickoff_utc"], strict=True)}  # fmt: skip
    g = closeness(matches, as_of, SETTINGS.features)
    assert len(g) == len(ids) and (g >= 0).all() and g.notna().all()
    later = matches["kickoff_utc"] > matches["kickoff_utc"].iloc[len(matches) // 2]
    altered = matches.copy()
    altered.loc[later, ["home_goals", "away_goals"]] = 9
    first = [i for i, late in zip(ids, later, strict=True) if not late]
    g2 = closeness(altered, {i: as_of[i] for i in first}, SETTINGS.features)
    np.testing.assert_allclose(g.loc[first].to_numpy(), g2.loc[first].to_numpy())
    assert closeness(matches, {}, SETTINGS.features).empty


def test_better_each_season():
    cur = {"ls_exact_A": 2.0, "ls_exact_B": 2.0, "ll_total_A": 1.0, "ll_total_B": 1.0}
    good = {"ls_exact_A": 1.9, "ls_exact_B": 1.99, "ll_total_A": 0.9, "ll_total_B": 0.99}
    mixed = dict(good, ll_total_B=1.01)
    assert better_each_season(good, cur, ["A", "B"])
    assert not better_each_season(mixed, cur, ["A", "B"])


# --- live forecasts (Telegram text, /pronos, dashboard) ----------------------------------------


def test_forecast_counts_cards_with_closeness():
    from src.models import forecasts as fc

    df, _ = yellow_league(beta=-0.5)
    df = df.assign(status="FINISHED", home_goals=1, away_goals=1)
    now = df["kickoff_utc"].iloc[300].to_pydatetime() - timedelta(hours=1)
    targets = df.iloc[300:302]
    params = CornersParams(closeness=True, xi_level=0.01, max_corners=15)
    run = fc.forecast_counts(df, targets, params, "yellows-test", now, fc.YELLOWS,
                             SETTINGS.features)  # fmt: skip
    assert len(run.forecasts) == 2 and not run.problems
    assert {f.kind for f in run.forecasts} == {"yellows"}
    altered = df.copy()
    altered.loc[altered.index >= 300, ["yellow_home", "yellow_away", "home_goals"]] = 9
    again = fc.forecast_counts(altered, targets, params, "yellows-test", now, fc.YELLOWS,
                               SETTINGS.features)  # fmt: skip
    for a, b in zip(run.forecasts, again.forecasts, strict=True):
        np.testing.assert_allclose(a.matrix, b.matrix)
    reds = df.rename(columns={"yellow_home": "red_home", "yellow_away": "red_away"})
    reds[["red_home", "red_away"]] = (reds[["red_home", "red_away"]] > 3).astype(float)
    red_run = fc.forecast_counts(reds, reds.iloc[300:301], CornersParams(dispersion="poisson",
                                 max_corners=8), "reds-test", now, fc.REDS)  # fmt: skip
    assert red_run.forecasts[0].kind == "reds" and red_run.forecasts[0].matrix.shape == (9, 9)


def test_card_messages_pronos_and_dashboard(engine):
    from src.alerts.forecast_messages import card_lines, forecast_messages
    from src.alerts.telegram_bot import handle_command
    from src.dashboard.forecasts import card_table, total_corners
    from src.models import forecasts as fc
    from src.models.dixon_coles import score_matrix
    from tests.test_goal_markets import NOW, _add_match

    yellows = split_matrix(1.9, 2.3, 1.1, 0.0, 15)
    reds = corner_matrix(0.1, 0.12, 1.0, 8)
    _add_match(engine, 1, NOW + timedelta(hours=10))
    fc.store(engine, [
        fc.Forecast(1, "dixon_coles-0.2", NOW, 1.5, 1.0, -0.05, score_matrix(1.5, 1.0, -0.05)),
        fc.Forecast(1, "yellows-0.1", NOW, 1.9, 2.3, None, yellows, fc.YELLOWS),
        fc.Forecast(1, "reds-0.1", NOW, 0.1, 0.12, None, reds, fc.REDS),
    ])  # fmt: skip
    end = NOW + timedelta(hours=24)
    found = [f for k in ("goals", fc.YELLOWS, fc.REDS) for f in fc.latest(engine, NOW, end, k)]
    msgs = forecast_messages(engine, SETTINGS, found)
    assert "(dixon_coles-0.2 · yellows-0.1 · reds-0.1)" in msgs[0]
    assert "Cartons jaunes attendus : 1,9 - 2,3" in msgs[0] and "au moins un rouge 20 %" in msgs[0]
    answer = handle_command("pronos", engine, SETTINGS, NOW)
    assert "Cartons jaunes attendus" in answer
    p = probabilities(yellows, YELLOW_MARKETS)
    text = "\n".join(card_lines(yellows, None, "A", "B"))
    assert f"+3,5 {100 * p['y_over_035']:.0f} %" in text and "rouge" not in text
    assert card_lines(None, reds, "A", "B") == ["Cartons : au moins un rouge 20 %"]
    assert card_lines(None, None, "A", "B") == []
    table = card_table(yellows, reds, "A", "B")
    assert len(table) == len(YELLOW_MARKETS) + len(RED_MARKETS)
    assert "A au moins un rouge" in table["Issue"].tolist()
    assert card_table(None, None, "A", "B").empty
    totals = total_corners(yellows, 0, 8)
    assert totals["total"].iloc[0] == "0" and totals["pct"].sum() == pytest.approx(100)
