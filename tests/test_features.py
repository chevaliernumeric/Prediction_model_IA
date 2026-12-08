"""Tests for src.features: Elo, form, build_features and the anti-leak rule."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.features.build import FeatureParams, build_features, build_features_at
from src.features.data import (
    MATCH_COLUMNS,
    STATS_COLUMNS,
    load_matches,
    prepare_matches,
    to_ns,
)
from src.features.elo import (
    EloParams,
    compute_elo_history,
    elo_before,
    expected_home_score,
    goal_diff_multiplier,
)
from src.features.form import FormParams
from tests.synthetic import make_league, two_season_league

ELO = EloParams(initial_rating=1500, k=20, home_advantage=60, season_regression=1 / 3)


def _frame(rows):
    """rows: (id, season, kickoff, home, away, hg, ag)."""
    data = [
        {
            "match_id": i, "league": "XX", "season": season, "kickoff_utc": kickoff,
            "home_team_id": home, "away_team_id": away, "home_goals": hg, "away_goals": ag,
            "status": "FINISHED" if hg is not None else "SCHEDULED",
        }
        for i, season, kickoff, home, away, hg, ag in rows
    ]  # fmt: skip
    return prepare_matches(pd.DataFrame(data, columns=MATCH_COLUMNS))


def _t(day, hour=15, minute=0, month=8, year=2020):
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _feature_columns(df):
    ids = {"match_id", "league", "season", "kickoff_utc", "cutoff_utc"}
    return [c for c in df.columns if c not in ids]


# --- Elo -------------------------------------------------------------------------


@pytest.mark.parametrize(("diff", "g"), [(0, 1), (1, 1), (-1, 1), (2, 1.5), (3, 1.75), (-5, 2)])
def test_goal_diff_multiplier(diff, g):
    assert goal_diff_multiplier(diff) == g


def test_expected_score():
    assert expected_home_score(1500, 1500, 0) == 0.5
    assert expected_home_score(1600, 1500, 0) == pytest.approx(1 / (1 + 10 ** (-0.25)))
    assert expected_home_score(1500, 1500, 60) > 0.5


def test_single_update_by_hand():
    m = _frame([(1, "2020-2021", _t(1), 1, 2, 2, 0), (2, "2020-2021", _t(8), 1, 2, None, None)])
    expected = 1 / (1 + 10 ** (-60 / 400))
    delta = 20 * 1.5 * (1 - expected)
    home, away = elo_before(m, 2, _t(8), ELO)
    assert home == pytest.approx(1500 + delta)
    assert away == pytest.approx(1500 - delta)


def test_result_counts_only_once_known():
    # Match 1 at 15:00, match 2 the same day at 17:30: the 15:00 result is only
    # known at 18:00 (3 h delay), so it cannot feed match 2.
    m = _frame(
        [
            (1, "2020-2021", _t(1), 1, 2, 3, 0),
            (2, "2020-2021", _t(1, 17, 30), 1, 3, None, None),
            (3, "2020-2021", _t(2), 1, 3, None, None),
        ]
    )
    assert elo_before(m, 2, _t(5), ELO)[0] == 1500
    assert elo_before(m, 3, _t(5), ELO)[0] > 1500
    # An as_of before the result is known also hides it.
    assert elo_before(m, 3, _t(1, 17, 59), ELO)[0] == 1500


def test_season_regression_and_promoted_team():
    m = _frame(
        [
            (1, "2020-2021", _t(1), 1, 2, 3, 0),
            (2, "2020-2021", _t(8), 3, 4, 0, 0),
            # 2021: team 2 relegated, team 5 promoted.
            (3, "2021-2022", _t(1, year=2021), 1, 5, None, None),
            (4, "2021-2022", _t(8, year=2021), 3, 4, None, None),
        ]
    )
    history = compute_elo_history(m, ELO, known_until_ns=to_ns(_t(30, year=2021)))
    cutoff = to_ns(_t(1, 14, year=2021))
    e = expected_home_score(1500, 1500, 60)
    delta = 20 * 1.75 * (1 - e)  # 3-0 win: G = (11 + 3) / 8
    draw = 20 * 1.0 * (0.5 - e)  # 0-0 draw: G = 1
    after = {1: 1500 + delta, 2: 1500 - delta, 3: 1500 + draw, 4: 1500 - draw}
    mean = np.mean(list(after.values()))
    regressed = {t: mean + (2 / 3) * (r - mean) for t, r in after.items()}
    assert history.rating_at("XX", 1, cutoff) == pytest.approx(regressed[1])
    assert history.rating_at("XX", 3, cutoff) == pytest.approx(regressed[3])
    # Promoted team 5 gets the rating of the relegated team 2.
    assert history.rating_at("XX", 5, cutoff) == pytest.approx(regressed[2])
    assert np.isnan(history.rating_at("XX", 99, cutoff))


def test_leagues_have_separate_scales():
    a = make_league({2020: [1, 2, 3, 4]}, league="AA", seed=1)
    b = make_league({2020: [1, 2, 3, 4]}, league="BB", seed=2, first_id=1000)
    both = pd.concat([a, b], ignore_index=True)
    later = to_ns(datetime(2021, 6, 1, tzinfo=UTC))
    h_ab = compute_elo_history(both, ELO, later)
    h_a = compute_elo_history(a, ELO, later)
    assert h_ab.rating_at("AA", 1, later) == pytest.approx(h_a.rating_at("AA", 1, later))


def test_params_from_settings_and_validation():
    features = {
        "result_delay_hours": 3,
        "elo": {"initial_rating": 1500, "k": 20, "home_advantage": 60, "season_regression": 0.3},
        "form": {"points_weights": [5, 4, 3, 2, 1], "goals_windows": [5, 10]},
    }
    params = FeatureParams.from_settings(features)
    assert params.elo.k == 20 and params.form.goals_windows == (5, 10)
    with pytest.raises(ValueError):
        EloParams(k=0)
    with pytest.raises(ValueError):
        EloParams(season_regression=1.5)
    with pytest.raises(ValueError):
        FormParams(goals_windows=(0,))


# --- Form --------------------------------------------------------------------------


def test_form_by_hand():
    # Team 1 plays 6 matches (results W, D, L, W, W, D from oldest to newest),
    # then the target match 7.
    scores = [(2, 0), (1, 1), (0, 1), (3, 1), (2, 1), (0, 0)]
    rows = [
        (i + 1, "2020-2021", _t(1) + timedelta(days=7 * i), 1, 10 + i, hg, ag)
        for i, (hg, ag) in enumerate(scores)
    ]
    rows.append((7, "2020-2021", _t(1, month=10), 1, 20, None, None))
    f = build_features(_frame(rows), _t(1, month=10), [7]).iloc[0]
    # Last 5, most recent first: D, W, W, L, D -> points 1, 3, 3, 0, 1, weights 5..1.
    assert f["home_form_points5"] == pytest.approx((5 * 1 + 4 * 3 + 3 * 3 + 2 * 0 + 1) / 15)
    assert f["home_gf5"] == pytest.approx((1 + 0 + 3 + 2 + 0) / 5)
    assert f["home_ga5"] == pytest.approx((1 + 1 + 1 + 1 + 0) / 5)
    assert np.isnan(f["home_gf10"])  # only 6 matches: missing, not guessed
    assert f["home_n_hist"] == 6
    last = _t(1) + timedelta(days=35)
    assert f["home_rest_days"] == pytest.approx((_t(1, month=10) - last).days)
    assert np.isnan(f["away_form_points5"]) and f["away_n_hist"] == 0


def test_rest_days_missing_across_seasons():
    m = two_season_league()
    first_2021 = m[m["season"] == "2021-2022"].iloc[0]
    f = build_features(m, first_2021["kickoff_utc"], [first_2021["match_id"]]).iloc[0]
    assert np.isnan(f["home_rest_days"]) and np.isnan(f["away_rest_days"])


# --- build_features ------------------------------------------------------------------


def test_build_features_shape_and_cutoff():
    m = two_season_league()
    ids = m["match_id"].iloc[[5, 30, 55]].tolist()
    as_of = datetime(2030, 1, 1, tzinfo=UTC)
    f = build_features(m, as_of, ids)
    assert f["match_id"].tolist() == ids
    # The effective cutoff never goes past kick-off.
    assert (f["cutoff_utc"] == f["kickoff_utc"]).all()
    assert {"elo_home", "elo_away", "elo_diff", "home_form_points5", "away_rest_days"} <= set(f)
    assert (f["elo_diff"] == f["elo_home"] + 60 - f["elo_away"]).all()


def test_build_features_rejects_naive_as_of_and_unknown_ids():
    m = two_season_league()
    with pytest.raises(ValueError, match="Naive"):
        build_features(m, datetime(2021, 1, 1), [1])  # noqa: DTZ001
    with pytest.raises(KeyError):
        build_features(m, datetime(2021, 1, 1, tzinfo=UTC), [99999])


def test_per_match_as_of_equals_individual_calls():
    m = two_season_league()
    rng = np.random.default_rng(3)
    picks = rng.choice(m["match_id"].to_numpy(), size=8, replace=False)
    as_of = {
        int(i): m.loc[m["match_id"] == i, "kickoff_utc"].iloc[0]
        - timedelta(hours=int(rng.integers(0, 200)))
        for i in picks
    }
    together = build_features_at(m, as_of).set_index("match_id")
    for match_id, when in as_of.items():
        alone = build_features(m, when, [match_id]).set_index("match_id")
        pd.testing.assert_frame_equal(together.loc[[match_id]], alone, check_dtype=False)


def test_build_features_from_database_matches_dataframe(tmp_path):
    from src.db import Match, Team, create_schema, get_engine, session_scope

    m = make_league({2020: [1, 2, 3, 4]}, league="E0", seed=5)
    engine = get_engine("sqlite://")
    create_schema(engine)
    with session_scope(engine) as s:
        s.add_all(Team(id=t, name=f"Equipe {t}") for t in (1, 2, 3, 4))
        s.flush()
        for r in m.itertuples():
            s.add(
                Match(id=r.match_id, league=r.league, season=r.season,
                      kickoff_utc=r.kickoff_utc.to_pydatetime(), home_team_id=r.home_team_id,
                      away_team_id=r.away_team_id, home_goals=int(r.home_goals),
                      away_goals=int(r.away_goals), status="FINISHED")
            )  # fmt: skip
    pd.testing.assert_frame_equal(load_matches(engine), m, check_dtype=False)
    as_of = datetime(2020, 10, 1, tzinfo=UTC)
    pd.testing.assert_frame_equal(
        build_features(engine, as_of, m["match_id"].tolist()),
        build_features(m, as_of, m["match_id"].tolist()),
        check_dtype=False,
    )


# --- Anti-leak (mandatory) -------------------------------------------------------------


@pytest.mark.parametrize("position", [0.3, 0.55, 0.8])
def test_changing_a_result_never_changes_earlier_matches(position):
    m = two_season_league()
    target = m.iloc[int(len(m) * position)]
    changed = m.copy()
    original = (target["home_goals"], target["away_goals"])
    new_score = (7, 0) if original != (7, 0) else (0, 7)
    changed.loc[changed["match_id"] == target["match_id"], ["home_goals", "away_goals"]] = new_score

    # Maximum information: each match sees everything known at its kick-off.
    as_of = {int(r.match_id): r.kickoff_utc for r in m.itertuples()}
    before = build_features_at(m, as_of).set_index("match_id")
    after = build_features_at(changed, as_of).set_index("match_id")
    columns = _feature_columns(before)

    kickoffs = m.set_index("match_id")["kickoff_utc"]
    earlier = kickoffs.index[kickoffs < target["kickoff_utc"]]
    assert len(earlier) > 0
    pd.testing.assert_frame_equal(before.loc[earlier, columns], after.loc[earlier, columns])

    # Matches starting before the result is known (same afternoon) are unaffected too.
    known_at = target["kickoff_utc"] + timedelta(hours=3)
    not_yet_known = kickoffs.index[kickoffs < known_at]
    pd.testing.assert_frame_equal(
        before.loc[not_yet_known, columns], after.loc[not_yet_known, columns]
    )

    # Sanity: the test can detect a change (later matches do move).
    later = kickoffs.index[kickoffs >= known_at]
    assert not before.loc[later, columns].equals(after.loc[later, columns])


def test_as_of_before_result_hides_it_for_every_match():
    m = two_season_league()
    target = m.iloc[len(m) // 2]
    changed = m.copy()
    changed.loc[changed["match_id"] == target["match_id"], ["home_goals", "away_goals"]] = (9, 9)
    as_of = target["kickoff_utc"] + timedelta(hours=2, minutes=59)  # result not yet known
    ids = m["match_id"].tolist()
    pd.testing.assert_frame_equal(
        build_features(m, as_of, ids), build_features(changed, as_of, ids)
    )


def test_load_matches_with_stats_keeps_missing_values_missing():
    from src.db import Match, MatchStats, Team, create_schema, get_engine, session_scope

    m = make_league({2020: [1, 2, 3, 4]}, league="E0", seed=5)
    engine = get_engine("sqlite://")
    create_schema(engine)
    with session_scope(engine) as s:
        s.add_all(Team(id=t, name=f"Equipe {t}") for t in (1, 2, 3, 4))
        s.flush()
        for r in m.itertuples():
            s.add(
                Match(id=r.match_id, league=r.league, season=r.season,
                      kickoff_utc=r.kickoff_utc.to_pydatetime(), home_team_id=r.home_team_id,
                      away_team_id=r.away_team_id, home_goals=int(r.home_goals),
                      away_goals=int(r.away_goals), status="FINISHED")
            )  # fmt: skip
        first, second = m["match_id"].iloc[:2]
        s.add(MatchStats(match_id=int(first), source="test", shots_on_target_home=5,
                         shots_on_target_away=2, xg_home=1.4))  # fmt: skip
        s.add(MatchStats(match_id=int(second), source="test", shots_home=10))
    plain = load_matches(engine)
    assert list(plain.columns) == MATCH_COLUMNS
    full = load_matches(engine, with_stats=True)
    assert list(full.columns) == MATCH_COLUMNS + STATS_COLUMNS
    pd.testing.assert_frame_equal(full[MATCH_COLUMNS], plain)
    row = full.set_index("match_id")
    assert row.loc[first, "shots_on_target_home"] == 5
    assert np.isnan(row.loc[first, "xg_away"])
    assert row.loc[second, STATS_COLUMNS].isna().all()  # stats row without these values
    assert row[STATS_COLUMNS].iloc[2:].isna().all().all()  # no stats row at all
