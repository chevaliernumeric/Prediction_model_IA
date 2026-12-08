"""Tests for src.backtest: schedule, walk-forward (anti-leak), calibration,
metrics, market odds, paper-betting simulation, final-test bookkeeping and
the HTML report. All leagues and odds are fictitious."""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.backtest.betting_sim import (
    PLACED,
    SKIP_DAY,
    SKIP_STOP,
    SKIP_WEEK,
    candidate_bets,
    max_drawdown,
    simulate,
)
from src.backtest.calibration import IsotonicCalibrator, calibrate_by_season, market_outcomes
from src.backtest.final_test import (
    get_view,
    held_out_start,
    params_fingerprint,
    register_view,
)
from src.backtest.metrics import calibration_curve, expected_calibration_error
from src.backtest.odds import load_odds, market_table
from src.backtest.walk_forward import (
    DixonColesForecaster,
    EloForecaster,
    Schedule,
    season_bounds,
    walk_forward,
)
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.features.build import FeatureParams
from src.models.dixon_coles import DixonColesParams
from tests.synthetic import backtest_engine, make_league, two_season_league

SETTINGS = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


# --- Schedule ---------------------------------------------------------------------------


def test_snapshot_before():
    kickoffs = pd.Series(
        [
            ts("2024-08-17 14:00"),  # Saturday -> Friday 12:00
            ts("2024-08-20 18:45"),  # Tuesday evening -> same Tuesday 12:00
            ts("2024-08-20 12:30"),  # Tuesday, < 1 h after the snapshot -> Friday before
            ts("2024-08-19 19:00"),  # Monday -> Friday before
            ts("2024-08-23 19:00"),  # Friday evening -> same Friday 12:00
        ]
    )
    got = Schedule().snapshot_before(kickoffs)
    expected = [ts("2024-08-16 12:00"), ts("2024-08-20 12:00"), ts("2024-08-16 12:00"),
                ts("2024-08-16 12:00"), ts("2024-08-23 12:00")]  # fmt: skip
    assert list(got) == expected
    assert (kickoffs - got >= pd.Timedelta(hours=1)).all()


def test_weekly_refit_uses_fridays_only():
    schedule = Schedule.from_settings({**SETTINGS.backtest, "refit": "weekly"})
    got = schedule.snapshot_before(pd.Series([ts("2024-08-21 19:00")]))  # Wednesday
    assert got.iloc[0] == ts("2024-08-16 12:00")
    with pytest.raises(ValueError):
        Schedule.from_settings({**SETTINGS.backtest, "refit": "daily"})


def test_season_bounds():
    start, end = season_bounds(2023)
    assert start == datetime(2023, 7, 1, tzinfo=UTC)
    assert end == datetime(2024, 7, 1, tzinfo=UTC)


# --- Walk-forward -----------------------------------------------------------------------


class SpyModel:
    """Records every fit and the matches predicted after it."""

    name, version = "spy", "spy-0"

    def __init__(self):
        self.calls: list[tuple[datetime, list[pd.Timestamp]]] = []

    def fit(self, as_of):
        self.calls.append((as_of, []))

    def predict(self, targets):
        self.calls[-1][1].extend(targets["kickoff_utc"])
        return pd.DataFrame(1 / 3, index=targets.index, columns=["p_home", "p_draw", "p_away"])


def test_walk_forward_fits_before_each_journee():
    m = two_season_league()
    spy = SpyModel()
    start, end = datetime(2020, 7, 1, tzinfo=UTC), datetime(2022, 7, 1, tzinfo=UTC)
    out = walk_forward(spy, m, start, end, Schedule())
    assert len(out) == len(m)
    fits = [c[0] for c in spy.calls]
    assert fits == sorted(fits) and len(set(fits)) == len(fits)
    for as_of, kickoffs in spy.calls:
        assert all(k - pd.Timestamp(as_of) >= pd.Timedelta(hours=1) for k in kickoffs)
    assert set(out["model_version"]) == {"spy-0"}
    assert out["computed_at"].notna().all()


def _dc_predictions(matches):
    model = DixonColesForecaster(matches, DixonColesParams(), "dc-test")
    start = datetime(2021, 7, 1, tzinfo=UTC)
    return walk_forward(model, matches, start, start + timedelta(days=365), Schedule())


def test_walk_forward_dixon_coles_ignores_later_results():
    m = two_season_league()
    before = _dc_predictions(m)
    assert before["p_home"].notna().all()
    cut = ts("2021-09-01")
    changed = m.copy()
    changed.loc[changed["kickoff_utc"] >= cut, ["home_goals", "away_goals"]] = (7, 0)
    after = _dc_predictions(changed)
    early = before["as_of_utc"] < cut
    late = before["as_of_utc"] > cut + pd.Timedelta(days=7)
    assert early.sum() >= 9 and late.sum() >= 9
    cols = ["p_home", "p_draw", "p_away", "p_over25"]
    np.testing.assert_array_equal(after.loc[early, cols], before.loc[early, cols])
    assert not np.allclose(after.loc[late, cols], before.loc[late, cols])


def test_walk_forward_elo_ignores_later_results():
    m = make_league({y: [1, 2, 3, 4, 5, 6] for y in (2019, 2020, 2021)}, seed=5)

    def run(matches):
        model = EloForecaster(matches, FeatureParams(), "elo-test", 2020, Schedule(),
                              min_train_rows=20)  # fmt: skip
        start = datetime(2020, 7, 1, tzinfo=UTC)
        return walk_forward(model, matches, start, start + timedelta(days=730), Schedule())

    before = run(m)
    assert before["p_home"].notna().sum() > 30
    assert before["p_over25"].isna().all()  # Elo has no goals market: left missing
    cut = ts("2021-09-01")
    changed = m.copy()
    changed.loc[changed["kickoff_utc"] >= cut, ["home_goals", "away_goals"]] = (0, 6)
    after = run(changed)
    early = before["as_of_utc"] < cut
    cols = ["p_home", "p_draw", "p_away"]
    np.testing.assert_array_equal(after.loc[early, cols], before.loc[early, cols])
    assert not np.allclose(after.loc[~early, cols], before.loc[~early, cols], equal_nan=True)


# --- Metrics ----------------------------------------------------------------------------


def test_calibration_curve_by_hand():
    probs = np.array([[0.05, 0.15, 0.8], [0.8, 0.15, 0.05]])
    y = np.array([2, 1])
    rows = {r["bin_low"]: r for r in calibration_curve(probs, y)}
    assert rows[0.0]["n"] == 2 and rows[0.0]["observed"] == 0.0
    assert rows[0.1]["n"] == 2 and rows[0.1]["observed"] == 0.5
    assert rows[0.8]["n"] == 2 and rows[0.8]["mean_predicted"] == pytest.approx(0.8)
    assert rows[0.8]["observed"] == 0.5
    # ECE = (2*0.05 + 2*0.35 + 2*0.3) / 6
    assert expected_calibration_error(probs, y) == pytest.approx((0.1 + 0.7 + 0.6) / 6)


def test_probability_one_falls_in_last_bin():
    rows = calibration_curve(np.array([[1.0, 0.0]]), np.array([0]))
    assert [r["bin_low"] for r in rows] == [0.0, 0.9]


# --- Calibration ------------------------------------------------------------------------


def test_isotonic_calibrator_outputs_distributions():
    rng = np.random.default_rng(0)
    raw = rng.dirichlet([2, 1, 1.5], 600)
    y = np.array([rng.choice(3, p=p) for p in raw])
    out = IsotonicCalibrator(3).fit(raw, y).transform(raw)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    assert (out > 0).all()
    two = IsotonicCalibrator(2).fit(raw[:, :2] / raw[:, :2].sum(1, keepdims=True), y == 1)
    out2 = two.transform(np.array([[0.3, 0.7], [0.9, 0.1]]))
    np.testing.assert_allclose(out2.sum(axis=1), 1.0)


def _fake_predictions(seasons, n, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for season in seasons:
        p = rng.dirichlet([3, 2, 2], n)
        hg, ag = rng.integers(0, 4, n), rng.integers(0, 4, n)
        over = rng.uniform(0.3, 0.7, n)
        rows.append(pd.DataFrame({"season": season, "home_goals": hg, "away_goals": ag,
                                  "p_home": p[:, 0], "p_draw": p[:, 1], "p_away": p[:, 2],
                                  "p_over25": over, "p_under25": 1 - over}))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def test_calibration_uses_only_earlier_seasons():
    pred = _fake_predictions(["2021-2022", "2022-2023", "2023-2024"], 600)
    cal = calibrate_by_season(pred, min_predictions=500)
    first = cal["season"] == "2021-2022"
    assert cal.loc[first, "cal_p_home"].isna().all()  # nothing earlier: uncalibrated
    assert (cal.loc[first, "cal_1x2_n"] == 0).all()
    assert (cal.loc[cal["season"] == "2022-2023", "cal_1x2_n"] == 600).all()
    assert (cal.loc[cal["season"] == "2023-2024", "cal_ou25_n"] == 1200).all()

    # Changing the results of 2022/23 must not change its own calibration...
    changed = pred.copy()
    mid = changed["season"] == "2022-2023"
    changed.loc[mid, ["home_goals", "away_goals"]] = (5, 0)
    cal2 = calibrate_by_season(changed, min_predictions=500)
    cols = ["cal_p_home", "cal_p_draw", "cal_p_away", "cal_p_over25"]
    np.testing.assert_array_equal(cal2.loc[mid, cols], cal.loc[mid, cols])
    # ...but does change the calibration of the next season.
    last = cal["season"] == "2023-2024"
    assert not np.allclose(cal2.loc[last, cols], cal.loc[last, cols])


def test_calibration_needs_minimum_predictions():
    pred = _fake_predictions(["2021-2022", "2022-2023"], 400)
    cal = calibrate_by_season(pred, min_predictions=500)
    assert cal["cal_p_home"].isna().all() and (cal["cal_1x2_n"] == 0).all()


def test_market_outcomes_unknown_result():
    pred = pd.DataFrame({"home_goals": [2, 1, None], "away_goals": [1, 1, None]})
    assert list(market_outcomes(pred, "1x2")) == [0, 1, -1]
    assert list(market_outcomes(pred, "ou25")) == [0, 1, -1]


# --- Market odds ------------------------------------------------------------------------


def _odds_rows(match_id, bookmaker, closing, prices):
    sel = [("1X2", "H"), ("1X2", "D"), ("1X2", "A"), ("OU25", "OVER"), ("OU25", "UNDER")]
    return [
        {"match_id": match_id, "bookmaker": bookmaker, "market": m, "selection": s,
         "price": p, "is_closing": closing}
        for (m, s), p in zip(sel, prices, strict=True) if p is not None
    ]  # fmt: skip


def test_market_table_by_hand():
    odds = pd.DataFrame(
        _odds_rows(1, "B365", False, [2.0, 3.5, 4.0, 1.9, 1.9])
        + _odds_rows(1, "PS", False, [2.1, 3.4, 3.9, 2.0, 1.85])
        + _odds_rows(1, "Max", False, [2.5, 3.9, 4.5, 2.2, 2.1])
        + _odds_rows(1, "Avg", False, [2.0, 3.4, 3.8, 1.9, 1.9])
        + _odds_rows(1, "Avg", True, [1.9, 3.5, 4.2, 1.8, 2.0])
        + _odds_rows(2, "Avg", True, [2.5, 3.2, 3.0, 2.0, 1.8])
        + _odds_rows(2, "PS", True, [2.6, 3.3, 3.1, None, None])
    )
    t = market_table(odds, [1, 2, 3]).set_index("match_id")
    assert t.loc[1, "best_h"] == 2.1 and t.loc[1, "best_h_bookmaker"] == "PS"  # Max excluded
    assert t.loc[1, "best_d"] == 3.5 and t.loc[1, "best_d_bookmaker"] == "B365"
    inv = np.array([1 / 2.0, 1 / 3.4, 1 / 3.8])
    assert t.loc[1, "pre_p_h"] == pytest.approx(inv[0] / inv.sum())
    inv_c = np.array([1 / 1.9, 1 / 3.5, 1 / 4.2])
    assert t.loc[1, "close_p_h"] == pytest.approx(inv_c[0] / inv_c.sum())
    # No PS closing for match 1 -> Avg closing is the CLV reference.
    assert t.loc[1, "ref_1x2_bookmaker"] == "Avg"
    assert t.loc[1, "ref_p_h"] == pytest.approx(t.loc[1, "close_p_h"])
    # Match 2: PS 1X2 complete -> PS; PS has no OU -> Avg for OU.
    assert t.loc[2, "ref_1x2_bookmaker"] == "PS" and t.loc[2, "ref_ou25_bookmaker"] == "Avg"
    assert np.isnan(t.loc[2, "best_h"])  # no pre-closing price: missing, not guessed
    assert t.loc[3].drop(["ref_1x2_bookmaker", "ref_ou25_bookmaker"]).isna().all()


def test_load_odds_reads_football_data_only(engine):
    from src.db import Match, Odds, Team, session_scope

    with session_scope(engine) as s:
        s.add_all([Team(id=1, name="A"), Team(id=2, name="B")])
        s.flush()
        s.add(Match(id=1, league="E0", season="2024-2025",
                    kickoff_utc=datetime(2024, 8, 17, 14, tzinfo=UTC), home_team_id=1,
                    away_team_id=2, status="SCHEDULED"))  # fmt: skip
        s.flush()
        for source in ("football_data", "odds_api"):
            s.add(Odds(match_id=1, source=source, bookmaker="PS", market="1X2", selection="H",
                       price=2.0, is_closing=False))  # fmt: skip
    odds = load_odds(engine, [1])
    assert len(odds) == 1 and odds.iloc[0]["bookmaker"] == "PS"


# --- Paper betting ----------------------------------------------------------------------


BETTING = dataclasses.replace(SETTINGS.betting)


def _bets(rows):
    """Candidate rows: (kickoff, edge, price, won, clv)."""
    out = []
    for i, (kickoff, edge, price, won, clv) in enumerate(rows):
        k = ts(kickoff)
        out.append({
            "match_id": i + 1, "league": "E0", "season": "2024-2025", "kickoff_utc": k,
            "placed_at": k - pd.Timedelta(hours=26), "home_goals": 2 if won else 0,
            "away_goals": 0 if won else 1, "market": "1X2", "selection": "H",
            "p_model": (1 + edge) / price, "p_source": "raw", "price": price,
            "bookmaker": "B365", "p_ref_close": (1 + clv) / price, "edge": edge, "clv": clv,
        })  # fmt: skip
    return pd.DataFrame(out)


def test_flat_simulation_by_hand():
    cands = _bets([("2024-08-17 14:00", 0.10, 2.0, True, 0.05),
                   ("2024-08-24 14:00", 0.08, 2.4, False, -0.02)])  # fmt: skip
    res = simulate(cands, BETTING, "flat")
    s = res.summary
    assert s["n_bets"] == 2 and s["staked"] == pytest.approx(2.0)
    assert s["profit"] == pytest.approx(1.0 - 1.0)
    assert s["roi"] == pytest.approx(0.0)
    assert s["final_bankroll"] == pytest.approx(100.0)
    assert s["mean_clv"] == pytest.approx(0.015) and s["share_clv_positive"] == 0.5
    assert s["max_drawdown"] == pytest.approx(1 / 101)
    assert list(res.curve["bankroll"]) == pytest.approx([100, 101, 100])


def test_kelly_stake_is_quarter_kelly_capped():
    # Full Kelly = edge / (price - 1). 0.05/1.5 = 3.33 % -> quarter 0.83 %.
    small = simulate(_bets([("2024-08-17 14:00", 0.05, 2.5, True, 0.0)]), BETTING, "kelly")
    assert small.bets.loc[0, "stake"] == pytest.approx(100 * 0.25 * 0.05 / 1.5)
    # 0.3/1.0 = 30 % -> quarter 7.5 % -> capped at 2 %.
    big = simulate(_bets([("2024-08-17 14:00", 0.30, 2.0, True, 0.0)]), BETTING, "kelly")
    assert big.bets.loc[0, "stake"] == pytest.approx(2.0)


def test_daily_cap_drops_lowest_edges():
    rows = [("2024-08-17 14:00", 0.05 + i / 100, 2.0, True, 0.0) for i in range(7)]
    res = simulate(_bets(rows), BETTING, "flat")
    placed = res.bets[res.bets["status"] == PLACED]
    assert len(placed) == 5  # 5 % of 100 with 1-unit stakes
    skipped = res.bets[res.bets["status"] == SKIP_DAY]
    assert set(skipped["edge"].round(2)) == {0.05, 0.06}


def test_weekly_cap():
    days = ["2024-08-12", "2024-08-13", "2024-08-14", "2024-08-15", "2024-08-16"]
    # Winning bets: the cap follows the current bankroll (10.3 to 10.6 here) -> 10 bets.
    rows = [(f"{d} 19:00", 0.05 + j / 100, 2.0, True, 0.0) for d in days for j in range(3)]
    res = simulate(_bets(rows), dataclasses.replace(BETTING, max_daily_loss=0.5), "flat")
    assert (res.bets["status"] == PLACED).sum() == 10
    assert (res.bets["status"] == SKIP_WEEK).sum() == 5


def test_stop_loss_halts_betting():
    betting = dataclasses.replace(BETTING, flat_stake_fraction=0.05, max_daily_loss=1.0,
                                  max_weekly_loss=1.0)  # fmt: skip
    start = ts("2024-08-01 14:00")
    rows = [(str(start + pd.Timedelta(days=2 * i)), 0.1, 2.0, False, 0.0) for i in range(8)]
    res = simulate(_bets(rows), betting, "flat")
    # 4 losses of 5 -> bankroll 80 = stop level: every later bet is skipped.
    assert (res.bets["status"] == PLACED).sum() == 4
    assert (res.bets["status"] == SKIP_STOP).sum() == 4
    assert res.summary["final_bankroll"] == pytest.approx(80)
    assert res.summary["stopped_at"] is not None


def test_missing_result_returns_stake():
    cands = _bets([("2024-08-17 14:00", 0.10, 2.0, True, 0.0)])
    cands[["home_goals", "away_goals"]] = np.nan
    res = simulate(cands, BETTING, "flat")
    assert res.bets.loc[0, "status"] == "result_missing"
    assert res.summary["n_bets"] == 0 and res.summary["final_bankroll"] == 100


def test_max_drawdown():
    assert max_drawdown([100, 120, 90, 130, 117]) == pytest.approx(0.25)
    assert max_drawdown([100, 101, 102]) == 0.0


def test_candidate_bets_selection():
    k = ts("2024-08-17 14:00")
    data = pd.DataFrame({
        "match_id": [1, 2], "league": "E0", "season": "2024-2025", "kickoff_utc": k,
        "as_of_utc": k - pd.Timedelta(hours=26), "home_goals": [1, 0], "away_goals": [0, 0],
        "p_home": [0.55, 0.30], "p_draw": [0.25, 0.30], "p_away": [0.20, 0.40],
        "cal_p_home": [np.nan, 0.50], "cal_p_draw": [np.nan, 0.30], "cal_p_away": [np.nan, 0.20],
        "p_over25": [0.6, 0.5], "p_under25": [0.4, 0.5],
        "best_h": [2.0, 2.2], "best_d": [4.4, 3.0], "best_a": [6.0, 3.0],
        "best_over": [1.5, 2.6], "best_under": [2.4, 1.6],
        "best_h_bookmaker": "B365", "best_d_bookmaker": "PS", "best_a_bookmaker": "PS",
        "best_over_bookmaker": "PS", "best_under_bookmaker": "PS",
        "ref_p_h": [0.5, 0.45], "ref_p_d": 0.25, "ref_p_a": 0.25, "ref_p_over": 0.5,
        "ref_p_under": 0.5,
    })  # fmt: skip
    c = candidate_bets(data, BETTING).set_index(["match_id", "market"])
    # Match 1, 1X2: home edge 0.10 (draw 0.10 at 4.40 and away 0.20 at 6.00 are outside
    # the odds range) -> home. OU: over at 1.50 edge -0.10, under 0.4*2.4-1 < 0 -> none.
    assert c.loc[(1, "1X2"), "selection"] == "H"
    assert c.loc[(1, "1X2"), "edge"] == pytest.approx(0.10)
    assert c.loc[(1, "1X2"), "clv"] == pytest.approx(0.0)
    assert (1, "OU25") not in c.index
    # Match 2 uses calibrated 1X2 probabilities: home 0.5*2.2-1 = 0.10 (raw would be < 0).
    assert c.loc[(2, "1X2"), "p_source"] == "calibrated"
    assert c.loc[(2, "1X2"), "edge"] == pytest.approx(0.10)
    # Match 2, OU: over has edge 0.30 but 2.60 > max_odds; under has a negative edge.
    assert (2, "OU25") not in c.index


def test_candidate_bets_respect_odds_range():
    k = ts("2024-08-17 14:00")
    data = pd.DataFrame({
        "match_id": [1], "league": "E0", "season": "2024-2025", "kickoff_utc": k,
        "as_of_utc": k - pd.Timedelta(hours=26), "home_goals": [1], "away_goals": [0],
        "p_home": [0.5], "p_draw": [0.3], "p_away": [0.2], "best_h": [2.6], "best_d": [1.4],
        "best_a": [2.0], "best_h_bookmaker": "B365", "best_d_bookmaker": "PS",
        "best_a_bookmaker": "PS",
    })  # fmt: skip
    assert candidate_bets(data, BETTING).empty  # 2.6 > max_odds, 1.4 < min_odds, away < 0


# --- Final test bookkeeping -------------------------------------------------------------


def test_held_out_season():
    assert held_out_start(date(2026, 12, 4)) == 2025
    assert held_out_start(date(2027, 3, 1)) == 2025


def test_register_view_keeps_first_date(engine):
    first = datetime(2026, 12, 4, 10, tzinfo=UTC)
    params = {"models": {"xi": 0.004}}
    s1 = register_view(engine, 2025, "dixon_coles", params, now=first)
    assert s1.first_view_now and not s1.params_changed
    s2 = register_view(engine, 2025, "dixon_coles", params, now=first + timedelta(days=3))
    assert not s2.first_view_now and s2.first_viewed_at == first and not s2.params_changed
    s3 = register_view(engine, 2025, "dixon_coles", {"models": {"xi": 0.005}})
    assert s3.params_changed and s3.first_viewed_at == first
    assert get_view(engine, 2025, "dixon_coles").first_viewed_at == first
    assert get_view(engine, 2025, "elo") is None
    assert params_fingerprint(params)[0] == params_fingerprint({"models": {"xi": 0.004}})[0]


# --- Pipeline and report ----------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "backtest.sqlite"
    engine = backtest_engine([2022, 2023, 2024, 2025], n_teams=8, url=f"sqlite:///{path}")
    engine.dispose()
    return f"sqlite:///{path}"


def test_run_backtest_keeps_final_season_apart(synthetic_db):
    from src.backtest.pipeline import run_backtest
    from src.db import get_engine

    engine = get_engine(synthetic_db)
    start = datetime(2023, 8, 1, tzinfo=UTC)
    settings = dataclasses.replace(
        SETTINGS, backtest={**SETTINGS.backtest, "calibration": {"enabled": True,
                                                                 "min_predictions": 50}}
    )  # fmt: skip
    res = run_backtest(engine, settings, "dixon_coles", start, 2025, ["E0"])
    assert res.validation_seasons == ["2023-2024", "2024-2025"]
    assert set(res.pred["season"]) == {"2023-2024", "2024-2025"}
    assert res.final_pred is None and not res.final_sims
    assert res.calibration_n["2023-2024"]["1x2"] == 0
    assert res.calibration_n["2024-2025"]["1x2"] == 56
    pooled = res.scores[(res.scores["group"] == "validation") & (res.scores["market"] == "1x2")]
    assert (pooled["n"] == pooled["n"].iloc[0]).all()  # every source scored on the same matches
    assert len(res.criteria) == 4
    for col in ("model_version", "computed_at", "as_of_utc", "best_h", "pre_p_h", "close_p_h"):
        assert res.pred[col].notna().all(), col

    final = run_backtest(engine, settings, "dixon_coles", start, 2025, ["E0"], final_test=True)
    assert set(final.final_pred["season"]) == {"2025-2026"}
    assert set(final.pred["season"]) == {"2023-2024", "2024-2025"}
    pd.testing.assert_frame_equal(final.scores, res.scores)  # validation unaffected
    engine.dispose()


def test_report_cli(synthetic_db, tmp_path, monkeypatch):
    from src.backtest import report
    from src.db import get_engine

    monkeypatch.setattr(report, "held_out_start", lambda today: 2025)
    args = ["--model", "dixon_coles", "--from", "2023-08-01", "--leagues", "E0",
            "--db-url", synthetic_db, "--output-dir", str(tmp_path)]  # fmt: skip
    assert report.main(args) == 0
    page = (tmp_path / "backtest_dixon_coles_2023-08-01.html").read_text(encoding="utf-8")
    assert "Critères de passage" in page and "Jamais consulté" in page
    assert "data:image/png;base64" in page
    assert (tmp_path / "backtests" / "dixon_coles_2023-08-01_bets_kelly.csv").exists()
    from src.betting.filters import load_bins

    version = SETTINGS.models["dixon_coles"]["version"]
    bins, reason = load_bins(tmp_path / "backtests", "dixon_coles", version)
    assert reason == "" and set(bins.markets) == {"1X2", "OU25"}
    assert bins.meta["seasons"] == ["2023-2024", "2024-2025"]  # never the final test
    assert "Tranches utilisables" in page

    assert report.main([*args, "--final-test"]) == 0
    page = (tmp_path / "backtest_dixon_coles_2023-08-01.html").read_text(encoding="utf-8")
    assert "Date de première consultation" in page and "(maintenant)" in page
    assert (tmp_path / "backtests" / "dixon_coles_2023-08-01_final_test_bets_flat.csv").exists()

    engine = get_engine(synthetic_db)
    first = get_view(engine, 2025, "dixon_coles").first_viewed_at
    engine.dispose()
    assert report.main([*args, "--final-test"]) == 0
    page = (tmp_path / "backtest_dixon_coles_2023-08-01.html").read_text(encoding="utf-8")
    assert "(maintenant)" not in page and f"{first:%d/%m/%Y}" in page


def test_go_live_criteria_ignore_markets_the_model_does_not_predict():
    from src.backtest.betting_sim import simulate
    from src.backtest.pipeline import go_live_criteria

    rows = []
    for market, ll_model, ece in (("1x2", 0.965, 0.01), ("ou25", np.nan, np.nan)):
        for source, ll in (("model_used", ll_model), ("preclosing", 0.962)):
            row_ece = ece if source == "model_used" else 0.01
            rows.append(
                {"group": "validation", "market": market, "source": source,
                 "log_loss": ll, "ece": row_ece}
            )  # fmt: skip
    win = _bets([("2024-08-17 14:00", 0.1, 2.0, True, 0.01)])
    sims = {(s, "flat"): simulate(win, BETTING, "flat") for s in ("A", "B", "continu")}
    crit = go_live_criteria(
        pd.DataFrame(rows), sims, ["A", "B"], SETTINGS.backtest["go_live_criteria"]
    )
    assert [c.passed for c in crit] == [True, True, True, True]
    assert "OU25" not in crit[1].measure


def test_logistic_calibration_fixes_overconfidence():
    from src.backtest.calibration import LogisticCalibrator

    rng = np.random.default_rng(1)
    true = rng.dirichlet([4, 3, 3], 3000)
    y = np.array([rng.choice(3, p=p) for p in true])
    sharp = true**2 / (true**2).sum(axis=1, keepdims=True)  # overconfident forecasts
    cal = LogisticCalibrator(3).fit(sharp[:2000], y[:2000]).transform(sharp[2000:])
    np.testing.assert_allclose(cal.sum(axis=1), 1.0)
    assert cal.min() > 0.01  # smooth: no 0/1 steps
    from src.backtest.metrics import log_loss

    assert log_loss(cal, y[2000:]) < log_loss(sharp[2000:], y[2000:])
    two = LogisticCalibrator(2).fit(np.c_[true[:, 0], 1 - true[:, 0]], (y != 0).astype(int))
    np.testing.assert_allclose(two.transform(np.array([[0.3, 0.7]])).sum(axis=1), 1.0)


def test_calibration_method_choice():
    pred = _fake_predictions(["2021-2022", "2022-2023"], 600)
    iso = calibrate_by_season(pred, 500, method="isotonic")
    logi = calibrate_by_season(pred, 500, method="logistic")
    late = pred["season"] == "2022-2023"
    assert iso.loc[late, "cal_p_home"].notna().all() and logi.loc[late, "cal_p_home"].notna().all()
    assert not np.allclose(iso.loc[late, "cal_p_home"], logi.loc[late, "cal_p_home"])
    with pytest.raises(ValueError):
        calibrate_by_season(pred, 500, method="platt")


def test_season_bins_use_earlier_seasons_only():
    from src.backtest.pipeline import add_used_probabilities, season_bins

    pred = add_used_probabilities(
        calibrate_by_season(_fake_predictions(["2021-2022", "2022-2023", "2023-2024"], 600))
    )
    bins = season_bins(pred, "v")
    assert bins["2021-2022"] is None  # nothing earlier: no bets that season
    n_2022 = sum(b.n for b in bins["2022-2023"].markets["1X2"])
    assert n_2022 == 600 * 3  # one-vs-rest points of 2021/22 only
    changed = pred.copy()
    changed.loc[changed["season"] == "2023-2024", ["home_goals", "away_goals"]] = (6, 0)
    again = season_bins(changed, "v")
    assert again["2023-2024"].to_json() == bins["2023-2024"].to_json()
