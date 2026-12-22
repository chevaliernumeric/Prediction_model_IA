"""First-half goals (src/models/half_time.py): parameters, league shares (only
results known at as_of), matrices, markets and the backtest helper."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.backtest.half_time_eval import share_run
from src.models.corners import CountModel
from src.models.goal_markets import outcomes, probabilities
from src.models.half_time import (
    HT_COLUMNS,
    HT_MARKETS,
    HalfTimeParams,
    expected_goals,
    first_half_shares,
    half_time_matrix,
    share_forecast,
)

START = datetime(2021, 8, 1, 15, 0, tzinfo=UTC)


def league(n: int = 300, seed: int = 0, share_h: float = 0.45, share_a: float = 0.40,
           strong: int | None = None) -> pd.DataFrame:  # fmt: skip
    """One match a day between 10 teams; each goal falls in the first half
    with probability share_h (home) / share_a (away). Team `strong` scores
    twice as many goals."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        h, a = rng.choice(10, 2, replace=False)
        lam_h = 1.5 * (2.0 if h == strong else 1.0)
        lam_a = 1.2 * (2.0 if a == strong else 1.0)
        fh, fa = rng.poisson(lam_h), rng.poisson(lam_a)
        rows.append({"match_id": k + 1, "league": "E0", "season": "2021-2022",
                     "kickoff_utc": START + timedelta(days=k), "home_team_id": int(h) + 1,
                     "away_team_id": int(a) + 1, "home_goals": float(fh), "away_goals": float(fa),
                     "ht_goals_home": float(rng.binomial(fh, share_h)),
                     "ht_goals_away": float(rng.binomial(fa, share_a))})  # fmt: skip
    df = pd.DataFrame(rows)
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    return df


def after(df: pd.DataFrame) -> datetime:
    return (df["kickoff_utc"].max() + timedelta(days=1)).to_pydatetime()


@pytest.mark.parametrize("kwargs", [{"method": "half"}, {"xi": -1}, {"max_goals": 3}])
def test_params_validation(kwargs):
    with pytest.raises(ValueError):
        HalfTimeParams(**kwargs)


def test_params_from_settings_and_count_params():
    p = HalfTimeParams.from_settings(
        {"goals_ht": {"method": "count", "xi": 0.004, "max_goals": 8, "team_effects": False}},
        {"result_delay_hours": 3},
    )
    assert (p.method, p.xi, p.max_goals, p.team_effects) == ("count", 0.004, 8, False)
    c = p.count_params()
    assert (c.dispersion, c.xi, c.max_corners, c.team_effects) == ("poisson", 0.004, 8, False)


def test_shares_recovered():
    df = league(n=3000)
    s = first_half_shares(df, "E0", after(df), HalfTimeParams(xi=0.0))
    assert s.n_matches == 3000
    assert s.home == pytest.approx(0.45, abs=0.02)
    assert s.away == pytest.approx(0.40, abs=0.02)


def test_shares_use_only_known_results():
    """Anti-leak: results of matches finished less than result_delay_hours
    before as_of, or played after it, change nothing."""
    df = league(n=400)
    as_of = df["kickoff_utc"].iloc[300].to_pydatetime() + timedelta(hours=2)  # match 301: unknown
    params = HalfTimeParams(xi=0.002)
    reference = first_half_shares(df, "E0", as_of, params)
    assert reference.n_matches == 300
    altered = df.copy()
    late = altered.index >= 300
    altered.loc[late, ["home_goals", "ht_goals_home"]] = 9.0
    altered.loc[late, ["away_goals", "ht_goals_away"]] = 0.0
    assert first_half_shares(altered, "E0", as_of, params) == reference
    known = first_half_shares(df, "E0", as_of + timedelta(hours=2), params)
    assert known.n_matches == 301


def test_shares_need_history_and_skip_missing_half_time():
    df = league(n=150)
    df.loc[df.index < 60, "ht_goals_home"] = np.nan  # no half-time score: ignored
    with pytest.raises(ValueError):
        first_half_shares(df, "E0", after(df), HalfTimeParams())
    assert first_half_shares(df, "E0", after(df), HalfTimeParams(min_matches=50)).n_matches == 90


def test_share_forecast_and_matrix():
    full = np.zeros((11, 11))
    full[2, 1] = 0.5
    full[0, 0] = 0.5
    assert expected_goals(full) == pytest.approx((1.0, 0.5))
    lam_h, lam_a, m = share_forecast(full, type("S", (), {"home": 0.4, "away": 0.5})(), 8)
    assert (lam_h, lam_a) == pytest.approx((0.4, 0.25))
    assert m.shape == (9, 9) and m.sum() == pytest.approx(1.0)
    p = probabilities(m, HT_MARKETS)
    assert p["exp_home"] == pytest.approx(0.4, abs=1e-6)
    assert p["ht_00"] == pytest.approx(np.exp(-0.65))
    assert p["ht_home"] + p["ht_draw"] + p["ht_away"] == pytest.approx(1.0)
    assert p["ht_over_005"] + p["ht_under_005"] == pytest.approx(1.0)
    assert p["ht_home_scores"] == pytest.approx(1 - np.exp(-0.4))


def test_half_time_markets_outcomes():
    y = outcomes([0, 2, 1], [0, 1, 1], HT_MARKETS)
    assert y["ht_draw"].tolist() == [1.0, 0.0, 1.0]
    assert y["ht_home"].tolist() == [0.0, 1.0, 0.0]
    assert y["ht_over_015"].tolist() == [0.0, 1.0, 1.0]
    assert y["ht_btts"].tolist() == [0.0, 1.0, 1.0]
    assert y["ht_x2"].tolist() == [1.0, 0.0, 1.0]
    assert len({m.key for m in HT_MARKETS}) == len(HT_MARKETS)


def test_count_model_on_first_half_goals_finds_strong_team():
    df = league(n=2000, strong=3)
    model = CountModel(df, "E0", HalfTimeParams(xi=0.0).count_params(), HT_COLUMNS)
    model.fit(after(df))
    lam_strong, _ = model.lambdas(4, 1)
    lam_other, _ = model.lambdas(2, 1)
    assert lam_strong > 1.5 * lam_other
    assert half_time_matrix(0.6, 0.5).sum() == pytest.approx(1.0)


def test_share_run_uses_shares_at_fit_time():
    df = league(n=400)
    meta = df.iloc[300:310][["match_id", "league", "season", "kickoff_utc"]].copy()
    meta["fit_at_utc"] = meta["kickoff_utc"].dt.floor("D") - pd.Timedelta(days=1)
    full = np.zeros((len(meta), 11, 11))
    full[:, 1, 1] = 1.0
    out, mats = share_run(df, meta.reset_index(drop=True), full, HalfTimeParams())
    assert len(out) == len(mats) == 10
    first = first_half_shares(df, "E0", meta["fit_at_utc"].iloc[0], HalfTimeParams())
    assert out["share_home"].iloc[0] == pytest.approx(first.home)
    assert probabilities(mats[0], HT_MARKETS)["exp_home"] == pytest.approx(first.home, abs=1e-6)
    assert (out["ht_goals_home"].to_numpy() == df.iloc[300:310]["ht_goals_home"].to_numpy()).all()


# --- live forecasts ---------------------------------------------------------------------------

SHARE_CFG = {"version": "goals_ht-test", "method": "share", "xi": 0.002, "max_goals": 8}
COUNT_CFG = {**SHARE_CFG, "method": "count", "team_effects": True}


def _with_targets(n: int = 400) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = league(n=n)
    last = df["kickoff_utc"].max()
    future = df.tail(3).assign(
        match_id=[9001, 9002, 9003], home_goals=np.nan, away_goals=np.nan,
        ht_goals_home=np.nan, ht_goals_away=np.nan,
        kickoff_utc=[last + timedelta(days=k) for k in (2, 3, 4)],
    )  # fmt: skip
    return pd.concat([df, future], ignore_index=True), future


def _goal(mid, at, lam_h=1.6, lam_a=1.1, version="dixon_coles-0.2"):
    from src.models.dixon_coles import score_matrix
    from src.models.forecasts import Forecast

    return Forecast(mid, version, at, lam_h, lam_a, -0.05, score_matrix(lam_h, lam_a, -0.05))


def test_forecast_half_time_share_and_count(monkeypatch):
    from src.models import forecasts as fc
    from tests.test_goal_markets import SETTINGS as S

    matches, targets = _with_targets()
    now = after(matches.iloc[:400])
    goals = [_goal(m, now) for m in targets["match_id"]]
    monkeypatch.setitem(S.models, "goals_ht", SHARE_CFG)
    run = fc.forecast_half_time(matches, goals, targets, S, now)
    params = HalfTimeParams.from_settings(S.models, S.features)
    shares = first_half_shares(matches, "E0", now, params)
    assert not run.problems and len(run.forecasts) == 3
    f = run.forecasts[0]
    assert (f.kind, f.model_version, f.rho) == ("goals_ht", "goals_ht-test/dixon_coles-0.2", None)
    exp_h, exp_a = expected_goals(goals[0].matrix)
    assert (f.lambda_home, f.lambda_away) == pytest.approx((exp_h * shares.home,
                                                            exp_a * shares.away))  # fmt: skip
    # Results after now change nothing (shares from known matches only).
    altered = matches.copy()
    altered.loc[altered["kickoff_utc"] >= now, ["ht_goals_home", "home_goals"]] = 7.0
    again = fc.forecast_half_time(altered, goals, targets, S, now)
    np.testing.assert_allclose(again.forecasts[0].matrix, f.matrix)
    # A league without history: reported (7 h run), or silent after the anchoring.
    lonely = targets.assign(league="YY")
    assert fc.forecast_half_time(matches, goals, lonely, S, now).problems[0].startswith("YY : ")
    assert fc.half_time_from_goals(matches, goals, {9001: "YY"}, HalfTimeParams(), "v", now,
                                   report=False).problems == []  # fmt: skip
    monkeypatch.setitem(S.models, "goals_ht", COUNT_CFG)
    count = fc.forecast_half_time(matches, goals, targets, S, now)
    assert len(count.forecasts) == 3 and count.forecasts[0].model_version == "goals_ht-test"
    assert count.forecasts[0].matrix.shape == (9, 9)


def test_half_time_message_pronos_and_dashboard(engine, monkeypatch):
    from src.alerts.forecast_messages import forecast_messages
    from src.alerts.telegram_bot import handle_command
    from src.dashboard.forecasts import half_time_table
    from src.models import forecasts as fc
    from tests.test_goal_markets import NOW, SETTINGS, _add_match

    _add_match(engine, 1, NOW + timedelta(hours=10), "E0")
    goal = _goal(1, NOW)
    half = fc.Forecast(1, "goals_ht-test/dixon_coles-0.2", NOW, 0.7, 0.5, None,
                       half_time_matrix(0.7, 0.5), fc.GOALS_HT)  # fmt: skip
    fc.store(engine, [goal, half])
    found = fc.latest(engine, NOW, NOW + timedelta(hours=24), fc.GOALS_HT)
    assert [f.kind for f in found] == ["goals_ht"] and found[0].rho is None
    msg = forecast_messages(engine, SETTINGS, [goal, half])[0]
    p = probabilities(half_time_matrix(0.7, 0.5), HT_MARKETS)
    assert f"1re mi-temps : 1 {100 * p['ht_home']:.0f} % · X {100 * p['ht_draw']:.0f} %" in msg
    assert f"+0,5 {100 * p['ht_over_005']:.0f} %" in msg
    assert msg.index("Scores probables") < msg.index("1re mi-temps")
    assert "1re mi-temps" in handle_command("pronos", engine, SETTINGS, NOW)
    table = half_time_table(half.matrix, "A", "B")
    assert len(table) == len(HT_MARKETS) and "A mène à la pause" in set(table["Issue"])


def test_anchored_forecast_carries_the_first_half(engine, monkeypatch):
    from src.models import forecasts as fc
    from tests.test_market_anchor import (
        ANCHORED,
        NOW,
        SETTINGS,
        _add_match,
        _base,
        _market,
        _prices,
    )

    monkeypatch.setitem(SETTINGS.models, "goals_ht", SHARE_CFG)
    history = league(n=400)  # E0 history with half-time scores, before NOW
    history["kickoff_utc"] = history["kickoff_utc"] - (history["kickoff_utc"].max() - NOW
                                                       + timedelta(days=2))  # fmt: skip
    history["match_id"] += 1000
    monkeypatch.setattr(fc, "load_matches", lambda *a, **k: history)
    _add_match(engine, 1, NOW + timedelta(minutes=90))
    _add_match(engine, 2, NOW + timedelta(minutes=90), "UECL")
    fc.store(engine, [_base(1)])
    q, over = _market(1.8, 1.0)
    _prices(engine, 1, q, over)
    run = fc.anchor_upcoming(engine, SETTINGS, [1, 2], NOW)
    kinds = {(f.match_id, f.kind): f for f in run.forecasts}
    assert set(kinds) == {(1, "goals"), (1, "goals_ht")}  # UECL: no history, no first half
    half = kinds[(1, "goals_ht")]
    assert half.model_version == f"goals_ht-test/{ANCHORED}"
    shares = first_half_shares(history, "E0", NOW, HalfTimeParams())
    exp_h, _ = expected_goals(kinds[(1, "goals")].matrix)
    assert half.lambda_home == pytest.approx(exp_h * shares.home)

    def boom(*a, **k):
        raise RuntimeError("base indisponible")

    monkeypatch.setattr(fc, "load_matches", boom)
    again = fc.anchor_upcoming(engine, SETTINGS, [1], NOW)
    assert [f.kind for f in again.forecasts] == ["goals"]
    assert "1re mi-temps non recalculée" in again.problems[-1]
