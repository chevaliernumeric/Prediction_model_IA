"""Score matrix anchored on Pinnacle: the fit itself, the live forecasts of
the first snapshot (prices, fallbacks, message) and the backtest helpers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from jobs import tasks
from src.alerts.forecast_messages import (
    ANCHORED_MIXED,
    ANCHORED_NOTE,
    ANCHORED_TITLE,
    LINE_NOTE,
    ODDS_ONLY_NOTE,
    UNTESTED,
    forecast_messages,
)
from src.alerts.notify import Notifier
from src.backtest.market_anchor_eval import anchored_matrices, log_loss_1x2, p1x2
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.db import Match, Odds, ScoreForecast, Team, TotalLine, session_scope
from src.models import forecasts as fc
from src.models.dixon_coles import score_matrix
from src.models.goal_markets import probabilities
from src.models.market_anchor import anchor_matrix, over_probability, poisson_start

SETTINGS = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
NOW = datetime(2026, 12, 9, 13, 30, tzinfo=UTC)
ANCHORED = SETTINGS.live["forecasts"]["anchor"]["version"]
BASE = SETTINGS.models["dixon_coles"]["version"]


def _market(lam_h, lam_a, rho=-0.06):
    p = probabilities(score_matrix(lam_h, lam_a, rho))
    return np.array([p["home"], p["draw"], p["away"]]), p["over_25"]


# --- the fit ----------------------------------------------------------------------------------


def test_anchor_recovers_the_expected_goals_of_a_dixon_coles_market():
    q, over = _market(1.9, 0.8)
    res = anchor_matrix(q, over, -0.06, start=poisson_start(q, over))
    assert res.lambda_home == pytest.approx(1.9, abs=1e-3)
    assert res.lambda_away == pytest.approx(0.8, abs=1e-3)
    assert res.loss == pytest.approx(0.0, abs=1e-8)
    assert res.matrix.sum() == pytest.approx(1.0)


def test_anchor_on_1x2_alone_reproduces_the_1x2():
    q = np.array([0.30, 0.28, 0.42])
    res = anchor_matrix(q, None, -0.05)
    p = probabilities(res.matrix)
    np.testing.assert_allclose([p["home"], p["draw"], p["away"]], q, atol=2e-3)
    assert res.lambda_away > res.lambda_home


def test_anchor_moves_toward_the_market_from_any_start():
    q, over = _market(1.3, 1.3)
    a = anchor_matrix(q, over, -0.06, start=(3.0, 0.3))
    b = anchor_matrix(q, over, -0.06, start=(0.6, 2.5))
    assert a.lambda_home == pytest.approx(b.lambda_home, abs=1e-3)


@pytest.mark.parametrize(
    "q, over",
    [
        ([0.5, 0.5, 0.0], 0.5),
        ([0.5, 0.3, 0.3], 0.5),
        ([0.4, 0.3, 0.3], 1.0),
        ([np.nan, 0.5, 0.5], 0.5),
    ],
)
def test_anchor_refuses_invalid_probabilities(q, over):
    with pytest.raises(ValueError):
        anchor_matrix(q, over, 0.0)


def test_poisson_start_follows_the_market():
    home, away = poisson_start([0.6, 0.25, 0.15], 0.6)
    assert home > away and 2.5 < home + away < 3.5


def test_over_probability_refunds_and_half_stakes():
    m = score_matrix(1.6, 1.2, -0.06)
    totals = np.add.outer(np.arange(11), np.arange(11))
    p = {k: m[totals == k].sum() for k in range(21)}
    over = {x: sum(v for k, v in p.items() if k > x) for x in (2, 2.5, 3)}
    under = {x: sum(v for k, v in p.items() if k < x) for x in (2, 2.5, 3)}
    assert over_probability(m, 2.5) == pytest.approx(over[2.5])
    assert over_probability(m, 3) == pytest.approx(over[3] / (over[3] + under[3]))  # refunded
    # 2,75: the fair price brings back nothing on average (half on 2,5, half on 3).
    price = 1 / over_probability(m, 2.75)
    gain = sum(0.5 * (price * over[x] + (1 - over[x] - under[x])) for x in (2.5, 3))
    assert gain == pytest.approx(1.0)
    for bad in (2.6, 0, float("nan")):
        with pytest.raises(ValueError):
            over_probability(m, bad)


@pytest.mark.parametrize("line", [1.75, 2.0, 2.25, 2.75, 3.0, 3.5, 4.25])
def test_anchor_recovers_the_expected_goals_from_any_line(line):
    m = score_matrix(1.9, 0.8, -0.06)
    q, _ = _market(1.9, 0.8)
    over = over_probability(m, line)
    res = anchor_matrix(q, over, -0.06, start=poisson_start(q, over, line), line=line)
    assert (res.lambda_home, res.lambda_away) == pytest.approx((1.9, 0.8), abs=1e-3)


# --- live forecasts at the first snapshot -----------------------------------------------------


def _add_match(engine, mid, kickoff, league="E0"):
    home, away = 2 * mid - 1, 2 * mid
    with session_scope(engine) as s:
        for tid in (home, away):
            s.add(Team(id=tid, name=f"Equipe {tid}"))
        s.flush()
        s.add(
            Match(
                id=mid,
                league=league,
                season="2026-2027",
                kickoff_utc=kickoff,
                home_team_id=home,
                away_team_id=away,
                status="SCHEDULED",
            )
        )


def _base(mid, at=NOW - timedelta(hours=6)):
    return fc.Forecast(mid, BASE, at, 1.4, 1.1, -0.06, score_matrix(1.4, 1.1, -0.06))


def _prices(
    engine, mid, q, over=None, at=NOW - timedelta(minutes=5), margin=1.05, bookmaker="pinnacle"
):
    rows = [] if q is None else [("1X2", s, p) for s, p in zip(("H", "D", "A"), q, strict=True)]
    if over is not None:
        rows += [("OU25", "OVER", over), ("OU25", "UNDER", 1 - over)]
    with session_scope(engine) as s:
        for market, sel, p in rows:
            s.add(
                Odds(
                    match_id=mid,
                    source="odds_api",
                    bookmaker=bookmaker,
                    market=market,
                    selection=sel,
                    price=1 / (p * margin),
                    captured_at=at,
                    is_closing=False,
                )
            )


def test_anchor_upcoming_uses_recent_pinnacle_prices(engine):
    kickoff = NOW + timedelta(minutes=90)
    for mid in (1, 2, 3, 4):
        _add_match(engine, mid, kickoff, "I2" if mid == 4 else "E0")
    fc.store(engine, [_base(m) for m in (1, 2, 3, 4)])
    q, over = _market(2.0, 0.9)
    _prices(engine, 1, q, over)
    _prices(engine, 2, q)  # no +/-2,5: Dixon-Coles kept
    _prices(engine, 3, q, over, at=NOW - timedelta(hours=3))  # too old
    _prices(engine, 4, q, over)  # Serie B: not anchored
    run = fc.anchor_upcoming(engine, SETTINGS, [1, 2, 3, 4], NOW)
    assert [f.match_id for f in run.forecasts] == [1]
    f = run.forecasts[0]
    assert f.model_version == ANCHORED and f.rho == pytest.approx(-0.06)
    assert f.lambda_home == pytest.approx(2.0, abs=5e-3)
    assert len(run.problems) == 2
    assert "1X2" in run.problems[0]
    assert run.problems[1].startswith("E0 : 1 match(s) sans cote Pinnacle de total de buts")
    fc.store(engine, run.forecasts)
    found = {g.match_id: g for g in fc.latest(engine, NOW, NOW + timedelta(hours=3))}
    assert found[1].model_version == ANCHORED and found[2].model_version == BASE
    p = probabilities(found[1].matrix)
    assert p["home"] == pytest.approx(q[0], abs=1e-3) and p["over_25"] == pytest.approx(over, 1e-3)


def test_anchor_falls_back_on_the_other_bookmakers_over_under(engine):
    fallback = SETTINGS.live["forecasts"]["anchor"]["fallback_version"]
    kickoff = NOW + timedelta(minutes=90)
    for mid in (1, 2):
        _add_match(engine, mid, kickoff)
    fc.store(engine, [_base(1), _base(2)])
    q, _ = _market(1.7, 1.0)
    _prices(engine, 1, q)  # Pinnacle: 1X2 only (main totals line not 2,5)
    _prices(engine, 1, None, 0.50, bookmaker="onexbet")
    _prices(engine, 1, None, 0.60, bookmaker="marathonbet", margin=1.05)
    _prices(engine, 1, None, 0.95, bookmaker="betfair_ex_eu")  # exchange: ignored
    _prices(engine, 1, None, 0.95, bookmaker="onexbet", at=NOW - timedelta(hours=3))  # old
    _prices(engine, 2, q)  # nobody has the 2,5 line: Dixon-Coles kept
    found = fc.market_over25(engine, [1, 2], NOW, timedelta(minutes=60),
                             ["pinnacle", "betfair_ex_eu"])  # fmt: skip
    assert set(found) == {1} and found[1][1] == 2
    avg = np.mean([[1 / 0.525, 1 / 0.525], [1 / 0.63, 1 / 0.42]], axis=0)  # prices averaged
    expected = (1 / avg[0]) / (1 / avg).sum()  # then margin removed
    assert found[1][0] == pytest.approx(expected, abs=1e-9)
    run = fc.anchor_upcoming(engine, SETTINGS, [1, 2], NOW)
    assert [(f.match_id, f.model_version) for f in run.forecasts] == [(1, fallback)]
    # 1X2 and +/-2,5 of different sources are not exactly compatible: a compromise,
    # much closer to the +/-2,5 asked for than the 1X2-only fit.
    got = probabilities(run.forecasts[0].matrix)["over_25"]
    alone = probabilities(anchor_matrix(q, None, -0.06).matrix)["over_25"]
    assert abs(got - expected) < 0.25 * abs(alone - expected)
    assert run.problems == ["E0 : 1 match(s) sans cote Pinnacle de total de buts récente, "
                            "pronostic de Dixon-Coles gardé"]  # fmt: skip
    msg = forecast_messages(engine, SETTINGS, run.forecasts)[0]
    assert ANCHORED_MIXED in msg and fallback in msg


def _line(engine, mid, line, p_over, at=NOW - timedelta(minutes=5), bookmaker="pinnacle"):
    with session_scope(engine) as s:
        s.add(TotalLine(match_id=mid, source="odds_api", bookmaker=bookmaker, line=line,
                        over=1 / (p_over * 1.04), under=1 / ((1 - p_over) * 1.04),
                        captured_at=at))  # fmt: skip


def test_anchor_uses_another_pinnacle_line_as_a_last_resort(engine):
    cfg = SETTINGS.live["forecasts"]["anchor"]
    for mid in (1, 2, 3, 4):
        _add_match(engine, mid, NOW + timedelta(minutes=90))
    fc.store(engine, [_base(m) for m in (1, 2, 3, 4)])
    q, over = _market(2.0, 0.9)
    over3 = over_probability(score_matrix(2.0, 0.9, -0.06), 3.0)
    for mid in (1, 2, 3, 4):
        _prices(engine, mid, q)
    _line(engine, 1, 3.0, over3)
    _line(engine, 1, 3.5, 0.9, at=NOW - timedelta(minutes=20))  # replaced by the later line
    _line(engine, 2, 3.0, 0.9)
    _prices(engine, 2, None, over, bookmaker="onexbet")  # validated source first
    _line(engine, 3, 3.0, over3, at=NOW - timedelta(hours=3))  # too old
    _line(engine, 4, 3.0, over3, bookmaker="onexbet")  # not Pinnacle
    run = fc.anchor_upcoming(engine, SETTINGS, [1, 2, 3, 4], NOW)
    assert [(f.match_id, f.model_version) for f in run.forecasts] == [
        (1, cfg["line_version"]), (2, cfg["fallback_version"])]  # fmt: skip
    f = run.forecasts[0]
    assert (f.lambda_home, f.lambda_away) == pytest.approx((2.0, 0.9), abs=5e-3)
    assert run.problems[0].startswith("E0 : 2 match(s) sans cote Pinnacle de total de buts")
    assert LINE_NOTE in forecast_messages(engine, SETTINGS, [f])[0]
    assert LINE_NOTE not in forecast_messages(engine, SETTINGS, run.forecasts[1:])[0]


def test_every_anchored_version_fits_its_column():
    """26-29/12/2026: "goals_ht-0.1/...+ou_marche" (51 characters) was refused by
    PostgreSQL and no anchored forecast was stored (SQLite ignores the length)."""
    limit = ScoreForecast.__table__.c.model_version.type.length
    cfg = SETTINGS.live["forecasts"]["anchor"]
    versions = [str(v) for k, v in cfg.items() if k.endswith("version")]
    half = SETTINGS.models["goals_ht"]["version"]
    assert len(versions) == 6 and max(len(f"{half}/{v}") for v in versions) <= limit


def test_store_accepts_the_longest_version(engine):
    _add_match(engine, 1, NOW + timedelta(minutes=90))
    version = (f"{SETTINGS.models['goals_ht']['version']}/"
               f"{SETTINGS.live['forecasts']['anchor']['fallback_version']}")  # fmt: skip
    f = _base(1)
    f.model_version, f.kind = version, fc.GOALS_HT
    fc.store(engine, [f])
    assert fc.latest(engine, NOW, NOW + timedelta(hours=3), fc.GOALS_HT)[0].model_version == version


def test_latest_prefers_the_last_stored_of_the_same_time(engine):
    _add_match(engine, 1, NOW + timedelta(minutes=90))
    fc.store(engine, [_base(1, NOW)])
    fc.store(engine, [fc.Forecast(1, ANCHORED, NOW, 1.8, 1.0, -0.06,
                                  score_matrix(1.8, 1.0, -0.06))])  # fmt: skip
    found = fc.latest(engine, NOW, NOW + timedelta(hours=3))
    assert [f.model_version for f in found] == [ANCHORED]


def test_anchor_upcoming_without_base_forecast_fits_dixon_coles(engine, monkeypatch):
    _add_match(engine, 1, NOW + timedelta(minutes=90))
    q, over = _market(1.5, 1.2)
    _prices(engine, 1, q, over)
    calls = []

    def fake_forecast(matches, targets, params_for, version, now):
        calls.append(list(targets["match_id"]))
        return fc.ForecastRun([_base(1, now)], [])

    monkeypatch.setattr(fc, "load_matches", lambda *a, **k: pd.DataFrame({"match_id": [1]}))
    monkeypatch.setattr(fc, "forecast", fake_forecast)
    run = fc.anchor_upcoming(engine, SETTINGS, [1], NOW)
    assert calls == [[1]] and [f.model_version for f in run.forecasts] == [ANCHORED]


def test_anchor_disabled_or_nothing_to_do(engine, monkeypatch):
    assert fc.anchor_upcoming(engine, SETTINGS, [], NOW).forecasts == []
    assert set(fc.anchor_leagues(SETTINGS)) == {"E0", "F1", "D1", "I1", "SP1"}
    _add_match(engine, 1, NOW + timedelta(minutes=90))
    monkeypatch.setitem(SETTINGS.live["forecasts"], "anchor", {"enabled": False})
    assert fc.anchor_leagues(SETTINGS) == []
    assert fc.anchor_upcoming(engine, SETTINGS, [1], NOW).forecasts == []


def _ctx(engine, tmp_path):
    return tasks.Context(
        engine=engine,
        settings=SETTINGS,
        notifier=Notifier(),
        client_factory=None,
        now=lambda: NOW,
        reports_dir=tmp_path / "reports",
    )


def test_send_anchored_forecasts_message_and_failure(engine, tmp_path, monkeypatch):
    _add_match(engine, 1, NOW + timedelta(minutes=90))
    fc.store(engine, [_base(1)])
    q, over = _market(1.8, 1.0)
    _prices(engine, 1, q, over)
    ctx = _ctx(engine, tmp_path)
    assert tasks.send_anchored_forecasts(ctx, [1], NOW) == 1
    msg = ctx.notifier.sent[0]
    assert msg.startswith(f"{ANCHORED_TITLE} · Premier League ({ANCHORED})")
    assert ANCHORED_NOTE in msg and "Equipe 1 - Equipe 2" in msg

    def boom(*a, **k):
        raise RuntimeError("cotes illisibles")

    monkeypatch.setattr(fc, "anchor_upcoming", boom)
    assert tasks.send_anchored_forecasts(ctx, [1], NOW) == 0
    assert ctx.notifier.sent[-1].startswith("⚠️") and "cotes illisibles" in ctx.notifier.sent[-1]


def test_pronos_header_mentions_anchoring(engine):
    _add_match(engine, 1, NOW + timedelta(minutes=90))
    anchored = fc.Forecast(1, ANCHORED, NOW, 1.8, 1.0, -0.06, score_matrix(1.8, 1.0, -0.06))
    msg = forecast_messages(engine, SETTINGS, [anchored])[0]
    assert ANCHORED_MIXED in msg
    plain = forecast_messages(engine, SETTINGS, [_base(1)])[0]
    assert ANCHORED_MIXED not in plain


# --- competitions without a league model (live_mode forecasts: UECL) ---------------------------


def test_odds_only_league_uses_the_mean_rho(engine):
    cfg = SETTINGS.live["forecasts"]["anchor"]
    kickoff = NOW + timedelta(minutes=90)
    for mid, league in ((1, "E0"), (2, "F1"), (3, "UECL"), (4, "UECL"), (5, "UECL")):
        _add_match(engine, mid, kickoff, league)

    def base(mid, rho, at):
        return fc.Forecast(mid, BASE, at, 1.4, 1.1, rho, score_matrix(1.4, 1.1, rho))

    fc.store(engine, [
        base(1, -0.15, NOW - timedelta(days=2)),  # replaced by the next one
        base(1, -0.08, NOW - timedelta(hours=6)),
        base(2, -0.04, NOW - timedelta(hours=6)),
        base(2, 0.15, NOW + timedelta(hours=1)),  # after as_of: never used
    ])  # fmt: skip
    assert fc.mean_rho(engine, SETTINGS, NOW) == pytest.approx(-0.06)
    q, over = _market(2.1, 0.7)
    _prices(engine, 3, q, over)
    _prices(engine, 4, q)
    _prices(engine, 4, None, over, bookmaker="onexbet")
    _prices(engine, 5, q)  # no 2,5 line anywhere: no forecast
    run = fc.anchor_upcoming(engine, SETTINGS, [3, 4, 5], NOW)
    assert [(f.match_id, f.model_version) for f in run.forecasts] == [
        (3, cfg["odds_only_version"]), (4, cfg["odds_only_fallback_version"])]  # fmt: skip
    f = run.forecasts[0]
    assert f.rho == pytest.approx(-0.06)
    assert (f.lambda_home, f.lambda_away) == pytest.approx((2.1, 0.7), abs=5e-3)
    assert run.problems == ["UECL : 1 match(s) sans cote Pinnacle de total de buts récente, "
                            "aucun pronostic"]  # fmt: skip
    for args in ((), (run.problems, ANCHORED_TITLE, ANCHORED_NOTE)):
        msg = forecast_messages(engine, SETTINGS, run.forecasts, *args)[0]
        assert msg.startswith("Pronostics · Ligue Conférence (")
        assert ODDS_ONLY_NOTE in msg and UNTESTED not in msg and ANCHORED_NOTE not in msg


def test_odds_only_league_without_any_rho_gives_no_forecast(engine):
    _add_match(engine, 1, NOW + timedelta(minutes=90), "UECL")
    q, over = _market(2.1, 0.7)
    _prices(engine, 1, q, over)
    run = fc.anchor_upcoming(engine, SETTINGS, [1], NOW)
    assert run.forecasts == [] and len(run.problems) == 1
    assert "pas de pronostic" in run.problems[0]


# --- backtest helpers -------------------------------------------------------------------------


def test_anchored_matrices_keep_dixon_coles_without_price():
    meta = pd.DataFrame(
        {"match_id": [10, 11], "rho": [-0.06, -0.06], "home_goals": [2, 0], "away_goals": [0, 0]}
    )
    mats = np.stack([score_matrix(1.4, 1.1, -0.06)] * 2)
    q, over = _market(2.2, 0.7)
    prices = pd.DataFrame(
        {
            "home": [q[0], np.nan],
            "draw": [q[1], np.nan],
            "away": [q[2], np.nan],
            "over_PS": [over, np.nan],
        },
        index=pd.Index([10, 11], name="match_id"),
    )
    new, detail = anchored_matrices(meta, mats, prices, "1x2_ou25")
    assert detail["anchored"].tolist() == [True, False]
    np.testing.assert_allclose(new[1], mats[1])
    np.testing.assert_allclose(p1x2(new[:1])[0], q, atol=1e-3)
    ll = log_loss_1x2(meta, p1x2(new))
    assert ll[0] == pytest.approx(-np.log(q[0]), abs=1e-3)
