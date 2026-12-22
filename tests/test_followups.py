"""Follow-up snapshots of the gap paper bets (src.betting.followups,
jobs.tasks.job_followup), snapshot markets per task, and the research
strategy (Serie B, gap_research). Fake API, fictitious prices only."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import select

from jobs import tasks
from jobs.planning import match_jobs
from src.betting import followups as fu
from src.betting import gap
from src.collect.odds_api import FOLLOWUP, Quota, budget_allows
from src.config import ConfigError
from src.db import Bet, GapFollowup, Match, Prediction, session_scope
from tests.test_live import SETTINGS, Recorder, add_teams, book, client, event, with_names

T0 = datetime(2026, 12, 6, 13, 30, tzinfo=UTC)  # bet recorded (first snapshot)
KICKOFF = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)


def test_rules_from_settings():
    assert fu.FollowupRules.from_settings(SETTINGS) == fu.FollowupRules((5, 15), 6)
    for bad in [{}, {"delays_minutes": [5]}, {"delays_minutes": [], "max_daily_credits": 6},
                {"delays_minutes": [0], "max_daily_credits": 6},
                {"delays_minutes": [5], "max_daily_credits": -1}]:  # fmt: skip
        with pytest.raises(ConfigError):
            fu.FollowupRules.from_settings(SimpleNamespace(live={"gap": {"followups": bad}}))


def test_budget_priority_and_market_cost(tmp_path):
    config = {**SETTINGS.source("odds_api")}
    ok, _ = budget_allows(config, Quota(remaining=300), FOLLOWUP, 1, date(2026, 12, 7))
    assert ok  # 300 credits / 25 days = 12 a day: at the threshold
    ok, why = budget_allows(config, Quota(remaining=200), FOLLOWUP, 1, date(2026, 12, 7))
    assert not ok and "seuil 12" in why
    c, _ = client(tmp_path, {})
    assert (c.odds_cost(), c.odds_cost(["h2h"]), c.odds_cost(["totals", "h2h"])) == (2, 1, 2)
    assert c.markets(["totals", "h2h"]) == ["h2h", "totals"]  # settings order
    for bad in (["spreads"], []):
        with pytest.raises(ValueError):
            c.odds_cost(bad)


def _bet(engine, mid, market="1X2", selection="H", strategy=gap.STRATEGY, edge=0.05):
    with session_scope(engine) as s:
        pred = Prediction(match_id=mid, model_version=f"t{market}{selection}", computed_at=T0,
                          p_home=0.5, p_draw=0.25, p_away=0.25, p_over25=0.5)  # fmt: skip
        s.add(pred)
        s.flush()
        bet = Bet(match_id=mid, prediction_id=pred.id, market=market, selection=selection,
                  price_taken=2.1, stake=1.0, edge=edge, result="PENDING", created_at=T0,
                  bookmaker="onexbet", p_model=0.5, strategy=strategy)  # fmt: skip
        s.add(bet)
        s.flush()
        return bet.id


def _match(engine, mid, kickoff, league="E0", home=1, away=2):
    with session_scope(engine) as s:
        s.add(Match(id=mid, league=league, season="2026-2027", kickoff_utc=kickoff,
                    home_team_id=home, away_team_id=away, status="SCHEDULED"))  # fmt: skip


def test_plan_followups_before_kickoff_only(engine):
    add_teams(engine)
    _match(engine, 1, T0 + timedelta(minutes=10))
    _match(engine, 2, KICKOFF, home=3, away=4)
    _match(engine, 3, KICKOFF, league="I2", home=5, away=6)
    ids = [_bet(engine, 1), _bet(engine, 2), _bet(engine, 3, strategy=gap.RESEARCH_STRATEGY)]
    plans = fu.plan_followups(engine, ids, T0, fu.FollowupRules((5, 15), 6))
    assert [(p.league, p.delay, p.bet_ids) for p in plans] == [
        ("E0", 5, (ids[0], ids[1])), ("I2", 5, (ids[2],)),
        ("E0", 15, (ids[1],)), ("I2", 15, (ids[2],)),  # match 1 kicks off before + 15 min
    ]  # fmt: skip
    assert plans[0].run_at == T0 + timedelta(minutes=5)
    assert plans[0].job_id == "followup:E0:5:20261206T133500"
    assert fu.plan_followups(engine, [], T0, fu.FollowupRules((5,), 6)) == []


def _rows(mid, book_key, h, d, a):
    return [
        {
            "match_id": mid,
            "bookmaker": book_key,
            "market": "1X2",
            "selection": s,
            "price": p,
            "captured_at": T0,
        }
        for s, p in zip("HDA", (h, d, a), strict=True)
    ]


def test_measure_persistence_and_report(engine):
    add_teams(engine)
    for mid in (1, 2, 3):
        _match(engine, mid, KICKOFF, home=2 * mid - 1, away=2 * mid)
    _match(engine, 4, T0, home=7, away=8)  # already kicked off
    ids = [_bet(engine, m, edge=0.05) for m in (1, 2, 3, 4)]
    bets = fu.followup_bets(engine, ids)
    rows = (_rows(1, "pinnacle", 2.0, 3.6, 4.2) + _rows(1, "onexbet", 2.1, 3.5, 4.0)
            + _rows(2, "pinnacle", 2.0, 3.6, 4.2) + _rows(2, "onexbet", 1.95, 3.5, 4.0)
            + _rows(3, "onexbet", 2.1, 3.5, 4.0))  # match 3: no Pinnacle  # fmt: skip
    now = T0 + timedelta(minutes=5)
    assert fu.measure(engine, bets, 5, now, rows, "pinnacle", now) == 4
    assert fu.measure(engine, bets, 5, now, rows, "pinnacle", now) == 0  # idempotent
    fair_h = (1 / 2.0) / (1 / 2.0 + 1 / 3.6 + 1 / 4.2)
    with session_scope(engine) as s:
        got = {r.bet_id: r for r in s.scalars(select(GapFollowup))}
    assert got[ids[0]].status == "measured"
    assert got[ids[0]].value == pytest.approx(2.1 * fair_h - 1)
    assert got[ids[0]].fair_p == pytest.approx(fair_h) and got[ids[0]].price == 2.1
    assert got[ids[1]].value == pytest.approx(1.95 * fair_h - 1)
    assert (got[ids[2]].status, got[ids[2]].detail) == ("missing", "absent du relevé : Pinnacle")
    assert (got[ids[3]].status, got[ids[3]].detail) == ("skipped", "match commencé")

    stats = fu.persistence(engine, gap.STRATEGY, "1X2", SETTINGS.betting.paper_start, 0.02,
                           (5, 15))  # fmt: skip
    v1, v2 = 2.1 * fair_h - 1, 1.95 * fair_h - 1
    assert (stats[0].measured, stats[0].still) == (2, int(v1 >= 0.02) + int(v2 >= 0.02))
    assert stats[0].mean_change == pytest.approx((v1 + v2) / 2 - 0.05)
    assert stats[1].measured == 0
    line = fu.persistence_line(stats, 0.02)
    assert line.startswith(f"Persistance de l'écart (relevés de suivi) : + 5 min : "
                           f"{stats[0].still}/2 encore ≥ 2 %, variation moyenne ")  # fmt: skip
    assert line.endswith("; + 15 min : non mesurée")
    assert fu.persistence_lines(engine, SETTINGS, "model") == []
    table = fu.report(engine, SETTINGS)
    row = table.iloc[0]
    assert (row["measured"], row["missing"], row["skipped"]) == (2, 1, 1)


def _followup_ctx(engine, tmp_path, ev_books, now, **kw):
    ev = event("e1", "Team 1", "Team 2", KICKOFF, books=ev_books)
    with_names(ev)
    c, session = client(tmp_path, {"/soccer_epl/odds": [ev]}, clock=lambda: now, cost=1, **kw)
    ctx = tasks.Context(engine=engine, settings=SETTINGS, notifier=Recorder(),
                        client_factory=lambda: c, now=lambda: now,
                        reports_dir=tmp_path / "reports")  # fmt: skip
    return ctx, session


def test_job_followup_end_to_end(engine, tmp_path):
    add_teams(engine)
    _match(engine, 1, KICKOFF)
    bet_id = _bet(engine, 1)
    books = [book("pinnacle", 2.0, 3.6, 4.2, over=None), book("onexbet", 2.1, 3.5, 4.0, over=None)]
    now = T0 + timedelta(minutes=5)
    ctx, session = _followup_ctx(engine, tmp_path, books, now)
    assert tasks.job_followup(ctx, "E0", [bet_id], 5, now) == 1
    ((url, params),) = session.calls
    assert params["markets"] == "h2h"  # only the market of the bet: 1 credit
    assert fu.credits_spent(engine, now.date()) == 1
    # + 15 min: same request, never served from the cache.
    later = T0 + timedelta(minutes=15)
    ctx15, session15 = _followup_ctx(engine, tmp_path, books, later)
    assert tasks.job_followup(ctx15, "E0", [bet_id], 15, later) == 1
    assert len(session15.calls) == 1 and fu.credits_spent(engine, now.date()) == 2
    with session_scope(engine) as s:
        rows = s.scalars(select(GapFollowup).order_by(GapFollowup.delay_minutes)).all()
        assert [(r.delay_minutes, r.status) for r in rows] == [(5, "measured"), (15, "measured")]
        assert len(s.scalars(select(Bet)).all()) == 1  # a follow-up never creates a bet


def test_job_followup_cap_budget_and_kickoff(engine, tmp_path):
    add_teams(engine)
    _match(engine, 1, KICKOFF)
    bet_id = _bet(engine, 1)
    books = [book("pinnacle", 2.0, 3.6, 4.2, over=None), book("onexbet", 2.1, 3.5, 4.0, over=None)]
    now = T0 + timedelta(minutes=5)
    fu.add_credits(engine, now.date(), 6, now)  # daily cap already spent
    ctx, session = _followup_ctx(engine, tmp_path, books, now)
    assert tasks.job_followup(ctx, "E0", [bet_id], 5, now) == 1
    assert session.calls == []
    with session_scope(engine) as s:
        row = s.scalars(select(GapFollowup)).one()
        assert (row.status, row.detail) == ("skipped", "plafond de 6 crédits/jour atteint")
    # Next day: counter reset; a low budget skips the call (optional priority).
    next_day = now + timedelta(days=1)
    assert fu.credits_spent(engine, next_day.date()) == 0
    ctx2, session2 = _followup_ctx(engine, tmp_path, books, next_day, remaining=30)
    ctx2.client().quota = Quota(remaining=30)
    _match(engine, 2, next_day + timedelta(hours=1), home=3, away=4)
    bet2 = _bet(engine, 2)
    assert tasks.job_followup(ctx2, "E0", [bet2], 5, next_day) == 1
    assert session2.calls == []
    with session_scope(engine) as s:
        row = s.scalars(select(GapFollowup).where(GapFollowup.bet_id == bet2)).one()
        assert row.status == "skipped" and row.detail.startswith("budget : ")
    # Kick-off passed: no call at all.
    after = KICKOFF + timedelta(minutes=1)
    ctx3, session3 = _followup_ctx(engine, tmp_path, books, after)
    assert tasks.job_followup(ctx3, "E0", [bet_id], 15, after) == 1
    assert session3.calls == []


def test_recommend_gaps_schedules_followups(engine, tmp_path, monkeypatch):
    add_teams(engine)
    _match(engine, 1, KICKOFF)
    odds = pd.DataFrame(
        [{"match_id": 1, "bookmaker": b, "market": "1X2", "selection": s, "price": p,
          "source": "odds_api", "captured_at": T0, "is_closing": False}
         for b, prices in (("pinnacle", (2.0, 3.6, 4.2)), ("onexbet", (2.15, 3.5, 4.0)))
         for s, p in zip("HDA", prices, strict=True)]
    )  # fmt: skip
    monkeypatch.setattr(tasks, "latest_prices", lambda *a, **k: odds)
    planned = []
    ctx = tasks.Context(engine=engine, settings=SETTINGS, notifier=Recorder(), now=lambda: T0,
                        reports_dir=tmp_path, schedule=lambda *a: planned.append(a))  # fmt: skip
    (bet_id,) = tasks.recommend_gaps(ctx, [1], T0, "Cotes en retard")
    assert [(job_id, run_at, kind, args[0], args[1], args[2]) for job_id, run_at, kind, args
            in planned] == [
        ("followup:E0:5:20261206T133500", T0 + timedelta(minutes=5), "followup", "E0", [bet_id], 5),
        ("followup:E0:15:20261206T134500", T0 + timedelta(minutes=15), "followup", "E0",
         [bet_id], 15),
    ]  # fmt: skip


def test_snapshot_markets_and_research_planning():
    assert tasks.snapshot_markets(SETTINGS, "E0", "first") == ["h2h", "totals"]
    assert tasks.snapshot_markets(SETTINGS, "E0", "later") == ["h2h"]
    assert tasks.snapshot_markets(SETTINGS, "I2", "first") == ["h2h"]
    assert tasks.snapshot_markets(SETTINGS, "I2", "later") == ["h2h"]
    plan = {j.id for j in match_jobs(SETTINGS, [("I2", KICKOFF), ("E0", KICKOFF)])}
    assert plan == {"first:I2:20261206", "late:I2:20261206T1500", "close:I2:20261206T1500",
                    "first:E0:20261206", "pre:E0:20261206T1500", "late:E0:20261206T1500",
                    "close:E0:20261206T1500"}  # fmt: skip


def test_light_leagues_snapshot_1x2_only_and_skip_h45():
    # B1, N1, T1 (22/12/2026): pinnacle_gap leagues, 1X2 only, no H - 45 min, no forecast.
    from src.models.forecasts import forecast_leagues

    for league in ("B1", "N1", "T1"):
        assert league in SETTINGS.gap_leagues and league in SETTINGS.light_leagues
        assert league not in SETTINGS.model_leagues and league not in forecast_leagues(SETTINGS)
        assert tasks.snapshot_markets(SETTINGS, league, "first") == ["h2h"]
        assert tasks.snapshot_markets(SETTINGS, league, "later") == ["h2h"]
    assert "E0" not in SETTINGS.light_leagues and "E0" in forecast_leagues(SETTINGS)
    plan = {j.id for j in match_jobs(SETTINGS, [("B1", KICKOFF)])}
    assert plan == {"first:B1:20261206", "late:B1:20261206T1500", "close:B1:20261206T1500"}


def test_light_league_records_pinnacle_gap_1x2_bets(engine, tmp_path):
    # Counted with the top 5 in gap-1x2 (user's choice, 22/12/2026).
    add_teams(engine)
    _match(engine, 1, KICKOFF, league="B1")
    ev = event("e1", "Team 1", "Team 2", KICKOFF, books=[
        book("pinnacle", 2.0, 3.6, 4.2, over=None, updated=T0),
        book("onexbet", 2.15, 3.5, 4.0, over=None, updated=T0)])  # fmt: skip
    with_names(ev)
    c, session = client(tmp_path, {"/soccer_belgium_first_div/odds": [ev]}, clock=lambda: T0,
                        cost=1)  # fmt: skip
    ctx = tasks.Context(engine=engine, settings=SETTINGS, notifier=Recorder(),
                        client_factory=lambda: c, now=lambda: T0, reports_dir=tmp_path,
                        schedule=lambda *a: None)  # fmt: skip
    ids = tasks.job_first(ctx, "B1", KICKOFF)
    ((url, params),) = session.calls
    assert params["markets"] == "h2h"  # light: 1X2 only, 1 credit
    with session_scope(engine) as s:
        bets = s.scalars(select(Bet)).all()
    assert [b.id for b in bets] == ids and len(ids) == 1
    assert bets[0].strategy == gap.STRATEGY and bets[0].market == "1X2"


def test_research_league_records_gap_research_bets(engine, tmp_path):
    add_teams(engine)
    _match(engine, 1, KICKOFF, league="I2")
    ev = event("e1", "Team 1", "Team 2", KICKOFF, books=[
        book("pinnacle", 2.0, 3.6, 4.2, over=None, updated=T0),
        book("onexbet", 2.15, 3.5, 4.0, over=None, updated=T0)])  # fmt: skip
    with_names(ev)
    c, session = client(tmp_path, {"/soccer_italy_serie_b/odds": [ev]}, clock=lambda: T0, cost=1)
    planned = []
    ctx = tasks.Context(engine=engine, settings=SETTINGS, notifier=Recorder(),
                        client_factory=lambda: c, now=lambda: T0, reports_dir=tmp_path,
                        schedule=lambda *a: planned.append(a))  # fmt: skip
    ids = tasks.job_first(ctx, "I2", KICKOFF)
    ((url, params),) = session.calls
    assert params["markets"] == "h2h"  # research: 1X2 only, 1 credit
    with session_scope(engine) as s:
        bets = s.scalars(select(Bet)).all()
    assert [b.id for b in bets] == ids and len(ids) == 1
    assert bets[0].strategy == gap.RESEARCH_STRATEGY and bets[0].market == "1X2"
    (summary,) = ctx.notifier.sent  # no model, no bet message (not activated)
    assert summary.startswith("Recherche : cotes en retard I2 06/12 15:00 UTC (premier relevé)")
    assert "1 pari(s) fictif(s) enregistré(s) sans alerte (alertes non activées : 1X2)." in summary
    assert len(planned) == 2  # follow-ups at + 5 and + 15 min
    # Its own bankroll: the pinnacle_gap journal is untouched.
    from src.betting.paper import load_paper_bets

    assert load_paper_bets(engine, SETTINGS.betting.paper_start, gap.STRATEGY).empty
    with pytest.raises(ValueError):
        gap.propose_gaps(engine, pd.DataFrame(), pd.Series(dtype=object), SETTINGS, "autre")
