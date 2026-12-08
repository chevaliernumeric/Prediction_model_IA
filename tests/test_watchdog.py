"""Planning of the tasks, job_runs, watchdog of missed runs and the results
catch-up (jobs.planning, src.alerts.job_runs, jobs.watchdog, jobs.scheduler,
jobs.tasks.job_results)."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from sqlalchemy import select

import jobs.scheduler as sched
from jobs import tasks
from jobs.planning import fixed_jobs, match_jobs
from jobs.watchdog import SINCE_KEY, check_missed, watchdog_since
from src.alerts.job_runs import last_successes, run_lines, started_since
from src.db import AppState, Bet, JobRun, Match, Odds, Prediction, session_scope
from tests.test_live import SETTINGS, _ctx, add_teams, client, iso

TZ = SETTINGS.timezone
SUNDAY = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
MONDAY_8 = datetime(2026, 12, 7, 8, 0, tzinfo=UTC)
E0_KICKOFF = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)


def _at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


def test_fixed_jobs_daily_and_weekly():
    jobs = fixed_jobs(SETTINGS, SUNDAY, MONDAY_8)
    assert [j.id for j in jobs] == [
        "backup:20261206T0530", "results:20261206T0600", "morning:20261206T0700",
        "retrain:20261207T0300", "backup:20261207T0530", "results:20261207T0600",
        "decision:20261207T0630", "morning:20261207T0700",
    ]  # fmt: skip
    assert jobs[3].run_at == _at(7, 3) and jobs[3].kind == "retrain"  # Monday only
    assert jobs[6].run_at == _at(7, 6, 30) and jobs[6].kind == "decision"  # Monday only


def test_match_jobs_per_league_day_and_slot():
    slots = [("E0", _at(6, 15)), ("E0", _at(6, 15)), ("E0", _at(6, 17, 30)), ("F1", _at(6, 20)),
             ("E0", _at(7, 20))]  # fmt: skip
    plan = {j.id: j for j in match_jobs(SETTINGS, slots)}
    assert set(plan) == {
        "first:E0:20261206", "first:F1:20261206", "first:E0:20261207",
        *(f"{kind}:{slot}" for kind in ("pre", "late", "close") for slot in (
            "E0:20261206T1500", "E0:20261206T1730", "F1:20261206T2000", "E0:20261207T2000")),
    }  # fmt: skip
    assert plan["first:E0:20261206"].run_at == _at(6, 13, 30)  # before the first slot only
    assert plan["first:E0:20261206"].args == ("E0", _at(6, 15))
    assert plan["pre:E0:20261206T1500"].run_at == _at(6, 14, 15)
    assert plan["late:E0:20261206T1730"].run_at == _at(6, 17, 18)
    assert plan["close:F1:20261206T2000"].run_at == _at(6, 19, 55)
    assert not any(j.kind == "settle" for j in plan.values())  # scores_from_odds_api: false


def _schedule_e0(engine):
    add_teams(engine)
    with session_scope(engine) as s:
        s.add(Match(id=1, league="E0", season="2026-2027", kickoff_utc=E0_KICKOFF,
                    home_team_id=1, away_team_id=2, status="SCHEDULED"))  # fmt: skip


def _run(engine, job, key, started, status="ok"):
    with session_scope(engine) as s:
        s.add(JobRun(job=job, key=key, started_at=started, finished_at=started, status=status))


def test_check_missed_reports_once(engine, tmp_path):
    _schedule_e0(engine)
    ctx = _ctx(engine, tmp_path)
    assert watchdog_since(engine, _at(5, 20)) == _at(5, 20)
    assert watchdog_since(engine, _at(7, 1)) == _at(5, 20)  # first start kept
    _run(engine, "results", "results", _at(6, 6, 0) + timedelta(seconds=30))
    _run(engine, "morning", "morning", _at(6, 7, 5), status="failed")  # it ran: not missed
    _run(engine, "pre_match", "pre:E0:20261206T1500", _at(6, 14, 15))
    _run(engine, "results", "results", _at(7, 6, 30))  # 30 min late > 20 min grace
    missed = check_missed(ctx, MONDAY_8)
    assert [j.id for j in missed] == [
        "backup:20261206T0530", "first:E0:20261206", "late:E0:20261206T1500",
        "close:E0:20261206T1500", "retrain:20261207T0300", "backup:20261207T0530",
        "results:20261207T0600", "decision:20261207T0630", "morning:20261207T0700",
    ]  # fmt: skip
    assert len(ctx.notifier.sent) == 1
    alert = ctx.notifier.sent[0]
    assert "Tâches prévues qui n'ont pas tourné" in alert
    assert "- clôture H - 5 min E0 prévu dim. 06/12 14:55" in alert
    assert "- relevé du matin prévu lun. 07/12 07:00" in alert
    with session_scope(engine) as s:
        rows = s.scalars(select(JobRun).where(JobRun.status == "missed")).all()
        assert {r.key for r in rows} == {j.id for j in missed}
        assert all(r.started_at is None for r in rows)
    # Next check: nothing new, no second alert.
    assert check_missed(ctx, MONDAY_8 + timedelta(minutes=30)) == []
    assert len(ctx.notifier.sent) == 1


def test_check_missed_ignores_runs_planned_before_first_start(engine, tmp_path):
    _schedule_e0(engine)
    ctx = _ctx(engine, tmp_path)
    assert check_missed(ctx, MONDAY_8) == []  # first call: watchdog_since = now
    with session_scope(engine) as s:
        assert s.get(AppState, SINCE_KEY).value == MONDAY_8.isoformat()
    assert ctx.notifier.sent == []


def test_guarded_records_runs_and_bilan_lines(engine, tmp_path):
    ctx = _ctx(engine, tmp_path)  # clock: Saturday 05/12 07:00

    def boom(ctx):
        raise ValueError("cassé")

    assert sched.guarded(ctx, "morning", lambda ctx: 3) == 3
    assert sched.guarded(ctx, "results", boom) is None
    with session_scope(engine) as s:
        runs = {r.job: r for r in s.scalars(select(JobRun))}
        assert runs["morning"].status == "ok" and runs["morning"].key == "morning"
        assert runs["results"].status == "failed"
        assert runs["results"].detail == "ValueError: cassé"
    assert set(last_successes(engine)) == {"morning"}
    lines = run_lines(engine, TZ)
    assert lines[0] == "Dernier passage réussi des tâches"
    assert "- Relevé du matin (7 h) : sam. 05/12 07:00" in lines
    assert (
        "- Résultats, règlement et rattrapage (6 h) : jamais" in lines
    )  # failed run is not a success
    assert started_since(engine, "results", _at(5, 6))
    assert not started_since(engine, "results", _at(5, 8))


def test_watchdog_tick_catches_up_a_missed_results_run(engine, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(tasks, "job_results", lambda ctx: calls.append(ctx.now()))
    monkeypatch.setattr(tasks, "job_backup", lambda ctx: "f.dump")
    decisions = []
    monkeypatch.setattr(tasks, "job_decision", lambda ctx: decisions.append(ctx.now()))
    mornings = []
    monkeypatch.setattr(tasks, "job_morning", lambda ctx: mornings.append(ctx.now()))
    with session_scope(engine) as s:
        s.add(AppState(key=SINCE_KEY, value=_at(6, 20).isoformat(), updated_at=_at(6, 20)))
    ctx = dataclasses.replace(_ctx(engine, tmp_path), now=lambda: _at(7, 10))
    scheduler = sched.build_scheduler(ctx)
    missed = sched.watchdog_tick(ctx, scheduler)
    assert {j.kind for j in missed} == {"retrain", "backup", "results", "decision", "morning"}
    assert calls == [_at(7, 10)]  # catch-up done once
    assert decisions == [_at(7, 10)]  # weekly market decision caught up too
    assert mornings == [_at(7, 10)]  # fixtures refreshed (morning task)
    assert started_since(engine, "results", _at(7, 9, 59))
    # Reported again (rows deleted), but a results run started less than an hour
    # ago: no second catch-up.
    with session_scope(engine) as s:
        s.query(JobRun).filter(JobRun.status == "missed").delete()
    assert len(sched.watchdog_tick(ctx, scheduler)) == 5
    assert calls == [_at(7, 10)] and decisions == [_at(7, 10)] and mornings == [_at(7, 10)]


def test_start_up_jobs(engine, tmp_path):
    ctx = _ctx(engine, tmp_path)
    scheduler = sched.build_scheduler(ctx)
    now = _at(7, 11)
    sched.start_up_jobs(scheduler, ctx, now)
    jobs = {j.id: j for j in scheduler.get_jobs()}
    assert jobs["catch_up"].trigger.run_date == now + timedelta(seconds=10)
    assert jobs["catch_up"].args[1:] == ("results", tasks.job_results)
    assert jobs["watchdog_start"].trigger.run_date == now + timedelta(minutes=5)


def test_results_catch_up_without_scores_spends_no_credit(engine, tmp_path, monkeypatch):
    """Default (live.scores_from_odds_api: false): results come from football-data
    only; a match it has not published yet stays SCHEDULED, no API call."""
    monkeypatch.setattr(
        tasks, "collect", lambda *a, **k: SimpleNamespace(files=[], unknown_teams=[])
    )
    _schedule_e0(engine)

    def no_api():
        raise AssertionError("aucun appel à The Odds API attendu")

    ctx = dataclasses.replace(_ctx(engine, tmp_path), client_factory=no_api,
                              now=lambda: _at(7, 10))  # fmt: skip
    tasks.job_results(ctx)
    with session_scope(engine) as s:
        assert s.get(Match, 1).status == "SCHEDULED"


def test_results_catch_up_settles_past_matches_and_fills_closing(engine, tmp_path, monkeypatch):
    """A match of Sunday still SCHEDULED on Monday morning (scheduler asleep):
    scores from The Odds API, settlement, reference closing from football-data."""
    monkeypatch.setattr(
        tasks, "collect", lambda *a, **k: SimpleNamespace(files=[], unknown_teams=[])
    )
    _schedule_e0(engine)
    with session_scope(engine) as s:
        s.add(Prediction(id=1, match_id=1, model_version="dc", computed_at=_at(6, 7),
                         p_home=0.5, p_draw=0.3, p_away=0.2))  # fmt: skip
        s.flush()
        s.add(Bet(match_id=1, prediction_id=1, market="1X2", selection="H", price_taken=2.2,
                  stake=1.0, edge=0.05, result="PENDING", created_at=_at(6, 7),
                  bookmaker="pinnacle", odds_source="odds_api"))  # fmt: skip
        for sel, price in {"H": 2.0, "D": 3.5, "A": 4.0}.items():
            s.add(Odds(match_id=1, source="football_data", bookmaker="Avg", market="1X2",
                       selection=sel, price=price, captured_at=None, is_closing=True))  # fmt: skip
    scores = [{
        "id": "e1", "commence_time": iso(E0_KICKOFF), "completed": True,
        "home_team": "Team 1", "away_team": "Team 2",
        "scores": [{"name": "Team 1", "score": "2"}, {"name": "Team 2", "score": "1"}],
    }]  # fmt: skip
    c, _ = client(tmp_path, {"/scores": scores}, clock=lambda: _at(7, 10))
    settings = dataclasses.replace(SETTINGS, live={**SETTINGS.live, "scores_from_odds_api": True})
    ctx = dataclasses.replace(_ctx(engine, tmp_path), client_factory=lambda: c,
                              now=lambda: _at(7, 10), settings=settings)  # fmt: skip
    tasks.job_results(ctx)
    with session_scope(engine) as s:
        match = s.get(Match, 1)
        assert (match.status, match.home_goals, match.away_goals) == ("FINISHED", 2, 1)
        bet = s.scalars(select(Bet)).one()
        assert bet.result == "WIN"
        assert bet.closing_source == "football_data:AvgC marge retirée"
        assert abs(bet.closing_price - 1 / ((1 / 2.0) / (1 / 2.0 + 1 / 3.5 + 1 / 4.0))) < 1e-9
    summary = next(m for m in ctx.notifier.sent if "(rattrapage)" in m)
    assert "CLV de référence (clôture moyenne football-data, marge retirée)" in summary
