"""Tests for the daily collection and the scheduled jobs: The Odds API client,
fixtures, live odds, settlement, alerts and planning. The API is replaced by
a fake session: no network call, no credit used. All data are fictitious."""

from __future__ import annotations

import dataclasses
import json
import logging
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest
import requests
from sqlalchemy import select

from jobs import scheduler as sched
from jobs import tasks
from src.alerts.notify import Notifier
from src.betting.filters import CalibrationBin, CalibrationBins, bins_path
from src.betting.settle import apply_scores, daily_summary, settle_bets
from src.collect.fixtures import FixtureReport, match_events, sync_fixtures
from src.collect.live_odds import (
    latest_prices,
    mark_closing,
    parse_odds,
    parse_total_lines,
    store_odds,
    store_total_lines,
)
from src.collect.odds_api import (
    ESSENTIAL,
    PRE_MATCH,
    SCORES,
    OddsApiClient,
    Quota,
    SourceError,
    budget_allows,
    next_reset,
)
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.db import Bet, Match, Odds, Prediction, Team, TeamAlias, get_engine, session_scope
from tests.synthetic import make_league

SETTINGS = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
CONFIG = SETTINGS.source("odds_api")
NOW = datetime(2026, 12, 5, 7, 0, tzinfo=UTC)  # Saturday 7:00 Dakar
KICKOFF = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


# --- fake API -----------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, data, status=200, headers=None):
        self.status_code, self._data = status, data
        self.headers = headers or {}

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    """Routes by path suffix; records every call (params without the key)."""

    def __init__(self, routes, remaining=400, cost=2):
        self.routes, self.calls = routes, []
        self.remaining, self.cost = remaining, cost

    def get(self, url, params=None, timeout=None):
        params = dict(params or {})
        self.calls.append((url, {k: v for k, v in params.items() if k != "apiKey"}))
        for suffix, answer in self.routes.items():
            if url.endswith(suffix):
                if isinstance(answer, Exception):
                    raise answer
                if isinstance(answer, FakeResponse):
                    return answer
                cost = 0 if suffix.endswith("/events") else self.cost
                self.remaining -= cost
                headers = {
                    "x-requests-remaining": str(self.remaining),
                    "x-requests-used": str(500 - self.remaining),
                    "x-requests-last": str(cost),
                }
                return FakeResponse(answer(params) if callable(answer) else answer, 200, headers)
        return FakeResponse({"message": "not found"}, 404)


def client(tmp_path, routes, clock=lambda: NOW, **kw) -> tuple[OddsApiClient, FakeSession]:
    session = FakeSession(routes, **kw)
    sleeps = []
    c = OddsApiClient(
        "SECRET-KEY",
        {**CONFIG, "cache_dir": "cache"},
        session=session,
        sleep=sleeps.append,
        now=clock,
        root=tmp_path,
    )
    c.sleeps = sleeps
    return c, session


def event(eid, home, away, kickoff, books=None):
    return {
        "id": eid,
        "sport_key": "soccer_epl",
        "commence_time": iso(kickoff),
        "home_team": home,
        "away_team": away,
        "bookmakers": books or [],
    }


def book(key, h, d, a, over=1.9, under=1.95, point=2.5, updated=NOW):
    markets = [
        {
            "key": "h2h",
            "last_update": iso(updated),
            "outcomes": [
                {"name": "HOME", "price": h},
                {"name": "Draw", "price": d},
                {"name": "AWAY", "price": a},
            ],
        }
    ]
    if over is not None:
        markets.append(
            {
                "key": "totals",
                "last_update": iso(updated),
                "outcomes": [
                    {"name": "Over", "price": over, "point": point},
                    {"name": "Under", "price": under, "point": point},
                ],
            }
        )
    return {"key": key, "title": key, "last_update": iso(updated), "markets": markets}


def with_names(ev):
    """Replace HOME/AWAY placeholders by the event's team names."""
    for b in ev["bookmakers"]:
        for m in b["markets"]:
            for o in m["outcomes"]:
                o["name"] = {"HOME": ev["home_team"], "AWAY": ev["away_team"]}.get(
                    o["name"], o["name"]
                )
    return ev


# --- client --------------------------------------------------------------------------------


def test_client_caches_tracks_quota_and_hides_key(tmp_path):
    c, session = client(tmp_path, {"/odds": [{"id": "e1"}]})
    first = c.odds("soccer_epl", NOW, NOW + timedelta(hours=48))
    assert first.cost == 2 and not first.from_cache
    assert c.quota.remaining == 398
    assert json.loads((tmp_path / "cache" / "quota.json").read_text())["remaining"] == 398
    params = session.calls[0][1]
    assert params["markets"] == "h2h,totals" and len(params["bookmakers"].split(",")) == 10
    assert params["commenceTimeFrom"] == "2026-12-05T07:00:00Z"
    again = c.odds("soccer_epl", NOW, NOW + timedelta(hours=48))
    assert again.from_cache and again.cost == 0 and len(session.calls) == 1
    for path in (tmp_path / "cache").rglob("*"):
        if path.is_file():
            assert "SECRET-KEY" not in path.name and "SECRET-KEY" not in path.read_text()


def test_cache_expires(tmp_path):
    clock = [NOW]
    c, session = client(tmp_path, {"/odds": []}, clock=lambda: clock[0])
    c.odds("soccer_epl", NOW, NOW + timedelta(hours=1))
    clock[0] = NOW + timedelta(minutes=11)
    c.odds("soccer_epl", NOW, NOW + timedelta(hours=1))
    assert len(session.calls) == 2


def test_client_retries_then_fails(tmp_path):
    c, session = client(tmp_path, {"/odds": requests.ConnectionError("down")})
    with pytest.raises(SourceError, match="ne répond pas"):
        c.odds("soccer_epl", NOW, NOW + timedelta(hours=1))
    assert len(session.calls) == 3
    assert [s for s in c.sleeps if s >= 10] == [10.0, 20.0]  # backoff 10 s x attempt
    c2, s2 = client(tmp_path, {"/odds": FakeResponse({"message": "bad key"}, 401)})
    with pytest.raises(SourceError, match="HTTP 401"):
        c2.odds("soccer_epl", NOW, NOW + timedelta(hours=1))
    assert len(s2.calls) == 1  # no retry on a client error


def test_missing_key_is_reported():
    with pytest.raises(SourceError, match="ODDS_API_KEY"):
        OddsApiClient("", CONFIG)


def test_odds_cost(tmp_path):
    c, _ = client(tmp_path, {})
    assert c.odds_cost() == 2  # 2 markets x 1 region (10 bookmakers)
    c.config = {**c.config, "bookmakers": [f"b{i}" for i in range(11)]}
    assert c.odds_cost() == 4


def test_budget_rules():
    today = date(2026, 12, 20)  # 12 days to the reset of 1 January
    assert next_reset(today, 1) == date(2027, 1, 1)
    assert next_reset(date(2026, 2, 10), 31) == date(2026, 2, 28)
    assert budget_allows(CONFIG, Quota(), PRE_MATCH, 2, today)[0]  # unknown quota
    assert budget_allows(CONFIG, Quota(remaining=3), ESSENTIAL, 2, today)[0]
    assert not budget_allows(CONFIG, Quota(remaining=1), ESSENTIAL, 2, today)[0]
    # 144 / 12 = 12 per day: pre-match allowed; 140 / 12 = 11.7: not allowed.
    assert budget_allows(CONFIG, Quota(remaining=144), PRE_MATCH, 2, today)[0]
    ok, reason = budget_allows(CONFIG, Quota(remaining=140), PRE_MATCH, 2, today)
    assert not ok and "budget insuffisant" in reason
    assert budget_allows(CONFIG, Quota(remaining=100), SCORES, 2, today)[0]  # 8.3 >= 8
    assert not budget_allows(CONFIG, Quota(remaining=21), SCORES, 2, date(2026, 12, 31))[0]


# --- database helpers ---------------------------------------------------------------------


def add_teams(engine, n=8):
    """Teams 1..n; ids left to the database so that its sequence stays in step
    (PostgreSQL), which sync_team_aliases relies on when it adds teams."""
    with session_scope(engine) as s:
        for i in range(1, n + 1):
            team = Team(name=f"Equipe {i}")
            s.add(team)
            s.flush()
            assert team.id == i
            s.add(TeamAlias(source="odds_api", alias=f"Team {i}", team_id=i))
            s.add(TeamAlias(source="football_data", alias=f"Equipe {i}", team_id=i))


# --- fixtures -----------------------------------------------------------------------------


def test_match_events_creates_and_reschedules(engine):
    add_teams(engine)
    report = FixtureReport()
    events = [
        event("e1", "Team 1", "Team 2", KICKOFF),
        event("e2", "Team 3", "Mystery FC", KICKOFF),
        event("e3", "Team 4", "Team 5", NOW - timedelta(minutes=5)),
    ]
    match_events(engine, "E0", events, NOW, report)
    assert len(report.created) == 1 and report.started == 1
    assert "« Mystery FC »" in report.problems[0]
    with session_scope(engine) as s:
        m = s.scalars(select(Match)).one()
        assert (m.season, m.status, m.kickoff_utc) == ("2026-2027", "SCHEDULED", KICKOFF)
    later = FixtureReport()
    match_events(
        engine, "E0", [event("e1", "Team 1", "Team 2", KICKOFF + timedelta(hours=2))], NOW, later
    )
    assert later.created == [] and len(later.rescheduled) == 1
    with session_scope(engine) as s:
        assert s.scalars(select(Match)).one().kickoff_utc == KICKOFF + timedelta(hours=2)


def test_play_off_event_never_goes_to_the_finished_regular_match(engine):
    # Belgian play-offs: the pair already met this season (FINISHED, 9 days ago).
    add_teams(engine)
    with session_scope(engine) as s:
        s.add(Match(league="B1", season="2026-2027", home_team_id=1, away_team_id=2,
                    kickoff_utc=NOW - timedelta(days=9), status="FINISHED",
                    home_goals=2, away_goals=0))  # fmt: skip
    report = FixtureReport()
    match_events(engine, "B1", [event("p1", "Team 1", "Team 2", KICKOFF)], NOW, report)
    assert len(report.created) == 1
    with session_scope(engine) as s:
        new = s.get(Match, report.created[0])
        assert (new.meeting, new.status, new.kickoff_utc) == (2, "SCHEDULED", KICKOFF)
        regular = s.scalars(select(Match).where(Match.meeting == 1)).one()
        assert (regular.home_goals, regular.away_goals) == (2, 0)
        new_id, regular_id = new.id, regular.id
    assert report.event_to_match["p1"] == new_id
    # The same event seen again (rescheduled by 2 h) keeps its meeting.
    again = FixtureReport()
    match_events(engine, "B1", [event("p1", "Team 1", "Team 2", KICKOFF + timedelta(hours=2))],
                 NOW, again)  # fmt: skip
    assert again.created == [] and again.event_to_match["p1"] == new_id
    # An event already started goes to the meeting with the closest kick-off.
    started = FixtureReport()
    match_events(engine, "B1", [event("r1", "Team 1", "Team 2", NOW - timedelta(days=9))],
                 NOW, started)  # fmt: skip
    assert started.event_to_match["r1"] == regular_id


def test_sync_fixtures_uses_free_events_endpoint(tmp_path, engine):
    add_teams(engine)
    c, session = client(tmp_path, {"/events": [event("e1", "Team 1", "Team 2", KICKOFF)]})
    report = sync_fixtures(c, engine, SETTINGS, NOW, leagues=["E0"])
    assert len(report.created) == 1 and c.quota.remaining == 400
    url, params = session.calls[0]
    assert url.endswith("/sports/soccer_epl/events")
    assert params["commenceTimeTo"] == "2026-12-07T07:00:00Z"  # 48 h


def test_sync_fixtures_skips_a_failing_league(tmp_path, engine):
    add_teams(engine)
    c, _ = client(tmp_path, {"soccer_epl/events": [event("e1", "Team 1", "Team 2", KICKOFF)]})
    report = sync_fixtures(c, engine, SETTINGS, NOW, leagues=["E0", "F1"])  # F1: HTTP 404
    assert len(report.created) == 1 and set(report.failed) == {"F1"}
    assert report.problems[0].startswith("Calendrier F1 indisponible")
    with pytest.raises(SourceError):
        sync_fixtures(c, engine, SETTINGS, NOW, leagues=["F1", "D1"])  # nothing answers


# --- live odds -----------------------------------------------------------------------------


def test_other_total_lines_are_stored_apart(engine):
    ev = with_names(event("e1", "Team 1", "Team 2", KICKOFF, [
        book("pinnacle", 2.0, 3.5, 4.0, 1.9, 1.95, point=2.75),
        book("williamhill", 2.0, 3.5, 4.0),  # 2,5 line: stays in odds
        book("paddypower", 2.0, 3.5, 4.0, 1.0, 1.95, point=3),  # invalid price
        book("unibet_fr", 2.0, 3.5, 4.0, over=None),
    ]))  # fmt: skip
    started = with_names(event("e2", "Team 3", "Team 4", NOW - timedelta(minutes=1),
                               [book("pinnacle", 2.0, 3.5, 4.0, point=3)]))  # fmt: skip
    rows = parse_total_lines([ev, started], {"e1": 1, "e2": 2}, NOW)
    assert rows == [{"match_id": 1, "source": "odds_api", "bookmaker": "pinnacle", "line": 2.75,
                     "over": 1.9, "under": 1.95, "captured_at": NOW}]  # fmt: skip
    odds, _, _ = parse_odds([ev], {"e1": 1}, NOW)
    assert {r["bookmaker"] for r in odds if r["market"] == "OU25"} == {"williamhill"}
    with session_scope(engine) as s:
        s.add_all([Team(id=1, name="Team 1"), Team(id=2, name="Team 2")])
        s.flush()
        s.add(Match(id=1, league="E0", season="2026-2027", kickoff_utc=KICKOFF, home_team_id=1,
                    away_team_id=2))  # fmt: skip
    assert store_total_lines(engine, rows) == 1 and store_total_lines(engine, rows) == 0


def test_parse_odds_checks():
    ev = with_names(
        event(
            "e1",
            "Team 1",
            "Team 2",
            KICKOFF,
            [
                book("pinnacle", 2.0, 3.5, 4.0),
                book("williamhill", 1.0, 3.4, 4.2),  # invalid price
                book("betfred_uk", 1.5, 2.0, 2.5, over=None),  # margin 33 %, no totals
                book("paddypower", 2.1, 3.3, 3.8, point=2.25),  # other totals line: ignored
            ],
        )
    )
    started = with_names(
        event(
            "e2", "Team 3", "Team 4", NOW - timedelta(minutes=1), [book("pinnacle", 2.0, 3.5, 4.0)]
        )
    )
    rows, issues, no_totals = parse_odds([ev, started], {"e1": 10, "e2": 11}, NOW)
    df = pd.DataFrame(rows)
    assert set(df["match_id"]) == {10}  # in-play event ignored
    pin = df[df["bookmaker"] == "pinnacle"].set_index("selection")["price"].to_dict()
    assert pin == {"H": 2.0, "D": 3.5, "A": 4.0, "OVER": 1.9, "UNDER": 1.95}
    assert set(df[df["bookmaker"] == "paddypower"]["market"]) == {"1X2"}
    assert len(issues) == 2 and "williamhill" in issues[0] and "marge" in issues[1]
    assert no_totals == 2  # betfred and paddypower have no 2.5 line
    assert (df["captured_at"] == NOW).all() and (df["source"] == "odds_api").all()


def test_parse_odds_caps_captured_at_at_reception():
    """The API clock runs ahead: a last_update after the response reached us
    is stored at the reception time, so the job can use the price at once."""
    ahead = NOW + timedelta(seconds=3)
    ev = with_names(event("e1", "Team 1", "Team 2", KICKOFF,
                          [book("pinnacle", 2.0, 3.5, 4.0, updated=ahead),
                           book("onexbet", 2.1, 3.4, 3.9)]))  # fmt: skip
    rows, _, _ = parse_odds([ev], {"e1": 10}, NOW, received_at=NOW)
    assert {r["captured_at"] for r in rows} == {NOW}
    rows, _, _ = parse_odds([ev], {"e1": 10}, NOW)  # no reception time: unchanged
    assert max(r["captured_at"] for r in rows) == ahead


def _match(engine, kickoff=KICKOFF, mid=1):
    with session_scope(engine) as s:
        s.add(
            Match(
                id=mid,
                league="E0",
                season="2026-2027",
                kickoff_utc=kickoff,
                home_team_id=1,
                away_team_id=2,
                status="SCHEDULED",
            )
        )


def _row(price, captured, selection="H", bookmaker="pinnacle", market="1X2", mid=1):
    return {
        "match_id": mid,
        "source": "odds_api",
        "bookmaker": bookmaker,
        "market": market,
        "selection": selection,
        "price": price,
        "captured_at": captured,
        "is_closing": False,
    }


def test_store_odds_is_idempotent_and_closing_is_last_before_kickoff(engine):
    add_teams(engine)
    _match(engine)
    rows = [
        _row(2.0, KICKOFF - timedelta(hours=8)),
        _row(2.1, KICKOFF - timedelta(minutes=6)),
        _row(2.3, KICKOFF + timedelta(minutes=2)),
    ]
    assert store_odds(engine, rows) == (3, 0)
    assert store_odds(engine, rows) == (0, 3)
    assert mark_closing(engine, [1]) == 1
    assert mark_closing(engine, [1]) == 1  # re-run: same result
    with session_scope(engine) as s:
        closing = s.scalars(select(Odds).where(Odds.is_closing.is_(True))).all()
        assert [o.price for o in closing] == [2.1]


def test_latest_prices_ignores_stale_ones(engine):
    add_teams(engine)
    _match(engine)
    store_odds(
        engine,
        [
            _row(2.0, NOW - timedelta(hours=3)),
            _row(2.2, NOW - timedelta(minutes=5)),
            _row(3.4, NOW - timedelta(hours=2), selection="D"),
        ],
    )
    prices = latest_prices(engine, [1], NOW, 60)
    assert prices[["selection", "price"]].to_numpy().tolist() == [["H", 2.2]]


# --- settlement ----------------------------------------------------------------------------


def _bet(engine, selection="H", price=2.0, stake=1.0, market="1X2"):
    with session_scope(engine) as s:
        if s.get(Prediction, 1) is None:
            s.add(
                Prediction(
                    id=1,
                    match_id=1,
                    model_version="dc",
                    computed_at=NOW,
                    p_home=0.5,
                    p_draw=0.3,
                    p_away=0.2,
                )
            )
            s.flush()
        s.add(
            Bet(
                match_id=1,
                prediction_id=1,
                market=market,
                selection=selection,
                price_taken=price,
                stake=stake,
                edge=0.1,
                result="PENDING",
                created_at=NOW,
                bookmaker="pinnacle",
                odds_source="odds_api",
            )
        )


def test_scores_and_settlement(engine):
    add_teams(engine)
    _match(engine, kickoff=NOW - timedelta(hours=4))
    _bet(engine, "H", 2.0, 1.0)
    _bet(engine, "UNDER", 1.9, 2.0, market="OU25")
    store_odds(engine, [_row(1.8, NOW - timedelta(hours=4, minutes=6))])
    mark_closing(engine, [1])
    scores = [
        {
            "id": "e1",
            "commence_time": iso(NOW - timedelta(hours=4)),
            "completed": True,
            "home_team": "Team 1",
            "away_team": "Team 2",
            "scores": [{"name": "Team 1", "score": "3"}, {"name": "Team 2", "score": "1"}],
        }
    ]
    report = apply_scores(engine, "E0", scores, NOW)
    assert report.updated == [1] and not report.issues
    settled = {b["selection"]: b for b in settle_bets(engine, NOW)}
    assert settled["H"]["result"] == "WIN" and settled["H"]["pnl"] == pytest.approx(1.0)
    assert settled["UNDER"]["result"] == "LOSE" and settled["UNDER"]["pnl"] == -2.0
    # Closing prices are filled later (src.betting.closing): none at settlement.
    assert settled["H"]["closing_price"] is None and settled["UNDER"]["closing_price"] is None
    text = daily_summary(engine, SETTINGS, list(settled.values()), "05/12/2026")
    assert "2 pari(s) réglé(s), 1 gagné(s)" in text and "-1,00" in text
    assert "CLV de référence : en attente de la clôture football-data" in text
    # A different score later is reported, never overwritten.
    scores[0]["scores"][1]["score"] = "2"
    again = apply_scores(engine, "E0", scores, NOW)
    assert "différent" in again.issues[0]


def test_result_not_known_before_delay(engine):
    add_teams(engine)
    _match(engine, kickoff=NOW - timedelta(hours=2))
    _bet(engine)
    with session_scope(engine) as s:
        m = s.get(Match, 1)
        m.home_goals, m.away_goals, m.status = 1, 0, "FINISHED"
    assert settle_bets(engine, NOW) == []  # kick-off + 3 h not reached


# --- alerts --------------------------------------------------------------------------------


class FakePost:
    def __init__(self, fail=False):
        self.posts, self.fail = [], fail

    def post(self, url, data=None, timeout=None):
        self.posts.append((url, data))
        if self.fail:
            raise requests.ConnectionError("down")
        return FakeResponse({"ok": True})


def test_notifier_logs_and_sends(caplog):
    caplog.set_level(logging.INFO)
    quiet = Notifier()
    quiet.alert("source muette")
    assert quiet.sent == ["⚠️ source muette"] and "source muette" in caplog.text
    post = FakePost()
    loud = Notifier("TOKEN123", "42", session=post)
    loud.info("bilan")
    assert post.posts[0][1] == {"chat_id": "42", "text": "bilan"}
    broken = Notifier("TOKEN123", "42", session=FakePost(fail=True), sleep=lambda s: None)
    broken.alert("x")  # never raises
    assert "TOKEN123" not in caplog.text


# --- planning ------------------------------------------------------------------------------


class Recorder(Notifier):
    pass


def _ctx(engine, tmp_path, routes=None, **kw):
    c = None
    if routes is not None:
        c, _ = client(tmp_path, routes, **kw)
    return tasks.Context(
        engine=engine,
        settings=SETTINGS,
        notifier=Recorder(),
        client_factory=(lambda: c) if c else None,
        now=lambda: NOW,
        reports_dir=tmp_path / "reports",
    )


def test_match_job_plan(engine, tmp_path):
    add_teams(engine)
    for mid, kickoff in enumerate(
        [
            NOW + timedelta(minutes=30),
            KICKOFF,
            KICKOFF,
            KICKOFF + timedelta(hours=3),
            NOW + timedelta(hours=50),
        ],
        1,
    ):
        with session_scope(engine) as s:
            s.add(
                Match(
                    id=mid,
                    league="E0",
                    season="2026-2027",
                    kickoff_utc=kickoff,
                    home_team_id=mid,
                    away_team_id=mid + 1 if mid < 8 else 1,
                    status="SCHEDULED",
                )
            )
    plan = {j.id: j for j in sched.match_job_plan(_ctx(engine, tmp_path), NOW)}
    soon = NOW + timedelta(minutes=30)
    stamp = f"E0:{soon:%Y%m%dT%H%M}"
    # H - 1 h 30 and H - 45 min already past for the 7:30 match.
    assert "first:E0:20261205" not in plan and f"pre:{stamp}" not in plan
    assert plan[f"late:{stamp}"].run_at == soon - timedelta(minutes=12)
    assert plan[f"close:{stamp}"].run_at == soon - timedelta(minutes=5)
    # Sunday: one first snapshot for the league-day, then per slot.
    assert plan["first:E0:20261206"].run_at == KICKOFF - timedelta(minutes=90)
    assert plan["first:E0:20261206"].args == ("E0", KICKOFF)
    assert plan["pre:E0:20261206T1500"].run_at == KICKOFF - timedelta(minutes=45)
    assert plan["late:E0:20261206T1800"].run_at == KICKOFF + timedelta(hours=3, minutes=-12)
    assert plan["close:E0:20261206T1800"].kind == "closing"
    assert not any(j.kind == "settle" for j in plan.values())  # results: football-data
    assert not any("20261207" in k for k in plan)  # beyond 48 h
    # Restart after the day's first kick-off: its first snapshot is not planned
    # again from a later slot.
    later = KICKOFF + timedelta(hours=1)
    replan = {j.id for j in sched.match_job_plan(_ctx(engine, tmp_path), later)}
    assert "first:E0:20261206" not in replan and "late:E0:20261206T1800" in replan


def test_match_jobs_settle_only_with_scores_from_odds_api(monkeypatch):
    from jobs.planning import match_jobs

    live = {**SETTINGS.live, "scores_from_odds_api": True}
    settings = dataclasses.replace(SETTINGS, live=live)
    plan = {j.id: j for j in match_jobs(settings, [("E0", KICKOFF)])}
    assert plan["settle:20261206"].run_at == KICKOFF + timedelta(minutes=135)


def test_match_job_plan_skips_minimums_only_leagues(engine, tmp_path):
    """P1 (live_mode minimums): no task at all, no credits. SA (live_mode
    forecasts): only the first snapshot of the day."""
    assert SETTINGS.leagues["P1"].live_mode == "minimums"
    add_teams(engine)
    with session_scope(engine) as s:
        for mid, league in ((1, "E0"), (2, "P1"), (3, "SA")):
            s.add(Match(id=mid, league=league, season="2026-2027", kickoff_utc=KICKOFF,
                        home_team_id=2 * mid - 1, away_team_id=2 * mid,
                        status="SCHEDULED"))  # fmt: skip
    plan = sched.match_job_plan(_ctx(engine, tmp_path), NOW)
    assert {j.id.split(":")[1] for j in plan} == {"E0", "SA"}
    assert {j.kind for j in plan if ":E0:" in j.id} == {"first", "pre_match", "late", "closing"}
    assert {j.kind for j in plan if ":SA:" in j.id} == {"first"}


def test_forecast_only_league_one_snapshot_a_day_and_no_bet(engine, tmp_path):
    """UECL (live_mode forecasts): one snapshot per day before the first
    kick-off, a forecast stored, never a paper bet even when 1xBet is far above
    Pinnacle's fair price; nothing to settle or to ask to /scores."""
    from src.db import ScoreForecast

    add_teams(engine)
    early, late = NOW + timedelta(minutes=90), NOW + timedelta(minutes=225)
    with session_scope(engine) as s:
        for mid, league, kickoff in ((1, "UECL", early), (2, "UECL", late),
                                     (3, "E0", NOW - timedelta(days=1))):  # fmt: skip
            s.add(Match(id=mid, league=league, season="2026-2027", kickoff_utc=kickoff,
                        home_team_id=2 * mid - 1, away_team_id=2 * mid,
                        status="SCHEDULED"))  # fmt: skip
        s.flush()
        s.add(ScoreForecast(match_id=3, kind="goals", computed_at=NOW - timedelta(days=1),
                            model_version=SETTINGS.models["dixon_coles"]["version"],
                            lambda_home=1.4, lambda_away=1.1, rho=-0.05,
                            matrix="[[1.0]]"))  # fmt: skip
    plan = sched.match_job_plan(_ctx(engine, tmp_path), NOW - timedelta(minutes=1))
    assert [(j.kind, j.args, j.run_at) for j in plan] == [("first", ("UECL", early), NOW)]

    updated = NOW - timedelta(minutes=2)
    priced = [with_names(event(f"u{i}", f"Team {2 * i - 1}", f"Team {2 * i}", k, [
        book("pinnacle", 2.0, 3.6, 4.2, updated=updated),
        book("onexbet", 2.9, 3.5, 4.0, updated=updated),
    ])) for i, k in ((1, early), (2, late))]  # fmt: skip
    ctx = _ctx(engine, tmp_path, {"conference_league/odds": priced})
    assert tasks.job_first(ctx, "UECL", early) == []
    with session_scope(engine) as s:
        assert s.scalars(select(Bet)).first() is None
        assert s.scalars(select(Prediction)).first() is None
        found = s.scalars(select(ScoreForecast).where(ScoreForecast.match_id < 3)).all()
        assert {f.match_id for f in found} == {1, 2}
        assert {f.model_version for f in found} == {"pinnacle-0.1+rho_moyen"}
    assert len([m for m in ctx.notifier.sent if "Ligue Conférence" in m]) == 1
    assert "UECL" not in SETTINGS.snapshot_leagues + SETTINGS.minimums_leagues


def test_morning_minimums_only_league(engine, tmp_path, monkeypatch):
    """A minimums-only league: fixtures, odds and the 7 h minimum prices
    (flagged as unverified) once the pinnacle_gap market is active, but no
    prediction and no paper bet, even when 1xBet is above Pinnacle's fair price."""
    from src.alerts.telegram_bot import UNVERIFIED_NOTE

    add_teams(engine)
    soon = NOW + timedelta(hours=10)
    ev = event("p1", "Team 1", "Team 2", soon)
    priced = with_names(event("p1", "Team 1", "Team 2", soon, [
        book("pinnacle", 2.0, 3.6, 4.2, updated=NOW - timedelta(minutes=2)),
        book("onexbet", 2.4, 3.5, 4.0, updated=NOW - timedelta(minutes=2)),
    ]))  # fmt: skip
    ctx = _ctx(engine, tmp_path, {"primeira_liga/events": [ev], "primeira_liga/odds": [priced]})
    monkeypatch.setattr(tasks, "active_markets", lambda *a, **k: {"1X2", "OU25"})
    assert tasks.job_morning(ctx) == []
    with session_scope(engine) as s:
        match = s.scalars(select(Match)).one()
        assert match.league == "P1"
        assert s.scalars(select(Odds)).first() is not None
        assert s.scalars(select(Bet)).first() is None
        assert s.scalars(select(Prediction)).first() is None
    minimums = [m for m in ctx.notifier.sent if m.startswith("Cotes minimum · Primeira Liga")]
    assert len(minimums) == 1
    assert UNVERIFIED_NOTE in minimums[0] and "Equipe 1 - Equipe 2" in minimums[0]
    assert not any(m.startswith(("Paris fictifs", "Cotes en retard")) for m in ctx.notifier.sent)


def test_scheduler_fixed_jobs(engine, tmp_path):
    scheduler = sched.build_scheduler(_ctx(engine, tmp_path))
    jobs = {j.id: j for j in scheduler.get_jobs()}
    assert set(jobs) == {"backup", "results", "morning", "retrain", "decision", "watchdog"}
    fields = {f.name: str(f) for f in jobs["retrain"].trigger.fields}
    assert (fields["day_of_week"], fields["hour"], fields["minute"]) == ("mon", "3", "0")
    fields = {f.name: str(f) for f in jobs["decision"].trigger.fields}
    assert (fields["day_of_week"], fields["hour"], fields["minute"]) == ("mon", "6", "30")
    assert str(jobs["morning"].trigger.timezone) == "Africa/Dakar"
    sched.plan_jobs(scheduler, _ctx(engine, tmp_path), NOW)  # no match: nothing added
    assert len(scheduler.get_jobs()) == 6


def test_guarded_job_alerts_on_failure(engine, tmp_path):
    ctx = _ctx(engine, tmp_path)

    def boom(ctx):
        raise ValueError("cassé")

    assert sched.guarded(ctx, "essai", boom) is None
    assert "Tâche essai en échec : ValueError: cassé" in ctx.notifier.sent[0]


# --- jobs end to end ------------------------------------------------------------------------


def _history_engine():
    """Fictitious E0 history (2024/25, 2025/26) with odds_api aliases."""
    engine = get_engine("sqlite://")
    from src.db import create_schema

    create_schema(engine)
    add_teams(engine)
    hist = make_league({2024: list(range(1, 9)), 2025: list(range(1, 9))}, league="E0", seed=3)
    with session_scope(engine) as s:
        for r in hist.itertuples():
            s.add(
                Match(
                    id=r.match_id,
                    league="E0",
                    season=r.season,
                    kickoff_utc=r.kickoff_utc.to_pydatetime(),
                    home_team_id=r.home_team_id,
                    away_team_id=r.away_team_id,
                    home_goals=int(r.home_goals),
                    away_goals=int(r.away_goals),
                    status="FINISHED",
                )
            )
    return engine


def good_bins(version):
    bins = [
        CalibrationBin(i / 10, (i + 1) / 10, 1000, i / 10 + 0.05, i / 10 + 0.05) for i in range(10)
    ]
    return CalibrationBins(version, {"1X2": bins, "OU25": bins})


def test_morning_first_late_closing_and_settle_jobs(tmp_path, monkeypatch):
    from src.models import live

    monkeypatch.setattr(live, "PROJECT_ROOT", tmp_path)  # never the real data/models
    engine = _history_engine()
    events = [event("e1", "Team 1", "Team 2", KICKOFF), event("e2", "Team 3", "Team 4", KICKOFF)]
    odds = [
        with_names(
            event(
                e["id"],
                e["home_team"],
                e["away_team"],
                KICKOFF,
                [
                    book("pinnacle", 1.6, 4.0, 6.0, updated=NOW - timedelta(minutes=2)),
                    book("williamhill", 2.45, 3.3, 3.0, updated=NOW - timedelta(minutes=2)),
                ],
            )
        )
        for e in events
    ]
    ctx = _ctx(
        engine,
        tmp_path,
        {
            "soccer_epl/events": events,
            "soccer_epl/odds": odds,
            "ligue_one/events": [],
            "ligue_one/odds": [],
            "bundesliga/events": [],
            "serie_a/events": [],
            "la_liga/events": [],
        },
    )
    version = SETTINGS.models["dixon_coles"]["version"]
    path = bins_path(tmp_path / "reports" / "backtests", "dixon_coles")
    path.parent.mkdir(parents=True)
    path.write_text(good_bins(version).to_json(), encoding="utf-8")

    # 7 h: fixtures only (free /events), no odds while the minimums are off.
    routes = {"soccer_epl/events": events, "soccer_epl/odds": odds, "ligue_one/events": [],
              "bundesliga/events": [], "serie_a/events": [], "la_liga/events": []}  # fmt: skip
    c_morning, session = client(tmp_path / "m", routes)
    tasks.job_morning(dataclasses.replace(ctx, client_factory=lambda: c_morning))
    assert not any(url.endswith("/odds") for url, _ in session.calls)
    with session_scope(engine) as s:
        assert s.scalars(select(Odds).where(Odds.source == "odds_api")).first() is None
        assert s.scalars(select(Prediction)).first() is None

    def priced(minutes, home=(1.6, 4.0, 6.0), soft=(2.45, 3.3, 3.0)):
        at = KICKOFF - timedelta(minutes=minutes)
        return [
            with_names(event(e["id"], e["home_team"], e["away_team"], KICKOFF, [
                book("pinnacle", *home, updated=at), book("williamhill", *soft, updated=at),
            ]))
            for e in events
        ]  # fmt: skip

    def at(minutes, answer):
        when = KICKOFF - timedelta(minutes=minutes)
        c, s = client(tmp_path / str(minutes), {"soccer_epl/odds": answer}, clock=lambda: when)
        return dataclasses.replace(ctx, client_factory=lambda: c, now=lambda: when), s

    # H - 1 h 30: odds of the league's matches of the day, predictions, paper bets.
    first_ctx, first_session = at(90, priced(92))
    tasks.job_first(first_ctx, "E0", KICKOFF)
    url, params = first_session.calls[0]
    assert url.endswith("soccer_epl/odds") and params["commenceTimeTo"] == "2026-12-07T00:00:00Z"
    with session_scope(engine) as s:
        preds = s.scalars(select(Prediction)).all()
        assert len(preds) == 2 and {p.model_version for p in preds} == {version}
        first_time = KICKOFF - timedelta(minutes=90)
        assert all(p.computed_at == first_time and p.odds_home is not None for p in preds)
        n_odds = len(s.scalars(select(Odds).where(Odds.source == "odds_api")).all())
        assert n_odds == 2 * 2 * 5
        bets = s.scalars(select(Bet)).all()
        assert all(b.price_taken in (2.45, 3.3, 3.0, 1.9, 1.95, 4.0, 6.0) for b in bets)
    title = "Paris fictifs E0 06/12 15:00 UTC (premier relevé)"
    message = next(m for m in first_ctx.notifier.sent if m.startswith(title))
    assert "Probabilités non calibrées" in message

    # H - 12 min: last snapshot. Before it, nothing is recent enough to be a
    # closing price (> 15 min before kick-off).
    slot = tasks._slot(ctx, "E0", KICKOFF)
    assert len(slot) == 2 and mark_closing(engine, slot, timedelta(minutes=15)) == 0
    late_ctx, _ = at(12, priced(13, (1.62, 3.9, 5.8), (2.4, 3.3, 3.1)))
    tasks.job_late(late_ctx, "E0", KICKOFF)

    # H - 5 min: flags the H - 12 min snapshot, without any API call.
    def no_api():
        raise AssertionError("aucun appel à The Odds API attendu")

    close_ctx = dataclasses.replace(ctx, client_factory=no_api,
                                    now=lambda: KICKOFF - timedelta(minutes=5))  # fmt: skip
    assert tasks.job_closing(close_ctx, "E0", KICKOFF) == 2 * 2 * 5
    # Evening settlement: no /scores by default (football-data at 6 h) ...
    later = dataclasses.replace(ctx, client_factory=no_api,
                                now=lambda: KICKOFF + timedelta(hours=4))  # fmt: skip
    tasks.job_settle(later, ["E0"])
    with session_scope(engine) as s:
        assert all(m.status == "SCHEDULED" for m in s.scalars(select(Match).where(
            Match.kickoff_utc == KICKOFF)))  # fmt: skip
    # ... and with live.scores_from_odds_api, scores from the API, then the summary.
    scores = [
        {
            "id": e["id"],
            "commence_time": iso(KICKOFF),
            "completed": True,
            "home_team": e["home_team"],
            "away_team": e["away_team"],
            "scores": [
                {"name": e["home_team"], "score": "0"},
                {"name": e["away_team"], "score": "0"},
            ],
        }
        for e in events
    ]
    c, _ = client(tmp_path / "s", {"/scores": scores})
    settings = dataclasses.replace(SETTINGS, live={**SETTINGS.live, "scores_from_odds_api": True})
    later = dataclasses.replace(later, client_factory=lambda: c, settings=settings)
    tasks.job_settle(later, ["E0"])
    with session_scope(engine) as s:
        assert all(m.status == "FINISHED" for m in s.scalars(select(Match)).all())
        assert all(b.result in ("WIN", "LOSE") for b in s.scalars(select(Bet)).all())


def test_morning_without_key_alerts(engine, tmp_path, monkeypatch):
    monkeypatch.setenv("ODDS_API_KEY", "")
    monkeypatch.setattr("jobs.tasks.get_secret", lambda name: "")
    ctx = _ctx(engine, tmp_path)
    assert tasks.job_morning(ctx) == []
    assert "ODDS_API_KEY" in ctx.notifier.sent[0]


def test_results_job_alerts_when_football_data_is_down(engine, tmp_path):
    from src.collect.football_data import RawFileStore

    def down(url, timeout):
        raise requests.ConnectionError("timeout")

    store = RawFileStore(tmp_path / "raw", 0, 6, fetch=down, sleep=lambda s: None)
    ctx = dataclasses.replace(_ctx(engine, tmp_path), store_factory=lambda: store)
    tasks.job_results(ctx)
    assert any("football-data ne répond pas" in m for m in ctx.notifier.sent)


# --- live calibrator -----------------------------------------------------------------------


def test_live_calibrator_roundtrip_and_version(tmp_path, monkeypatch):
    from sklearn.linear_model import LogisticRegression

    from src.models import live

    rng = pd.Series(range(900))
    p_home = 0.2 + 0.5 * (rng % 10) / 10
    pred = pd.DataFrame(
        {
            "p_home": p_home,
            "p_draw": 0.25,
            "p_away": 0.75 - p_home,
            "p_over25": 0.3 + 0.4 * (rng % 7) / 7,
        }
    )
    pred["p_under25"] = 1 - pred["p_over25"]
    pred["home_goals"] = (rng % 3 == 0).astype(int) * 2
    pred["away_goals"] = (rng % 5 == 0).astype(int)
    cal = live.fit_live_calibrator(pred, "dc-1", 500, {"seasons": ["x"]})
    assert set(cal.markets) == {"1x2", "ou25"} and cal.meta["n"]["1x2"] == 900
    monkeypatch.setattr(live, "PROJECT_ROOT", tmp_path)
    path = live.calibrator_path(SETTINGS)
    cal.save(path)
    loaded, reason = live.load_calibrator(SETTINGS, "dc-1")
    assert reason == "" and loaded is not None
    a = cal.apply(pred)[["cal_p_home", "cal_p_draw", "cal_p_away"]].to_numpy()
    b = loaded.apply(pred)[["cal_p_home", "cal_p_draw", "cal_p_away"]].to_numpy()
    assert abs(a - b).max() < 1e-12 and abs(a.sum(axis=1) - 1).max() < 1e-9
    x = (
        pd.DataFrame({"h": p_home, "d": 0.25, "a": 0.75 - p_home})
        .clip(1e-6)
        .map(lambda v: __import__("math").log(v))
    )
    from src.backtest.calibration import market_outcomes

    ref = LogisticRegression(C=100, max_iter=1000).fit(x.to_numpy(), market_outcomes(pred, "1x2"))
    assert abs(ref.predict_proba(x.to_numpy()) - a).max() < 1e-3
    other, reason = live.load_calibrator(SETTINGS, "dc-2")
    assert other is None and "dc-1" in reason


def test_exchange_prices_are_stored_but_never_taken():
    """betfair_ex_eu: no 1X2 margin check (back prices sum to ~100 %), never
    a best price nor in the market average."""
    import numpy as np

    from src.alerts.telegram_bot import market_probabilities
    from src.betting.implied import implied_probabilities
    from src.betting.value import best_prices, live_price_exclusions

    assert "betfair_ex_eu" in SETTINGS.source("odds_api")["bookmakers"]
    assert "sport888" not in SETTINGS.source("odds_api")["bookmakers"]
    assert len(SETTINGS.source("odds_api")["bookmakers"]) <= 10  # 1 region
    exclude = live_price_exclusions(SETTINGS)
    assert {"Max", "Avg", "BFE", "betfair_ex_eu"} <= set(exclude)
    ev = with_names(event("e1", "Team 1", "Team 2", KICKOFF, [
        book("betfair_ex_eu", 2.02, 3.75, 4.3),  # margin -0.4 %
        book("williamhill", 1.95, 3.5, 4.0),
    ]))  # fmt: skip
    rows, issues, _ = parse_odds([ev], {"e1": 1}, NOW, exchanges=("betfair_ex_eu",))
    assert issues == [] and {r["bookmaker"] for r in rows} == {"betfair_ex_eu", "williamhill"}
    _, issues, _ = parse_odds([ev], {"e1": 1}, NOW)
    assert any("betfair_ex_eu / 1X2 : marge" in i for i in issues)  # checked without the flag
    odds = pd.DataFrame(rows).assign(is_closing=False)
    best = best_prices(odds, exclude)
    home = best[(best["market"] == "1X2") & (best["selection"] == "H")].iloc[0]
    assert (home["bookmaker"], home["price"]) == ("williamhill", 1.95)
    consensus = market_probabilities(odds, exclude)
    wh = implied_probabilities(np.array([[1.95, 3.5, 4.0]]))[0]
    assert consensus[(1, "1X2", "H")] == pytest.approx(wh[0])
