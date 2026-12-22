"""Tests for src.collect.football_data (no network: fixtures + fake HTTP)."""

from __future__ import annotations

import os
import shutil
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import requests
from sqlalchemy import func, select

from src.collect.football_data import (
    ODDS_COLUMNS,
    SOURCE,
    RawFileStore,
    classify_columns,
    collect,
    coverage,
    format_report,
    load_parsed,
    main,
    parse_csv,
    season_code,
    season_label,
    season_start_for,
    seasons_to_load,
)
from src.collect.team_aliases import alias_map, load_team_specs, sync_team_aliases
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.db import Match, MatchStats, Odds, create_schema, get_engine, session_scope

FIXTURES = Path(__file__).parent / "fixtures" / "football_data"
E0_2021 = FIXTURES / "E0_2021_sample.csv"
F1_2627 = FIXTURES / "F1_2627_sample.csv"
LONDON = ZoneInfo("Europe/London")
E0_ODDS_COLUMNS = 64  # loadable odds columns in the 2020/21 header


@pytest.fixture
def engine():
    eng = get_engine("sqlite://")
    create_schema(eng)
    with session_scope(eng) as s:
        sync_team_aliases(s, load_team_specs())
    yield eng
    eng.dispose()


@pytest.fixture
def settings():
    return load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")


def _load(engine, path, league="E0", season="2020-2021"):
    parsed = parse_csv(path, league, LONDON)
    with session_scope(engine) as s:
        return load_parsed(s, parsed, league, season, alias_map(s, SOURCE))


# --- Seasons -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("day", "expected"),
    [(date(2026, 12, 4), 2026), (date(2027, 6, 30), 2026), (date(2026, 7, 1), 2026),
     (date(2026, 6, 30), 2025)],
)  # fmt: skip
def test_season_start(day, expected):
    assert season_start_for(day) == expected


def test_seasons_to_load_is_complete_seasons_plus_current():
    assert seasons_to_load(6, date(2026, 12, 4)) == [2020, 2021, 2022, 2023, 2024, 2025, 2026]


def test_season_codes():
    assert season_code(2020) == "2021"
    assert season_code(2099) == "9900"
    assert season_label(2026) == "2026-2027"


# --- Columns -------------------------------------------------------------------


def test_column_mapping_follows_notes():
    assert ODDS_COLUMNS["B365CH"] == ("B365CH", "B365", "1X2", "H", True)
    assert ODDS_COLUMNS["P>2.5"].bookmaker == "PS"  # Pinnacle over/under code is P
    assert ODDS_COLUMNS["PC<2.5"][1:] == ("PS", "OU25", "UNDER", True)
    assert ODDS_COLUMNS["BFD"][1:4] == ("BF", "1X2", "D")  # Betfair draw...
    assert ODDS_COLUMNS["BFDD"][1:4] == ("BFD", "1X2", "D")  # ...not Betfred
    assert ODDS_COLUMNS["BFEC>2.5"][1:] == ("BFE", "OU25", "OVER", True)
    assert ODDS_COLUMNS["SKBH"].bookmaker == "SKB"  # undocumented code, kept as is


def test_classify_columns_ignores_stats_and_reports_unknown():
    odds, unknown = classify_columns(["Div", "HC", "AC", "AHh", "B365AHH", "BbMxH", "AvgH", "ZZH"])
    assert [o.column for o in odds] == ["AvgH"]
    assert unknown == ["ZZH"]


def test_fixture_headers_are_fully_recognised():
    for path in (E0_2021, F1_2627):
        assert parse_csv(path, path.name[:2], LONDON).unknown_columns == []


# --- Parsing -------------------------------------------------------------------


def test_parse_real_rows_and_reject_broken_ones():
    parsed = parse_csv(E0_2021, "E0", LONDON)
    teams = [(r.home, r.away) for r in parsed.rows]
    assert teams == [
        ("Fulham", "Arsenal"),
        ("Crystal Palace", "Southampton"),
        ("Burnley", "Everton"),
        ("Equipe Fictive", "Arsenal"),  # unknown teams are rejected at load time
        ("Leeds", "Wolves"),
    ]
    assert {(i.line, i.reason) for i in parsed.issues} == {
        (6, "date ou heure manquante"),
        (8, "match en double dans le fichier"),
        (9, "score incomplet"),
    }


def test_kickoff_converted_from_london_time_to_utc():
    rows = parse_csv(E0_2021, "E0", LONDON).rows
    assert rows[0].kickoff_utc == datetime(2020, 9, 12, 11, 30, tzinfo=UTC)  # BST (UTC+1)
    assert rows[2].kickoff_utc == datetime(2020, 12, 5, 12, 30, tzinfo=UTC)  # GMT


def test_odds_values_never_guessed():
    parsed = parse_csv(E0_2021, "E0", LONDON)
    fulham = {c.column: p for c, p in parsed.rows[0].odds}
    assert len(fulham) == E0_ODDS_COLUMNS
    assert (fulham["B365H"], fulham["B365CH"], fulham["PSCH"]) == (6.0, 5.0, 5.48)
    leeds = {c.column: p for c, p in parsed.rows[4].odds}
    # B365H = 0, B365CH = "abc" -> ignored and counted; PSH empty -> stays missing.
    assert not {"B365H", "B365CH", "PSH"} & set(leeds)
    assert len(leeds) == E0_ODDS_COLUMNS - 3
    assert parsed.invalid_values == {"B365H": 1, "B365CH": 1}


def test_parse_recent_file_with_xg():
    parsed = parse_csv(F1_2627, "F1", LONDON)
    marseille = parsed.rows[0]
    assert (marseille.home_goals, marseille.away_goals) == (4, 0)
    assert (marseille.xg_home, marseille.xg_away) == (1.86, 0.19)
    assert (marseille.shots_home, marseille.shots_away) == (14, 5)
    assert (marseille.shots_on_target_home, marseille.shots_on_target_away) == (8, 2)
    assert (marseille.corners_home, marseille.corners_away) == (3, 4)
    assert (marseille.yellow_home, marseille.yellow_away) == (1, 2)
    assert (marseille.red_home, marseille.red_away) == (0, 1)
    assert (marseille.ht_goals_home, marseille.ht_goals_away) == (0, 0)
    assert (parsed.rows[1].ht_goals_home, parsed.rows[1].ht_goals_away) == (1, 0)
    assert marseille.kickoff_utc == datetime(2026, 8, 21, 18, 45, tzinfo=UTC)
    assert parsed.rows[1].kickoff_utc == datetime(2026, 11, 1, 14, 0, tzinfo=UTC)
    bookmakers = {c.bookmaker for c, _ in marseille.odds}
    assert {"PP", "SKB", "BFE", "Max", "Avg"} <= bookmakers
    assert "PS" not in bookmakers


def test_wrong_division_rejected(tmp_path):
    path = tmp_path / "x.csv"
    shutil.copy(F1_2627, path)
    parsed = parse_csv(path, "E0", LONDON)
    assert parsed.rows == []
    assert {i.reason for i in parsed.issues} == {"championnat inattendu"}


# --- Loading -------------------------------------------------------------------


def test_load_inserts_matches_odds_and_stats(engine):
    result = _load(engine, E0_2021)
    assert result.matches_inserted == 4
    assert result.unknown_teams == {"Equipe Fictive": 1}
    assert result.odds_inserted == 3 * E0_ODDS_COLUMNS + (E0_ODDS_COLUMNS - 3)
    with session_scope(engine) as s:
        match = s.scalars(select(Match).order_by(Match.kickoff_utc)).first()
        assert (match.status, match.home_goals, match.away_goals) == ("FINISHED", 0, 3)
        odds = s.scalars(select(Odds).where(Odds.match_id == match.id)).all()
        assert {o.source for o in odds} == {SOURCE}
        assert all(o.captured_at is None for o in odds)
        closing = {(o.bookmaker, o.selection): o.price for o in odds if o.is_closing}
        assert closing[("PS", "H")] == 5.48
        stats = s.scalars(select(MatchStats).where(MatchStats.match_id == match.id)).one()
        assert (stats.shots_home, stats.shots_away, stats.xg_home) == (5, 13, None)
        assert (stats.shots_on_target_home, stats.shots_on_target_away) == (2, 6)
        assert (stats.corners_home, stats.corners_away) == (2, 3)
        assert (stats.yellow_home, stats.yellow_away, stats.red_home, stats.red_away) == (
            2,
            2,
            0,
            0,
        )
        assert (stats.ht_goals_home, stats.ht_goals_away) == (0, 1)
        assert coverage(s, "E0", "2020-2021") == (4, 4, 4)


def test_load_is_idempotent(engine):
    _load(engine, E0_2021)
    with session_scope(engine) as s:
        before = (s.scalar(select(func.count(Match.id))), s.scalar(select(func.count(Odds.id))))
    again = _load(engine, E0_2021)
    assert (again.matches_inserted, again.matches_updated) == (0, 0)
    assert (again.odds_inserted, again.odds_updated) == (0, 0)
    with session_scope(engine) as s:
        after = (s.scalar(select(func.count(Match.id))), s.scalar(select(func.count(Odds.id))))
    assert after == before


def test_changed_price_is_updated_not_duplicated(engine, tmp_path):
    _load(engine, E0_2021)
    changed = tmp_path / "E0.csv"
    text = E0_2021.read_text(encoding="utf-8-sig")
    header = text.splitlines()[0].split(",")
    lines = text.splitlines()
    fields = lines[1].split(",")
    fields[header.index("AvgCH")] = "9.99"
    lines[1] = ",".join(fields)
    changed.write_text("\n".join(lines), encoding="utf-8")
    result = _load(engine, changed)
    assert (result.odds_inserted, result.odds_updated) == (0, 1)
    with session_scope(engine) as s:
        prices = s.scalars(
            select(Odds.price).where(
                Odds.bookmaker == "Avg", Odds.is_closing, Odds.selection == "H"
            )
        ).all()
    assert 9.99 in prices


def _repeated_file(tmp_path, dates):
    """The Fulham-Arsenal line of the sample, once per date (repeated meetings)."""
    lines = E0_2021.read_text(encoding="utf-8-sig").splitlines()
    out = [lines[0]]
    for day in dates:
        fields = lines[1].split(",")
        fields[1] = day
        out.append(",".join(fields))
    path = tmp_path / f"E0_{len(dates)}.csv"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def test_repeated_meetings_are_kept_and_numbered(engine, tmp_path):
    # Same pair on two days = two meetings; twice the same day = a duplicated line.
    path = _repeated_file(tmp_path, ["12/09/2020", "20/12/2020", "20/12/2020"])
    parsed = parse_csv(path, "E0", LONDON)
    assert len(parsed.rows) == 2
    assert [(i.line, i.reason) for i in parsed.issues] == [(4, "match en double dans le fichier")]
    result = _load(engine, path)
    assert result.matches_inserted == 2
    with session_scope(engine) as s:
        rows = s.execute(select(Match.meeting, Match.kickoff_utc).order_by(Match.meeting)).all()
    assert [(m, k.date()) for m, k in rows] == [(1, date(2020, 9, 12)), (2, date(2020, 12, 20))]
    # Reloaded with a third meeting: the first two are found again, not duplicated.
    third = _repeated_file(tmp_path, ["12/09/2020", "20/12/2020", "07/03/2021"])
    again = _load(engine, third)
    assert (again.matches_inserted, again.matches_updated) == (1, 0)
    with session_scope(engine) as s:
        assert s.scalars(select(Match.meeting).order_by(Match.meeting)).all() == [1, 2, 3]


def test_row_goes_to_the_live_meeting_with_the_closest_kickoff(engine, tmp_path):
    # A meeting created from The Odds API (SCHEDULED) gets the football-data
    # result of the same game, not the first meeting's.
    _load(engine, _repeated_file(tmp_path, ["12/09/2020"]))
    with session_scope(engine) as s:
        first = s.scalars(select(Match)).one()
        live = Match(
            league="E0", season="2020-2021", home_team_id=first.home_team_id,
            away_team_id=first.away_team_id, meeting=2, status="SCHEDULED",
            kickoff_utc=datetime(2020, 12, 20, 15, 0, tzinfo=UTC),
        )  # fmt: skip
        s.add(live)
        s.flush()
        live_id = live.id
    result = _load(engine, _repeated_file(tmp_path, ["12/09/2020", "20/12/2020"]))
    assert result.matches_inserted == 0
    with session_scope(engine) as s:
        live = s.get(Match, live_id)
        assert (live.status, live.home_goals, live.away_goals) == ("FINISHED", 0, 3)
        assert live.kickoff_utc == datetime(2020, 12, 20, 12, 30, tzinfo=UTC)  # GMT


# --- Download ------------------------------------------------------------------


class FakeHttp:
    def __init__(self, content=b"Div,Date\r\nE0,01/01/2021\r\n", error=None):
        self.calls, self.content, self.error = [], content, error

    def __call__(self, url, timeout):
        self.calls.append(url)
        if self.error:
            raise self.error
        return self.content


class FakeClock:
    def __init__(self):
        self.t, self.sleeps = 100.0, []

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += seconds


def _store(tmp_path, http, clock=None, refresh_hours=6):
    clock = clock or FakeClock()
    return RawFileStore(
        tmp_path, delay_seconds=3, refresh_hours=refresh_hours, fetch=http,
        sleep=clock.sleep, monotonic=clock.monotonic,
    )  # fmt: skip


def test_download_writes_raw_copy_and_waits_between_requests(tmp_path):
    http, clock = FakeHttp(), FakeClock()
    store = _store(tmp_path, http, clock)
    a = store.get("u1", store.path_for("2021", "E0"), refresh=False, offline=False)
    b = store.get("u2", store.path_for("2021", "F1"), refresh=False, offline=False)
    assert (a.status, b.status) == ("downloaded", "downloaded")
    assert a.path.read_bytes() == http.content
    assert clock.sleeps == [3]  # no wait before the first request


def test_complete_season_uses_cache(tmp_path):
    http = FakeHttp()
    store = _store(tmp_path, http)
    path = store.path_for("2021", "E0")
    store.get("u", path, refresh=False, offline=False)
    assert store.get("u", path, refresh=False, offline=False).status == "cache"
    assert len(http.calls) == 1


def test_current_season_refreshed_when_copy_is_old(tmp_path):
    http = FakeHttp()
    store = _store(tmp_path, http)
    path = store.path_for("2627", "E0")
    store.get("u", path, refresh=True, offline=False)
    assert store.get("u", path, refresh=True, offline=False).status == "cache"  # fresh copy
    old = path.stat().st_mtime - 7 * 3600
    os.utime(path, (old, old))
    assert store.get("u", path, refresh=True, offline=False).status == "downloaded"
    assert len(http.calls) == 2


def test_offline_never_downloads(tmp_path):
    http = FakeHttp()
    store = _store(tmp_path, http)
    outcome = store.get("u", store.path_for("2021", "E0"), refresh=True, offline=True)
    assert outcome.status == "missing" and outcome.path is None
    assert http.calls == []


def test_http_error_reported_and_old_copy_kept(tmp_path):
    response = requests.Response()
    response.status_code = 404
    store = _store(tmp_path, FakeHttp(error=requests.HTTPError(response=response)))
    path = store.path_for("2627", "E0")
    assert store.get("u", path, refresh=True, offline=False).detail == "HTTP 404"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"Div,old")
    old = path.stat().st_mtime - 7 * 3600
    os.utime(path, (old, old))
    outcome = store.get("u", path, refresh=True, offline=False)
    assert outcome.status == "stale_cache"
    assert path.read_bytes() == b"Div,old"


def test_unexpected_content_not_saved(tmp_path):
    store = _store(tmp_path, FakeHttp(content=b"<html>error</html>"))
    path = store.path_for("2021", "E0")
    assert store.get("u", path, refresh=False, offline=False).status == "error"
    assert not path.exists()


# --- End to end ------------------------------------------------------------------


def test_collect_and_report(engine, settings, tmp_path):
    raw = tmp_path / "raw"
    (raw / "2021").mkdir(parents=True)
    shutil.copy(E0_2021, raw / "2021" / "E0.csv")
    store = _store(raw, FakeHttp())
    report = collect(
        engine, settings, ["E0"], complete_seasons=1, store=store,
        today=date(2021, 3, 1), offline=True,
    )  # fmt: skip
    by_season = {f.season: f for f in report.files}
    assert by_season["2019-2020"].fetch.status == "missing"  # not downloaded offline
    assert by_season["2020-2021"].matches == 4
    assert report.has_errors
    assert dict(report.unknown_teams) == {"Equipe Fictive": ["E0 2020-2021"]}

    text = format_report(report)
    assert "E0    2020-2021  copie locale        4     100,0 %       100,0 %         4" in text
    assert "'Equipe Fictive' : E0 2020-2021" in text
    assert "ligne 6 : date ou heure manquante" in text
    assert "B365CH (1)" in text


def test_main_refuses_database_without_schema(tmp_path, capsys):
    url = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    assert main(["--leagues", "E0", "--db-url", url, "--offline"]) == 2
    assert "alembic upgrade head" in capsys.readouterr().err


def test_main_rejects_zero_seasons():
    with pytest.raises(SystemExit):
        main(["--leagues", "E0", "--seasons", "0"])
