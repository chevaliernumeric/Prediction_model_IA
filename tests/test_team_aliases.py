"""Tests for src.collect.team_aliases."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select

from src.collect.team_aliases import (
    TeamSpec,
    alias_map,
    load_team_specs,
    sync_team_aliases,
)
from src.config import ConfigError
from src.db import Team, TeamAlias, create_schema, get_engine, session_scope


@pytest.fixture
def engine():
    eng = get_engine("sqlite://")
    create_schema(eng)
    yield eng
    eng.dispose()


def test_project_aliases_file_is_valid():
    specs = load_team_specs()
    # E0 + F1 (59), D1, I1, SP1 (90), lower divisions (167), P1 (29), SA (18), UECL (30),
    # research leagues N1, B1, SC0, T1, G1 (117 new, 7 already listed for the UECL)
    assert len(specs) == 510
    by_name = {s.name: s for s in specs}
    assert by_name["Nott'm Forest"].aliases == {
        "football_data": ("Nott'm Forest",),
        "odds_api": ("Nottingham Forest",),
    }
    assert by_name["Monaco"].country == "Monaco"
    assert by_name["Paris SG"].country == "France"


@pytest.mark.parametrize(
    "content",
    [
        "teams:\n  - name: A\n  - name: A\n",
        "teams:\n  - name: A\n    aliases: {fd: [X]}\n  - name: B\n    aliases: {fd: [X]}\n",
        "teams:\n  - country: England\n",
        "teams:\n  - name: A\n    aliases: {fd: X}\n",
        "clubs: []\n",
    ],
)
def test_invalid_aliases_file_rejected(tmp_path, content):
    path = tmp_path / "aliases.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_team_specs(path)


def test_sync_is_idempotent(engine):
    specs = load_team_specs()
    with session_scope(engine) as s:
        first = sync_team_aliases(s, specs)
    with session_scope(engine) as s:
        second = sync_team_aliases(s, specs)
        assert s.scalar(select(func.count(Team.id))) == 510
        # 469 football_data (124 for the leagues added on 22/12/2026) + 238 odds_api
        # (31 UECL clubs added on 17/12/2026, 32 B1 and N1 teams and Braga on 22/12/2026,
        # 24 Championship teams on 01/01/2027)
        assert s.scalar(select(func.count(TeamAlias.id))) == 707
    assert (first.teams_created, first.aliases_created) == (510, 707)
    assert (second.teams_created, second.aliases_created) == (0, 0)


def test_alias_map_is_exact_and_per_source(engine):
    specs = [
        TeamSpec("Man United", "England", {"football_data": ("Man United",),
                                           "odds_api": ("Manchester United",)}),
    ]  # fmt: skip
    with session_scope(engine) as s:
        sync_team_aliases(s, specs)
        fd = alias_map(s, "football_data")
        assert set(fd) == {"Man United"}
        assert "man united" not in fd  # no fuzzy matching
        assert set(alias_map(s, "odds_api")) == {"Manchester United"}


def test_alias_moved_in_file_is_remapped(engine):
    with session_scope(engine) as s:
        sync_team_aliases(s, [TeamSpec("A", None, {"fd": ("X",)}), TeamSpec("B", None, {})])
    with session_scope(engine) as s:
        result = sync_team_aliases(
            s, [TeamSpec("A", None, {}), TeamSpec("B", None, {"fd": ("X",)})]
        )
        assert result.aliases_remapped == ["fd:X -> B"]
        team_b = s.scalars(select(Team).where(Team.name == "B")).one()
        assert alias_map(s, "fd") == {"X": team_b.id}
