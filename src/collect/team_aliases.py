"""Team name normalisation: config/team_aliases.yaml -> teams / team_aliases.

Unknown names are never matched approximately: callers report them so that a
human adds the alias to the YAML file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.config import PROJECT_ROOT, ConfigError
from src.db import Team, TeamAlias

DEFAULT_ALIASES_PATH = PROJECT_ROOT / "config" / "team_aliases.yaml"


@dataclass(frozen=True)
class TeamSpec:
    name: str
    country: str | None
    aliases: dict[str, tuple[str, ...]]  # source -> names used by that source


@dataclass
class SyncResult:
    teams_created: int = 0
    aliases_created: int = 0
    aliases_remapped: list[str] = field(default_factory=list)


def load_team_specs(path: Path = DEFAULT_ALIASES_PATH) -> list[TeamSpec]:
    """Read and validate the aliases file (no duplicate names or aliases)."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or not isinstance(raw.get("teams"), list):
        raise ConfigError(f"{path}: expected a 'teams' list")

    specs: list[TeamSpec] = []
    seen_names: set[str] = set()
    seen_aliases: dict[tuple[str, str], str] = {}
    for entry in raw["teams"]:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"{path}: team without a name: {entry!r}")
        if name in seen_names:
            raise ConfigError(f"{path}: duplicate team '{name}'")
        seen_names.add(name)

        aliases: dict[str, tuple[str, ...]] = {}
        for source, names in (entry.get("aliases") or {}).items():
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise ConfigError(f"{path}: aliases of '{name}' for '{source}' must be a list")
            for alias in names:
                other = seen_aliases.get((source, alias))
                if other is not None:
                    raise ConfigError(
                        f"{path}: alias '{alias}' ({source}) used by '{other}' and '{name}'"
                    )
                seen_aliases[(source, alias)] = name
            aliases[source] = tuple(names)
        specs.append(TeamSpec(name=name, country=entry.get("country"), aliases=aliases))
    return specs


def sync_team_aliases(session: Session, specs: list[TeamSpec]) -> SyncResult:
    """Create missing teams/aliases; remap an alias if the file moved it."""
    result = SyncResult()
    teams = {t.name: t for t in session.scalars(select(Team))}
    for spec in specs:
        team = teams.get(spec.name)
        if team is None:
            team = Team(name=spec.name, country=spec.country)
            session.add(team)
            teams[spec.name] = team
            result.teams_created += 1
        elif spec.country and team.country != spec.country:
            team.country = spec.country
    session.flush()

    existing = {(a.source, a.alias): a for a in session.scalars(select(TeamAlias))}
    for spec in specs:
        team_id = teams[spec.name].id
        for source, names in spec.aliases.items():
            for alias in names:
                row = existing.get((source, alias))
                if row is None:
                    session.add(TeamAlias(source=source, alias=alias, team_id=team_id))
                    result.aliases_created += 1
                elif row.team_id != team_id:
                    row.team_id = team_id
                    result.aliases_remapped.append(f"{source}:{alias} -> {spec.name}")
    session.flush()
    return result


def alias_map(session: Session, source: str) -> dict[str, int]:
    """Exact name -> team_id for one source."""
    rows = session.execute(
        select(TeamAlias.alias, TeamAlias.team_id).where(TeamAlias.source == source)
    ).all()
    return {alias: team_id for alias, team_id in rows}
