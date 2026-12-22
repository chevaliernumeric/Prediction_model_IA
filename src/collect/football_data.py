"""Historical results and odds from football-data.co.uk.

Usage:
    python -m src.collect.football_data --leagues E0 F1 --seasons 6

Loads, for N complete seasons plus the current one: results, 1X2 and
over/under 2.5 odds of every bookmaker present in the file (pre-closing and
closing), market maximum/average odds, shots, shots on target and xG. Raw files are kept in
data/raw/football_data/. Loading is idempotent. Unknown team names are
reported, never guessed.

Column codes come from https://football-data.co.uk/notes.txt.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, tzinfo
from pathlib import Path
from typing import NamedTuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from sqlalchemy import Engine, func, insert, inspect, select
from sqlalchemy.orm import Session

from src.collect import meetings
from src.collect.team_aliases import (
    DEFAULT_ALIASES_PATH,
    alias_map,
    load_team_specs,
    sync_team_aliases,
)
from src.config import PROJECT_ROOT, Settings, load_settings
from src.db import Match, MatchStats, Odds, get_engine, session_scope

SOURCE = "football_data"
USER_AGENT = "football-prediction/0.1 (personal, non-commercial use)"

# --- Column mapping ------------------------------------------------------------

# 1X2 bookmaker prefixes documented in notes.txt, plus SKB: present in the
# 2026/27 files but not documented (notes.txt only lists SK = Skybet). Codes are
# stored as they appear in the file; only P (Pinnacle) is stored as PS.
BOOKMAKERS_1X2 = (
    "1XB", "B365", "BF", "BFD", "BFE", "BMGM", "BS", "BV", "BW", "CL", "GB", "IW",
    "LB", "P", "PP", "PS", "SB", "SJ", "SK", "SKB", "SO", "SY", "VC", "WH", "Max", "Avg",
)  # fmt: skip
BOOKMAKERS_OU25 = ("B365", "BFE", "GB", "P", "Max", "Avg")
STORED_BOOKMAKER = {"P": "PS"}  # notes.txt: "PSH and PH = Pinnacle", "P>2.5 = Pinnacle"

# Known columns that are deliberately not loaded as odds.
NON_ODDS_COLUMNS = frozenset((
    "Div", "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HG", "AG", "Res",
    "HTHG", "HTAG", "HTR", "Attendance", "Referee", "HxG", "AxG", "HS", "AS", "HST", "AST",
    "HHW", "AHW", "HC", "AC", "HF", "AF", "HFKC", "AFKC", "HO", "AO", "HY", "AY", "HR", "AR",
    "HBP", "ABP", "Bb1X2", "BbOU", "BbAH",
))  # fmt: skip


class OddsColumn(NamedTuple):
    column: str
    bookmaker: str
    market: str
    selection: str
    is_closing: bool


def _build_odds_columns() -> dict[str, OddsColumn]:
    columns: dict[str, OddsColumn] = {}

    def add(column: str, prefix: str, market: str, selection: str, closing: bool) -> None:
        if column in columns:  # guard against ambiguous prefixes
            raise RuntimeError(f"Ambiguous football-data column {column}")
        bookmaker = STORED_BOOKMAKER.get(prefix, prefix)
        columns[column] = OddsColumn(column, bookmaker, market, selection, closing)

    for prefix in BOOKMAKERS_1X2:
        for closing in (False, True):
            for code, selection in (("H", "H"), ("D", "D"), ("A", "A")):
                add(f"{prefix}{'C' if closing else ''}{code}", prefix, "1X2", selection, closing)
    for prefix in BOOKMAKERS_OU25:
        for closing in (False, True):
            for code, selection in ((">2.5", "OVER"), ("<2.5", "UNDER")):
                add(f"{prefix}{'C' if closing else ''}{code}", prefix, "OU25", selection, closing)
    return columns


ODDS_COLUMNS = _build_odds_columns()


def _is_ignored_column(column: str) -> bool:
    """Known columns not loaded: stats, Asian handicap, BetBrain aggregates."""
    return column in NON_ODDS_COLUMNS or "AH" in column or column.startswith("Bb")


def classify_columns(columns: Iterable[str]) -> tuple[list[OddsColumn], list[str]]:
    """Split a header into loadable odds columns and unrecognised columns."""
    odds, unknown = [], []
    for column in columns:
        if column in ODDS_COLUMNS:
            odds.append(ODDS_COLUMNS[column])
        elif not _is_ignored_column(column):
            unknown.append(column)
    return odds, unknown


# --- Seasons -------------------------------------------------------------------


def season_start_for(day: date) -> int:
    """A season starts on 1 July: 2026-12-04 -> 2026 (season 2026/27)."""
    return day.year if day.month >= 7 else day.year - 1


def seasons_to_load(complete_seasons: int, today: date) -> list[int]:
    current = season_start_for(today)
    return list(range(current - complete_seasons, current + 1))


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    return f"{start_year}-{start_year + 1}"


# --- Parsing -------------------------------------------------------------------


@dataclass(frozen=True)
class RowIssue:
    line: int  # line number in the CSV file (header = line 1)
    reason: str  # user-facing, French
    detail: str = ""


@dataclass(frozen=True)
class ParsedRow:
    line: int
    home: str
    away: str
    kickoff_utc: datetime
    home_goals: int | None
    away_goals: int | None
    odds: tuple[tuple[OddsColumn, float], ...]
    shots_home: int | None = None
    shots_away: int | None = None
    xg_home: float | None = None
    xg_away: float | None = None
    shots_on_target_home: int | None = None
    shots_on_target_away: int | None = None
    corners_home: int | None = None
    corners_away: int | None = None
    yellow_home: int | None = None
    yellow_away: int | None = None
    red_home: int | None = None
    red_away: int | None = None
    ht_goals_home: int | None = None
    ht_goals_away: int | None = None


@dataclass
class ParsedFile:
    rows: list[ParsedRow] = field(default_factory=list)
    issues: list[RowIssue] = field(default_factory=list)
    unknown_columns: list[str] = field(default_factory=list)
    invalid_values: Counter[str] = field(default_factory=Counter)  # column -> count


def _parse_kickoff(day: str, hour: str, source_tz: tzinfo) -> datetime:
    fmt = "%d/%m/%Y" if len(day) == 10 else "%d/%m/%y"
    local = datetime.strptime(f"{day} {hour}", f"{fmt} %H:%M").replace(tzinfo=source_tz)
    return local.astimezone(UTC)


def _to_float(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _goal(value: str) -> int | None:
    number = _to_float(value)
    if number is None or number < 0 or not number.is_integer():
        raise ValueError(value)
    return int(number)


def parse_csv(path: Path, league: str, source_tz: tzinfo) -> ParsedFile:
    """Parse one football-data CSV. Never fills in missing values."""
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(lambda col: col.str.strip())
    parsed = ParsedFile()
    odds_columns, parsed.unknown_columns = classify_columns(df.columns)
    # A pair met twice on the same day = a duplicated line. On different days it
    # is a repeated meeting (play-offs, Scottish split), kept (22/12/2026).
    seen_pairs: set[tuple[str, str, date]] = set()

    for index, record in enumerate(df.to_dict("records")):
        line = index + 2
        if not any(record.values()):
            continue  # blank line
        home, away = record.get("HomeTeam", ""), record.get("AwayTeam", "")
        div = record.get("Div", league)
        if div != league:
            parsed.issues.append(RowIssue(line, "championnat inattendu", div))
            continue
        if not home or not away:
            parsed.issues.append(RowIssue(line, "équipe manquante"))
            continue
        if home == away:
            parsed.issues.append(RowIssue(line, "même équipe à domicile et à l'extérieur", home))
            continue
        if not record.get("Date") or not record.get("Time"):
            parsed.issues.append(
                RowIssue(line, "date ou heure manquante", f"{record.get('Date', '')!r}")
            )
            continue
        try:
            kickoff = _parse_kickoff(record["Date"], record["Time"], source_tz)
        except ValueError:
            parsed.issues.append(
                RowIssue(line, "date ou heure illisible", f"{record['Date']} {record['Time']}")
            )
            continue
        if (home, away, kickoff.date()) in seen_pairs:
            parsed.issues.append(
                RowIssue(line, "match en double dans le fichier", f"{home}-{away}")
            )
            continue

        hg, ag = record.get("FTHG", ""), record.get("FTAG", "")
        if bool(hg) != bool(ag):
            parsed.issues.append(RowIssue(line, "score incomplet", f"{hg!r}-{ag!r}"))
            continue
        try:
            home_goals, away_goals = (_goal(hg), _goal(ag)) if hg else (None, None)
        except ValueError:
            parsed.issues.append(RowIssue(line, "score illisible", f"{hg}-{ag}"))
            continue

        prices = []
        for col in odds_columns:
            raw = record.get(col.column, "")
            if not raw:
                continue  # missing price: stays missing
            price = _to_float(raw)
            if price is None or price <= 1:
                parsed.invalid_values[col.column] += 1
                continue
            prices.append((col, price))

        stats: dict[str, float | int | None] = {}
        for column, key, cast in (
            ("HS", "shots_home", int),
            ("AS", "shots_away", int),
            ("HST", "shots_on_target_home", int),
            ("AST", "shots_on_target_away", int),
            ("HC", "corners_home", int),
            ("AC", "corners_away", int),
            ("HY", "yellow_home", int),
            ("AY", "yellow_away", int),
            ("HR", "red_home", int),
            ("AR", "red_away", int),
            ("HTHG", "ht_goals_home", int),
            ("HTAG", "ht_goals_away", int),
            ("HxG", "xg_home", float),
            ("AxG", "xg_away", float),
        ):
            raw = record.get(column, "")
            number = _to_float(raw) if raw else None
            if raw and (number is None or number < 0 or (cast is int and not number.is_integer())):
                parsed.invalid_values[column] += 1
                number = None
            stats[key] = cast(number) if number is not None else None

        seen_pairs.add((home, away, kickoff.date()))
        parsed.rows.append(
            ParsedRow(line, home, away, kickoff, home_goals, away_goals, tuple(prices), **stats)
        )
    return parsed


# --- Download ------------------------------------------------------------------


def http_fetch(url: str, timeout: float) -> bytes:
    response = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    return response.content


@dataclass(frozen=True)
class FetchOutcome:
    path: Path | None
    status: str  # cache | downloaded | stale_cache | missing | error
    detail: str = ""


class RawFileStore:
    """Downloads files into raw_dir, with a minimum delay between requests."""

    def __init__(
        self,
        raw_dir: Path,
        delay_seconds: float,
        refresh_hours: float,
        timeout_seconds: float = 30,
        fetch: Callable[[str, float], bytes] = http_fetch,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.raw_dir = raw_dir
        self.delay_seconds = delay_seconds
        self.refresh_seconds = refresh_hours * 3600
        self.timeout_seconds = timeout_seconds
        self._fetch, self._sleep, self._monotonic, self._now = fetch, sleep, monotonic, now
        self._last_request: float | None = None

    def path_for(self, season: str, league: str) -> Path:
        return self.raw_dir / season / f"{league}.csv"

    def _throttle(self) -> None:
        if self._last_request is not None:
            wait = self.delay_seconds - (self._monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._monotonic()

    def get(self, url: str, path: Path, refresh: bool, offline: bool) -> FetchOutcome:
        if path.exists():
            fresh = not refresh or self._now() - path.stat().st_mtime < self.refresh_seconds
            if fresh or offline:
                return FetchOutcome(path, "cache")
        elif offline:
            return FetchOutcome(None, "missing", "absent en local (mode hors ligne)")

        self._throttle()
        try:
            content = self._fetch(url, self.timeout_seconds)
        except requests.RequestException as exc:
            detail = str(exc)
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                detail = f"HTTP {exc.response.status_code}"
            if path.exists():
                return FetchOutcome(path, "stale_cache", detail)
            return FetchOutcome(None, "error", detail)

        if not content.decode("utf-8-sig", errors="replace").startswith("Div,"):
            if path.exists():
                return FetchOutcome(path, "stale_cache", "contenu inattendu")
            return FetchOutcome(None, "error", "contenu inattendu (pas un CSV football-data)")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".csv.tmp")
        tmp.write_bytes(content)
        tmp.replace(path)
        return FetchOutcome(path, "downloaded")


# --- Loading -------------------------------------------------------------------


@dataclass
class LoadResult:
    matches_inserted: int = 0
    matches_updated: int = 0
    odds_inserted: int = 0
    odds_updated: int = 0
    unknown_teams: Counter[str] = field(default_factory=Counter)  # name -> rows
    issues: list[RowIssue] = field(default_factory=list)


def load_parsed(
    session: Session, parsed: ParsedFile, league: str, season: str, aliases: dict[str, int]
) -> LoadResult:
    """Upsert matches, odds and stats of one parsed file (idempotent)."""
    result = LoadResult()
    existing: dict[tuple[int, int], list[Match]] = defaultdict(list)
    for m in session.scalars(select(Match).where(Match.league == league, Match.season == season)):
        existing[(m.home_team_id, m.away_team_id)].append(m)
    by_pair: dict[tuple[int, int], list[ParsedRow]] = defaultdict(list)
    for row in parsed.rows:
        unknown = [name for name in (row.home, row.away) if name not in aliases]
        if unknown:
            for name in unknown:
                result.unknown_teams[name] += 1
            result.issues.append(RowIssue(row.line, "équipe non reconnue", ", ".join(unknown)))
            continue
        by_pair[(aliases[row.home], aliases[row.away])].append(row)
    # Repeated meetings of a pair (src/collect/meetings.py): each row goes to the
    # meeting with the closest kick-off, else becomes the next meeting.
    targets: dict[int, tuple[tuple[int, int], Match | None]] = {}
    for key, rows in by_pair.items():
        rows.sort(key=lambda r: r.kickoff_utc)
        for row, match in zip(rows, meetings.assign([r.kickoff_utc for r in rows],
                                                    existing[key]), strict=True):  # fmt: skip
            targets[row.line] = (key, match)

    loaded: list[tuple[ParsedRow, Match]] = []
    for row in sorted((r for rows in by_pair.values() for r in rows), key=lambda r: r.line):
        key, match = targets[row.line]
        status = "FINISHED" if row.home_goals is not None else "SCHEDULED"
        values = {
            "kickoff_utc": row.kickoff_utc,
            "home_goals": row.home_goals,
            "away_goals": row.away_goals,
            "status": status,
        }
        if match is None:
            match = Match(
                league=league, season=season, home_team_id=key[0], away_team_id=key[1],
                meeting=meetings.next_meeting(existing[key]), **values,
            )  # fmt: skip
            session.add(match)
            existing[key].append(match)
            result.matches_inserted += 1
        elif any(getattr(match, k) != v for k, v in values.items()):
            for k, v in values.items():
                setattr(match, k, v)
            result.matches_updated += 1
        loaded.append((row, match))
    session.flush()

    match_ids = [m.id for _, m in loaded]
    current_odds = {
        (o.match_id, o.bookmaker, o.market, o.selection, o.is_closing): o
        for o in session.scalars(
            select(Odds).where(Odds.source == SOURCE, Odds.match_id.in_(match_ids))
        )
    } if match_ids else {}  # fmt: skip
    current_stats = {
        s.match_id: s
        for s in session.scalars(select(MatchStats).where(MatchStats.match_id.in_(match_ids)))
    } if match_ids else {}  # fmt: skip

    new_odds = []
    for row, match in loaded:
        for col, price in row.odds:
            key = (match.id, col.bookmaker, col.market, col.selection, col.is_closing)
            current = current_odds.get(key)
            if current is None:
                new_odds.append(
                    {
                        "match_id": match.id,
                        "source": SOURCE,
                        "bookmaker": col.bookmaker,
                        "market": col.market,
                        "selection": col.selection,
                        "price": price,
                        "captured_at": None,  # not given by the source, never guessed
                        "is_closing": col.is_closing,
                    }
                )
            elif current.price != price:
                current.price = price
                result.odds_updated += 1

        stats = {
            "shots_home": row.shots_home,
            "shots_away": row.shots_away,
            "shots_on_target_home": row.shots_on_target_home,
            "shots_on_target_away": row.shots_on_target_away,
            "corners_home": row.corners_home,
            "corners_away": row.corners_away,
            "yellow_home": row.yellow_home,
            "yellow_away": row.yellow_away,
            "red_home": row.red_home,
            "red_away": row.red_away,
            "ht_goals_home": row.ht_goals_home,
            "ht_goals_away": row.ht_goals_away,
            "xg_home": row.xg_home,
            "xg_away": row.xg_away,
        }
        current = current_stats.get(match.id)
        if current is None and any(v is not None for v in stats.values()):
            session.add(MatchStats(match_id=match.id, source=SOURCE, **stats))
        elif current is not None and current.source == SOURCE:
            for k, v in stats.items():
                setattr(current, k, v)

    if new_odds:
        session.execute(insert(Odds), new_odds)
    result.odds_inserted = len(new_odds)
    session.flush()
    return result


def coverage(session: Session, league: str, season: str) -> tuple[int, int, int]:
    """(matches, matches with pre-closing odds, matches with closing odds)."""
    n_matches = session.scalar(
        select(func.count())
        .select_from(Match)
        .where(Match.league == league, Match.season == season)
    )

    def with_odds(closing: bool) -> int:
        return session.scalar(
            select(func.count(func.distinct(Odds.match_id)))
            .join(Match, Match.id == Odds.match_id)
            .where(
                Match.league == league,
                Match.season == season,
                Odds.source == SOURCE,
                Odds.is_closing == closing,
            )
        )

    return n_matches, with_odds(False), with_odds(True)


# --- Orchestration and report ----------------------------------------------------


@dataclass
class FileReport:
    league: str
    season: str
    fetch: FetchOutcome
    rows_in_file: int = 0
    issues: list[RowIssue] = field(default_factory=list)
    unknown_columns: list[str] = field(default_factory=list)
    invalid_values: Counter[str] = field(default_factory=Counter)
    load: LoadResult | None = None
    matches: int = 0
    with_odds: int = 0
    with_closing: int = 0


@dataclass
class CollectionReport:
    started_at: datetime
    files: list[FileReport] = field(default_factory=list)
    unknown_teams: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    @property
    def has_errors(self) -> bool:
        return any(f.fetch.status in ("error", "missing") for f in self.files)


def collect(
    engine: Engine,
    settings: Settings,
    leagues: Sequence[str],
    complete_seasons: int,
    store: RawFileStore,
    today: date,
    offline: bool = False,
    aliases_path: Path = DEFAULT_ALIASES_PATH,
) -> CollectionReport:
    source = settings.source("football_data")
    source_tz = ZoneInfo(source["source_timezone"])
    report = CollectionReport(started_at=datetime.now(settings.timezone))
    current = season_start_for(today)

    with session_scope(engine) as session:
        sync_team_aliases(session, load_team_specs(aliases_path))

    for start_year in seasons_to_load(complete_seasons, today):
        for league in leagues:
            code, label = season_code(start_year), season_label(start_year)
            url = source["season_url"].format(season=code, league=league)
            outcome = store.get(
                url, store.path_for(code, league), refresh=start_year == current, offline=offline
            )
            file_report = FileReport(league, label, outcome)
            report.files.append(file_report)
            if outcome.path is None:
                continue
            parsed = parse_csv(outcome.path, league, source_tz)
            file_report.rows_in_file = len(parsed.rows) + len(parsed.issues)
            file_report.unknown_columns = parsed.unknown_columns
            file_report.invalid_values = parsed.invalid_values
            with session_scope(engine) as session:
                load = load_parsed(session, parsed, league, label, alias_map(session, SOURCE))
                file_report.load = load
                file_report.issues = parsed.issues + load.issues
                for name in load.unknown_teams:
                    report.unknown_teams[name].append(f"{league} {label}")
                session.flush()
                file_report.matches, file_report.with_odds, file_report.with_closing = coverage(
                    session, league, label
                )
    return report


_FETCH_LABELS = {
    "cache": "copie locale",
    "downloaded": "téléchargé",
    "stale_cache": "local (échec)",
    "missing": "absent",
    "error": "erreur",
}


def _pct(part: int, total: int) -> str:
    if total == 0:
        return "     -"
    return f"{100 * part / total:5.1f} %".replace(".", ",")


def format_report(report: CollectionReport) -> str:
    """User-facing summary, in French."""
    lines = [
        f"Collecte football-data.co.uk - {report.started_at:%d/%m/%Y %H:%M} (Africa/Dakar)",
        "",
        f"{'Ligue':<6}{'Saison':<11}{'Fichier':<14}{'Matchs':>7}{'Avec cotes':>12}"
        f"{'Avec clôture':>14}{'Rejetées':>10}",
    ]
    for f in report.files:
        lines.append(
            f"{f.league:<6}{f.season:<11}{_FETCH_LABELS[f.fetch.status]:<14}{f.matches:>7}"
            f"{_pct(f.with_odds, f.matches):>12}{_pct(f.with_closing, f.matches):>14}"
            f"{len(f.issues):>10}"
        )

    total = sum(f.matches for f in report.files)
    lines += [
        "",
        f"Total : {total} matchs, {_pct(sum(f.with_odds for f in report.files), total).strip()}"
        f" avec cotes, {_pct(sum(f.with_closing for f in report.files), total).strip()}"
        " avec cotes de clôture.",
    ]
    inserted = sum(f.load.matches_inserted for f in report.files if f.load)
    updated = sum(f.load.matches_updated for f in report.files if f.load)
    odds_new = sum(f.load.odds_inserted for f in report.files if f.load)
    odds_upd = sum(f.load.odds_updated for f in report.files if f.load)
    lines.append(
        f"Cette exécution : {inserted} matchs ajoutés, {updated} mis à jour, "
        f"{odds_new} cotes ajoutées, {odds_upd} mises à jour."
    )

    lines += ["", "Équipes non reconnues (à ajouter dans config/team_aliases.yaml) :"]
    if report.unknown_teams:
        for name, where in sorted(report.unknown_teams.items()):
            lines.append(f"  - {name!r} : {', '.join(where)}")
    else:
        lines.append("  aucune")

    problems = [f for f in report.files if f.fetch.status != "cache" and f.fetch.detail]
    if problems:
        lines += ["", "Fichiers :"]
        lines += [f"  - {f.league} {f.season} : {f.fetch.detail}" for f in problems]

    unknown_columns = sorted({c for f in report.files for c in f.unknown_columns})
    if unknown_columns:
        lines += ["", f"Colonnes non reconnues (non chargées) : {', '.join(unknown_columns)}"]

    invalid: Counter[str] = Counter()
    for f in report.files:
        invalid.update(f.invalid_values)
    if invalid:
        detail = ", ".join(f"{c} ({n})" for c, n in sorted(invalid.items()))
        lines += ["", f"Valeurs ignorées (0, illisibles ou cote <= 1) : {detail}"]

    rejected = [(f, i) for f in report.files for i in f.issues if i.reason != "équipe non reconnue"]
    if rejected:
        lines += ["", "Lignes rejetées :"]
        for f, issue in rejected[:30]:
            detail = f" ({issue.detail})" if issue.detail else ""
            lines.append(f"  - {f.league} {f.season} ligne {issue.line} : {issue.reason}{detail}")
        if len(rejected) > 30:
            lines.append(f"  ... et {len(rejected) - 30} autres")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accents when piped on Windows
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Collecte historique football-data.co.uk")
    parser.add_argument("--leagues", nargs="+", choices=settings.history_leagues, required=True)
    parser.add_argument(
        "--seasons",
        type=int,
        default=settings.complete_seasons,
        help="nombre de saisons complètes, en plus de la saison en cours",
    )
    parser.add_argument("--offline", action="store_true", help="copies locales uniquement")
    parser.add_argument("--db-url", help="base de données (par défaut : configuration)")
    args = parser.parse_args(argv)
    if args.seasons < 1:
        parser.error("--seasons doit être au moins 1")

    engine = get_engine(args.db_url)
    if not inspect(engine).has_table("odds"):
        print("Base non initialisée : lancez d'abord « alembic upgrade head ».", file=sys.stderr)
        return 2

    source = settings.source("football_data")
    store = RawFileStore(
        raw_dir=PROJECT_ROOT / source["raw_dir"],
        delay_seconds=source["request_delay_seconds"],
        refresh_hours=source["current_season_refresh_hours"],
        timeout_seconds=source["request_timeout_seconds"],
    )
    report = collect(
        engine,
        settings,
        args.leagues,
        args.seasons,
        store,
        today=datetime.now(settings.timezone).date(),
        offline=args.offline,
    )
    print(format_report(report))
    engine.dispose()
    return 1 if report.has_errors else 0


if __name__ == "__main__":
    sys.exit(main())
