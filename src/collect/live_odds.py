"""Current 1X2 and over/under 2.5 odds from several bookmakers (The Odds API),
stored in `odds` with source odds_api and captured_at = the market's
last_update (when the API last saw that price), capped at the time the response
was received: the API clock runs a few seconds ahead, and a price can never be
known later than it reached us.

Checks (an issue is reported, the price is not stored):
    price <= 1, missing price, 1X2 incomplete or margin outside
    [alerts.min_margin_1x2, alerts.max_margin_1x2], unknown team names.
Events already under way are ignored (the API then serves in-play odds).
Only the totals_point (2.5) line goes to `odds`; a missing 2.5 line stays
missing. The other lines are stored apart (total_lines), for the anchored
forecasts only: a failure there never blocks the odds.

Closing price: mark_closing() flags, for each match, bookmaker, market and
selection, the last price captured before kick-off as is_closing, when it was
captured at most max_age before kick-off (live.closing.live_max_age_minutes):
an older snapshot is not a closing price.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
from sqlalchemy import Engine, select

from src.collect.fixtures import FixtureReport, match_events, parse_time
from src.collect.odds_api import ESSENTIAL, OddsApiClient, budget_allows
from src.db import Match, Odds, TotalLine, session_scope

log = logging.getLogger(__name__)
SOURCE = "odds_api"


@dataclass
class OddsReport:
    league: str
    priority: str
    skipped: str = ""  # reason when the call was not made (budget)
    credits: int = 0
    events: int = 0
    inserted: int = 0
    already_known: int = 0
    no_totals_line: int = 0
    issues: list[str] = field(default_factory=list)
    fixtures: FixtureReport = field(default_factory=FixtureReport)
    rows: list[dict[str, Any]] = field(default_factory=list)  # prices of this response


def parse_odds(
    events: list[dict[str, Any]],
    event_to_match: dict[str, int],
    now: datetime,
    totals_point: float = 2.5,
    margin_range: tuple[float, float] = (0.0, 0.15),
    received_at: datetime | None = None,
    exchanges: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Rows for `odds`, issues found, number of bookmakers without the 2.5 line.
    Exchanges have no 1X2 margin check (their back prices sum to about 100 %)."""
    rows, issues, no_totals = [], [], 0
    for event in events:
        match_id = event_to_match.get(event["id"])
        if match_id is None or parse_time(event["commence_time"]) <= now:
            continue
        label = f"{event['home_team']} - {event['away_team']}"
        for book in event.get("bookmakers", []):
            has_totals = False
            for market in book.get("markets", []):
                captured = parse_time(market.get("last_update") or book["last_update"])
                if received_at is not None and captured > received_at:
                    captured = received_at
                prices: dict[str, float] = {}
                if market["key"] == "h2h":
                    names = {event["home_team"]: "H", event["away_team"]: "A", "Draw": "D"}
                    for o in market.get("outcomes", []):
                        if o.get("name") in names:
                            prices[names[o["name"]]] = o.get("price")
                    db_market = "1X2"
                    expected = {"H", "D", "A"}
                elif market["key"] == "totals":
                    for o in market.get("outcomes", []):
                        if o.get("point") == totals_point and o.get("name") in ("Over", "Under"):
                            prices[o["name"].upper()] = o.get("price")
                    if not prices:
                        continue
                    has_totals = True
                    db_market = "OU25"
                    expected = {"OVER", "UNDER"}
                else:
                    continue
                bad = {s: p for s, p in prices.items() if not isinstance(p, int | float) or p <= 1}
                if bad or set(prices) != expected:
                    issues.append(
                        f"{label} / {book['key']} / {db_market} : cotes incohérentes "
                        f"ou incomplètes {prices}"
                    )
                    continue
                if db_market == "1X2" and book["key"] not in exchanges:
                    margin = sum(1 / p for p in prices.values()) - 1
                    if not margin_range[0] <= margin <= margin_range[1]:
                        issues.append(
                            f"{label} / {book['key']} / 1X2 : marge {margin:.1%} hors plage"
                        )
                        continue
                for selection, price in prices.items():
                    rows.append(
                        {
                            "match_id": match_id,
                            "source": SOURCE,
                            "bookmaker": book["key"],
                            "market": db_market,
                            "selection": selection,
                            "price": float(price),
                            "captured_at": captured,
                            "is_closing": False,
                        }
                    )
            if not has_totals:
                no_totals += 1
    return rows, issues, no_totals


def parse_total_lines(
    events: list[dict[str, Any]],
    event_to_match: dict[str, int],
    now: datetime,
    totals_point: float = 2.5,
    received_at: datetime | None = None,
) -> list[dict[str, Any]]:
    """Rows for `total_lines`: complete over / under pairs of the lines other
    than totals_point. An incomplete or invalid pair is left out."""
    rows = []
    for event in events:
        match_id = event_to_match.get(event["id"])
        if match_id is None or parse_time(event["commence_time"]) <= now:
            continue
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                if market["key"] != "totals":
                    continue
                captured = parse_time(market.get("last_update") or book["last_update"])
                if received_at is not None and captured > received_at:
                    captured = received_at
                lines: dict[float, dict[str, float]] = {}
                for o in market.get("outcomes", []):
                    point, price = o.get("point"), o.get("price")
                    if (
                        isinstance(point, int | float) and point > 0 and point != totals_point
                        and isinstance(price, int | float) and price > 1
                        and o.get("name") in ("Over", "Under")
                    ):  # fmt: skip
                        lines.setdefault(float(point), {})[o["name"].lower()] = float(price)
                rows += [
                    {"match_id": match_id, "source": SOURCE, "bookmaker": book["key"],
                     "line": line, **pair, "captured_at": captured}
                    for line, pair in lines.items() if set(pair) == {"over", "under"}
                ]  # fmt: skip
    return rows


def store_total_lines(engine: Engine, rows: list[dict[str, Any]]) -> int:
    """Insert the new lines (idempotent). Returns the number inserted."""
    if not rows:
        return 0
    inserted = 0
    with session_scope(engine) as s:
        existing = {
            (t.match_id, t.bookmaker, t.line, t.captured_at)
            for t in s.scalars(
                select(TotalLine).where(
                    TotalLine.source == SOURCE,
                    TotalLine.match_id.in_(sorted({r["match_id"] for r in rows})),
                )
            )
        }
        for r in rows:
            key = (r["match_id"], r["bookmaker"], r["line"], r["captured_at"])
            if key not in existing:
                existing.add(key)
                s.add(TotalLine(**r))
                inserted += 1
    return inserted


def store_odds(engine: Engine, rows: list[dict[str, Any]]) -> tuple[int, int]:
    """Insert new prices; a price already stored with the same capture time is
    skipped (idempotent). Returns (inserted, already known)."""
    if not rows:
        return 0, 0
    inserted = known = 0
    with session_scope(engine) as s:
        match_ids = sorted({r["match_id"] for r in rows})
        existing = {
            (o.match_id, o.bookmaker, o.market, o.selection, o.captured_at)
            for o in s.scalars(
                select(Odds).where(Odds.source == SOURCE, Odds.match_id.in_(match_ids))
            )
        }
        for r in rows:
            key = (r["match_id"], r["bookmaker"], r["market"], r["selection"], r["captured_at"])
            if key in existing:
                known += 1
                continue
            existing.add(key)
            s.add(Odds(**r))
            inserted += 1
    return inserted, known


def snapshot(
    client: OddsApiClient,
    engine: Engine,
    settings,
    league: str,
    start: datetime,
    end: datetime,
    now: datetime,
    priority: str = ESSENTIAL,
    markets: Sequence[str] | None = None,
    fresh: bool = False,
) -> OddsReport:
    """One /odds call for the matches of `league` kicking off in [start, end].
    markets: The Odds API keys (None = all the settings markets); fresh: never
    reuse a cached response."""
    config = settings.source("odds_api")
    report = OddsReport(league, priority)
    cost = client.odds_cost(markets)
    ok, reason = budget_allows(config, client.quota, priority, cost, now.date())
    if not ok:
        report.skipped = reason
        log.warning("Relevé %s %s non fait : %s", league, priority, reason)
        return report
    sport = settings.leagues[league].odds_api_sport_key
    response = client.odds(sport, start, end, markets, fresh)
    received_at = max(now, datetime.now(UTC))
    report.credits = response.cost
    events = response.data
    report.events = len(events)
    match_events(engine, league, events, now, report.fixtures)
    alerts = settings.alerts
    rows, issues, no_totals = parse_odds(
        events,
        report.fixtures.event_to_match,
        now,
        float(config["totals_point"]),
        (float(alerts["min_margin_1x2"]), float(alerts["max_margin_1x2"])),
        received_at,
        tuple(config.get("exchanges") or ()),
    )
    report.issues = issues + report.fixtures.problems
    report.no_totals_line = no_totals if "totals" in client.markets(markets) else 0
    report.rows = rows
    report.inserted, report.already_known = store_odds(engine, rows)
    try:  # information only: never blocks the odds of the paper bets
        store_total_lines(engine, parse_total_lines(
            events, report.fixtures.event_to_match, now, float(config["totals_point"]),
            received_at))  # fmt: skip
    except Exception as exc:  # noqa: BLE001
        log.exception("Autres lignes de buts non enregistrées")
        report.issues.append(f"Autres lignes de buts non enregistrées ({type(exc).__name__})")
    return report


def mark_closing(engine: Engine, match_ids: Sequence[int], max_age: timedelta | None = None) -> int:
    """For each match, the last odds_api price captured before kick-off (and
    no earlier than kick-off - max_age) becomes the closing price (per
    bookmaker, market and selection)."""
    marked = 0
    with session_scope(engine) as s:
        kickoff = dict(
            s.execute(
                select(Match.id, Match.kickoff_utc).where(Match.id.in_(list(match_ids)))
            ).all()
        )
        rows = s.scalars(
            select(Odds).where(Odds.source == SOURCE, Odds.match_id.in_(list(match_ids)))
        ).all()
        latest: dict[tuple, Odds] = {}
        for o in rows:
            o.is_closing = False
            if o.captured_at is None or o.captured_at >= kickoff[o.match_id]:
                continue
            if max_age is not None and o.captured_at < kickoff[o.match_id] - max_age:
                continue
            key = (o.match_id, o.bookmaker, o.market, o.selection)
            if key not in latest or o.captured_at > latest[key].captured_at:
                latest[key] = o
        s.flush()
        for o in latest.values():
            o.is_closing = True
            marked += 1
    return marked


def latest_prices(
    engine: Engine, match_ids: Sequence[int], at: datetime, max_age_minutes: float
) -> pd.DataFrame:
    """Most recent odds_api price per (match, bookmaker, market, selection)
    captured in [at - max_age, at]: what could be bet at time `at`."""
    columns = [
        "match_id",
        "bookmaker",
        "market",
        "selection",
        "price",
        "source",
        "captured_at",
        "is_closing",
    ]
    oldest = at - timedelta(minutes=max_age_minutes)
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                Odds.match_id,
                Odds.bookmaker,
                Odds.market,
                Odds.selection,
                Odds.price,
                Odds.source,
                Odds.captured_at,
                Odds.is_closing,
            ).where(
                Odds.source == SOURCE,
                Odds.match_id.in_(list(match_ids)),
                Odds.captured_at >= oldest,
                Odds.captured_at <= at,
            )
        ).all()
    df = pd.DataFrame(rows, columns=columns)
    if df.empty:
        return df
    df = df.sort_values("captured_at").drop_duplicates(
        ["match_id", "bookmaker", "market", "selection"], keep="last"
    )
    return df.reset_index(drop=True)
