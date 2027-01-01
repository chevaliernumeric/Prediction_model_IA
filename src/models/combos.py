"""Fictitious combos (validated by the user on 01/01/2027): study only.

One combo of each kind per local day, built on the stored goal forecasts:
    draws       4 draws: the most probable set whose estimated odds >= target;
    favourites  most probable outcome of each match, probability inside
                favourite_range, added from the most probable down until the
                estimated odds reach the target (max_legs at most);
    confidence  small "Confiance" ticket: most probable goal market of each
                match inside its own range, same way down to its own target;
                nothing when the odds end above max_odds.
One leg per match, so legs are treated as independent. Odds are ESTIMATED,
1 / (p x (1 + leg_margin)) per leg: no bookmaker price, no credit. Kept out of
`bets`: bankroll, CLV and market decisions never see them. Rules fixed before
any result (live.combos).

By hand, another day (forecasts computed but not stored):
    python -m src.models.combos --day 2027-01-02 [--send]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import combinations

import numpy as np
from sqlalchemy import Engine, select

from src.db import Combo, Match, Team, session_scope
from src.models.goal_markets import BY_KEY, probabilities

DRAWS, FAVOURITES, CONFIDENCE = "draws", "favourites", "confidence"
HIGH_ODDS = (DRAWS, FAVOURITES)
KINDS = (*HIGH_ODDS, CONFIDENCE)
DRAW_LEGS = 4
MAX_DRAWS = 20  # most probable draws searched (4 845 sets)


@dataclass(frozen=True)
class ConfidenceRules:
    target_odds: float
    max_odds: float
    probability_range: tuple[float, float]
    markets: tuple[str, ...]  # keys of src.models.goal_markets


@dataclass(frozen=True)
class ComboRules:
    target_odds: float
    leg_margin: float
    favourite_range: tuple[float, float]
    max_legs: int
    leagues: tuple[str, ...]
    confidence: ConfidenceRules | None = None

    @classmethod
    def from_settings(cls, settings) -> ComboRules | None:
        raw = settings.live.get("combos") or {}
        if not raw.get("enabled", False):
            return None
        low, high = raw["favourite_range"]
        conf = raw.get("confidence") or {}
        confidence = None
        if conf.get("enabled", False):
            bottom, top = conf["probability_range"]
            confidence = ConfidenceRules(
                float(conf["target_odds"]), float(conf["max_odds"]), (float(bottom), float(top)),
                tuple(conf["markets"]))  # fmt: skip
        return cls(float(raw["target_odds"]), float(raw["leg_margin"]), (float(low), float(high)),
                   int(raw["max_legs"]), tuple(raw["leagues"]), confidence)  # fmt: skip


@dataclass(frozen=True)
class Leg:
    match_id: int
    selection: str  # H, D, A, or a goal market key (confidence)
    probability: float
    model_version: str


def joint(legs: Sequence[Leg]) -> float:
    return math.prod(leg.probability for leg in legs)


def estimated_odds(legs: Sequence[Leg], margin: float) -> float:
    return 1.0 / (joint(legs) * (1.0 + margin) ** len(legs))


def outcomes(match_id: int, matrix: np.ndarray, version: str) -> dict[str, Leg]:
    i, j = np.indices(matrix.shape)
    return {s: Leg(match_id, s, float(matrix[mask].sum()), version)
            for s, mask in (("H", i > j), ("D", i == j), ("A", i < j))}  # fmt: skip


def until_target(legs: Iterable[Leg], target: float, margin: float, max_legs: int) -> list[Leg]:
    """Legs from the most probable down until the target odds; [] if never reached."""
    ranked = sorted(legs, key=lambda x: -x.probability)[:max_legs]
    for n in range(1, len(ranked) + 1):
        if estimated_odds(ranked[:n], margin) >= target:
            return ranked[:n]
    return []


def confidence_legs(forecasts, rules: ComboRules) -> list[Leg]:
    conf = rules.confidence
    if conf is None:
        return []
    low, high = conf.probability_range
    best = []
    for f in forecasts:
        p = probabilities(f.matrix, [BY_KEY[k] for k in conf.markets])
        usable = [Leg(f.match_id, k, p[k], f.model_version)
                  for k in conf.markets if low <= p[k] <= high]  # fmt: skip
        if usable:
            best.append(max(usable, key=lambda x: x.probability))
    legs = until_target(best, conf.target_odds, rules.leg_margin, rules.max_legs)
    return legs if legs and estimated_odds(legs, rules.leg_margin) <= conf.max_odds else []


def build(forecasts, rules: ComboRules) -> dict[str, list[Leg]]:
    """{kind: legs} for the kinds that reach the target with these matches."""
    table = [outcomes(f.match_id, f.matrix, f.model_version) for f in forecasts]
    found: dict[str, list[Leg]] = {}

    draws = sorted((t["D"] for t in table), key=lambda x: -x.probability)[:MAX_DRAWS]
    sets = [c for c in combinations(draws, DRAW_LEGS)
            if estimated_odds(c, rules.leg_margin) >= rules.target_odds]  # fmt: skip
    if sets:
        found[DRAWS] = list(max(sets, key=joint))

    low, high = rules.favourite_range
    best = [max(t.values(), key=lambda x: x.probability) for t in table]
    favourites = until_target((b for b in best if low <= b.probability <= high),
                              rules.target_odds, rules.leg_margin, rules.max_legs)  # fmt: skip
    if favourites:
        found[FAVOURITES] = favourites
    confidence = confidence_legs(forecasts, rules)
    if confidence:
        found[CONFIDENCE] = confidence
    return found


def day_bounds(day: date, tz) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time(0, 0), tzinfo=tz)
    return start.astimezone(UTC), (start + timedelta(days=1)).astimezone(UTC)


def eligible(engine: Engine, rules: ComboRules, start: datetime, end: datetime) -> set[int]:
    with session_scope(engine) as s:
        return set(s.scalars(select(Match.id).where(
            Match.league.in_(rules.leagues), Match.status == "SCHEDULED",
            Match.kickoff_utc > start, Match.kickoff_utc < end)))  # fmt: skip


def create(engine: Engine, settings, forecasts, day: date, now: datetime) -> list[int]:
    """Build and store the combos of `day` that do not exist yet, from matches
    not started at `now`. Returns the ids created."""
    rules = ComboRules.from_settings(settings)
    if rules is None:
        return []
    start, end = day_bounds(day, settings.timezone)
    ids = eligible(engine, rules, max(start, now), end)
    built = build([f for f in forecasts if f.match_id in ids], rules)
    created = []
    with session_scope(engine) as s:
        present = set(s.scalars(select(Combo.kind).where(Combo.day == day)))
        for kind in KINDS:
            if kind not in built or kind in present:
                continue
            legs = built[kind]
            row = Combo(day=day, kind=kind, computed_at=now, probability=joint(legs),
                        odds=estimated_odds(legs, rules.leg_margin),
                        legs=json.dumps([asdict(leg) for leg in legs]))  # fmt: skip
            s.add(row)
            s.flush()
            created.append(row.id)
    return created


def create_from_stored(engine: Engine, settings, now: datetime) -> list[int]:
    """7 h task: today's combos from the forecasts just stored."""
    from src.models.forecasts import latest

    day = now.astimezone(settings.timezone).date()
    start, end = day_bounds(day, settings.timezone)
    return create(engine, settings, latest(engine, max(start, now), end), day, now)


# --- results ------------------------------------------------------------------------------


@dataclass(frozen=True)
class LegView:
    leg: Leg
    league: str
    home: str
    away: str
    kickoff: datetime
    state: str  # pending, won, lost, void


@dataclass(frozen=True)
class ComboView:
    id: int
    day: date
    kind: str
    probability: float
    odds: float
    legs: list[LegView]

    @property
    def state(self) -> str:
        states = {leg.state for leg in self.legs}
        for state in ("lost", "void", "pending"):
            if state in states:
                return state
        return "won"

    @property
    def near_miss(self) -> bool:
        """Every match played, exactly one leg lost."""
        states = [leg.state for leg in self.legs]
        return states.count("lost") == 1 and states.count("won") == len(states) - 1


def leg_state(match: Match, selection: str, day: date, tz) -> str:
    """A match postponed, cancelled or moved to another day voids its leg."""
    if match.status in ("POSTPONED", "CANCELLED"):
        return "void"
    if match.kickoff_utc.astimezone(tz).date() != day:
        return "void"
    if match.status != "FINISHED" or match.home_goals is None or match.away_goals is None:
        return "pending"
    if selection in BY_KEY:
        event = BY_KEY[selection].event
        return "won" if bool(event(match.home_goals, match.away_goals)) else "lost"
    diff = match.home_goals - match.away_goals
    result = "H" if diff > 0 else "D" if diff == 0 else "A"
    return "won" if result == selection else "lost"


def load(engine: Engine, settings, ids: Sequence[int] | None = None) -> list[ComboView]:
    """Stored combos, oldest first, legs in kick-off order, with the results known."""
    with session_scope(engine) as s:
        query = select(Combo).order_by(Combo.day, Combo.id)
        if ids is not None:
            query = query.where(Combo.id.in_(list(ids)))
        combos = s.scalars(query).all()
        legs = {c.id: [Leg(**x) for x in json.loads(c.legs)] for c in combos}
        wanted = {leg.match_id for items in legs.values() for leg in items}
        matches = {m.id: m for m in s.scalars(select(Match).where(Match.id.in_(wanted)))}
        teams = {m.home_team_id for m in matches.values()} | {
            m.away_team_id for m in matches.values()
        }
        names = dict(s.execute(select(Team.id, Team.name).where(Team.id.in_(teams))).all())
        out = []
        for c in combos:
            views = []
            for leg in legs[c.id]:
                m = matches[leg.match_id]
                views.append(LegView(leg, m.league, names[m.home_team_id], names[m.away_team_id],
                                     m.kickoff_utc,
                                     leg_state(m, leg.selection, c.day,
                                               settings.timezone)))  # fmt: skip
            views.sort(key=lambda v: (v.kickoff, v.leg.match_id))
            out.append(ComboView(c.id, c.day, c.kind, c.probability, c.odds, views))
    return out


@dataclass(frozen=True)
class Stats:
    combos: int  # decided (won or lost)
    won: int
    expected_won: float
    near_misses: int
    balance: float  # stakes of 1, estimated odds
    legs: int  # legs with a result
    legs_won: int
    legs_expected: float


def stats(views: Sequence[ComboView]) -> Stats:
    done = [v for v in views if v.state in ("won", "lost")]
    won = [v for v in done if v.state == "won"]
    legs = [leg for v in views for leg in v.legs if leg.state in ("won", "lost")]
    return Stats(
        combos=len(done), won=len(won), expected_won=sum(v.probability for v in done),
        near_misses=sum(v.near_miss for v in done),
        balance=sum(v.odds for v in won) - len(done),
        legs=len(legs), legs_won=sum(x.state == "won" for x in legs),
        legs_expected=sum(x.leg.probability for x in legs),
    )  # fmt: skip


# --- CLI ----------------------------------------------------------------------------------


def forecasts_of_day(engine: Engine, settings, day: date, now: datetime):
    """Dixon-Coles forecasts of the day's matches at as_of = now, not stored."""
    from src.features.data import load_matches
    from src.models.forecasts import forecast, params_from_settings

    rules = ComboRules.from_settings(settings)
    start, end = day_bounds(day, settings.timezone)
    ids = eligible(engine, rules, max(start, now), end) if rules else set()
    if not ids:
        return []
    matches = load_matches(engine, settings.history_leagues, with_stats=True)
    targets = matches[matches["match_id"].isin(ids)]
    version = str(settings.models["dixon_coles"]["version"])
    return forecast(matches, targets, params_from_settings(settings), version, now).forecasts


def main(argv: Sequence[str] | None = None) -> int:
    from src.alerts.combo_messages import combo_messages
    from src.alerts.notify import Notifier
    from src.config import load_settings
    from src.db import get_engine

    parser = argparse.ArgumentParser(description="Combinés fictifs (étude)")
    parser.add_argument("--day", type=date.fromisoformat, required=True, help="AAAA-MM-JJ")
    parser.add_argument("--send", action="store_true", help="envoyer aussi sur Telegram")
    args = parser.parse_args(argv)
    settings, engine, now = load_settings(), get_engine(), datetime.now(UTC)
    ids = create(engine, settings, forecasts_of_day(engine, settings, args.day, now), args.day, now)
    if not ids:
        print("Aucun nouveau combiné : pas assez de matchs, ou déjà créé pour ce jour.")
        return 0
    messages = combo_messages(load(engine, settings, ids), settings)
    print("\n\n".join(messages))
    if args.send:
        notifier = Notifier.from_env(float(settings.alerts["telegram_timeout_seconds"]))
        for message in messages:
            notifier.info(message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
