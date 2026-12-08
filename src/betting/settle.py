"""Results of the day and settlement of paper bets.

apply_scores(): completed events from The Odds API /scores update the
matches (score, FINISHED). A score that is not a whole number, or that
differs from one already stored, is reported, never overwritten silently.
settle_bets(): PENDING bets whose match is finished get WIN/LOSE and the
profit. Closing prices are filled separately (src.betting.closing): the
reference comes from football-data, often a few days later.
daily_summary(): French summary for the alert channel.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import Engine, select

from src.betting.gap import RESEARCH_STRATEGY as RESEARCH
from src.betting.gap import STRATEGY as GAP
from src.betting.paper import paper_bankroll
from src.collect.fixtures import FixtureReport, match_events
from src.db import Bet, Match, session_scope

WINS = {
    ("1X2", "H"): lambda h, a: h > a,
    ("1X2", "D"): lambda h, a: h == a,
    ("1X2", "A"): lambda h, a: h < a,
    ("OU25", "OVER"): lambda h, a: h + a > 2.5,
    ("OU25", "UNDER"): lambda h, a: h + a < 2.5,
}


@dataclass
class ScoresReport:
    updated: list[int] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    fixtures: FixtureReport = field(default_factory=FixtureReport)


def _score(event: dict[str, Any], team: str) -> int | None:
    for s in event.get("scores") or []:
        if s.get("name") == team:
            try:
                value = float(s.get("score"))
            except (TypeError, ValueError):
                return None
            return int(value) if value.is_integer() and value >= 0 else None
    return None


def apply_scores(
    engine: Engine, league: str, events: list[dict[str, Any]], now: datetime
) -> ScoresReport:
    report = ScoresReport()
    completed = [e for e in events if e.get("completed")]
    match_events(engine, league, completed, now, report.fixtures, create=False)
    report.issues += report.fixtures.problems
    with session_scope(engine) as s:
        for event in completed:
            match_id = report.fixtures.event_to_match.get(event["id"])
            if match_id is None:
                continue
            home, away = _score(event, event["home_team"]), _score(event, event["away_team"])
            label = f"{event['home_team']} - {event['away_team']}"
            if home is None or away is None:
                report.issues.append(f"{label} : score absent ou invalide {event.get('scores')}")
                continue
            match = s.get(Match, match_id)
            if match.home_goals is not None and (match.home_goals, match.away_goals) != (
                home,
                away,
            ):
                report.issues.append(
                    f"{label} : score {home}-{away} différent de celui enregistré "
                    f"{match.home_goals}-{match.away_goals} (non modifié)"
                )
                continue
            if match.home_goals is None:
                match.home_goals, match.away_goals, match.status = home, away, "FINISHED"
                report.updated.append(match_id)
    return report


def settle_bets(engine: Engine, now: datetime, result_delay_hours: float = 3.0) -> list[dict]:
    """Settle PENDING bets whose result is known (kick-off + delay <= now)."""
    settled = []
    with session_scope(engine) as s:
        rows = s.execute(
            select(Bet, Match).join(Match, Match.id == Bet.match_id).where(Bet.result == "PENDING")
        ).all()
        for bet, match in rows:
            known = match.kickoff_utc + timedelta(hours=result_delay_hours) <= now
            if not known or match.home_goals is None or match.away_goals is None:
                continue
            won = WINS[(bet.market, bet.selection)](match.home_goals, match.away_goals)
            bet.result = "WIN" if won else "LOSE"
            bet.pnl = bet.stake * (bet.price_taken - 1) if won else -bet.stake
            settled.append(
                {
                    "bet_id": bet.id,
                    "match_id": bet.match_id,
                    "market": bet.market,
                    "selection": bet.selection,
                    "price": bet.price_taken,
                    "stake": bet.stake,
                    "result": bet.result,
                    "pnl": bet.pnl,
                    "closing_price": bet.closing_price,  # reference, if already known
                    "strategy": bet.strategy,
                }
            )
    return settled


def missing_results(engine: Engine, now: datetime, hours: float) -> list[str]:
    """Bets still pending long after kick-off: the result is missing."""
    with session_scope(engine) as s:
        rows = s.execute(
            select(Bet.id, Match.id, Match.kickoff_utc)
            .join(Match, Match.id == Bet.match_id)
            .where(Bet.result == "PENDING", Match.kickoff_utc < now - timedelta(hours=hours))
        ).all()
    return [
        f"pari {b} (match {m}, {k:%d/%m %H:%M} UTC) : résultat toujours absent" for b, m, k in rows
    ]


def _fmt(x: float, digits: int = 2) -> str:
    return f"{x:+.{digits}f}".replace(".", ",")


STRATEGY_LABELS = {"model": "Modèle", GAP: "Cotes en retard sur Pinnacle",
                   RESEARCH: "Recherche : cotes en retard sur Pinnacle"}  # fmt: skip


def daily_summary(engine: Engine, settings, settled: Sequence[dict], day_label: str) -> str:
    """Settled bets of the day and paper bankroll, per strategy."""
    lines = [f"Bilan des paris fictifs du {day_label}"]
    if not settled:
        lines.append("Aucun pari réglé.")
    for strategy, label in STRATEGY_LABELS.items():
        bets = [b for b in settled if b.get("strategy", "model") == strategy]
        if not bets and settled:
            continue
        state = paper_bankroll(engine, settings, strategy)
        if not bets:
            lines.append(f"{label} :")
        else:
            staked = sum(b["stake"] for b in bets)
            pnl = sum(b["pnl"] for b in bets)
            wins = sum(b["result"] == "WIN" for b in bets)
            lines.append(
                f"{label} : {len(bets)} pari(s) réglé(s), {wins} gagné(s) ; misé "
                f"{staked:.2f}, résultat {_fmt(pnl)}".replace(".", ",")
            )
            clv = [b["price"] / b["closing_price"] - 1 for b in bets if b["closing_price"]]
            if clv:
                lines.append(
                    f"  CLV de référence (clôture moyenne football-data, marge retirée) : "
                    f"{_fmt(100 * sum(clv) / len(clv), 1)} % sur {len(clv)} pari(s)"
                )
            else:
                lines.append("  CLV de référence : en attente de la clôture football-data")
        lines.append(f"  Bankroll fictive : {state.current:.2f}".replace(".", ","))
        if state.stopped:
            lines.append("  " + state.message)
    return "\n".join(lines)
