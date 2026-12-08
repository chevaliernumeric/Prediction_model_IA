"""Follow-up snapshots of the gap paper bets (pinnacle_gap, gap_research):
does the gap with Pinnacle persist a few minutes after the bet, and by how
much? (plan validated on 07/12/2026)

When a snapshot records gap paper bets, the league is snapshotted again at
+ 5 and + 15 min (live.gap.followups.delays_minutes), only for the bets whose
match has not kicked off by then, only the market(s) of those bets (1 credit
for 1X2), never from the cache. The follow-up never creates a bet: it stores,
per bet and delay, the same bookmaker's price for the same selection and
Pinnacle's fair probability in that response (table gap_followups):
value = price x fair probability - 1, compared with the value at the bet
(bets.edge). Credits: at most live.gap.followups.max_daily_credits a day, and
only while the budget allows (priority followup, threshold
followup_min_daily_budget, never below min_remaining_requests).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import pandas as pd
from sqlalchemy import Engine, select

from src.config import ConfigError
from src.db import AppState, Bet, GapFollowup, Match, session_scope

CREDITS_KEY = "followup_credits"  # app_state: "<local date>:<credits spent>"


@dataclass(frozen=True)
class FollowupRules:
    delays: tuple[int, ...]  # minutes after the bet
    max_daily_credits: int

    @classmethod
    def from_settings(cls, settings) -> FollowupRules:
        cfg = (settings.live.get("gap") or {}).get("followups")
        if not isinstance(cfg, dict) or "delays_minutes" not in cfg \
                or "max_daily_credits" not in cfg:  # fmt: skip
            raise ConfigError("Missing required setting 'live.gap.followups' "
                              "(delays_minutes, max_daily_credits)")  # fmt: skip
        delays = tuple(int(d) for d in cfg["delays_minutes"])
        if not delays or any(d <= 0 for d in delays):
            raise ConfigError("'live.gap.followups.delays_minutes': positive minutes")
        cap = cfg["max_daily_credits"]
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 0:
            raise ConfigError("'live.gap.followups.max_daily_credits' must be an integer >= 0")
        return cls(delays, cap)


@dataclass(frozen=True)
class FollowupPlan:
    league: str
    delay: int
    run_at: datetime
    bet_ids: tuple[int, ...]

    @property
    def job_id(self) -> str:
        return f"followup:{self.league}:{self.delay}:{self.run_at:%Y%m%dT%H%M%S}"


def plan_followups(engine: Engine, bet_ids: list[int], now: datetime, rules: FollowupRules
                   ) -> list[FollowupPlan]:  # fmt: skip
    """One follow-up per league and delay, for the bets whose match kicks off
    after the follow-up time."""
    if not bet_ids:
        return []
    with session_scope(engine) as s:
        rows = s.execute(
            select(Bet.id, Match.league, Match.kickoff_utc)
            .join(Match, Match.id == Bet.match_id)
            .where(Bet.id.in_(list(bet_ids)))
        ).all()
    plans = []
    for delay in rules.delays:
        run_at = now + timedelta(minutes=delay)
        by_league: dict[str, list[int]] = defaultdict(list)
        for bet_id, league, kickoff in rows:
            if kickoff > run_at:
                by_league[league].append(int(bet_id))
        plans += [FollowupPlan(lg, delay, run_at, tuple(sorted(ids)))
                  for lg, ids in sorted(by_league.items())]  # fmt: skip
    return plans


def followup_bets(engine: Engine, bet_ids) -> pd.DataFrame:
    """bet_id, match_id, market, selection, bookmaker, edge, kickoff_utc."""
    with session_scope(engine) as s:
        rows = s.execute(
            select(Bet.id, Bet.match_id, Bet.market, Bet.selection, Bet.bookmaker, Bet.edge,
                   Match.kickoff_utc)
            .join(Match, Match.id == Bet.match_id)
            .where(Bet.id.in_([int(b) for b in bet_ids]))
        ).all()  # fmt: skip
    return pd.DataFrame(rows, columns=["bet_id", "match_id", "market", "selection", "bookmaker",
                                       "edge", "kickoff_utc"])  # fmt: skip


# --- daily credit cap -------------------------------------------------------------------------


def credits_spent(engine: Engine, day: date) -> int:
    with session_scope(engine) as s:
        row = s.get(AppState, CREDITS_KEY)
    if row is None:
        return 0
    stamp, _, spent = row.value.partition(":")
    return int(spent) if stamp == day.isoformat() else 0


def add_credits(engine: Engine, day: date, credits: int, now: datetime) -> None:
    total = credits_spent(engine, day) + int(credits)
    with session_scope(engine) as s:
        row = s.get(AppState, CREDITS_KEY)
        value = f"{day.isoformat()}:{total}"
        if row is None:
            s.add(AppState(key=CREDITS_KEY, value=value, updated_at=now))
        else:
            row.value, row.updated_at = value, now


# --- measures ---------------------------------------------------------------------------------


def _fair(rows: pd.DataFrame, sharp: str) -> dict[tuple[int, str, str], float]:
    from src.betting.gap import fair_probabilities

    if rows.empty:
        return {}
    fair = fair_probabilities(rows, sharp)
    return {(int(r.match_id), r.market, r.selection): float(r.fair_p) for r in fair.itertuples()}


def record_skipped(engine: Engine, bets: pd.DataFrame, delay: int, planned: datetime,
                   reason: str) -> int:  # fmt: skip
    return _store(engine, [
        {"bet_id": int(b.bet_id), "delay_minutes": delay, "planned_at": planned,
         "status": "skipped", "detail": reason} for b in bets.itertuples()
    ])  # fmt: skip


def measure(engine: Engine, bets: pd.DataFrame, delay: int, planned: datetime,
            prices: list[dict], sharp: str, now: datetime) -> int:  # fmt: skip
    """One gap_followups row per bet from the prices of the follow-up response."""
    rows = pd.DataFrame(prices, columns=["match_id", "bookmaker", "market", "selection", "price",
                                         "captured_at"])  # fmt: skip
    fair = _fair(rows, sharp)
    out = []
    for b in bets.itertuples():
        key = (int(b.match_id), b.market, b.selection)
        hit = rows[(rows["match_id"] == b.match_id) & (rows["bookmaker"] == b.bookmaker)
                   & (rows["market"] == b.market) & (rows["selection"] == b.selection)]  # fmt: skip
        row = {"bet_id": int(b.bet_id), "delay_minutes": delay, "planned_at": planned,
               "captured_at": now}  # fmt: skip
        if b.kickoff_utc <= now:
            out.append({**row, "status": "skipped", "detail": "match commencé"})
            continue
        price = float(hit["price"].iloc[-1]) if len(hit) else None
        fair_p = fair.get(key)
        missing = [name for name, v in (("cote du bookmaker", price), ("Pinnacle", fair_p))
                   if v is None]  # fmt: skip
        if missing:
            out.append({**row, "price": price, "fair_p": fair_p, "status": "missing",
                        "detail": "absent du relevé : " + ", ".join(missing)})  # fmt: skip
            continue
        out.append({**row, "price": price, "fair_p": fair_p, "value": price * fair_p - 1,
                    "status": "measured"})  # fmt: skip
    return _store(engine, out)


def _store(engine: Engine, rows: list[dict]) -> int:
    """Insert, ignoring (bet, delay) pairs already stored."""
    stored = 0
    with session_scope(engine) as s:
        for r in rows:
            exists = s.scalars(select(GapFollowup.id).where(
                GapFollowup.bet_id == r["bet_id"], GapFollowup.delay_minutes == r["delay_minutes"]
            )).first()  # fmt: skip
            if exists is None:
                s.add(GapFollowup(**r))
                stored += 1
    return stored


# --- persistence ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Persistence:
    delay: int
    measured: int
    still: int  # value still >= min_value
    mean_change: float  # follow-up value - value at the bet (NaN without measure)


def persistence(engine: Engine, strategy: str, market: str | None, since: date,
                min_value: float, delays: tuple[int, ...]) -> list[Persistence]:  # fmt: skip
    start = datetime.combine(since, time(0, 0), tzinfo=UTC)
    query = (
        select(GapFollowup.delay_minutes, GapFollowup.value, Bet.edge)
        .join(Bet, Bet.id == GapFollowup.bet_id)
        .where(Bet.strategy == strategy, Bet.created_at >= start, GapFollowup.status == "measured")
    )
    if market is not None:
        query = query.where(Bet.market == market)
    with session_scope(engine) as s:
        rows = s.execute(query).all()
    out = []
    for delay in delays:
        part = [(v, e) for d, v, e in rows if d == delay]
        change = sum(v - e for v, e in part) / len(part) if part else float("nan")
        still = sum(v >= min_value - 1e-12 for v, _ in part)
        out.append(Persistence(delay, len(part), still, change))
    return out


def persistence_line(stats: list[Persistence], min_value: float) -> str:
    parts = []
    for p in stats:
        if not p.measured:
            parts.append(f"+ {p.delay} min : non mesurée")
            continue
        change = f"{100 * p.mean_change:+.1f}".replace(".", ",")
        parts.append(f"+ {p.delay} min : {p.still}/{p.measured} encore ≥ "
                     f"{100 * min_value:.0f} %, variation moyenne {change} point(s)")  # fmt: skip
    return "Persistance de l'écart (relevés de suivi) : " + " ; ".join(parts)


def persistence_lines(engine: Engine, settings, strategy: str, market: str | None = None
                      ) -> list[str]:  # fmt: skip
    """Empty for the model (no follow-up)."""
    from src.betting.gap import GAP_STRATEGIES, GapRules

    if strategy not in GAP_STRATEGIES:
        return []
    rules = FollowupRules.from_settings(settings)
    min_value = GapRules.from_settings(settings).min_value
    stats = persistence(engine, strategy, market, settings.betting.paper_start, min_value,
                        rules.delays)  # fmt: skip
    return [persistence_line(stats, min_value)]


def report(engine: Engine, settings) -> pd.DataFrame:
    """Per strategy, market and delay: measured, still >= min_value, mean
    change; plus the missing / skipped counts."""
    from src.betting.gap import GAP_STRATEGIES, GapRules

    min_value = GapRules.from_settings(settings).min_value
    start = datetime.combine(settings.betting.paper_start, time(0, 0), tzinfo=UTC)
    with session_scope(engine) as s:
        rows = s.execute(
            select(Bet.strategy, Bet.market, GapFollowup.delay_minutes, GapFollowup.status,
                   GapFollowup.value, Bet.edge)
            .join(Bet, Bet.id == GapFollowup.bet_id)
            .where(Bet.created_at >= start, Bet.strategy.in_(list(GAP_STRATEGIES)))
        ).all()  # fmt: skip
    df = pd.DataFrame(rows, columns=["strategy", "market", "delay", "status", "value", "edge"])
    out = []
    for (strategy, market, delay), g in df.groupby(["strategy", "market", "delay"]):
        m = g[g["status"] == "measured"]
        change = float((m["value"] - m["edge"]).mean()) if len(m) else math.nan
        out.append({"strategy": strategy, "market": market, "delay_minutes": int(delay),
                    "measured": len(m), "still_above_min": int((m["value"] >= min_value).sum()),
                    "mean_value_change": change,
                    "missing": int((g["status"] == "missing").sum()),
                    "skipped": int((g["status"] == "skipped").sum())})  # fmt: skip
    return pd.DataFrame(out)


def main() -> int:
    """python -m src.betting.followups : persistence report (screen + CSV)."""
    from src.config import PROJECT_ROOT, load_settings
    from src.db import get_engine

    settings = load_settings()
    table = report(get_engine(), settings)
    out = PROJECT_ROOT / "reports" / "followups" / "persistance.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    if table.empty:
        print("Aucun relevé de suivi pour l'instant.")
    else:
        print(table.to_string(index=False))
    print(f"Écrit : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
