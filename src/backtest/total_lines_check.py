"""Consistency check of the anchoring on any Pinnacle totals line.

    python -m src.backtest.total_lines_check

football-data only has the 2,5 line, so this cannot be backtested on past
seasons. The Odds API answers already in the cache (no credit) are used:
matches of the top 5 where, in the same answer received before the kick-off,
Pinnacle quotes 1X2 and a main line other than 2,5, and another bookmaker
quotes 2,5. P(over 2,5) deduced from Pinnacle's line is compared with the
market average at 2,5 (margin removed), the source validated by the backtest.
One answer per match: the last one.

Criteria fixed on 30/12/2026 before any result, all required:
- |mean difference| <= 1 point;
- mean absolute difference <= 2.5 points.
It measures agreement with the market, not the quality of the forecasts (live
reliability: src.models.forecast_review).

Information: the same comparison where Pinnacle itself quotes 2,5 (ordinary
disagreement between bookmakers).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from src.betting.implied import implied_probabilities
from src.betting.value import live_price_exclusions
from src.collect.fixtures import parse_time
from src.config import PROJECT_ROOT, load_settings
from src.db import Match, ScoreForecast, get_engine
from src.models.market_anchor import anchor_matrix, over_probability, poisson_start

MAX_BIAS = 0.01
MAX_MAE = 0.025
OUT = PROJECT_ROOT / "reports" / "scores" / "market_anchor" / "rapport_lignes.txt"


def answers(cache_dir: Path) -> Iterator[tuple[datetime, dict]]:
    """(reception time, event) of every cached /odds answer, oldest first."""
    for path in sorted((cache_dir / "odds").glob("*.json")):
        stamp = path.name.split("_")[0]
        received = datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
        for event in events_of(json.loads(path.read_text(encoding="utf-8"))):
            yield received, event


def events_of(content) -> list[dict]:
    data = content.get("data", []) if isinstance(content, dict) else content
    return [e for e in data if isinstance(e, dict) and "bookmakers" in e]


def prices_1x2(event: dict, book: dict) -> np.ndarray | None:
    names = [event["home_team"], "Draw", event["away_team"]]
    for market in book["markets"]:
        if market["key"] == "h2h":
            found = {o["name"]: o["price"] for o in market["outcomes"]}
            if set(names) <= set(found):
                return implied_probabilities([found[n] for n in names])[0]
    return None


def totals_of(book: dict) -> dict[float, np.ndarray]:
    """line -> (over price, under price), complete pairs only."""
    lines: dict[float, dict] = {}
    for market in book["markets"]:
        if market["key"] == "totals":
            for o in market["outcomes"]:
                lines.setdefault(float(o["point"]), {})[o["name"]] = float(o["price"])
    return {x: np.array([p["Over"], p["Under"]]) for x, p in lines.items()
            if {"Over", "Under"} <= set(p) and min(p.values()) > 1}  # fmt: skip


def compare_event(event: dict, rho: float, exclude: set[str]) -> dict | None:
    """P(over 2,5) from Pinnacle's main line and from the other bookmakers."""
    books = {b["key"]: b for b in event["bookmakers"]}
    sharp = books.get("pinnacle")
    if sharp is None:
        return None
    q, lines = prices_1x2(event, sharp), totals_of(sharp)
    soft = [t[2.5] for k, b in books.items() if k not in exclude and 2.5 in (t := totals_of(b))]
    if q is None or not np.all(np.isfinite(q)) or not lines or not soft:
        return None
    line = 2.5 if 2.5 in lines else min(lines, key=lambda x: (abs(x - 2.5), x))
    over = float(implied_probabilities(lines[line])[0][0])
    fit = anchor_matrix(q, over, rho, start=poisson_start(q, over, line), line=line)
    market = float(implied_probabilities(np.mean(soft, axis=0))[0][0])
    return {"line": line, "deduced": over_probability(fit.matrix), "market": market,
            "books": len(soft)}  # fmt: skip


def league_rho(engine: Engine, version: str) -> dict[str, float]:
    """Mean Dixon-Coles rho of the stored forecasts, per league."""
    with engine.connect() as conn:
        rows = conn.execute(
            select(Match.league, ScoreForecast.rho)
            .join(Match, Match.id == ScoreForecast.match_id)
            .where(ScoreForecast.model_version == version, ScoreForecast.kind == "goals")
        ).all()
    return pd.DataFrame(rows, columns=["league", "rho"]).groupby("league")["rho"].mean().to_dict()


def summary(rows: pd.DataFrame) -> tuple[float, float]:
    diff = rows["deduced"] - rows["market"]
    return float(diff.mean()), float(diff.abs().mean())


def main() -> int:
    settings = load_settings()
    leagues = settings.live["forecasts"]["anchor"]["leagues"]
    league_of = {settings.leagues[c].odds_api_sport_key: c for c in leagues}
    rho = league_rho(get_engine(), settings.models["dixon_coles"]["version"])
    exclude = {"pinnacle", *live_price_exclusions(settings)}
    last: dict[str, dict] = {}
    cache = PROJECT_ROOT / settings.source("odds_api")["cache_dir"]
    for received, event in answers(cache):
        league = league_of.get(event["sport_key"])
        if league is None or received >= parse_time(event["commence_time"]):
            continue
        row = compare_event(event, rho[league], exclude)
        if row is not None:
            last[event["id"]] = {"league": league, **row}
    table = pd.DataFrame(last.values())
    other, same = table[table["line"] != 2.5], table[table["line"] == 2.5]
    bias, mae = summary(other)
    ok = abs(bias) <= MAX_BIAS and mae <= MAX_MAE
    lines = [f"P(+2,5) déduite de la ligne Pinnacle contre moyenne du marché à 2,5 : "
             f"{len(other)} matchs du top 5 (cache The Odds API)",
             f"Écart moyen {100 * bias:+.2f} point(s) (seuil {100 * MAX_BIAS:.1f}) ; écart "
             f"absolu moyen {100 * mae:.2f} (seuil {100 * MAX_MAE:.1f})",
             f"Verdict : {'RETENU' if ok else 'NON RETENU'}"]  # fmt: skip
    if len(same):
        b, m = summary(same)
        lines.append(f"Information, Pinnacle à 2,5 ({len(same)} matchs) : écart moyen "
                     f"{100 * b:+.2f}, absolu {100 * m:.2f}")  # fmt: skip
    lines.append("Information, par ligne :")
    for line, g in other.groupby("line"):
        b, m = summary(g)
        lines.append(f"  {line:g} : {len(g)} matchs, moyen {100 * b:+.2f}, absolu {100 * m:.2f}")
    text = "\n".join(lines)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
