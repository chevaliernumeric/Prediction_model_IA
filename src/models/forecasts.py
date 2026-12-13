"""Information-only forecasts for upcoming matches: every goal market, the
corner markets (kind "corners", src.models.corners, settings models.corners
chosen by src.backtest.corners_eval) and the card markets (kinds "yellows" and
"reds", src.models.cards, settings models.yellows / models.reds chosen by
src.backtest.cards_eval).

    python -m src.models.forecasts [--hours 24] [--send]

For each upcoming match of the live leagues that have a football-data
history, the league's Dixon-Coles (live settings) is fitted with as_of = now
(only results known at that moment: kick-off + 3 h rule), and the full score
matrix is stored in score_forecasts with the model version and computation
time (rule 4). Every market (draw, number of goals, both teams score...) is
derived from it by src.models.goal_markets.

The count models (corners, yellow cards, red cards) are fitted the same way
(as_of = now, counts known at that moment) and their matrix P(home = i,
away = j) is stored with their kind (rho empty).

Never used for paper bets or alerts: only 1X2 and +/-2,5 of the model go
through the betting rules. A match whose league or team is unknown to the fit
gets no forecast (reported, never guessed).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import Engine, func, select

from src.db import Match, ScoreForecast, session_scope
from src.features.data import load_matches
from src.models.cards import RED_COLUMNS, YELLOW_COLUMNS, closeness
from src.models.corners import CORNER_COLUMNS, CornersParams, CountModel
from src.models.dixon_coles import DixonColes, DixonColesParams
from src.models.goal_markets import check

log = logging.getLogger(__name__)
KIND = "goals"
CORNERS = "corners"
YELLOWS = "yellows"
REDS = "reds"
CLOSENESS_LEAD = timedelta(hours=24)  # history matches: closeness at kick-off - 24 h


@dataclass
class Forecast:
    match_id: int
    model_version: str
    computed_at: datetime
    lambda_home: float
    lambda_away: float
    rho: float | None
    matrix: np.ndarray
    kind: str = KIND


@dataclass
class ForecastRun:
    forecasts: list[Forecast]
    problems: list[str]  # French, one line per match or league without forecast


def forecast_leagues(settings) -> list[str]:
    """Live leagues with a football-data history (a model can be fitted)."""
    return [c for c in settings.live_leagues if settings.leagues[c].football_data]


def params_from_settings(settings) -> Callable[[str], DixonColesParams]:
    return lambda league: DixonColesParams.from_settings(settings.models, settings.features,
                                                         league)  # fmt: skip


def forecast(
    matches: pd.DataFrame,
    targets: pd.DataFrame,
    params_for: Callable[[str], DixonColesParams],
    version: str,
    now: datetime,
) -> ForecastRun:
    """Fit each league of `targets` at as_of = now and predict its matches.
    matches: history (load_matches with stats); targets: rows of matches."""
    out, problems = [], []
    for league, group in targets.groupby("league", sort=True):
        model = DixonColes(matches, str(league), params_for(str(league)))
        try:
            model.fit(now)
        except ValueError as exc:
            problems.append(f"{league} : modèle non ajusté ({exc})")
            continue
        for r in group.itertuples():
            try:
                lam_h, lam_a = model.lambdas(int(r.home_team_id), int(r.away_team_id))
                matrix = check(model.predict_score_matrix(int(r.home_team_id),
                                                          int(r.away_team_id)))  # fmt: skip
            except KeyError:
                problems.append(f"{league} match {r.match_id} : équipe inconnue du modèle "
                                "(pas assez d'historique)")  # fmt: skip
                continue
            out.append(Forecast(int(r.match_id), version, now, lam_h, lam_a,
                                float(model.state.rho), matrix))  # fmt: skip
    return ForecastRun(out, problems)


COUNT_KINDS = {  # kind -> (columns, settings key, French name in problems)
    CORNERS: (CORNER_COLUMNS, "corners", "de corners"),
    YELLOWS: (YELLOW_COLUMNS, "yellows", "de cartons jaunes"),
    REDS: (RED_COLUMNS, "reds", "de cartons rouges"),
}


def forecast_counts(matches: pd.DataFrame, targets: pd.DataFrame, params: CornersParams,
                    version: str, now: datetime, kind: str = CORNERS,
                    features: dict | None = None) -> ForecastRun:  # fmt: skip
    """Count model (corners, yellow or red cards) of each league of `targets`,
    fitted at as_of = now. With params.closeness, `features` (settings) gives
    the Elo settings: every history match gets its closeness at its own
    kick-off - 24 h, every target at now."""
    columns, _, name = COUNT_KINDS[kind]
    out, problems = [], []
    for league, group in targets.groupby("league", sort=True):
        covariate = None
        if params.closeness:
            history = matches[matches["league"] == league]
            as_of = {int(m): k.to_pydatetime() - CLOSENESS_LEAD
                     for m, k in zip(history["match_id"], history["kickoff_utc"],
                                     strict=True)}  # fmt: skip
            as_of.update({int(m): now for m in group["match_id"]})
            covariate = closeness(history, as_of, features)
        model = CountModel(matches, str(league), params, columns, covariate)
        try:
            model.fit(now)
        except ValueError as exc:
            problems.append(f"{league} : modèle {name} non ajusté ({exc})")
            continue
        for r in group.itertuples():
            home, away = int(r.home_team_id), int(r.away_team_id)
            g = float(covariate[int(r.match_id)]) if covariate is not None else None
            try:
                lam_h, lam_a = model.lambdas(home, away, g)
                matrix = check(model.predict_matrix(home, away, g))
            except KeyError:
                problems.append(f"{league} match {r.match_id} : équipe inconnue du modèle {name} "
                                "(pas assez d'historique)")  # fmt: skip
                continue
            out.append(Forecast(int(r.match_id), version, now, lam_h, lam_a, None, matrix, kind))
    return ForecastRun(out, problems)


def forecast_corners(matches: pd.DataFrame, targets: pd.DataFrame, params: CornersParams,
                     version: str, now: datetime) -> ForecastRun:  # fmt: skip
    """Corners model of each league of `targets`, fitted at as_of = now."""
    return forecast_counts(matches, targets, params, version, now, CORNERS)


def upcoming_targets(engine: Engine, settings, start: datetime, end: datetime) -> list[int]:
    leagues = forecast_leagues(settings)
    with engine.connect() as conn:
        ids = (
            conn.execute(
                select(Match.id).where(
                    Match.league.in_(leagues),
                    Match.kickoff_utc >= start,
                    Match.kickoff_utc < end,
                    Match.status == "SCHEDULED",
                )
            )
            .scalars()
            .all()
        )
    return list(ids)


def forecast_upcoming(engine: Engine, settings, now: datetime, hours: float) -> ForecastRun:
    """Goal forecasts, then corners, yellow and red cards, of the next hours."""
    ids = upcoming_targets(engine, settings, now, now + timedelta(hours=hours))
    if not ids:
        return ForecastRun([], [])
    matches = load_matches(engine, settings.history_leagues, with_stats=True)
    targets = matches[matches["match_id"].isin(ids)]
    version = settings.models["dixon_coles"]["version"]
    runs = [forecast(matches, targets, params_from_settings(settings), version, now)]
    for kind, (_, key, _) in COUNT_KINDS.items():
        params = CornersParams.from_settings(settings.models, settings.features, key)
        runs.append(forecast_counts(matches, targets, params,
                                    str(settings.models[key]["version"]), now, kind,
                                    settings.features))  # fmt: skip
    return ForecastRun(
        [f for r in runs for f in r.forecasts], [p for r in runs for p in r.problems]
    )


def store(engine: Engine, forecasts: Sequence[Forecast]) -> int:
    with session_scope(engine) as s:
        for f in forecasts:
            s.add(ScoreForecast(
                match_id=f.match_id, kind=f.kind, model_version=f.model_version,
                computed_at=f.computed_at, lambda_home=f.lambda_home,
                lambda_away=f.lambda_away, rho=f.rho,
                matrix=json.dumps(np.round(f.matrix, 8).tolist()),
            ))  # fmt: skip
    return len(forecasts)


def latest(engine: Engine, start: datetime, end: datetime, kind: str = KIND) -> list[Forecast]:
    """Latest stored forecast of each match kicking off in [start, end)."""
    with engine.connect() as conn:
        last = (
            select(ScoreForecast.match_id, func.max(ScoreForecast.computed_at).label("at"))
            .where(ScoreForecast.kind == kind)
            .group_by(ScoreForecast.match_id)
            .subquery()
        )
        rows = conn.execute(
            select(ScoreForecast)
            .join(
                last,
                (last.c.match_id == ScoreForecast.match_id)
                & (last.c.at == ScoreForecast.computed_at),
            )  # fmt: skip
            .join(Match, Match.id == ScoreForecast.match_id)
            .where(
                ScoreForecast.kind == kind, Match.kickoff_utc >= start, Match.kickoff_utc < end
            )  # fmt: skip
            .order_by(Match.kickoff_utc, Match.id)
        ).all()
    out = []
    for r in rows:
        m = np.asarray(json.loads(r.matrix), dtype=float)
        out.append(Forecast(r.match_id, r.model_version, r.computed_at, r.lambda_home,
                            r.lambda_away, r.rho, m / m.sum(), kind))  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> int:
    from src.alerts.forecast_messages import forecast_messages
    from src.alerts.notify import Notifier
    from src.config import load_settings
    from src.db import get_engine

    parser = argparse.ArgumentParser(description="Pronostics (buts, corners) des prochains matchs")
    parser.add_argument("--hours", type=float, default=None, help="fenêtre (défaut : réglage)")
    parser.add_argument("--send", action="store_true", help="envoyer aussi sur Telegram")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    engine = get_engine()
    now = datetime.now(UTC)
    hours = args.hours or float(settings.live["forecasts"]["window_hours"])
    run = forecast_upcoming(engine, settings, now, hours)
    store(engine, run.forecasts)
    messages = forecast_messages(engine, settings, run.forecasts, run.problems)
    print("\n\n".join(messages) if messages else "Aucun match dans la fenêtre.")
    if args.send and messages:
        notifier = Notifier.from_env(float(settings.alerts["telegram_timeout_seconds"]))
        for message in messages:
            notifier.info(message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
