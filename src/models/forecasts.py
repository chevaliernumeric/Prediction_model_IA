"""Information-only forecasts for upcoming matches: every goal market, the
corner markets (kind "corners", src.models.corners, settings models.corners
chosen by src.backtest.corners_eval) and the card markets (kinds "yellows" and
"reds", src.models.cards, settings models.yellows / models.reds chosen by
src.backtest.cards_eval) and the first-half goals (kind "goals_ht",
src.models.half_time, settings models.goals_ht chosen by
src.backtest.half_time_eval).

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

Anchoring on Pinnacle (live.forecasts.anchor, top 5): at the first snapshot
(H - 90 min) anchor_upcoming refits the two expected goals of each match so
that the matrix reproduces Pinnacle's 1X2 and +/-2,5 (src.models.market_anchor,
rho of the Dixon-Coles forecast), stored with its own version; latest() then
returns it. Retained by src.backtest.market_anchor_eval (16/12/2026). When
Pinnacle's main totals line is not 2,5 (most of the time on The Odds API), the
+/-2,5 is the average of the other bookmakers (ou_fallback, own version; this
fallback was retained by the same backtest). Without any 2,5 line, Pinnacle's
own main line (3, 2,75...; any_line, table total_lines, version "+ligne") is
used: not backtested, only checked against the market
(src.backtest.total_lines_check).

First-half goals: method "share" = the league's first-half shares (known at
now) applied to the goal forecast of the match, version
"<goals_ht version>/<goal version>"; it is recomputed after the anchoring on
Pinnacle, so it follows the latest goal forecast. Method "count" = a count
model on first-half goals, at 7 h only.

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
from src.models.half_time import HT_COLUMNS, HalfTimeParams, first_half_shares, share_forecast

log = logging.getLogger(__name__)
KIND = "goals"
CORNERS = "corners"
YELLOWS = "yellows"
REDS = "reds"
GOALS_HT = "goals_ht"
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
    """Live leagues with a football-data history (a model can be fitted), except
    the light ones (1X2 paper bets only, no forecast: plan of 22/12/2026)."""
    return [c for c in settings.live_leagues
            if settings.leagues[c].football_data and not settings.leagues[c].light]  # fmt: skip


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


COUNT_COLUMNS = {  # kind -> (columns, French name in problems), every count model
    **{kind: (columns, name) for kind, (columns, _, name) in COUNT_KINDS.items()},
    GOALS_HT: (HT_COLUMNS, "de buts de 1re mi-temps"),
}


def forecast_counts(matches: pd.DataFrame, targets: pd.DataFrame, params: CornersParams,
                    version: str, now: datetime, kind: str = CORNERS,
                    features: dict | None = None) -> ForecastRun:  # fmt: skip
    """Count model (corners, yellow or red cards, first-half goals) of each
    league of `targets`, fitted at as_of = now. With params.closeness,
    `features` (settings) gives the Elo settings: every history match gets its
    closeness at its own kick-off - 24 h, every target at now."""
    columns, name = COUNT_COLUMNS[kind]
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


def half_time_params(settings) -> HalfTimeParams | None:
    if "goals_ht" not in settings.models:
        return None
    return HalfTimeParams.from_settings(settings.models, settings.features)


def forecast_half_time(matches: pd.DataFrame, goals: Sequence[Forecast], targets: pd.DataFrame,
                       settings, now: datetime, report: bool = True) -> ForecastRun:  # fmt: skip
    """First-half goal forecasts of `targets` (settings models.goals_ht).
    "share": from the goal forecasts `goals` and the league shares known at
    now; "count": count model fitted at now. report=False: leagues without
    shares are skipped silently (already reported by the 7 h run)."""
    params = half_time_params(settings)
    if params is None or targets.empty:
        return ForecastRun([], [])
    version = str(settings.models["goals_ht"]["version"])
    if params.method == "count":
        return forecast_counts(matches, targets, params.count_params(), version, now, GOALS_HT)
    league_of = dict(zip(targets["match_id"].astype(int), targets["league"], strict=True))
    return half_time_from_goals(matches, goals, league_of, params, version, now, report)


def half_time_from_goals(matches: pd.DataFrame, goals: Sequence[Forecast],
                         league_of: dict[int, str], params: HalfTimeParams, version: str,
                         now: datetime, report: bool = True) -> ForecastRun:  # fmt: skip
    """("share" method) first-half forecast of each goal forecast whose league
    has shares at now."""
    shares: dict[str, object] = {}
    out, problems = [], []
    for f in goals:
        league = league_of.get(int(f.match_id))
        if league is None or f.kind != KIND:
            continue
        if league not in shares:
            try:
                shares[league] = first_half_shares(matches, str(league), now, params)
            except ValueError as exc:
                shares[league] = None
                if report:
                    problems.append(f"{league} : pas de pronostic de 1re mi-temps ({exc})")
        if shares[league] is None:
            continue
        lam_h, lam_a, matrix = share_forecast(f.matrix, shares[league], params.max_goals)
        out.append(Forecast(int(f.match_id), f"{version}/{f.model_version}", now, lam_h, lam_a,
                            None, matrix, GOALS_HT))  # fmt: skip
    return ForecastRun(out, problems)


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
    """Goal forecasts, first-half goals, then corners, yellow and red cards,
    of the next hours."""
    ids = upcoming_targets(engine, settings, now, now + timedelta(hours=hours))
    if not ids:
        return ForecastRun([], [])
    matches = load_matches(engine, settings.history_leagues, with_stats=True)
    targets = matches[matches["match_id"].isin(ids)]
    version = settings.models["dixon_coles"]["version"]
    runs = [forecast(matches, targets, params_from_settings(settings), version, now)]
    runs.append(forecast_half_time(matches, runs[0].forecasts, targets, settings, now))
    for kind, (_, key, _) in COUNT_KINDS.items():
        params = CornersParams.from_settings(settings.models, settings.features, key)
        runs.append(forecast_counts(matches, targets, params,
                                    str(settings.models[key]["version"]), now, kind,
                                    settings.features))  # fmt: skip
    return ForecastRun(
        [f for r in runs for f in r.forecasts], [p for r in runs for p in r.problems]
    )


def anchor_config(settings) -> dict:
    return dict((settings.live.get("forecasts") or {}).get("anchor") or {})


def anchor_leagues(settings) -> list[str]:
    """Leagues whose goal forecasts are anchored on Pinnacle at the first
    snapshot (validated on the top 5 with 1X2 + +/-2,5 prices only)."""
    cfg = anchor_config(settings)
    if not cfg.get("enabled", False):
        return []
    return [c for c in cfg.get("leagues", []) if c in forecast_leagues(settings)]


def odds_only_leagues(settings) -> list[str]:
    """Competitions without a league model (live_mode forecasts): goal
    forecasts deduced from the odds alone, same method as the anchoring."""
    if not anchor_config(settings).get("enabled", False):
        return []
    return list(settings.forecast_only_leagues)


def mean_rho(engine: Engine, settings, now: datetime) -> float | None:
    """Mean of the latest Dixon-Coles rho of the anchored leagues (one value per
    league, forecasts computed at `now` at the latest). None without any: the
    low-score correction of a competition we cannot fit is never invented."""
    with engine.connect() as conn:
        rows = conn.execute(
            select(Match.league, ScoreForecast.rho)
            .join(Match, Match.id == ScoreForecast.match_id)
            .where(
                ScoreForecast.kind == KIND, ScoreForecast.rho.is_not(None),
                ScoreForecast.model_version == settings.models["dixon_coles"]["version"],
                ScoreForecast.computed_at <= now, Match.league.in_(anchor_leagues(settings)),
            )
            .order_by(ScoreForecast.computed_at)
        ).all()  # fmt: skip
    latest_rho = {league: float(rho) for league, rho in rows}  # last one wins
    return float(np.mean(list(latest_rho.values()))) if latest_rho else None


def pinnacle_prices(engine: Engine, match_ids: Sequence[int], bookmaker: str, now: datetime,
                    max_age: timedelta) -> dict[int, tuple[np.ndarray, float | None]]:  # fmt: skip
    """Latest complete 1X2 and +/-2,5 prices of the bookmaker (The Odds API),
    captured in [now - max_age, now], margin removed: {match_id: (1X2, over)}.
    A market whose latest snapshot is incomplete is missing (never guessed)."""
    from src.betting.implied import implied_probabilities
    from src.db import Odds

    if not match_ids:
        return {}
    with engine.connect() as conn:
        rows = conn.execute(
            select(Odds.match_id, Odds.market, Odds.selection, Odds.price, Odds.captured_at).where(
                Odds.source == "odds_api",
                Odds.bookmaker == bookmaker,
                Odds.is_closing.is_(False),
                Odds.market.in_(["1X2", "OU25"]),
                Odds.match_id.in_([int(m) for m in match_ids]),
                Odds.captured_at <= now,
                Odds.captured_at >= now - max_age,
            )  # fmt: skip
        ).all()
    df = pd.DataFrame(rows, columns=["match_id", "market", "selection", "price", "captured_at"])
    out: dict[int, tuple[np.ndarray, float | None]] = {}
    wanted = {"1X2": ["H", "D", "A"], "OU25": ["OVER", "UNDER"]}
    for match_id, group in df.groupby("match_id"):
        found: dict[str, np.ndarray] = {}
        for market, sels in wanted.items():
            g = group[group["market"] == market]
            if g.empty:
                continue
            g = g[g["captured_at"] == g["captured_at"].max()].drop_duplicates("selection")
            prices = g.set_index("selection")["price"].reindex(sels).to_numpy(float)
            p = implied_probabilities(prices)[0]
            if np.all(np.isfinite(p)):
                found[market] = p
        if "1X2" in found:
            over = float(found["OU25"][0]) if "OU25" in found else None
            out[int(match_id)] = (found["1X2"], over)
    return out


def market_over25(engine: Engine, match_ids: Sequence[int], now: datetime, max_age: timedelta,
                  exclude: Sequence[str]) -> dict[int, tuple[float, int]]:  # fmt: skip
    """+/-2,5 of the other bookmakers (The Odds API), like football-data's Avg:
    each bookmaker's latest complete OVER/UNDER prices captured in
    [now - max_age, now], prices averaged over the bookmakers, then margin
    removed. {match_id: (P(over), number of bookmakers)}."""
    from src.betting.implied import implied_probabilities
    from src.db import Odds

    if not match_ids:
        return {}
    with engine.connect() as conn:
        rows = conn.execute(
            select(
                Odds.match_id, Odds.bookmaker, Odds.selection, Odds.price, Odds.captured_at
            ).where(
                Odds.source == "odds_api",
                Odds.bookmaker.not_in(list(exclude)),
                Odds.is_closing.is_(False),
                Odds.market == "OU25",
                Odds.match_id.in_([int(m) for m in match_ids]),
                Odds.captured_at <= now,
                Odds.captured_at >= now - max_age,
            )  # fmt: skip
        ).all()
    df = pd.DataFrame(rows, columns=["match_id", "bookmaker", "selection", "price", "captured_at"])
    out: dict[int, tuple[float, int]] = {}
    for match_id, group in df.groupby("match_id"):
        books = []
        for _, g in group.groupby("bookmaker"):
            g = g[g["captured_at"] == g["captured_at"].max()].drop_duplicates("selection")
            prices = g.set_index("selection")["price"].reindex(["OVER", "UNDER"]).to_numpy(float)
            if np.all(np.isfinite(prices)) and np.all(prices > 1):
                books.append(prices)
        if books:
            p = implied_probabilities(np.mean(books, axis=0))[0]
            out[int(match_id)] = (float(p[0]), len(books))
    return out


def pinnacle_lines(engine: Engine, match_ids: Sequence[int], bookmaker: str, now: datetime,
                   max_age: timedelta) -> dict[int, tuple[float, float]]:  # fmt: skip
    """Latest totals line other than 2,5 of the bookmaker captured in
    [now - max_age, now]: {match_id: (line, P(over) margin removed)}; of several
    lines captured together, the closest to 2,5."""
    from src.betting.implied import implied_probabilities
    from src.db import TotalLine

    if not match_ids:
        return {}
    with engine.connect() as conn:
        rows = conn.execute(
            select(TotalLine.match_id, TotalLine.line, TotalLine.over, TotalLine.under,
                   TotalLine.captured_at)
            .where(TotalLine.source == "odds_api", TotalLine.bookmaker == bookmaker,
                   TotalLine.match_id.in_([int(m) for m in match_ids]),
                   TotalLine.captured_at <= now, TotalLine.captured_at >= now - max_age)
        ).all()  # fmt: skip
    best = {}
    for r in sorted(rows, key=lambda r: (r.captured_at, -abs(r.line - 2.5), -r.line)):
        best[int(r.match_id)] = r  # last one wins: latest, then closest to 2,5
    return {m: (float(r.line), float(implied_probabilities([r.over, r.under])[0][0]))
            for m, r in best.items()}  # fmt: skip


def anchor_upcoming(engine: Engine, settings, match_ids: Sequence[int], now: datetime
                    ) -> ForecastRun:  # fmt: skip
    """Goal forecasts anchored on Pinnacle (src.models.market_anchor) for the
    matches of the anchored leagues: rho of the latest Dixon-Coles forecast
    (the 7 h one, or computed now if missing), expected goals fitted to the
    Pinnacle 1X2 and total goals prices of the last minutes: Pinnacle's 2,5
    line, else the other bookmakers' 2,5, else Pinnacle's own line. Without both
    the Dixon-Coles forecast is kept (the 1X2-only variant failed the
    backtest selection rule).

    Forecast-only competitions (odds_only_leagues) have no Dixon-Coles fit: same
    method with the mean rho of the anchored leagues, and no forecast at all
    without both prices. Not backtested on these competitions."""
    from src.models.market_anchor import anchor_matrix, poisson_start

    cfg = anchor_config(settings)
    odds_only = set(odds_only_leagues(settings))
    leagues = [*anchor_leagues(settings), *sorted(odds_only)]
    if not leagues or not match_ids:
        return ForecastRun([], [])
    base_version = settings.models["dixon_coles"]["version"]
    with engine.connect() as conn:
        info = {int(r.id): r for r in conn.execute(
            select(Match.id, Match.league, Match.kickoff_utc).where(
                Match.id.in_([int(m) for m in match_ids]), Match.league.in_(leagues),
                Match.kickoff_utc > now, Match.status == "SCHEDULED"))}  # fmt: skip
        if not info:
            return ForecastRun([], [])
        last = (
            select(ScoreForecast.match_id, func.max(ScoreForecast.computed_at).label("at"))
            .where(ScoreForecast.kind == KIND, ScoreForecast.model_version == base_version,
                   ScoreForecast.match_id.in_(list(info)), ScoreForecast.computed_at <= now)
            .group_by(ScoreForecast.match_id)
            .subquery()
        )  # fmt: skip
        base_rows = conn.execute(
            select(ScoreForecast).join(
                last, (last.c.match_id == ScoreForecast.match_id)
                & (last.c.at == ScoreForecast.computed_at))
            .where(ScoreForecast.kind == KIND, ScoreForecast.model_version == base_version)
        ).all()  # fmt: skip
    bases = {int(r.match_id): (r.lambda_home, r.lambda_away, r.rho,
                               len(json.loads(r.matrix)) - 1) for r in base_rows}  # fmt: skip
    problems: list[str] = []
    if any(r.league in odds_only for r in info.values()):
        rho = mean_rho(engine, settings, now)
        if rho is None:
            problems.append("Compétitions sans modèle : aucun pronostic Dixon-Coles récent, "
                            "correction des petits scores inconnue, pas de pronostic")  # fmt: skip
        else:
            top = int(settings.models["dixon_coles"]["max_goals"])
            bases.update({m: (None, None, rho, top) for m, r in info.items()
                          if r.league in odds_only})  # fmt: skip
    missing = [m for m in info if m not in bases and info[m].league not in odds_only]
    if missing:  # 7 h forecast missed (computer asleep...): Dixon-Coles now
        matches = load_matches(engine, settings.history_leagues, with_stats=True)
        run = forecast(matches, matches[matches["match_id"].isin(missing)],
                       params_from_settings(settings), base_version, now)  # fmt: skip
        store(engine, run.forecasts)
        problems += run.problems
        bases.update({f.match_id: (f.lambda_home, f.lambda_away, f.rho, f.matrix.shape[0] - 1)
                      for f in run.forecasts})  # fmt: skip
    max_age = timedelta(minutes=float(settings.live["max_price_age_minutes"]))
    prices = pinnacle_prices(engine, list(info), str(cfg.get("bookmaker", "pinnacle")), now,
                             max_age)  # fmt: skip
    fallback = {}
    if cfg.get("ou_fallback", False):
        from src.betting.value import live_price_exclusions

        exclude = [str(cfg.get("bookmaker", "pinnacle")), *live_price_exclusions(settings)]
        fallback = market_over25(engine, list(info), now, max_age, exclude)
    lines = {}
    if cfg.get("any_line", False):
        lines = pinnacle_lines(engine, list(info), str(cfg.get("bookmaker", "pinnacle")), now,
                               max_age)  # fmt: skip
    out = []
    unpriced: dict[tuple[str, str], int] = {}
    for match_id in sorted(info, key=lambda m: (info[m].kickoff_utc, m)):
        if match_id not in bases:
            continue
        lam_h, lam_a, rho, max_goals = bases[match_id]
        q = prices.get(match_id)
        alone = info[match_id].league in odds_only
        version = str(cfg["odds_only_version" if alone else "version"])
        over, line = None if q is None else q[1], 2.5
        if q is not None and over is None and match_id in fallback:
            over = fallback[match_id][0]
            version = str(cfg["odds_only_fallback_version" if alone else "fallback_version"])
        if q is not None and over is None and match_id in lines:
            line, over = lines[match_id]
            version = str(cfg["odds_only_line_version" if alone else "line_version"])
        if q is None or over is None:
            key = (info[match_id].league, "1X2" if q is None else "de total de buts")
            unpriced[key] = unpriced.get(key, 0) + 1
            continue
        start = poisson_start(q[0], over, line) if alone else (lam_h, lam_a)
        res = anchor_matrix(q[0], over, float(rho or 0.0), max_goals, start, line)
        out.append(Forecast(match_id, version, now, res.lambda_home, res.lambda_away,
                            rho, check(res.matrix)))  # fmt: skip
    problems += [f"{league} : {n} match(s) sans cote Pinnacle {what} récente, "
                 + ("aucun pronostic" if league in odds_only else "pronostic de Dixon-Coles gardé")
                 for (league, what), n in sorted(unpriced.items())]  # fmt: skip
    ht = half_time_params(settings)
    with_history = [f for f in out if info[f.match_id].league not in odds_only]
    if ht is not None and ht.method == "share" and with_history:
        # First-half goals follow the anchored goal forecast (no history: none).
        # Information only: a failure here never blocks the anchored goals.
        league_of = {f.match_id: str(info[f.match_id].league) for f in with_history}
        try:
            history = load_matches(engine, sorted(set(league_of.values())), with_stats=True)
            out += half_time_from_goals(history, with_history, league_of, ht,
                                        str(settings.models["goals_ht"]["version"]), now,
                                        report=False).forecasts  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            log.exception("1re mi-temps après ancrage en échec")
            problems.append(f"1re mi-temps non recalculée ({type(exc).__name__}: {exc})")
    return ForecastRun(out, problems)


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
    """Latest stored forecast of each match kicking off in [start, end). Of two
    computed at the same time (Dixon-Coles then anchored, when the 7 h forecast
    was missing), the last one stored."""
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
            .order_by(Match.kickoff_utc, Match.id, ScoreForecast.id)
        ).all()
    out = []
    for r in {r.match_id: r for r in rows}.values():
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
