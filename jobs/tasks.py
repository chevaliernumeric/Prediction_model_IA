"""Daily tasks. Each one logs what it does and sends an alert when a source
is down or returns incoherent data; none of them places a real bet.

    results   (6 h)      football-data refresh: results and statistics, closing
                         prices, settlement of the remaining paper bets
    morning   (7 h)      fixtures (free); odds only for the minimum prices
    first     (H - 1 h 30) per league and day: odds, predictions, paper bets
    pre_match (H - 45 min) extra snapshot (optional credits), recompute
    late      (H - 12 min) last snapshot, last paper bets
    closing   (H - 5 min) is_closing flags (no credit)
    followup  (+ 5 / + 15 min after a gap paper bet) does the gap persist?
    settle    (only with live.scores_from_odds_api) scores, settlement, summary
    retrain   (Monday 3 h) validation backtest, calibration bins, live calibrator
    decision  (Monday 6 h 30) weekly state of every market (src.betting.alert_gate),
                         then the live reliability of the forecasts
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta

import pandas as pd
from sqlalchemy import Engine, select

from jobs.planning import scores_from_odds_api
from src.alerts.telegram_bot import bet_messages, gap_messages, minimum_messages
from src.backtest.final_test import get_view, held_out_start
from src.betting import gap
from src.betting.alert_gate import (
    GateRules,
    active_markets,
    decide,
    observed_line,
    transition_message,
)
from src.betting.closing import ClosingRules, fill_closings
from src.betting.filters import load_bins
from src.betting.followups import (
    FollowupRules,
    add_credits,
    credits_spent,
    followup_bets,
    measure,
    persistence_lines,
    plan_followups,
    record_skipped,
)
from src.betting.paper import MODEL, propose, record, summary_lines
from src.betting.settle import apply_scores, daily_summary, missing_results, settle_bets
from src.collect.fixtures import LineupSource, NoLineupSource, sync_fixtures
from src.collect.football_data import RawFileStore, collect
from src.collect.live_odds import latest_prices, mark_closing, snapshot
from src.collect.odds_api import (
    API_MARKETS,
    ESSENTIAL,
    FOLLOWUP,
    PRE_MATCH,
    SCORES,
    OddsApiClient,
    SourceError,
    budget_allows,
)
from src.config import PROJECT_ROOT, get_secret
from src.db import Match, session_scope
from src.models.forecasts import anchor_leagues, odds_only_leagues
from src.models.live import (
    calibrator_path,
    fit_live_calibrator,
    load_calibrator,
    model_version,
    predict_upcoming,
)

log = logging.getLogger("jobs")
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass
class Context:
    engine: Engine
    settings: object
    notifier: object
    client_factory: Callable[[], OddsApiClient] | None = None
    store_factory: Callable[[], RawFileStore] | None = None
    lineups: LineupSource = field(default_factory=NoLineupSource)
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    reports_dir: object = REPORTS_DIR
    # Plans a one-off task (job id, run time, kind, args): set by the scheduler
    # (follow-up snapshots); None elsewhere (tests, one-shot runs).
    schedule: Callable[[str, datetime, str, tuple], None] | None = None

    def client(self) -> OddsApiClient:
        if self.client_factory is not None:
            return self.client_factory()
        return OddsApiClient(get_secret("ODDS_API_KEY"), self.settings.source("odds_api"))

    def store(self) -> RawFileStore:
        if self.store_factory is not None:
            return self.store_factory()
        source = self.settings.source("football_data")
        return RawFileStore(
            raw_dir=PROJECT_ROOT / source["raw_dir"],
            delay_seconds=source["request_delay_seconds"],
            refresh_hours=source["current_season_refresh_hours"],
            timeout_seconds=source["request_timeout_seconds"],
        )


# --- helpers ------------------------------------------------------------------------------


def upcoming_matches(engine: Engine, start: datetime, end: datetime, league: str | None = None):
    """(match_id, league, kickoff) of scheduled matches kicking off in (start, end]."""
    query = select(Match.id, Match.league, Match.kickoff_utc).where(
        Match.status == "SCHEDULED", Match.kickoff_utc > start, Match.kickoff_utc <= end
    )
    if league is not None:
        query = query.where(Match.league == league)
    with session_scope(engine) as s:
        return [tuple(r) for r in s.execute(query.order_by(Match.kickoff_utc, Match.id)).all()]


def _report_snapshot(ctx: Context, report) -> None:
    if report.issues:
        ctx.notifier.alert(
            f"Cotes {report.league} : données incohérentes\n- " + "\n- ".join(report.issues[:15])
        )
    if report.skipped:
        log.warning("Relevé %s (%s) non fait : %s", report.league, report.priority, report.skipped)
    log.info(
        "Cotes %s (%s) : %d matchs, %d cotes nouvelles, %d déjà connues, %d crédit(s), "
        "%d bookmaker(s) sans ligne 2,5",
        report.league,
        report.priority,
        report.events,
        report.inserted,
        report.already_known,
        report.credits,
        report.no_totals_line,
    )


def _check_quota(ctx: Context, client: OddsApiClient) -> None:
    remaining = client.quota.remaining
    limit = int(ctx.settings.source("odds_api")["alert_remaining_below"])
    if remaining is not None and remaining < limit:
        ctx.notifier.alert(f"The Odds API : plus que {remaining} crédits ce mois-ci.")


def _client_or_alert(ctx: Context) -> OddsApiClient | None:
    try:
        return ctx.client()
    except Exception as exc:  # noqa: BLE001 - missing key or bad config
        ctx.notifier.alert(f"The Odds API indisponible : {exc}")
        return None


def recommend(ctx: Context, match_ids: list[int], now: datetime, title: str) -> list[int]:
    """Predictions (with the version and the odds used) and paper bets."""
    if not match_ids:
        return []
    settings = ctx.settings
    version = model_version(settings)
    calibrator, why_raw = load_calibrator(settings, version)
    pred = predict_upcoming(ctx.engine, settings, match_ids, now, calibrator)
    if pred.empty:
        log.warning("Aucune prédiction possible pour %s", match_ids)
        return []
    odds = latest_prices(
        ctx.engine, pred["match_id"].tolist(), now, float(settings.live["max_price_age_minutes"])
    )
    bins, why_bins = load_bins(ctx.reports_dir / "backtests", settings.live["model"], version)
    active = active_markets(ctx.engine, settings, MODEL)  # before this run's bets
    run = propose(ctx.engine, pred, odds, settings, bins, why_bins)
    ids = record(ctx.engine, run, now)
    lines = [title, *summary_lines(run, with_bets=False)]
    quiet = observed_line(run.staked, active)
    if quiet:
        lines.append(quiet)
    if calibrator is None:
        lines.append(f"Probabilités non calibrées : {why_raw}")
    if bins is None:
        lines.append(f"Aucune recommandation possible : {why_bins}")
    if run.staked.empty and not run.bankroll.stopped:
        lines.append("Aucun pari de valeur retenu.")
    ctx.notifier.info("\n".join(lines))
    for message in bet_messages(ctx.engine, run, odds, settings, markets=active):
        ctx.notifier.info(message)
    return ids


def recommend_gaps(ctx: Context, match_ids: list[int], now: datetime, title: str,
                   strategy: str = gap.STRATEGY) -> list[int]:  # fmt: skip
    """Strategy pinnacle_gap (or gap_research in the research leagues): the
    user's bookmaker above Pinnacle's fair price (paper bets, one message per
    gap of an activated market), then follow-up snapshots at + 5 / + 15 min."""
    settings = ctx.settings
    if not match_ids or not gap.enabled(settings):
        return []
    rules = gap.GapRules.from_settings(settings)
    odds = latest_prices(ctx.engine, match_ids, now, float(settings.live["max_price_age_minutes"]))
    labels = gap.match_labels(ctx.engine, match_ids)
    kickoffs = pd.Series({m: v[1] for m, v in labels.items()}, dtype=object)
    active = active_markets(ctx.engine, settings, strategy)  # before this run's bets
    run = gap.propose_gaps(ctx.engine, odds, kickoffs, settings, strategy)
    ids = gap.record_gaps(ctx.engine, run, now)
    _schedule_followups(ctx, ids, now)
    books = set(odds["bookmaker"]) if len(odds) else set()
    lines = [title, f"Bankroll fictive : {run.bankroll.current:.2f}".replace(".", ",")]
    if run.bankroll.stopped:
        lines.append(run.bankroll.message)
    missing = [b for b in (rules.sharp, *rules.bookmakers) if b not in books]
    if missing:
        lines.append("Absent du relevé : " + ", ".join(missing))
    if len(run.staked):
        sent = int(run.staked["market"].isin(list(active)).sum())
        lines.append(f"{len(run.staked)} cote(s) en retard, {sent} message(s) de pari.")
        quiet = observed_line(run.staked, active)
        if quiet:
            lines.append(quiet)
    elif not run.bankroll.stopped:
        lines.append("Aucune cote en retard sur Pinnacle.")
    ctx.notifier.info("\n".join(lines))
    for message in gap_messages(ctx.engine, run, settings, markets=active):
        ctx.notifier.info(message)
    return ids


def _schedule_followups(ctx: Context, bet_ids: list[int], now: datetime) -> None:
    if not bet_ids or ctx.schedule is None:
        return
    for plan in plan_followups(ctx.engine, bet_ids, now, FollowupRules.from_settings(ctx.settings)):
        ctx.schedule(plan.job_id, plan.run_at, "followup",
                     (plan.league, list(plan.bet_ids), plan.delay, plan.run_at))  # fmt: skip
        log.info("Relevé de suivi %s prévu à %s (%d pari(s))", plan.job_id, plan.run_at,
                 len(plan.bet_ids))  # fmt: skip


def job_followup(ctx: Context, league: str, bet_ids: list[int], delay: int,
                 planned: datetime) -> int:  # fmt: skip
    """+ delay min after gap paper bets: snapshot of their market(s) only,
    never cached, within the daily credit cap and the budget; stores the
    bookmaker's price and Pinnacle's fair probability (src.betting.followups).
    Never creates a bet. Returns the number of rows stored."""
    now = ctx.now()
    settings = ctx.settings
    bets = followup_bets(ctx.engine, bet_ids)
    if bets.empty:
        return 0
    started, waiting = bets[bets["kickoff_utc"] <= now], bets[bets["kickoff_utc"] > now]
    stored = record_skipped(ctx.engine, started, delay, planned, "match commencé")
    if waiting.empty:
        return stored
    client = _client_or_alert(ctx)
    if client is None:
        return stored + record_skipped(ctx.engine, waiting, delay, planned,
                                       "The Odds API indisponible")  # fmt: skip
    markets = [API_MARKETS[m] for m in sorted(set(waiting["market"]))]
    cost = client.odds_cost(markets)
    day = now.astimezone(settings.timezone).date()
    cap = FollowupRules.from_settings(settings).max_daily_credits
    if credits_spent(ctx.engine, day) + cost > cap:
        log.info("Relevé de suivi %s +%d min non fait : plafond de %d crédits/jour", league,
                 delay, cap)  # fmt: skip
        return stored + record_skipped(ctx.engine, waiting, delay, planned,
                                       f"plafond de {cap} crédits/jour atteint")  # fmt: skip
    start = waiting["kickoff_utc"].min() - timedelta(minutes=1)
    end = waiting["kickoff_utc"].max() + timedelta(minutes=1)
    try:
        report = snapshot(client, ctx.engine, settings, league, start, end, now, FOLLOWUP,
                          markets, fresh=True)  # fmt: skip
    except SourceError as exc:
        ctx.notifier.alert(str(exc))
        return stored + record_skipped(ctx.engine, waiting, delay, planned, "erreur de la source")
    if report.skipped:
        return stored + record_skipped(ctx.engine, waiting, delay, planned,
                                       f"budget : {report.skipped}")  # fmt: skip
    add_credits(ctx.engine, day, report.credits, now)
    _report_snapshot(ctx, report)
    _check_quota(ctx, client)
    sharp = gap.GapRules.from_settings(settings).sharp
    return stored + measure(ctx.engine, waiting, delay, planned, report.rows, sharp, ctx.now())


def job_decision(ctx: Context) -> list:
    """Monday 6 h 30 (and catch-up): weekly state of every market; one message
    per change (src.betting.alert_gate). Alerts of an active market start only
    after the user's /activer."""
    settings = ctx.settings
    changes = decide(ctx.engine, settings, ctx.now())
    rules = GateRules.from_settings(settings)
    for t in changes:
        persistence = persistence_lines(ctx.engine, settings, t.strategy, t.market)
        ctx.notifier.info(transition_message(t, rules, persistence))
    log.info("Décision hebdomadaire des marchés : %d changement(s)", len(changes))
    send_review(ctx)
    return changes


def send_review(ctx: Context) -> bool:
    """Weekly reliability of the stored forecasts (information only). Nothing is
    sent without any measured match; a failure is reported and never blocks the
    market decision."""
    from src.alerts.forecast_messages import review_text
    from src.models.forecast_review import review

    try:
        result = review(ctx.engine, ctx.settings, ctx.now())
        if not any(k.n for k in result.kinds):
            return False
        ctx.notifier.info(review_text(result, ctx.settings.timezone))
    except Exception as exc:  # noqa: BLE001 - information only: report and go on
        log.exception("Fiabilité des pronostics en échec")
        ctx.notifier.alert(f"Fiabilité des pronostics en échec : {type(exc).__name__}: {exc}")
        return False
    return True


def send_minimums(ctx: Context, match_ids: list[int], now: datetime) -> int:
    """Minimum price of each selection (Pinnacle fair + min_value), for the
    matches of the next live.gap.minimums_window_hours, to compare by hand with
    bookmakers the API does not cover (Linebet). Informative: nothing recorded.
    Only the markets where pinnacle_gap is active (src.betting.alert_gate): the
    others are "en observation", so no minimum price is sent for them."""
    settings = ctx.settings
    cfg = settings.live.get("gap") or {}
    if not match_ids or not gap.enabled(settings) or not cfg.get("daily_minimums", False):
        return 0
    active = active_markets(ctx.engine, settings, gap.STRATEGY)
    if not active:
        log.info("Cotes minimum non envoyées : marchés en observation")
        return 0
    rules = gap.GapRules.from_settings(settings)
    end = now + timedelta(hours=float(cfg.get("minimums_window_hours", 24)))
    soon = {m for m, _, k in upcoming_matches(ctx.engine, now, end) if m in set(match_ids)}
    if not soon:
        return 0
    max_age = float(settings.live["max_price_age_minutes"])
    odds = latest_prices(ctx.engine, sorted(soon), now, max_age)
    table = gap.minimum_prices(odds, rules)
    if len(table):
        table = table[table["market"].isin(list(active))]
    messages = minimum_messages(ctx.engine, table, settings, rules.min_value)
    for message in messages:
        ctx.notifier.info(message)
    return len(messages)


def job_results(ctx: Context) -> None:
    """Results and catch-up (6 h, at start-up, and when the 6 h run was missed):
    football-data refresh of the current season (results, statistics, closing
    odds), scores of past matches still scheduled (The Odds API, last 3 days,
    within the budget, only with live.scores_from_odds_api), closing prices of
    the bets, settlement."""
    now = ctx.now()
    leagues = ctx.settings.history_leagues
    with session_scope(ctx.engine) as s:
        before = {
            m.id: (m.home_goals, m.away_goals)
            for m in s.scalars(
                select(Match).where(
                    Match.status == "FINISHED", Match.kickoff_utc > now - timedelta(days=10)
                )
            )
        }
    report = collect(
        ctx.engine,
        ctx.settings,
        leagues,
        0,
        ctx.store(),
        now.astimezone(ctx.settings.timezone).date(),
    )
    failed = [
        f"{f.league} {f.season} : {f.fetch.status} {f.fetch.detail}".strip()
        for f in report.files
        if f.fetch.status in ("error", "missing", "stale_cache")
    ]
    if failed:
        ctx.notifier.alert("football-data ne répond pas :\n- " + "\n- ".join(failed))
    if report.unknown_teams:
        ctx.notifier.alert("football-data : équipes inconnues " + ", ".join(report.unknown_teams))
    with session_scope(ctx.engine) as s:
        changed = [
            f"match {m.id} : {before[m.id][0]}-{before[m.id][1]} -> {m.home_goals}-{m.away_goals}"
            for m in s.scalars(select(Match).where(Match.id.in_(list(before))))
            if (m.home_goals, m.away_goals) != before[m.id]
        ]
    if changed:
        ctx.notifier.alert(
            "Scores différents entre The Odds API et football-data :\n- " + "\n- ".join(changed)
        )
    if scores_from_odds_api(ctx.settings):
        _scores_of_past_matches(ctx, now)
    closings = fill_closings(ctx.engine, ctx.settings, now)
    log.info("Clôtures complétées : %d de référence, %d pour information",
             len(closings.reference), closings.info)  # fmt: skip
    _settle_and_report(ctx, now, f"{now:%d/%m/%Y} (rattrapage)")


SCORES_DAYS = 3  # The Odds API /scores: completed events of the last 3 days at most


def _scores_of_past_matches(ctx: Context, now: datetime) -> None:
    """Matches of the paper-bet leagues that kicked off in the last 3 days and
    are still SCHEDULED (football-data not published yet): The Odds API scores,
    only when the budget allows."""
    delay = timedelta(hours=float(ctx.settings.features["result_delay_hours"]))
    with session_scope(ctx.engine) as s:
        leagues = sorted(set(s.scalars(
            select(Match.league).where(
                Match.status == "SCHEDULED", Match.kickoff_utc <= now - delay,
                Match.kickoff_utc > now - timedelta(days=SCORES_DAYS),
                Match.league.in_(list(ctx.settings.snapshot_leagues)),
            )
        ).all()))  # fmt: skip
    if not leagues:
        return
    client = _client_or_alert(ctx)
    if client is None:
        return
    config = ctx.settings.source("odds_api")
    for league in leagues:
        ok, reason = budget_allows(config, client.quota, SCORES, 2, now.date())
        if not ok:
            log.warning("Résultats %s via The Odds API non demandés : %s", league, reason)
            continue
        try:
            sport = ctx.settings.leagues[league].odds_api_sport_key
            events = client.scores(sport, days_from=SCORES_DAYS).data
        except SourceError as exc:
            ctx.notifier.alert(str(exc))
            continue
        report = apply_scores(ctx.engine, league, events, now)
        if report.issues:
            ctx.notifier.alert(f"Résultats {league} incohérents :\n- " + "\n- ".join(report.issues))


def minimums_active(ctx: Context) -> bool:
    """The 7 h minimum prices would be sent for at least one market."""
    cfg = ctx.settings.live.get("gap") or {}
    if not gap.enabled(ctx.settings) or not cfg.get("daily_minimums", False):
        return False
    return bool(active_markets(ctx.engine, ctx.settings, gap.STRATEGY))


def send_forecasts(ctx: Context, now: datetime) -> int:
    """Goal forecasts (every market, information only) of the next hours:
    stored, then one message per league. A failure is reported and never
    blocks the rest of the morning task. Returns the number stored."""
    from src.alerts.forecast_messages import forecast_messages
    from src.models.forecasts import forecast_upcoming, store

    hours = float(ctx.settings.live["forecasts"]["window_hours"])
    try:
        run = forecast_upcoming(ctx.engine, ctx.settings, now, hours)
        n = store(ctx.engine, run.forecasts)
        messages = forecast_messages(ctx.engine, ctx.settings, run.forecasts, run.problems)
    except Exception as exc:  # noqa: BLE001 - information only: report and go on
        log.exception("Pronostics en échec")
        ctx.notifier.alert(f"Pronostics de 7 h en échec : {type(exc).__name__}: {exc}")
        return 0
    for message in messages:
        ctx.notifier.info(message)
    log.info("%d pronostic(s) enregistré(s)", n)
    return n


def send_combos(ctx: Context, now: datetime) -> int:
    """Today's fictitious combos (study only, no credit): stored, then one
    message for the high odds and one for the Confiance ticket. A failure never
    blocks the morning task."""
    from src.alerts.combo_messages import combo_messages
    from src.models.combos import create_from_stored, load

    try:
        ids = create_from_stored(ctx.engine, ctx.settings, now)
        messages = combo_messages(load(ctx.engine, ctx.settings, ids), ctx.settings) if ids else []
    except Exception as exc:  # noqa: BLE001 - information only: report and go on
        log.exception("Combinés fictifs en échec")
        ctx.notifier.alert(f"Combinés fictifs en échec : {type(exc).__name__}: {exc}")
        return 0
    for message in messages:
        ctx.notifier.info(message)
    log.info("%d combiné(s) fictif(s) enregistré(s)", len(ids))
    return len(ids)


def send_anchored_forecasts(ctx: Context, match_ids: list[int], now: datetime) -> int:
    """First snapshot: goal forecasts anchored on the Pinnacle prices just
    taken (information only), stored then one message per league. A failure is
    reported and never blocks the paper bets. Returns the number stored."""
    from src.alerts.forecast_messages import ANCHORED_NOTE, ANCHORED_TITLE, forecast_messages
    from src.models.forecasts import anchor_upcoming, store

    try:
        run = anchor_upcoming(ctx.engine, ctx.settings, match_ids, now)
        n = store(ctx.engine, run.forecasts)
        messages = forecast_messages(ctx.engine, ctx.settings, run.forecasts, run.problems,
                                     ANCHORED_TITLE, ANCHORED_NOTE)  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - information only: report and go on
        log.exception("Pronostics ancrés en échec")
        ctx.notifier.alert(f"Pronostics ancrés sur Pinnacle en échec : {type(exc).__name__}: {exc}")
        return 0
    for message in messages:
        ctx.notifier.info(message)
    if n:
        log.info("%d pronostic(s) ancré(s) sur Pinnacle enregistré(s)", n)
    return n


def job_morning(ctx: Context) -> list[int]:
    """7 h: fixtures of the next 48 h (free). Odds only for the minimum prices,
    when at least one pinnacle_gap market is active; paper bets are made by the
    snapshots just before kick-off (job_first, job_pre_match, job_late)."""
    now = ctx.now()
    client = _client_or_alert(ctx)
    if client is None:
        return []
    settings = ctx.settings
    try:
        fixtures = sync_fixtures(client, ctx.engine, settings, now)
    except SourceError as exc:
        ctx.notifier.alert(str(exc))
        return []
    if fixtures.problems:
        ctx.notifier.alert("Calendrier :\n- " + "\n- ".join(fixtures.problems))
    send_forecasts(ctx, now)
    send_combos(ctx, now)
    if not minimums_active(ctx):
        log.info("Relevé de 7 h sans cotes : cotes minimum coupées (marchés en observation)")
        return []
    end = now + timedelta(hours=float(settings.live["gap"].get("minimums_window_hours", 24)))
    match_ids = []
    for league in settings.minimums_leagues:
        upcoming = upcoming_matches(ctx.engine, now, end, league)
        if not upcoming:
            continue
        try:
            report = snapshot(client, ctx.engine, settings, league, now, end, now, ESSENTIAL,
                              snapshot_markets(settings, league, "first"))  # fmt: skip
        except SourceError as exc:
            ctx.notifier.alert(str(exc))
            continue
        _report_snapshot(ctx, report)
        match_ids += [m for m, _, _ in upcoming]
    _check_quota(ctx, client)
    send_minimums(ctx, match_ids, ctx.now())
    return []


def _slot(ctx: Context, league: str, kickoff: datetime) -> list[int]:
    minute = timedelta(minutes=1)
    return [
        m for m, _, _ in upcoming_matches(ctx.engine, kickoff - minute, kickoff + minute, league)
    ]


def _end_of_day(ctx: Context, kickoff: datetime) -> datetime:
    tz = ctx.settings.timezone
    day = kickoff.astimezone(tz).date() + timedelta(days=1)
    return datetime.combine(day, time(0, 0), tzinfo=tz)


def snapshot_markets(settings, league: str, kind: str) -> list[str]:
    """The Odds API markets of a snapshot (live.snapshots): kind first or later."""
    cfg = settings.live["snapshots"]
    if league in settings.light_leagues:  # research and light leagues: 1X2 only
        return list(cfg["research_markets"])
    return list(cfg["first_markets"] if kind == "first" else cfg["later_markets"])


def _snapshot_and_recommend(ctx: Context, league: str, kickoff: datetime, ids: list[int],
                            priority: str, title: str, kind: str = "later"
                            ) -> list[int]:  # fmt: skip
    """One /odds call for the league's matches from `kickoff` to the end of
    its local day (same cost whatever the number of matches; markets of
    live.snapshots), then paper bets for `ids`."""
    if not ids:
        return []
    now = ctx.now()
    client = _client_or_alert(ctx)
    if client is not None:
        try:
            start = kickoff - timedelta(minutes=1)
            report = snapshot(client, ctx.engine, ctx.settings, league, start,
                              _end_of_day(ctx, kickoff), now, priority,
                              snapshot_markets(ctx.settings, league, kind))  # fmt: skip
            _report_snapshot(ctx, report)
            _check_quota(ctx, client)
        except SourceError as exc:
            ctx.notifier.alert(str(exc))
    if league in ctx.settings.forecast_only_leagues:
        return []  # forecasts only: never a paper bet
    now = ctx.now()  # as_of = when the odds are in hand
    stamp = f"{league} {kickoff:%d/%m %H:%M} UTC"
    bet_ids = []
    if league in ctx.settings.research_leagues:
        return recommend_gaps(ctx, ids, now, f"Recherche : cotes en retard {stamp} ({title})",
                              gap.RESEARCH_STRATEGY)  # fmt: skip
    if league in ctx.settings.model_leagues:
        bet_ids += recommend(ctx, ids, now, f"Paris fictifs {stamp} ({title})")
    bet_ids += recommend_gaps(ctx, ids, now, f"Cotes en retard {stamp} ({title})")
    return bet_ids


def job_first(ctx: Context, league: str, kickoff: datetime) -> list[int]:
    """H - 1 h 30 before the league's first kick-off of the day: odds of all
    its matches of the day, paper bets."""
    ids = [m for m, _, _ in upcoming_matches(ctx.engine, kickoff - timedelta(minutes=1),
                                             _end_of_day(ctx, kickoff), league)]  # fmt: skip
    bet_ids = _snapshot_and_recommend(ctx, league, kickoff, ids, ESSENTIAL, "premier relevé",
                                      "first")  # fmt: skip
    if ids and league in anchor_leagues(ctx.settings) + odds_only_leagues(ctx.settings):
        send_anchored_forecasts(ctx, ids, ctx.now())
    return bet_ids


def job_pre_match(ctx: Context, league: str, kickoff: datetime) -> list[int]:
    """H - 45 min: extra snapshot when the budget allows, then recompute."""
    ids = _slot(ctx, league, kickoff)
    lineups = ctx.lineups.lineups(ids) if ids else None
    note = "" if lineups else f" — {getattr(ctx.lineups, 'note', 'compositions non disponibles')}"
    return _snapshot_and_recommend(ctx, league, kickoff, ids, PRE_MATCH, f"H - 45 min{note}")


def job_late(ctx: Context, league: str, kickoff: datetime) -> list[int]:
    """H - 12 min: last snapshot (a live closing price), last paper bets."""
    return _snapshot_and_recommend(ctx, league, kickoff, _slot(ctx, league, kickoff), ESSENTIAL,
                                   "relevé tardif")  # fmt: skip


def job_closing(ctx: Context, league: str, kickoff: datetime) -> int:
    """5 min before kick-off: flags the latest snapshot taken at most
    live.closing.live_max_age_minutes before kick-off (the H - 12 min one) as
    the closing price. No credit."""
    ids = _slot(ctx, league, kickoff)
    if not ids:
        return 0
    max_age = ClosingRules.from_settings(ctx.settings).live_max_age
    marked = mark_closing(ctx.engine, ids, max_age)
    log.info("Clôture %s %s : %d cotes marquées", league, kickoff, marked)
    return marked


def _settle_and_report(ctx: Context, now: datetime, label: str) -> None:
    settled = settle_bets(ctx.engine, now, float(ctx.settings.features["result_delay_hours"]))
    missing = missing_results(
        ctx.engine, now, float(ctx.settings.live["missing_result_alert_hours"])
    )
    if missing:
        ctx.notifier.alert("Résultats manquants :\n- " + "\n- ".join(missing))
    if settled:
        ctx.notifier.info(daily_summary(ctx.engine, ctx.settings, settled, label))


def job_settle(ctx: Context, leagues: list[str]) -> None:
    """After the last match of the day: scores (only with
    live.scores_from_odds_api), settlement, summary."""
    now = ctx.now()
    client = _client_or_alert(ctx) if scores_from_odds_api(ctx.settings) else None
    if client is not None:
        config = ctx.settings.source("odds_api")
        for league in leagues:
            ok, reason = budget_allows(config, client.quota, SCORES, 2, now.date())
            if not ok:
                log.warning(
                    "Résultats %s via The Odds API non demandés : %s (football-data à 6 h)",
                    league,
                    reason,
                )
                continue
            try:
                sport = ctx.settings.leagues[league].odds_api_sport_key
                events = client.scores(sport, days_from=1).data
            except SourceError as exc:
                ctx.notifier.alert(str(exc))
                continue
            report = apply_scores(ctx.engine, league, events, now)
            if report.issues:
                ctx.notifier.alert(
                    f"Résultats {league} incohérents :\n- " + "\n- ".join(report.issues)
                )
    _settle_and_report(ctx, now, f"{now:%d/%m/%Y}")


def job_backup(ctx: Context) -> str:
    """5 h 30 (and at start-up / after a missed run): pg_dump of the database,
    checked, 7 most recent automatic backups kept (jobs.backup)."""
    from jobs.backup import BackupRules, run_backup

    path = run_backup(ctx.engine.url, BackupRules.from_settings(ctx.settings), ctx.now())
    return path.name


def job_retrain(ctx: Context) -> None:
    """Monday 3 h: validation backtest (never the final test unless already
    consulted), calibration bins for paper betting, live calibrator."""
    from src.backtest.pipeline import run_backtest
    from src.backtest.report import render_html, write_bins, write_criteria, write_csv

    settings = ctx.settings
    now = ctx.now()
    model = settings.live["model"]
    held = held_out_start(now.astimezone(settings.timezone).date())
    viewed = get_view(ctx.engine, held, model) is not None
    start = datetime.fromisoformat(str(settings.live["calibration_from"])).replace(tzinfo=UTC)
    result = run_backtest(
        ctx.engine, settings, model, start, held, settings.model_leagues, final_test=viewed
    )
    stem = f"{model}_{start:%Y-%m-%d}"
    reports_dir = ctx.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    view = get_view(ctx.engine, held, model)
    status = None
    if viewed:
        from src.backtest.final_test import register_view, tuned_parameters

        status = register_view(ctx.engine, held, model, tuned_parameters(settings))
    (reports_dir / f"backtest_{stem}.html").write_text(
        render_html(result, settings, status, view), encoding="utf-8"
    )
    write_csv(result, reports_dir / "backtests", stem)
    write_bins(result, reports_dir / "backtests")
    write_criteria(result, reports_dir / "backtests")

    import pandas as pd

    training = (
        result.pred if result.final_pred is None else pd.concat([result.pred, result.final_pred])
    )
    seasons = sorted(training["season"].unique())
    calibrator = fit_live_calibrator(
        training,
        result.model_version,
        int(settings.backtest["calibration"]["min_predictions"]),
        {"seasons": seasons, "fitted_at": now.isoformat(timespec="seconds")},
    )
    calibrator.save(calibrator_path(settings))
    ctx.notifier.info(
        f"Réentraînement {result.model_version} terminé : calibrateur sur {', '.join(seasons)}"
        f"{' (test final inclus, déjà consulté)' if viewed else ''}. "
        + "Critères : "
        + ", ".join(
            f"{c.name} {'✔' if c.passed else '✘' if c.passed is False else '?'}"
            for c in result.criteria
        )
    )
