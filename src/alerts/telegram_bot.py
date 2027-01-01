"""Telegram bot: one message per value bet, and the /bilan, /pronos, /combines,
/fiabilite, /pause, /reprise, /activer and /desactiver commands. Paper bets only:
nothing here places a real bet.

    python -m src.alerts.telegram_bot

TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID come from .env. The bot answers only
the chat TELEGRAM_CHAT_ID; messages from anyone else are ignored without a
reply. /pause stops bet messages and daily summaries (bets are still recorded
in the journal; incident alerts are still sent); /reprise turns them back on.
A market sends bet messages only when the weekly decision says "actif" AND
the user turned it on with /activer <code> (src.betting.alert_gate).
"""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import Collection, Sequence
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import Engine, select
from sqlalchemy.orm import aliased

from src.alerts.job_runs import run_lines
from src.alerts.state import is_paused, set_paused
from src.betting.alert_gate import activate, deactivate, gate_lines
from src.betting.closing import info_clv
from src.betting.implied import implied_probabilities
from src.betting.journal import summarize
from src.betting.value import AGGREGATE_BOOKMAKERS, SELECTIONS, live_price_exclusions
from src.db import Match, Team

log = logging.getLogger(__name__)

BOOKMAKER_NAMES = {"onexbet": "1xBet / Linebet", "pinnacle": "Pinnacle", "betclic_fr": "Betclic",
                   "winamax_fr": "Winamax", "unibet_fr": "Unibet"}  # fmt: skip
WEEKDAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
COMMANDS = ("bilan", "pronos", "combines", "fiabilite", "pause", "reprise", "activer",
            "desactiver", "aide")  # fmt: skip
HELP = (
    "Commandes :\n"
    "/bilan : ROI, CLV, bankroll fictive et alertes par marché\n"
    "/pronos : pronostics des prochaines 24 h (nul, buts, scores, mi-temps, corners, "
    "cartons...)\n"
    "/combines : combinés fictifs à grosse cote du dernier jour et bilan de l'étude\n"
    "/fiabilite : pronostics enregistrés comparés aux résultats réels\n"
    "/pause : suspend l'envoi des paris et des bilans (les alertes de panne restent)\n"
    "/reprise : relance l'envoi\n"
    "/activer <marché> : démarre les alertes d'un marché déclaré actif "
    "(gap-1x2, gap-ou25, modele-1x2, modele-ou25, recherche-1x2)\n"
    "/desactiver <marché> : coupe les alertes de ce marché"
)


# --- formatting -----------------------------------------------------------------------------


def _fr(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _pct(x: float, signed: bool = False) -> str:
    """0.59 -> "59 %", signed: 0.09 -> "+9 %"."""
    return f"{100 * x:{'+' if signed else ''}.0f} %"


def _stake_pct(fraction: float) -> str:
    """0.01 -> "1 %", 0.013 -> "1,3 %"."""
    v = round(100 * fraction, 1)
    return f"{v:.0f} %" if v == int(v) else f"{_fr(v, 1)} %"


def kickoff_label(kickoff: datetime, tz) -> str:
    """Local weekday and hour: "samedi 17 h", "samedi 17 h 30"."""
    local = kickoff.astimezone(tz)
    hour = f"{local.hour} h" if local.minute == 0 else f"{local.hour} h {local.minute:02d}"
    return f"{WEEKDAYS[local.weekday()]} {hour}"


def selection_label(market: str, selection: str, home: str, away: str) -> str:
    return {
        ("1X2", "H"): f"victoire {home}",
        ("1X2", "D"): "match nul",
        ("1X2", "A"): f"victoire {away}",
        ("OU25", "OVER"): "plus de 2,5 buts",
        ("OU25", "UNDER"): "moins de 2,5 buts",
    }[(market, selection)]


def format_bet(
    league_name: str,
    home: str,
    away: str,
    kickoff: datetime,
    tz,
    market: str,
    selection: str,
    price: float,
    p_model: float,
    p_market: float,
    edge: float,
    stake_fraction: float,
) -> str:
    market_text = "indisponible" if p_market is None or math.isnan(p_market) else _pct(p_market)
    return "\n".join(
        [
            f"{league_name} · {home} - {away} · {kickoff_label(kickoff, tz)}",
            f"Pari : {selection_label(market, selection, home, away)} à {_fr(price)} "
            "(meilleure cote)",
            f"Modèle : {_pct(p_model)} · Marché : {market_text} · Avantage : {_pct(edge, True)}",
            f"Mise conseillée : {_stake_pct(stake_fraction)} de la bankroll fictive",
        ]
    )


def market_probabilities(odds: pd.DataFrame, exclude: Sequence[str] = AGGREGATE_BOOKMAKERS):
    """Consensus probability per (match_id, market, selection): mean over the
    bookmakers quoting every selection of the market, margin removed
    proportionally. Closing prices and aggregates are ignored."""
    out: dict[tuple[int, str, str], float] = {}
    if odds is None or odds.empty:
        return out
    data = odds[~odds["bookmaker"].isin(list(exclude))]
    if "is_closing" in data.columns:
        data = data[~data["is_closing"].astype(bool)]
    for market, selections in SELECTIONS.items():
        part = data[data["market"] == market]
        if part.empty:
            continue
        wide = part.pivot_table(
            index=["match_id", "bookmaker"], columns="selection", values="price", aggfunc="last"
        )
        if not set(selections) <= set(wide.columns):
            continue
        wide = wide[list(selections)].dropna()
        probs = pd.DataFrame(
            implied_probabilities(wide.to_numpy()), index=wide.index, columns=list(selections)
        ).dropna()
        for match_id, row in probs.groupby(level="match_id").mean().iterrows():
            for sel in selections:
                out[(int(match_id), market, sel)] = float(row[sel])
    return out


def _in_markets(staked: pd.DataFrame, markets: Collection[str] | None) -> pd.DataFrame:
    """Staked bets of the given markets only (None = all; src.betting.alert_gate)."""
    return staked if markets is None else staked[staked["market"].isin(list(markets))]


def bet_messages(
    engine: Engine, run, odds: pd.DataFrame, settings, markets: Collection[str] | None = None
) -> list[str]:
    """One message per staked paper bet of a PaperRun, in `markets` only."""
    staked = _in_markets(run.staked, markets)
    if staked.empty:
        return []
    home, away = aliased(Team), aliased(Team)
    ids = [int(m) for m in staked["match_id"].unique()]
    with engine.connect() as conn:
        rows = conn.execute(
            select(Match.id, Match.league, Match.kickoff_utc, home.name, away.name)
            .join(home, home.id == Match.home_team_id)
            .join(away, away.id == Match.away_team_id)
            .where(Match.id.in_(ids))
        ).all()
    matches = {r[0]: r[1:] for r in rows}
    consensus = market_probabilities(odds, live_price_exclusions(settings))
    bankroll = run.bankroll.current
    messages = []
    for r in staked.sort_values(["kickoff_utc", "match_id"]).itertuples():
        league, kickoff, home_name, away_name = matches[int(r.match_id)]
        name = settings.leagues[league].name if league in settings.leagues else league
        messages.append(
            format_bet(
                name,
                home_name,
                away_name,
                kickoff,
                settings.timezone,
                r.market,
                r.selection,
                float(r.price),
                float(r.p_model),
                consensus.get((int(r.match_id), r.market, r.selection), float("nan")),
                float(r.edge),
                float(r.stake) / bankroll if bankroll > 0 else float("nan"),
            )  # fmt: skip
        )
    return messages


def format_gap(
    league_name: str,
    home: str,
    away: str,
    kickoff: datetime,
    tz,
    market: str,
    selection: str,
    bookmaker: str,
    price: float,
    fair_p: float,
    value: float,
    min_price: float,
    stake_fraction: float,
) -> str:
    book = BOOKMAKER_NAMES.get(bookmaker, bookmaker)
    return "\n".join(
        [
            f"{league_name} · {home} - {away} · {kickoff_label(kickoff, tz)}",
            f"Pari : {selection_label(market, selection, home, away)} à {_fr(price)} chez {book}",
            f"Pinnacle (juste) : {_pct(fair_p)} · Avantage : {_pct(value, True)}",
            f"Cote minimum à vérifier : {_fr(min_price)}",
            f"Mise conseillée : {_stake_pct(stake_fraction)} de la bankroll fictive",
        ]
    )


def gap_messages(engine: Engine, run, settings, markets: Collection[str] | None = None
                 ) -> list[str]:  # fmt: skip
    """One message per staked gap of a GapRun (src.betting.gap), in `markets` only."""
    from src.betting.gap import match_labels

    staked = _in_markets(run.staked, markets)
    if staked.empty:
        return []
    labels = match_labels(engine, staked["match_id"].unique())
    bankroll = run.bankroll.current
    messages = []
    for r in staked.sort_values(["kickoff_utc", "match_id"]).itertuples():
        league, kickoff, home, away = labels[int(r.match_id)]
        name = settings.leagues[league].name if league in settings.leagues else league
        messages.append(
            format_gap(
                name,
                home,
                away,
                kickoff,
                settings.timezone,
                r.market,
                r.selection,
                r.bookmaker,
                float(r.price),
                float(r.fair_p),
                float(r.value),
                float(r.min_price),
                float(r.stake) / bankroll if bankroll > 0 else float("nan"),
            )  # fmt: skip
        )
    return messages


SHORT_LABELS = {("1X2", "H"): "1", ("1X2", "D"): "N", ("1X2", "A"): "2",
                ("OU25", "OVER"): "+2,5 buts", ("OU25", "UNDER"): "-2,5 buts"}  # fmt: skip


# Leagues without pinnacle_gap paper bets: the backtest has not validated them.
UNVERIFIED_NOTE = "\nÀ titre indicatif : stratégie non validée par le backtest dans ce championnat."


def minimum_messages(engine: Engine, table: pd.DataFrame, settings, min_value: float) -> list[str]:
    """One message per league: minimum price of each selection, to compare
    by hand with any bookmaker (Linebet...). table = gap.minimum_prices()."""
    from src.betting.gap import SELECTIONS as GAP_SELECTIONS
    from src.betting.gap import match_labels

    if table.empty:
        return []
    labels = match_labels(engine, table["match_id"].unique())
    by_league: dict[str, list[tuple]] = {}
    for match_id, rows in table.groupby("match_id"):
        league, kickoff, home, away = labels[int(match_id)]
        prices = {(r.market, r.selection): r.min_price for r in rows.itertuples()}
        lines = [f"{home} - {away} · {kickoff_label(kickoff, settings.timezone)}"]
        for market, sels in GAP_SELECTIONS.items():
            parts = [f"{SHORT_LABELS[(market, s)]} ≥ {_fr(prices[(market, s)])}"
                     for s in sels if (market, s) in prices]  # fmt: skip
            if parts:
                lines.append(" · ".join(parts))
        by_league.setdefault(league, []).append((kickoff, "\n".join(lines)))
    messages = []
    for league in sorted(by_league):
        name = settings.leagues[league].name if league in settings.leagues else league
        header = (f"Cotes minimum · {name}\n(Pinnacle juste + {100 * min_value:.0f} % ; "
                  "parier seulement si votre bookmaker affiche au moins cette cote)")  # fmt: skip
        if league not in settings.gap_leagues:
            header += UNVERIFIED_NOTE
        blocks = [text for _, text in sorted(by_league[league], key=lambda x: x[0])]
        messages.append("\n\n".join([header, *blocks]))
    return messages


def _info_line(info: dict[str, tuple[int, float]]) -> str:
    from src.betting.closing import KIND_LABELS

    parts = [f"{label} {_fr(100 * info[k][1], 1)} % ({info[k][0]})"
             for k, label in KIND_LABELS.items() if k in info]  # fmt: skip
    return "Autres clôtures (information) : " + (" · ".join(parts) if parts else "aucune")


def _summary_lines(s, minimum: int) -> list[str]:
    lines = [f"Paris : {s.n_settled} réglé(s), {s.n_pending} en attente"]
    if s.n_settled:
        lines.append(
            f"ROI : {_fr(100 * s.roi, 1)} % (misé {_fr(s.staked)}, résultat "
            f"{'+' if s.pnl >= 0 else ''}{_fr(s.pnl)})"
        )
    else:
        lines.append("ROI : aucun pari réglé")
    if s.n_clv:
        lines.append(f"CLV de référence (clôture moyenne football-data, marge retirée) : "
                     f"{_fr(100 * s.mean_clv, 1)} % ({s.n_clv} pari(s))")  # fmt: skip
    else:
        lines.append("CLV de référence : aucune clôture football-data pour l'instant")
    lines.append(f"Bankroll fictive : {_fr(s.bankroll)}")
    if s.stopped:
        lines.append(s.stop_message)
    lines.append(f"Paris fictifs réglés pour juger le passage au réel : {s.n_settled} / {minimum}")
    return lines


def bilan_text(engine: Engine, settings) -> str:
    from src.betting.followups import persistence_lines
    from src.betting.gap import RESEARCH_STRATEGY as RESEARCH
    from src.betting.gap import STRATEGY as GAP

    start = settings.betting.paper_start
    gap_min = int((settings.live.get("gap") or {}).get("min_paper_bets", 100))
    model_min = int(settings.backtest["go_live_criteria"].get("min_paper_bets", 200))
    lines = [f"Bilan des paris fictifs depuis le {start:%d/%m/%Y} (cumulés, sans remise à "
             "zéro par saison)", "", "Cotes en retard sur Pinnacle (1xBet / Linebet)"]  # fmt: skip
    since = datetime.combine(start, datetime.min.time(), tzinfo=UTC)
    lines += _summary_lines(summarize(engine, settings, strategy=GAP), gap_min)
    lines.append(_info_line(info_clv(engine, since, GAP)))
    lines += persistence_lines(engine, settings, GAP)
    if settings.research_leagues:
        names = ", ".join(settings.leagues[c].name for c in settings.research_leagues)
        lines += ["", f"Recherche : cotes en retard sur Pinnacle ({names}, 1X2, bankroll à part)"]
        lines += _summary_lines(summarize(engine, settings, strategy=RESEARCH), gap_min)
        lines.append(_info_line(info_clv(engine, since, RESEARCH)))
        lines += persistence_lines(engine, settings, RESEARCH)
    lines += ["", "Modèle Dixon-Coles"]
    lines += _summary_lines(summarize(engine, settings, strategy="model"), model_min)
    lines.append(_info_line(info_clv(engine, since, "model")))
    lines += ["", *gate_lines(engine, settings)]
    lines += ["", *run_lines(engine, settings.timezone)]
    lines += ["", f"Envoi des paris : {'en pause' if is_paused(engine) else 'actif'}"]
    return "\n".join(lines)


# --- commands -------------------------------------------------------------------------------


def forecasts_text(engine: Engine, settings, now: datetime) -> list[str]:
    """/pronos: latest stored forecasts (goals, corners, cards) of the next hours."""
    from datetime import timedelta

    from src.alerts.forecast_messages import forecast_messages
    from src.models.forecasts import CORNERS, GOALS_HT, REDS, YELLOWS, latest

    hours = float(settings.live["forecasts"]["window_hours"])
    end = now + timedelta(hours=hours)
    found = [f for kind in ("goals", GOALS_HT, CORNERS, YELLOWS, REDS)
             for f in latest(engine, now, end, kind)]  # fmt: skip
    messages = forecast_messages(engine, settings, found)
    return messages or [f"Aucun pronostic enregistré pour les {hours:.0f} prochaines heures "
                        "(ils sont calculés à 7 h)."]  # fmt: skip


def split_message(text: str, limit: int = 4000) -> list[str]:
    """Telegram refuses messages above 4096 characters: cut between
    paragraphs (blank lines), or hard-cut a paragraph longer than the limit."""
    parts, current = [], ""
    for para in text.split("\n\n"):
        while len(para) > limit:
            if current:
                parts.append(current)
                current = ""
            parts.append(para[:limit])
            para = para[limit:]
        if current and len(current) + 2 + len(para) > limit:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current or not parts:
        parts.append(current)
    return parts


def parse_chat_id(raw: str | None) -> int:
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("TELEGRAM_CHAT_ID doit être un nombre entier") from exc


def is_authorized(chat_id: int | None, allowed: int) -> bool:
    return chat_id is not None and int(chat_id) == allowed


def handle_command(command: str, engine: Engine, settings, now: datetime | None = None,
                   args: Sequence[str] = ()) -> str:  # fmt: skip
    """Answer of an authorized command (French text)."""
    now = now or datetime.now(UTC)
    if command == "bilan":
        return bilan_text(engine, settings)
    if command == "pronos":
        return "\n\n".join(forecasts_text(engine, settings, now))
    if command == "combines":
        from src.alerts.combo_messages import combos_text

        return "\n\n".join(combos_text(engine, settings, now))
    if command == "fiabilite":
        from src.alerts.forecast_messages import review_text
        from src.models.forecast_review import review

        return review_text(review(engine, settings, now), settings.timezone)
    if command == "activer":
        return activate(engine, settings, args[0] if args else None, now)
    if command == "desactiver":
        return deactivate(engine, settings, args[0] if args else None, now)
    if command == "pause":
        set_paused(engine, True, now)
        return (
            "Envoi des paris et des bilans en pause. Les paris fictifs continuent d'être "
            "enregistrés ; les alertes de panne restent envoyées. /reprise pour relancer."
        )
    if command == "reprise":
        set_paused(engine, False, now)
        return "Envoi des paris et des bilans relancé."
    return HELP


def build_application(token: str, chat_id: int, engine: Engine, settings):
    """python-telegram-bot application: every handler is limited to chat_id,
    so other chats get no answer at all."""
    from telegram.ext import Application, CommandHandler, filters

    only_me = filters.Chat(chat_id=chat_id)

    def make_handler(command: str):
        async def handler(update, context) -> None:
            chat = update.effective_chat
            if not is_authorized(chat.id if chat else None, chat_id):  # defence in depth
                return
            try:
                text = handle_command(
                    command, engine, settings, args=tuple(getattr(context, "args", None) or ())
                )
            except Exception as exc:  # noqa: BLE001 - reported to the owner, bot keeps running
                log.exception("Commande /%s en échec", command)
                text = f"⚠️ Commande /{command} en échec : {type(exc).__name__}"
            for part in split_message(text):
                await update.effective_message.reply_text(part)

        return handler

    app = Application.builder().token(token).build()
    for command in COMMANDS:
        app.add_handler(CommandHandler(command, make_handler(command), filters=only_me))
    app.add_handler(CommandHandler("start", make_handler("aide"), filters=only_me))
    return app


def polling_options(settings) -> dict:
    """Arguments of Application.run_polling. The connection to api.telegram.org
    is unstable: with bootstrap_retries, python-telegram-bot retries its startup
    calls (getMe, deleteWebhook) instead of exiting on the first time-out.
    Finite on purpose (the library advises against endless retries): once they
    are spent the process exits and Docker restarts it."""
    return {
        "allowed_updates": ["message"],
        "drop_pending_updates": True,
        "bootstrap_retries": int(settings.alerts["telegram_bootstrap_retries"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    from src.config import PROJECT_ROOT, ConfigError, get_secret, load_settings
    from src.db import get_engine
    from src.logging_setup import setup_logging

    settings = load_settings()
    alerts = settings.alerts
    setup_logging(PROJECT_ROOT / alerts["logs_dir"], int(alerts["keep_days"]))
    try:
        token = get_secret("TELEGRAM_BOT_TOKEN")
        chat_id = parse_chat_id(get_secret("TELEGRAM_CHAT_ID"))
    except (ConfigError, ValueError) as exc:
        print(f"Bot Telegram non démarré : {exc}. Renseignez TELEGRAM_BOT_TOKEN et "
              "TELEGRAM_CHAT_ID dans .env.", file=sys.stderr)  # fmt: skip
        return 1
    # httpx logs every request URL, which contains the token: keep it quiet.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    engine = get_engine()
    app = build_application(token, chat_id, engine, settings)
    log.info("Bot Telegram démarré (réponses au seul chat autorisé)")
    app.run_polling(**polling_options(settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
