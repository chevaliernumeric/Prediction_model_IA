"""French Telegram texts of the fictitious combos (src/models/combos.py)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import Engine

from src.models.combos import (
    CONFIDENCE,
    DRAWS,
    FAVOURITES,
    HIGH_ODDS,
    KINDS,
    ComboView,
    load,
    stats,
)
from src.models.goal_markets import BY_KEY

TITLES = {DRAWS: "4 matchs nuls", FAVOURITES: "Favoris", CONFIDENCE: "Ticket Confiance"}
GROUPS = ((HIGH_ODDS, "Combinés fictifs"), ((CONFIDENCE,), "Ticket Confiance (fictif)"))
MARKS = {"won": " ✅", "lost": " ❌", "void": " (annulé)", "pending": ""}
STATES = {"won": "GAGNÉ", "lost": "perdu", "void": "annulé (match reporté)", "pending": "en cours"}
NOTE = ("Étude en argent fictif. Cotes estimées, pas celles d'un bookmaker : à vérifier. "
        "Le modèle ne bat pas les bookmakers.")  # fmt: skip


def _fr(x: float, digits: int) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _pick(leg) -> str:
    key = leg.leg.selection
    if key == "btts":
        return "les deux équipes marquent"
    if key == "btts_no":
        return "au moins une équipe ne marque pas"
    if key in BY_KEY:
        text = BY_KEY[key].label.format(home=leg.home, away=leg.away)
        return text if text.startswith(leg.home) else text[0].lower() + text[1:]
    return {"H": leg.home, "D": "match nul", "A": leg.away}[leg.leg.selection]


def combo_block(view: ComboView, tz, with_state: bool = False) -> str:
    small = view.kind == CONFIDENCE
    title = f"{TITLES[view.kind]} · cote estimée {_fr(view.odds, 1 if small else 0)}"
    if with_state:
        title += f" · {STATES[view.state]}"
    lines = [title, f"Chance de passer : {_fr(100 * view.probability, 0 if small else 2)} % "
                    f"(1 sur {_fr(1 / view.probability, 1 if small else 0)})"]  # fmt: skip
    for leg in view.legs:
        at = leg.kickoff.astimezone(tz)
        hour = f"{at.hour} h" + (f" {at.minute:02d}" if at.minute else "")
        lines.append(f"- {hour} · {leg.home} - {leg.away} : {_pick(leg)} "
                     f"({100 * leg.leg.probability:.0f} %){MARKS[leg.state]}")  # fmt: skip
    return "\n".join(lines)


def combo_messages(views: Sequence[ComboView], settings, with_state: bool = False) -> list[str]:
    """One message for the high-odds combos, a separate one for the Confiance
    ticket; each shows the latest day found in `views` for its group."""
    messages = []
    for kinds, title in GROUPS:
        mine = [v for v in views if v.kind in kinds]
        if not mine:
            continue
        day = max(v.day for v in mine)
        blocks = [combo_block(v, settings.timezone, with_state) for v in mine if v.day == day]
        messages.append(f"{title} du {day:%d/%m/%Y}\n{NOTE}\n\n" + "\n\n".join(blocks))
    return messages


def stats_text(views: Sequence[ComboView]) -> str:
    lines = ["Bilan de l'étude"]
    for kind in KINDS:
        mine = [v for v in views if v.kind == kind]
        s = stats(mine)
        pending = sum(v.state == "pending" for v in mine)
        if not s.combos:
            lines.append(f"{TITLES[kind]} : aucun combiné terminé, {pending} en cours")
            continue
        sign = "+" if s.balance > 0 else ""
        balance = _fr(s.balance, 1 if kind == CONFIDENCE else 0)
        lines.append(
            f"{TITLES[kind]} : {s.won} gagné(s) sur {s.combos} (attendu {_fr(s.expected_won, 2)}), "
            f"{s.near_misses} à un match près, solde {sign}{balance} mise(s), "
            f"{pending} en cours"
        )
        lines.append(f"  Matchs réussis : {s.legs_won} sur {s.legs} "
                     f"({100 * s.legs_won / s.legs:.0f} %, prévu "
                     f"{100 * s.legs_expected / s.legs:.0f} %)")  # fmt: skip
    return "\n".join(lines)


def combos_text(engine: Engine, settings, now: datetime) -> list[str]:
    """/combines: latest high-odds combos, latest Confiance ticket, then the results."""
    views = load(engine, settings)
    if not views:
        return ["Aucun combiné fictif enregistré (calcul à 7 h, s'il y a assez de matchs)."]
    return [*combo_messages(views, settings, with_state=True), stats_text(views)]
