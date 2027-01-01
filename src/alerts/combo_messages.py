"""French Telegram texts of the fictitious high-odds combos (src/models/combos.py)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import Engine

from src.models.combos import DRAWS, FAVOURITES, KINDS, ComboView, load, stats

TITLES = {DRAWS: "4 matchs nuls", FAVOURITES: "Favoris"}
MARKS = {"won": " ✅", "lost": " ❌", "void": " (annulé)", "pending": ""}
STATES = {"won": "GAGNÉ", "lost": "perdu", "void": "annulé (match reporté)", "pending": "en cours"}
NOTE = ("Étude en argent fictif. Cotes estimées, pas celles d'un bookmaker : à vérifier. "
        "Le modèle ne bat pas les bookmakers.")  # fmt: skip


def _fr(x: float, digits: int) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _pick(leg) -> str:
    return {"H": leg.home, "D": "match nul", "A": leg.away}[leg.leg.selection]


def combo_block(view: ComboView, tz, with_state: bool = False) -> str:
    title = f"{TITLES[view.kind]} · cote estimée {view.odds:.0f}"
    if with_state:
        title += f" · {STATES[view.state]}"
    lines = [title, f"Chance de passer : {_fr(100 * view.probability, 2)} % "
                    f"(1 sur {1 / view.probability:.0f})"]  # fmt: skip
    for leg in view.legs:
        at = leg.kickoff.astimezone(tz)
        hour = f"{at.hour} h" + (f" {at.minute:02d}" if at.minute else "")
        lines.append(f"- {hour} · {leg.home} - {leg.away} : {_pick(leg)} "
                     f"({100 * leg.leg.probability:.0f} %){MARKS[leg.state]}")  # fmt: skip
    return "\n".join(lines)


def combo_message(views: Sequence[ComboView], settings, with_state: bool = False) -> str:
    blocks = [combo_block(v, settings.timezone, with_state) for v in views]
    return f"Combinés fictifs du {views[0].day:%d/%m/%Y}\n{NOTE}\n\n" + "\n\n".join(blocks)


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
        lines.append(
            f"{TITLES[kind]} : {s.won} gagné(s) sur {s.combos} (attendu {_fr(s.expected_won, 2)}), "
            f"{s.near_misses} à un match près, solde {sign}{_fr(s.balance, 0)} mise(s), "
            f"{pending} en cours"
        )
        lines.append(f"  Matchs réussis : {s.legs_won} sur {s.legs} "
                     f"({100 * s.legs_won / s.legs:.0f} %, prévu "
                     f"{100 * s.legs_expected / s.legs:.0f} %)")  # fmt: skip
    return "\n".join(lines)


def combos_text(engine: Engine, settings, now: datetime) -> list[str]:
    """/combines: combos of the latest day, then the results of the study."""
    views = load(engine, settings)
    if not views:
        return ["Aucun combiné fictif enregistré (calcul à 7 h, s'il y a assez de matchs)."]
    last = [v for v in views if v.day == views[-1].day]
    return [combo_message(last, settings, with_state=True), stats_text(views)]
