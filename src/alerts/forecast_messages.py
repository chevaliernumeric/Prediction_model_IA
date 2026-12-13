"""French Telegram text of the forecasts (src.models.forecasts).

One message per league (split if longer than Telegram's limit): for each
match the 1X2 with the draw, double chance, expected goals, the number of
goals, over/under lines, both teams score, goals per team and the most
likely exact scores; then, when the count models have a forecast, expected
corners, total corners lines and which side wins more corners; expected
yellow cards (as football-data counts them), total lines, which side gets
more, and the chance of at least one red card. Information only: never a bet
advice.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import Engine

from src.models.cards import RED_MARKETS, YELLOW_MARKETS
from src.models.corner_markets import CORNER_MARKETS
from src.models.goal_markets import probabilities, top_scores

TELEGRAM_LIMIT = 4000  # Telegram refuses messages above 4096 characters
NOTE = ("Probabilités du modèle (information seulement, aucun pari fictif) : au backtest, "
        "le modèle ne bat pas les bookmakers.")  # fmt: skip
UNTESTED = "Championnat hors backtest du modèle : probabilités non vérifiées."
KIND_ORDER = ("goals", "corners", "yellows", "reds")


def pct(p: float) -> str:
    return f"{100 * p:.0f} %"


def _fr(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def corner_lines(matrix, home: str, away: str) -> list[str]:
    p = probabilities(matrix, CORNER_MARKETS)
    lines = " · ".join(f"+{_fr(x)} {pct(p[f'c_over_{int(x * 10):03d}'])}"
                       for x in (8.5, 9.5, 10.5, 11.5))  # fmt: skip
    return [
        f"Corners attendus : {_fr(p['exp_home'])} - {_fr(p['exp_away'])} · {lines}",
        f"Plus de corners : {home} {pct(p['c_home_more'])} · égalité {pct(p['c_equal'])} · "
        f"{away} {pct(p['c_away_more'])}",
    ]


def card_lines(yellows, reds, home: str, away: str) -> list[str]:
    """Yellow card lines (matrix may be None) and the red card chance."""
    red = f"au moins un rouge {pct(probabilities(reds, RED_MARKETS)['r_any'])}" \
        if reds is not None else None  # fmt: skip
    if yellows is None:
        return [f"Cartons : {red}"] if red else []
    p = probabilities(yellows, YELLOW_MARKETS)
    lines = " · ".join(f"+{_fr(x)} {pct(p[f'y_over_{int(x * 10):03d}'])}"
                       for x in (2.5, 3.5, 4.5, 5.5))  # fmt: skip
    more = (f"Plus de jaunes : {home} {pct(p['y_home_more'])} · égalité {pct(p['y_equal'])} · "
            f"{away} {pct(p['y_away_more'])}")  # fmt: skip
    return [f"Cartons jaunes attendus : {_fr(p['exp_home'])} - {_fr(p['exp_away'])} · {lines}",
            more + (f" · {red}" if red else "")]  # fmt: skip


def match_block(matrix, home: str, away: str, when: str, n_scores: int = 3,
                corners=None, yellows=None, reds=None) -> str:  # fmt: skip
    """Goal lines (matrix of goals, may be None), then corner and card lines
    (when those forecasts exist)."""
    lines = [f"{home} - {away} · {when}"]
    if matrix is not None:
        lines += goal_lines(matrix, home, away, n_scores)
    if corners is not None:
        lines += corner_lines(corners, home, away)
    lines += card_lines(yellows, reds, home, away)
    return "\n".join(lines)


def goal_lines(matrix, home: str, away: str, n_scores: int = 3) -> list[str]:
    p = probabilities(matrix)
    five_plus = sum(v for k, v in p.items() if k in ("total_5", "total_6plus"))
    totals = " · ".join(f"{k} : {pct(p[f'total_{k}'])}" for k in range(5))
    scores = " · ".join(f"{h}-{a} {pct(q)}" for h, a, q in top_scores(matrix, n_scores))
    return [
        f"1 {pct(p['home'])} · X {pct(p['draw'])} · 2 {pct(p['away'])} "
        f"(1X {pct(p['1x'])} · X2 {pct(p['x2'])} · 12 {pct(p['12'])})",
        f"Buts attendus : {_fr(p['exp_home'])} - {_fr(p['exp_away'])} · nul 0-0 "
        f"{pct(p['draw_00'])}",
        f"Nombre de buts : {totals} · 5+ : {pct(five_plus)}",
        " · ".join(f"+{_fr(x)} {pct(p[f'over_{int(x * 10):02d}'])}"
                   for x in (0.5, 1.5, 2.5, 3.5, 4.5)),  # fmt: skip
        f"Les deux marquent : {pct(p['btts'])} · {home} 2+ buts {pct(p['home_over_15'])} · "
        f"{away} 2+ buts {pct(p['away_over_15'])}",
        f"Scores probables : {scores}",
    ]  # fmt: skip


def _split(header: str, blocks: Sequence[str]) -> list[str]:
    messages, current = [], header
    for block in blocks:
        if len(current) + 2 + len(block) > TELEGRAM_LIMIT and current != header:
            messages.append(current)
            current = header + " (suite)"
        current += "\n\n" + block
    messages.append(current)
    return messages


def forecast_messages(engine: Engine, settings, forecasts, problems: Sequence[str] = ()
                      ) -> list[str]:  # fmt: skip
    from src.alerts.telegram_bot import kickoff_label
    from src.betting.gap import match_labels

    if not forecasts and not problems:
        return []
    by_match: dict[int, dict] = {}
    for f in forecasts:
        by_match.setdefault(f.match_id, {})[getattr(f, "kind", "goals")] = f
    labels = match_labels(engine, list(by_match))
    by_league: dict[str, list] = {}
    for match_id, kinds in by_match.items():
        league, kickoff, home, away = labels[match_id]
        by_league.setdefault(league, []).append((kickoff, match_id, kinds, home, away))
    n_scores = int(settings.live["forecasts"]["top_scores"])
    messages = []
    for league in sorted(by_league):
        rows = sorted(by_league[league], key=lambda x: (x[0], x[1]))
        name = settings.leagues[league].name if league in settings.leagues else league
        found = {(KIND_ORDER.index(k) if k in KIND_ORDER else len(KIND_ORDER), f.model_version)
                 for _, _, kinds, _, _ in rows for k, f in kinds.items()}  # fmt: skip
        versions = list(dict.fromkeys(v for _, v in sorted(found)))
        header = f"Pronostics · {name} ({' · '.join(versions)})\n{NOTE}"
        if league not in settings.model_leagues:
            header += "\n" + UNTESTED
        blocks = []
        for kickoff, _, kinds, home, away in rows:
            m = {k: (f.matrix if f is not None else None)
                 for k in KIND_ORDER for f in [kinds.get(k)]}  # fmt: skip
            blocks.append(match_block(m["goals"], home, away,
                                      kickoff_label(kickoff, settings.timezone), n_scores,
                                      m["corners"], m["yellows"], m["reds"]))  # fmt: skip
        messages += _split(header, blocks)
    if problems:
        messages.append("Pronostics impossibles :\n- " + "\n- ".join(problems))
    return messages
