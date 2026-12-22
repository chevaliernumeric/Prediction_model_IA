"""Every goal market derived from a score matrix P(home = i, away = j).

One definition per market: an event on the final score (i, j). Its
probability is the sum of the matrix cells where the event holds, and the
same function tells whether it happened for an actual score, so the live
display and the backtest calibration check use exactly the same markets.

Information only: none of these markets is used for paper bets (only 1X2 and
+/-2,5 are, with their own rules) and none was compared with bookmaker
prices (no historical prices for them).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

Event = Callable[[np.ndarray, np.ndarray], np.ndarray]
TOTAL_MAX = 6  # total goals shown 0..5, then "6 ou plus"
LINES = (0.5, 1.5, 2.5, 3.5, 4.5)
TEAM_LINES = (0.5, 1.5, 2.5)


@dataclass(frozen=True)
class Market:
    key: str
    group: str  # French, shown to the user
    label: str  # French; {home} / {away} replaced by the team names
    event: Event


def _line(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def _markets() -> list[Market]:
    m = [
        Market("home", "Résultat", "Victoire {home}", lambda i, j: i > j),
        Market("draw", "Résultat", "Match nul", lambda i, j: i == j),
        Market("away", "Résultat", "Victoire {away}", lambda i, j: i < j),
        Market("1x", "Double chance", "{home} ou nul (1X)", lambda i, j: i >= j),
        Market("x2", "Double chance", "Nul ou {away} (X2)", lambda i, j: i <= j),
        Market("12", "Double chance", "Pas de nul (12)", lambda i, j: i != j),
        Market("draw_00", "Match nul", "Nul 0-0", lambda i, j: (i == 0) & (j == 0)),
        Market(
            "draw_goals",
            "Match nul",
            "Nul avec buts (1-1, 2-2...)",
            lambda i, j: (i == j) & (i > 0),
        ),  # fmt: skip
    ]
    for k in range(TOTAL_MAX):
        m.append(Market(f"total_{k}", "Nombre de buts", f"Exactement {k} but{'s' if k > 1 else ''}",
                        lambda i, j, k=k: i + j == k))  # fmt: skip
    m.append(Market(f"total_{TOTAL_MAX}plus", "Nombre de buts", f"{TOTAL_MAX} buts ou plus",
                    lambda i, j: i + j >= TOTAL_MAX))  # fmt: skip
    for x in LINES:
        tag = f"{int(x * 10):02d}"
        m.append(Market(f"over_{tag}", "Plus / moins de buts", f"Plus de {_line(x)} buts",
                        lambda i, j, x=x: i + j > x))  # fmt: skip
        m.append(Market(f"under_{tag}", "Plus / moins de buts", f"Moins de {_line(x)} buts",
                        lambda i, j, x=x: i + j < x))  # fmt: skip
    m += [
        Market("btts", "Les deux équipes marquent", "Oui", lambda i, j: (i > 0) & (j > 0)),
        Market("btts_no", "Les deux équipes marquent", "Non", lambda i, j: (i == 0) | (j == 0)),
    ]
    for x in TEAM_LINES:
        tag = f"{int(x * 10):02d}"
        m.append(Market(f"home_over_{tag}", "Buts par équipe", f"{{home}} plus de {_line(x)}",
                        lambda i, j, x=x: i > x))  # fmt: skip
        m.append(Market(f"away_over_{tag}", "Buts par équipe", f"{{away}} plus de {_line(x)}",
                        lambda i, j, x=x: j > x))  # fmt: skip
    m += [
        Market("home_clean", "Buts par équipe", "{home} n'encaisse pas", lambda i, j: j == 0),
        Market("away_clean", "Buts par équipe", "{away} n'encaisse pas", lambda i, j: i == 0),
        Market("home_by2", "Écart", "{home} gagne par 2 buts ou plus", lambda i, j: i - j >= 2),
        Market("away_by2", "Écart", "{away} gagne par 2 buts ou plus", lambda i, j: j - i >= 2),
        Market(
            "by1",
            "Écart",
            "Victoire par 1 but (une des deux équipes)",
            lambda i, j: np.abs(i - j) == 1,
        ),  # fmt: skip
    ]
    return m


MARKETS: tuple[Market, ...] = tuple(_markets())
BY_KEY = {m.key: m for m in MARKETS}


def _grid(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = matrix.shape[-1]
    return np.meshgrid(np.arange(g), np.arange(g), indexing="ij")


def check(matrix: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"Expected a square score matrix, got {m.shape}")
    if (m < -tol).any() or abs(m.sum() - 1.0) > tol:
        raise ValueError("A score matrix must be non-negative and sum to 1")
    return m


def probabilities(matrix: np.ndarray, markets: Sequence[Market] = MARKETS) -> dict[str, float]:
    """P(event) for every market, plus expected count of each side."""
    m = check(matrix)
    i, j = _grid(m)
    out = {mk.key: float(m[mk.event(i, j)].sum()) for mk in markets}
    out["exp_home"] = float((m * i).sum())
    out["exp_away"] = float((m * j).sum())
    return out


def top_scores(matrix: np.ndarray, n: int = 5) -> list[tuple[int, int, float]]:
    """The n most likely exact scores, most likely first (ties: lower total first)."""
    m = check(matrix)
    i, j = _grid(m)
    order = np.lexsort(((i + j).ravel(), -m.ravel()))[:n]
    return [(int(i.flat[k]), int(j.flat[k]), float(m.flat[k])) for k in order]


def market_table(matrix: np.ndarray, home: str, away: str,
                 markets: Sequence[Market] = MARKETS) -> pd.DataFrame:  # fmt: skip
    """Every market: group, French label, probability and fair price (1 / p)."""
    p = probabilities(matrix, markets)
    rows = []
    for mk in markets:
        prob = p[mk.key]
        rows.append({"groupe": mk.group, "issue": mk.label.format(home=home, away=away),
                     "cle": mk.key, "probabilite": prob,
                     "cote_juste": 1.0 / prob if prob > 0 else float("nan")})  # fmt: skip
    return pd.DataFrame(rows)


# --- calibration on past matches ------------------------------------------------------------


def outcomes(home_goals, away_goals, markets: Sequence[Market] = MARKETS) -> pd.DataFrame:
    """1/0 per market for actual scores (one row per match)."""
    hg, ag = np.asarray(home_goals, dtype=int), np.asarray(away_goals, dtype=int)
    return pd.DataFrame({mk.key: mk.event(hg, ag).astype(float) for mk in markets})


def match_probabilities(matrices: np.ndarray, markets: Sequence[Market] = MARKETS
                        ) -> pd.DataFrame:  # fmt: skip
    """P(event) per market for (n, G, G) matrices (one row per match)."""
    mats = np.asarray(matrices, dtype=float)
    i, j = _grid(mats[0])
    return pd.DataFrame({mk.key: mats[:, mk.event(i, j)].sum(axis=1) for mk in markets})


def calibration(matrices: np.ndarray, home_goals, away_goals, n_bins: int = 10,
                markets: Sequence[Market] = MARKETS) -> pd.DataFrame:  # fmt: skip
    """Per market: mean predicted vs observed frequency, z (independent
    matches), log loss of the model and of a constant equal to the observed
    frequency (in-sample, so slightly flattering for the constant), and the
    largest gap between predicted and observed among probability bins holding
    at least 100 matches."""
    p = match_probabilities(matrices, markets)
    y = outcomes(home_goals, away_goals, markets)
    n = len(p)
    rows = []
    for mk in markets:
        pk, yk = p[mk.key].to_numpy(), y[mk.key].to_numpy()
        se = float(np.sqrt((pk * (1 - pk)).sum()) / n)
        obs = float(yk.mean())
        pc = np.clip(pk, 1e-15, 1 - 1e-15)
        ll = float(-(yk * np.log(pc) + (1 - yk) * np.log(1 - pc)).mean())
        oc = min(max(obs, 1e-15), 1 - 1e-15)
        ll_const = float(-(obs * np.log(oc) + (1 - obs) * np.log(1 - oc)))
        bins = np.minimum((pk * n_bins).astype(int), n_bins - 1)
        worst = 0.0
        for b in np.unique(bins):
            sel = bins == b
            if sel.sum() >= 100:
                worst = max(worst, abs(float(yk[sel].mean() - pk[sel].mean())))
        rows.append({"cle": mk.key, "groupe": mk.group, "issue": mk.label, "n": n,
                     "predit": float(pk.mean()), "observe": obs, "ecart": obs - float(pk.mean()),
                     "z": (obs - float(pk.mean())) / se if se > 0 else float("nan"),
                     "log_loss": ll, "log_loss_constante": ll_const,
                     "pire_tranche": worst})  # fmt: skip
    return pd.DataFrame(rows)
