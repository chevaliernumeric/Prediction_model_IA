"""Tables of the dashboard's forecast page (pure functions, tested)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.cards import RED_MARKETS, YELLOW_MARKETS
from src.models.corner_markets import CORNER_MARKETS, total_distribution
from src.models.goal_markets import market_table
from src.models.half_time import HT_MARKETS

CALIBRATION_FILE = "calibration_marches.csv"
CORNERS_CALIBRATION_FILE = "calibration_corners.csv"  # reports/corners/ (corners_eval)
YELLOWS_CALIBRATION_FILE = "calibration_cartons_jaunes.csv"  # reports/cards/ (cards_eval)
REDS_CALIBRATION_FILE = "calibration_cartons_rouges.csv"
HALF_TIME_CALIBRATION_FILE = "calibration_mi_temps.csv"  # reports/half_time/ (half_time_eval)
META_SUFFIX = ".meta.txt"


def _fr(x: float, digits: int) -> str:
    return "-" if pd.isna(x) else f"{x:.{digits}f}".replace(".", ",")


def shown_table(matrix: np.ndarray, home: str, away: str, markets=None) -> pd.DataFrame:
    t = market_table(matrix, home, away) if markets is None else \
        market_table(matrix, home, away, markets)  # fmt: skip
    return pd.DataFrame({
        "Groupe": t["groupe"],
        "Issue": t["issue"],
        "Probabilité": [f"{_fr(100 * p, 1)} %" for p in t["probabilite"]],
        "Cote juste (1 / p)": [_fr(c, 2) for c in t["cote_juste"]],
    })  # fmt: skip


def matrix_long(matrix: np.ndarray, cap: int = 5) -> pd.DataFrame:
    """Score grid 0..cap-1 then "cap+" on each side, in percent (long form)."""
    m = np.asarray(matrix, dtype=float)
    g = m.shape[0]
    idx = np.minimum(np.arange(g), cap)
    folded = np.zeros((cap + 1, cap + 1))
    np.add.at(folded, (idx[:, None], idx[None, :]), m)
    names = [str(k) for k in range(cap)] + [f"{cap}+"]
    rows = [{"dom": names[i], "ext": names[j], "pct": 100 * folded[i, j]}
            for i in range(cap + 1) for j in range(cap + 1)]  # fmt: skip
    return pd.DataFrame(rows)


def corner_table(matrix: np.ndarray, home: str, away: str) -> pd.DataFrame:
    return shown_table(matrix, home, away, CORNER_MARKETS)


def half_time_table(matrix: np.ndarray, home: str, away: str) -> pd.DataFrame:
    return shown_table(matrix, home, away, HT_MARKETS)


def card_table(yellows: np.ndarray | None, reds: np.ndarray | None, home: str,
               away: str) -> pd.DataFrame:  # fmt: skip
    """Yellow card markets then red card markets (each when available)."""
    parts = []
    if yellows is not None:
        parts.append(shown_table(yellows, home, away, YELLOW_MARKETS))
    if reds is not None:
        parts.append(shown_table(reds, home, away, RED_MARKETS))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def total_corners(matrix: np.ndarray, low: int = 4, high: int = 16) -> pd.DataFrame:
    """P(total = k) in percent, "<= low" and ">= high" folded (corners by
    default; cards with low=0, high=8)."""
    p = total_distribution(matrix)
    first = f"{low} ou moins" if low > 0 else "0"
    rows = [{"total": first, "ordre": low, "pct": 100 * float(p[: low + 1].sum())}]
    rows += [{"total": str(k), "ordre": k, "pct": 100 * float(p[k])} for k in range(low + 1, high)]
    rows.append({"total": f"{high} ou plus", "ordre": high, "pct": 100 * float(p[high:].sum())})
    return pd.DataFrame(rows)


def calibration_table(c: pd.DataFrame) -> pd.DataFrame:
    """French table of src.models.goal_markets.calibration + a verdict column."""
    return pd.DataFrame({
        "Groupe": c["groupe"],
        "Issue": c["issue"].str.replace("{home}", "Domicile").str.replace("{away}", "Extérieur"),
        "Prédit": [f"{_fr(100 * x, 1)} %" for x in c["predit"]],
        "Observé": [f"{_fr(100 * x, 1)} %" for x in c["observe"]],
        "z": [_fr(z, 1) for z in c["z"]],
        "Pire tranche": [f"{_fr(100 * x, 1)} pt" for x in c["pire_tranche"]],
        "Log loss modèle": [_fr(x, 4) for x in c["log_loss"]],
        "Log loss fréquence fixe": [_fr(x, 4) for x in c["log_loss_constante"]],
        "Verdict": c["verdict"],
    })  # fmt: skip


def calibration_view(path: Path) -> tuple[pd.DataFrame, str] | None:
    """French table of src.backtest.goal_markets_check's CSV, and its header."""
    if not path.exists():
        return None
    meta_path = path.with_name(path.name + META_SUFFIX)
    meta = meta_path.read_text(encoding="utf-8").strip() if meta_path.exists() else ""
    return calibration_table(pd.read_csv(path)), meta


def comparison_table(rows, first: str, second: str) -> pd.DataFrame:
    """French table of src.models.forecast_review.Comparison rows (log losses)."""
    return pd.DataFrame({
        "Mesure": [c.label for c in rows],
        "Matchs": [c.n for c in rows],
        first: [_fr(c.first, 4) for c in rows],
        second: [_fr(c.second, 4) for c in rows],
        "Écart": [_fr(c.diff, 4) for c in rows],
        "Marge (95 %)": [_fr(c.half_width, 4) for c in rows],
    })  # fmt: skip
