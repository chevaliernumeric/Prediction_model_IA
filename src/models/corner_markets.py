"""Corner markets derived from a corners matrix P(home = i, away = j).

Same machinery as src.models.goal_markets (one event per market, used for the
live display and the backtest calibration alike). Information only: there are
no historical corner prices, nothing says these beat the bookmakers.
"""

from __future__ import annotations

import numpy as np

from src.models.goal_markets import Market

TOTAL_LINES = (7.5, 8.5, 9.5, 10.5, 11.5, 12.5)
HOME_LINES = (3.5, 4.5, 5.5, 6.5)
AWAY_LINES = (2.5, 3.5, 4.5, 5.5)


def _line(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def _tag(x: float) -> str:
    return f"{int(x * 10):03d}"


def _markets() -> list[Market]:
    m = [
        Market("c_home_more", "Plus de corners", "{home}", lambda i, j: i > j),
        Market("c_equal", "Plus de corners", "Autant de corners", lambda i, j: i == j),
        Market("c_away_more", "Plus de corners", "{away}", lambda i, j: i < j),
    ]
    for x in TOTAL_LINES:
        m.append(Market(f"c_over_{_tag(x)}", "Total de corners", f"Plus de {_line(x)}",
                        lambda i, j, x=x: i + j > x))  # fmt: skip
        m.append(Market(f"c_under_{_tag(x)}", "Total de corners", f"Moins de {_line(x)}",
                        lambda i, j, x=x: i + j < x))  # fmt: skip
    for x in HOME_LINES:
        m.append(Market(f"c_home_over_{_tag(x)}", "Corners par équipe",
                        f"{{home}} plus de {_line(x)}", lambda i, j, x=x: i > x))  # fmt: skip
    for x in AWAY_LINES:
        m.append(Market(f"c_away_over_{_tag(x)}", "Corners par équipe",
                        f"{{away}} plus de {_line(x)}", lambda i, j, x=x: j > x))  # fmt: skip
    return m


CORNER_MARKETS: tuple[Market, ...] = tuple(_markets())


def total_distribution(matrix: np.ndarray) -> np.ndarray:
    """P(total = 0, 1, ..., 2 x max)."""
    m = np.asarray(matrix, dtype=float)
    g = m.shape[0]
    i, j = np.indices(m.shape)
    return np.bincount((i + j).ravel(), weights=m.ravel(), minlength=2 * g - 1)
