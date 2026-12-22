"""Cards: yellow and red cards of each side, with the count model of
src.models.corners (columns yellow_home / yellow_away, red_home / red_away,
football-data HY / AY / HR / AR, counted as football-data counts them, which
may differ from a bookmaker's settlement rules).

Markets (same machinery as src.models.goal_markets, information only: no
historical card prices, nothing says these beat the bookmakers):
- yellows: total over / under 2.5 to 6.5, each side over 0.5 to 2.5, which
  side gets more;
- reds: at least one red card in the match, for each side.

Closeness covariate: g = |Elo difference (home advantage included)| / 400 of
the match, from src.features.build_features_at (the only entry point for
features) at the given as_of of each match (kick-off - 24 h for the history
and the backtest, now for the live forecast): only results known then.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

import pandas as pd

from src.features.build import FeatureParams, build_features_at
from src.models.corner_markets import _line, _tag
from src.models.goal_markets import Market

YELLOW_COLUMNS = ("yellow_home", "yellow_away")
RED_COLUMNS = ("red_home", "red_away")

YELLOW_TOTAL_LINES = (2.5, 3.5, 4.5, 5.5, 6.5)
YELLOW_SIDE_LINES = (0.5, 1.5, 2.5)


def _yellow_markets() -> list[Market]:
    m = [
        Market("y_home_more", "Plus de cartons jaunes", "{home}", lambda i, j: i > j),
        Market("y_equal", "Plus de cartons jaunes", "Autant de cartons", lambda i, j: i == j),
        Market("y_away_more", "Plus de cartons jaunes", "{away}", lambda i, j: i < j),
    ]
    for x in YELLOW_TOTAL_LINES:
        m.append(Market(f"y_over_{_tag(x)}", "Total de cartons jaunes", f"Plus de {_line(x)}",
                        lambda i, j, x=x: i + j > x))  # fmt: skip
        m.append(Market(f"y_under_{_tag(x)}", "Total de cartons jaunes", f"Moins de {_line(x)}",
                        lambda i, j, x=x: i + j < x))  # fmt: skip
    for x in YELLOW_SIDE_LINES:
        m.append(Market(f"y_home_over_{_tag(x)}", "Cartons jaunes par équipe",
                        f"{{home}} plus de {_line(x)}", lambda i, j, x=x: i > x))  # fmt: skip
    for x in YELLOW_SIDE_LINES:
        m.append(Market(f"y_away_over_{_tag(x)}", "Cartons jaunes par équipe",
                        f"{{away}} plus de {_line(x)}", lambda i, j, x=x: j > x))  # fmt: skip
    return m


YELLOW_MARKETS: tuple[Market, ...] = tuple(_yellow_markets())
RED_MARKETS: tuple[Market, ...] = (
    Market("r_any", "Cartons rouges", "Au moins un carton rouge", lambda i, j: i + j > 0),
    Market("r_home", "Cartons rouges", "{home} au moins un rouge", lambda i, j: i > 0),
    Market("r_away", "Cartons rouges", "{away} au moins un rouge", lambda i, j: j > 0),
)

_FEATURE_COLUMNS = ["match_id", "league", "season", "kickoff_utc", "home_team_id",
                    "away_team_id", "home_goals", "away_goals", "status"]  # fmt: skip


def closeness(matches: pd.DataFrame, as_of_by_match: Mapping[int, datetime],
              features: dict) -> pd.Series:  # fmt: skip
    """|Elo difference| / 400 of each match of as_of_by_match, indexed by
    match_id. `matches`: history of the leagues concerned (results known
    after each as_of are ignored by build_features_at)."""
    if not as_of_by_match:
        return pd.Series(dtype=float)
    base = matches[[c for c in _FEATURE_COLUMNS if c in matches]]
    table = build_features_at(base, as_of_by_match, FeatureParams.from_settings(features))
    return pd.Series((table["elo_diff"].abs() / 400).to_numpy(float),
                     index=table["match_id"].astype("int64").to_numpy(),
                     name="closeness")  # fmt: skip
