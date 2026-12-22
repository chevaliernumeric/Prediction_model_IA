"""First-half goals: a matrix P(home first-half goals = i, away = j).

Two methods (params.method), compared by src.backtest.half_time_eval:
- "share": the expected goals of each side over the whole match (read from a
  full-match goal matrix: Dixon-Coles, or the one anchored on Pinnacle) times
  the league's first-half share of that side's goals, then independent
  Poisson counts. The share of a side = sum(first-half goals) / sum(goals)
  over the league matches known at as_of (kick-off + result_delay_hours,
  CLAUDE.md rule 1), weighted by exp(-xi x days).
- "count": the count model of src.models.corners (Poisson, team effects with
  gaussian priors) fitted directly on the first-half goals.

Data: football-data HTHG / HTAG (match_stats.ht_goals_home / ht_goals_away).
Markets (same machinery as src.models.goal_markets): half-time result, double
chance, over / under 0.5 to 2.5, both teams score, each side scores. Information
only: there are no historical first-half prices, nothing says these beat the
bookmakers; never used for paper bets.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from src.features.data import to_ns
from src.models.corner_markets import _line, _tag
from src.models.corners import CornersParams, corner_matrix
from src.models.goal_markets import Market, check

HT_COLUMNS = ("ht_goals_home", "ht_goals_away")
METHODS = ("share", "count")
HT_LINES = (0.5, 1.5, 2.5)
_DAY_NS = 86_400 * 10**9


@dataclass(frozen=True)
class HalfTimeParams:
    method: str = "share"
    xi: float = 0.002  # per day: share weights ("share") or count model weights ("count")
    max_goals: int = 8  # matrix 0..max_goals (last row / column = tail)
    prior_sd: float = 0.2  # "count" only
    newcomer_prior_sd: float = 0.3  # "count" only
    team_effects: bool = True  # "count" only (False = league-only baseline)
    result_delay_hours: float = 3.0
    min_matches: int = 100

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.xi < 0:
            raise ValueError("xi must be >= 0")
        if self.max_goals < 5:
            raise ValueError("max_goals must be >= 5")

    @classmethod
    def from_settings(cls, models: dict, features: dict) -> HalfTimeParams:
        c = dict(models["goals_ht"])
        return cls(method=str(c["method"]), xi=float(c["xi"]), max_goals=int(c["max_goals"]),
                   prior_sd=float(c.get("prior_sd", 0.2)),
                   newcomer_prior_sd=float(c.get("newcomer_prior_sd", 0.3)),
                   team_effects=bool(c.get("team_effects", True)),
                   result_delay_hours=float(features["result_delay_hours"]))  # fmt: skip

    def count_params(self) -> CornersParams:
        """Settings of the count model on first-half goals."""
        return CornersParams(xi=self.xi, prior_sd=self.prior_sd,
                             newcomer_prior_sd=self.newcomer_prior_sd, dispersion="poisson",
                             team_effects=self.team_effects, max_corners=self.max_goals,
                             result_delay_hours=self.result_delay_hours,
                             min_matches=self.min_matches)  # fmt: skip


@dataclass(frozen=True)
class Shares:
    home: float  # share of the home side's goals scored before half-time
    away: float
    n_matches: int


def first_half_shares(matches: pd.DataFrame, league: str, as_of: datetime | pd.Timestamp,
                      params: HalfTimeParams) -> Shares:  # fmt: skip
    """League first-half shares from the matches known at as_of only."""
    rows = matches[matches["league"] == league]
    delay = int(params.result_delay_hours * 3600 * 10**9)
    as_of_ns = int(to_ns(as_of))
    kickoff = to_ns(rows["kickoff_utc"])
    known = (
        (kickoff + delay <= as_of_ns)
        & rows["home_goals"].notna() & rows["away_goals"].notna()
        & rows[HT_COLUMNS[0]].notna() & rows[HT_COLUMNS[1]].notna()
    )  # fmt: skip
    train = rows[known]
    if len(train) < params.min_matches:
        raise ValueError(f"{league}: {len(train)} matches with a half-time score before {as_of}")
    age = (as_of_ns - to_ns(train["kickoff_utc"]).to_numpy()) / _DAY_NS
    w = np.exp(-params.xi * age)
    out = []
    for ht, ft in ((HT_COLUMNS[0], "home_goals"), (HT_COLUMNS[1], "away_goals")):
        total = float((w * train[ft].to_numpy(float)).sum())
        if total <= 0:
            raise ValueError(f"{league}: no goals before {as_of}")
        out.append(float((w * train[ht].to_numpy(float)).sum()) / total)
    return Shares(out[0], out[1], len(train))


def expected_goals(matrix: np.ndarray) -> tuple[float, float]:
    """Expected goals of each side of a full-match goal matrix."""
    m = check(matrix)
    g = np.arange(m.shape[0])
    return float((m.sum(axis=1) * g).sum()), float((m.sum(axis=0) * g).sum())


def half_time_matrix(lam_h: float, lam_a: float, max_goals: int = 8) -> np.ndarray:
    """Independent Poisson first-half goals (last row / column = tail)."""
    return check(corner_matrix(lam_h, lam_a, 1.0, max_goals))


def share_forecast(goals_matrix: np.ndarray, shares: Shares, max_goals: int = 8
                   ) -> tuple[float, float, np.ndarray]:  # fmt: skip
    """("share" method) first-half expected goals and matrix of one match."""
    exp_h, exp_a = expected_goals(goals_matrix)
    lam_h, lam_a = exp_h * shares.home, exp_a * shares.away
    return lam_h, lam_a, half_time_matrix(lam_h, lam_a, max_goals)


def _markets() -> list[Market]:
    group_res, group_dc = "Résultat à la mi-temps", "Double chance à la mi-temps"
    m = [
        Market("ht_home", group_res, "{home} mène à la pause", lambda i, j: i > j),
        Market("ht_draw", group_res, "Égalité à la pause", lambda i, j: i == j),
        Market("ht_away", group_res, "{away} mène à la pause", lambda i, j: i < j),
        Market("ht_1x", group_dc, "{home} ou égalité (1X)", lambda i, j: i >= j),
        Market("ht_x2", group_dc, "Égalité ou {away} (X2)", lambda i, j: i <= j),
        Market("ht_12", group_dc, "Pas d'égalité (12)", lambda i, j: i != j),
        Market(
            "ht_00", "Score à la mi-temps", "0-0 à la pause", lambda i, j: (i == 0) & (j == 0)
        ),  # fmt: skip
    ]
    for x in HT_LINES:
        m.append(Market(f"ht_over_{_tag(x)}", "Buts en 1re mi-temps", f"Plus de {_line(x)}",
                        lambda i, j, x=x: i + j > x))  # fmt: skip
        m.append(Market(f"ht_under_{_tag(x)}", "Buts en 1re mi-temps", f"Moins de {_line(x)}",
                        lambda i, j, x=x: i + j < x))  # fmt: skip
    m += [
        Market(
            "ht_btts",
            "Buts en 1re mi-temps",
            "Les deux équipes marquent",
            lambda i, j: (i > 0) & (j > 0),
        ),  # fmt: skip
        Market(
            "ht_home_scores", "Buts en 1re mi-temps", "{home} marque", lambda i, j: i > 0
        ),  # fmt: skip
        Market(
            "ht_away_scores", "Buts en 1re mi-temps", "{away} marque", lambda i, j: j > 0
        ),  # fmt: skip
    ]
    return m


HT_MARKETS: tuple[Market, ...] = tuple(_markets())
