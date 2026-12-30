"""Live reliability of the stored forecasts (score_forecasts) against the
actual results: goals, first-half goals, corners, yellow and red cards.

    python -m src.models.forecast_review

Rules fixed on 30/12/2026, before this review was run:
- one forecast per match and kind: the last one computed BEFORE the kick-off
  (what the user saw last); a forecast computed later is ignored;
- a result counts once it is known at `now` (kick-off + result delay). A match
  without its result or its statistics is counted as missing, never guessed;
  the forecast-only competitions (no result source) are "not measured";
- below live.forecasts.review.min_matches (100) matches: "trop tôt", no verdict;
- a market is "à surveiller" when |z| >= live.forecasts.review.watch_z (3):
  about 90 markets are looked at every week, |z| >= 2 would flag several of them
  by chance alone.
Goals only: log loss 1X2 and +/-2,5 against the football-data closing average
(margin removed), and Dixon-Coles against the Pinnacle-anchored forecast on the
same matches.

Information only: nothing here changes a setting, a forecast or a paper bet.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import Engine, func, select

from src.betting.implied import implied_probabilities
from src.config import ConfigError
from src.db import Match, MatchStats, Odds, ScoreForecast
from src.models.cards import RED_COLUMNS, RED_MARKETS, YELLOW_COLUMNS, YELLOW_MARKETS
from src.models.corner_markets import CORNER_MARKETS
from src.models.corners import CORNER_COLUMNS
from src.models.goal_markets import MARKETS, Market, calibration
from src.models.half_time import HT_COLUMNS, HT_MARKETS

EPS = 1e-15
GOALS = "goals"
CLOSING = {"1X2": ("H", "D", "A"), "OU25": ("OVER", "UNDER")}
LOSSES = {"1X2": "ll_1x2", "OU25": "ll_ou25"}


@dataclass(frozen=True)
class Kind:
    key: str  # score_forecasts.kind
    name: str  # French
    columns: tuple[str, str]  # actual counts (home, away)
    markets: tuple[Market, ...]


KINDS = (
    Kind(GOALS, "Buts", ("home_goals", "away_goals"), MARKETS),
    Kind("goals_ht", "Buts en 1re mi-temps", HT_COLUMNS, HT_MARKETS),
    Kind("corners", "Corners", CORNER_COLUMNS, CORNER_MARKETS),
    Kind("yellows", "Cartons jaunes", YELLOW_COLUMNS, YELLOW_MARKETS),
    Kind("reds", "Cartons rouges", RED_COLUMNS, RED_MARKETS),
)


@dataclass(frozen=True)
class ReviewRules:
    min_matches: int
    watch_z: float

    @classmethod
    def from_settings(cls, settings) -> ReviewRules:
        cfg = (settings.live.get("forecasts") or {}).get("review") or {}
        try:
            rules = cls(int(cfg["min_matches"]), float(cfg["watch_z"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError("Missing or invalid setting 'live.forecasts.review' "
                              "(min_matches, watch_z)") from exc  # fmt: skip
        if rules.min_matches < 1 or rules.watch_z <= 0:
            raise ConfigError("'live.forecasts.review': min_matches >= 1 and watch_z > 0")
        return rules


@dataclass
class KindReview:
    kind: Kind
    n: int  # matches measured
    missing: int  # played, result or statistics not published yet
    table: pd.DataFrame  # calibration per market + verdict; empty when n = 0
    enough: bool

    @property
    def watched(self) -> pd.DataFrame:
        """Markets to watch, one row per pair of opposite markets (over / under)."""
        if self.table.empty:
            return self.table
        return distinct(self.table[self.table["a_surveiller"]])


@dataclass(frozen=True)
class Comparison:
    """Mean log losses on the same matches; diff = first - second (< 0: better)."""

    label: str
    n: int
    first: float
    second: float
    half_width: float  # 95 % normal interval of the mean difference (NaN if n < 2)

    @property
    def diff(self) -> float:
        return self.first - self.second


@dataclass
class Review:
    rules: ReviewRules
    since: datetime | None  # first kick-off with a forecast
    unmeasured: int  # matches of competitions without results
    kinds: list[KindReview] = field(default_factory=list)
    closing: list[Comparison] = field(default_factory=list)  # forecast - closing
    anchored: list[Comparison] = field(default_factory=list)  # anchored - Dixon-Coles
    other_lines: list[Comparison] = field(default_factory=list)  # same, "+ligne" versions only


# --- data ---------------------------------------------------------------------------------


def load_forecasts(engine: Engine, before: datetime) -> pd.DataFrame:
    """Last forecast before the kick-off of each (match, kind, model version),
    matches kicked off at `before` at the latest, with the actual counts
    (NaN when not published)."""
    last = (
        select(ScoreForecast.match_id, ScoreForecast.kind, ScoreForecast.model_version,
               func.max(ScoreForecast.computed_at).label("at"))
        .join(Match, Match.id == ScoreForecast.match_id)
        .where(ScoreForecast.computed_at < Match.kickoff_utc, Match.kickoff_utc <= before)
        .group_by(ScoreForecast.match_id, ScoreForecast.kind, ScoreForecast.model_version)
        .subquery()
    )  # fmt: skip
    counts = [Match.home_goals, Match.away_goals]
    counts += [getattr(MatchStats, c) for k in KINDS if k.key != GOALS for c in k.columns]
    query = (
        select(ScoreForecast.id, ScoreForecast.match_id, ScoreForecast.kind,
               ScoreForecast.model_version, ScoreForecast.computed_at, ScoreForecast.matrix,
               Match.league, Match.kickoff_utc, *counts)
        .join(last, (last.c.match_id == ScoreForecast.match_id)
              & (last.c.kind == ScoreForecast.kind)
              & (last.c.model_version == ScoreForecast.model_version)
              & (last.c.at == ScoreForecast.computed_at))
        .join(Match, Match.id == ScoreForecast.match_id)
        .outerjoin(MatchStats, MatchStats.match_id == Match.id)
        .order_by(ScoreForecast.computed_at, ScoreForecast.id)
    )  # fmt: skip
    with engine.connect() as conn:
        result = conn.execute(query)
        df = pd.DataFrame(result.all(), columns=list(result.keys()))
    for column in [c for k in KINDS for c in k.columns]:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    return df


def closing_probabilities(engine: Engine, match_ids: Sequence[int], bookmaker: str
                          ) -> dict[str, pd.DataFrame]:  # fmt: skip
    """football-data closing prices, margin removed: market -> one row per match
    with every selection quoted (the others are left out, never guessed)."""
    with engine.connect() as conn:
        rows = conn.execute(
            select(Odds.match_id, Odds.market, Odds.selection, Odds.price).where(
                Odds.source == "football_data", Odds.bookmaker == bookmaker,
                Odds.is_closing.is_(True), Odds.market.in_(list(CLOSING)),
                Odds.match_id.in_([int(m) for m in match_ids]),
            )
        ).all()  # fmt: skip
    df = pd.DataFrame(rows, columns=["match_id", "market", "selection", "price"])
    out = {}
    for market, sels in CLOSING.items():
        wide = df[df["market"] == market].pivot_table(
            index="match_id", columns="selection", values="price", aggfunc="last"
        )
        wide = wide.reindex(columns=list(sels)).astype(float)
        probs = implied_probabilities(wide.to_numpy()) if len(wide) else np.empty((0, len(sels)))
        out[market] = pd.DataFrame(probs, index=wide.index, columns=list(sels)).dropna()
    return out


# --- measures (pure) ----------------------------------------------------------------------


def stack(matrices: Sequence[str]) -> np.ndarray:
    """JSON matrices -> (n, G, G), normalised; smaller ones are padded with 0."""
    mats = [np.asarray(json.loads(m), dtype=float) for m in matrices]
    size = max(m.shape[0] for m in mats)
    out = np.zeros((len(mats), size, size))
    for k, m in enumerate(mats):
        out[k, : m.shape[0], : m.shape[1]] = m / m.sum()
    return out


def distinct(table: pd.DataFrame) -> pd.DataFrame:
    """Drop a market that is the exact opposite of one already kept."""
    kept: list[int] = []
    for i in range(len(table)):
        row = table.iloc[i]
        opposite = any(
            abs(row["predit"] + table.iloc[k]["predit"] - 1) < 1e-6
            and abs(row["observe"] + table.iloc[k]["observe"] - 1) < 1e-9
            for k in kept
        )
        if not opposite:
            kept.append(i)
    return table.iloc[kept]


def review_kind(rows: pd.DataFrame, kind: Kind, rules: ReviewRules) -> KindReview:
    """rows: one forecast per match of this kind, with the actual counts."""
    known = rows[list(kind.columns)].notna().all(axis=1) if len(rows) else pd.Series(dtype=bool)
    done = rows[known]
    enough = len(done) >= rules.min_matches
    if done.empty:
        return KindReview(kind, 0, len(rows), pd.DataFrame(), False)
    table = calibration(stack(done["matrix"]), done[kind.columns[0]], done[kind.columns[1]],
                        markets=kind.markets)  # fmt: skip
    table["a_surveiller"] = enough & (table["z"].abs() >= rules.watch_z)
    table["verdict"] = np.where(
        table["a_surveiller"], "à surveiller", "rien à signaler" if enough else "trop tôt"
    )
    return KindReview(kind, len(done), len(rows) - len(done), table, enough)


def goal_losses(rows: pd.DataFrame) -> pd.DataFrame:
    """Per match: result index (0 home, 1 draw, 2 away), over 2,5, and the log
    losses of the forecast (1X2, +/-2,5, exact score)."""
    m = stack(rows["matrix"])
    hg, ag = rows["home_goals"].to_numpy(int), rows["away_goals"].to_numpy(int)
    n, size = len(m), m.shape[1]
    i, j = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    p = np.column_stack([m[:, e].sum(axis=1) for e in (i > j, i == j, i < j)])
    result = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    over = hg + ag > 2
    p_over = m[:, i + j > 2].sum(axis=1)
    exact = m[np.arange(n), np.minimum(hg, size - 1), np.minimum(ag, size - 1)]

    def loss(prob: np.ndarray) -> np.ndarray:
        return -np.log(np.clip(prob, EPS, None))

    return pd.DataFrame(
        {"result": result, "over": over, "ll_1x2": loss(p[np.arange(n), result]),
         "ll_ou25": loss(np.where(over, p_over, 1 - p_over)), "ll_exact": loss(exact)},
        index=pd.Index(rows["match_id"].astype(int), name="match_id"),
    )  # fmt: skip


def compare(label: str, first: np.ndarray, second: np.ndarray) -> Comparison:
    diff = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    n = len(diff)
    half = 1.96 * float(diff.std(ddof=1)) / n**0.5 if n > 1 else float("nan")
    return Comparison(label, n, float(np.mean(first)), float(np.mean(second)), half)


def compare_closing(losses: pd.DataFrame, closing: dict[str, pd.DataFrame]) -> list[Comparison]:
    out = []
    for market, label in (("1X2", "1X2"), ("OU25", "+/-2,5 buts")):
        q = closing[market]
        rows = losses[losses.index.isin(q.index)]
        if rows.empty:
            continue
        q = q.loc[rows.index].to_numpy()
        pick = rows["result"] if market == "1X2" else np.where(rows["over"], 0, 1)
        market_loss = -np.log(np.clip(q[np.arange(len(q)), np.asarray(pick)], EPS, None))
        out.append(compare(label, rows[LOSSES[market]].to_numpy(), market_loss))
    return out


def is_anchored(version: str) -> bool:
    return "pinnacle" in version


def compare_anchored(goals: pd.DataFrame) -> list[Comparison]:
    """Anchored forecast against Dixon-Coles, matches with both only."""
    anchored = goals["model_version"].map(is_anchored).astype(bool)
    pairs = [goals[sel].drop_duplicates("match_id", keep="last") for sel in (anchored, ~anchored)]
    if any(p.empty for p in pairs):
        return []
    a, b = (goal_losses(p) for p in pairs)
    common = a.index.intersection(b.index)
    if common.empty:
        return []
    return [compare(label, a.loc[common, c].to_numpy(), b.loc[common, c].to_numpy())
            for label, c in (("1X2", "ll_1x2"), ("+/-2,5 buts", "ll_ou25"),
                             ("Score exact", "ll_exact"))]  # fmt: skip


# --- review -------------------------------------------------------------------------------


def review(engine: Engine, settings, now: datetime) -> Review:
    rules = ReviewRules.from_settings(settings)
    delay = timedelta(hours=float(settings.features["result_delay_hours"]))
    every = load_forecasts(engine, now - delay)
    since = None if every.empty else pd.Timestamp(every["kickoff_utc"].min()).to_pydatetime()
    without_results = every["league"].isin(settings.forecast_only_leagues)
    unmeasured = int(every.loc[without_results, "match_id"].nunique())
    data = every[~without_results]
    # Rows are sorted by computation time then id: the last one is what was shown.
    last = data.drop_duplicates(["match_id", "kind"], keep="last")
    out = Review(rules, since, unmeasured)
    out.kinds = [review_kind(last[last["kind"] == k.key], k, rules) for k in KINDS]
    played = data["home_goals"].notna() & data["away_goals"].notna()
    goals = data[(data["kind"] == GOALS) & played]
    if len(goals):
        shown = goals.drop_duplicates("match_id", keep="last")
        reference = str(settings.live["closing"]["reference"])
        closing = closing_probabilities(engine, shown["match_id"].tolist(), reference)
        out.closing = compare_closing(goal_losses(shown), closing)
        out.anchored = compare_anchored(goals)
        version = goals["model_version"]
        keep = ~version.map(is_anchored).astype(bool) | version.str.endswith("+ligne")
        out.other_lines = compare_anchored(goals[keep])
    return out


def main() -> int:
    from src.alerts.forecast_messages import review_text
    from src.config import load_settings
    from src.db import get_engine

    settings = load_settings()
    print(review_text(review(get_engine(), settings, datetime.now(UTC)), settings.timezone))
    return 0


if __name__ == "__main__":
    sys.exit(main())
