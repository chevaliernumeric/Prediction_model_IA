"""Backtest bets against strong home teams (diagnostic, no trial).

Dixon-Coles 0.2 under-predicts the home goals of the strongest home teams
(score-distribution diagnostic, 07/12/2026), so it may see false value against
them: away win, draw, under 2.5 goals. This module splits the candidate bets
of a betting backtest by the home team's pre-match strength tier and compares
their CLV and flat-stake ROI.

Strength = the home team's Elo at the bet's as_of (src.features.build_features_at,
nothing known after it), tertiles per league and season over every match of
the predictions file. Every candidate bet is counted at a 1-unit stake,
whatever the bankroll rules did with it (the stop at -20 % skips most of them):
the backtest is judged on the CLV of all candidates.

    python -m src.backtest.bet_tiers [--bets ...] [--predictions ...]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.score_metrics import block_bootstrap

BACKTESTS = Path("reports/backtests")
DEFAULT_BETS = BACKTESTS / "dixon_coles_2021-08-01_bets_flat.csv"
DEFAULT_PREDICTIONS = BACKTESTS / "dixon_coles_2021-08-01_predictions.csv"
OUT_PATH = Path("reports/scores/paris_equipes_fortes.csv")

AGAINST_HOME = {("1X2", "A"), ("1X2", "D"), ("OU25", "UNDER")}
FOR_HOME = {("1X2", "H"), ("OU25", "OVER")}
TIERS = ("faible", "moyen", "fort")


def home_tiers(predictions: pd.DataFrame, elo_home: pd.Series) -> pd.Series:
    """Tertile of the home team's pre-match Elo within league and season,
    indexed by match_id. elo_home: indexed by match_id."""
    t = predictions[["match_id", "league", "season"]].drop_duplicates("match_id")
    t = t.assign(elo=t["match_id"].map(elo_home))
    tier = t.groupby(["league", "season"])["elo"].transform(
        lambda x: pd.qcut(x, 3, labels=list(TIERS)).astype(str)
    )
    return pd.Series(tier.to_numpy(), index=t["match_id"].to_numpy())


def bet_won(bets: pd.DataFrame) -> pd.Series:
    """Outcome of each bet from the final score (the backtest's 'won' column is
    only filled for staked bets); <NA> when the score is missing."""
    hg, ag = bets["home_goals"].astype(float), bets["away_goals"].astype(float)
    sel = bets["selection"]
    outcome = np.select(
        [sel == "H", sel == "D", sel == "A", sel == "OVER", sel == "UNDER"],
        [hg > ag, hg == ag, hg < ag, hg + ag > 2.5, hg + ag < 2.5],
        default=False,
    )
    won = pd.Series(outcome, index=bets.index).astype("boolean")
    won[hg.isna() | ag.isna()] = pd.NA
    return won


def flat_profit(bets: pd.DataFrame) -> pd.Series:
    """Profit of a 1-unit stake (decimal odds); NaN when the score is missing."""
    won = bet_won(bets)
    profit = np.where(won.fillna(False), bets["price"] - 1.0, -1.0)
    return pd.Series(np.where(won.isna(), np.nan, profit), index=bets.index)


def classify(bets: pd.DataFrame, tiers: pd.Series) -> pd.Series:
    """'contre fort domicile' / 'pour fort domicile' / 'autres'."""
    tier = bets["match_id"].map(tiers)
    side = [(m, s) for m, s in zip(bets["market"], bets["selection"], strict=True)]
    against = np.array([x in AGAINST_HOME for x in side])
    favour = np.array([x in FOR_HOME for x in side])
    strong = (tier == "fort").to_numpy()
    return pd.Series(np.select([strong & against, strong & favour],
                               ["contre fort domicile", "pour fort domicile"], "autres"),
                     index=bets.index)  # fmt: skip


def summary(bets: pd.DataFrame, groups: pd.Series, n_boot: int = 2000) -> pd.DataFrame:
    """Per group: number and share of bets, mean CLV and flat ROI with 95 %
    intervals (bootstrap on league x bet-day blocks), hit rate, mean odds."""
    b = bets.assign(group=groups.to_numpy(), profit=flat_profit(bets).to_numpy(),
                    won=bet_won(bets).to_numpy())  # fmt: skip
    b["block"] = b["league"] + ":" + pd.to_datetime(b["placed_at"]).dt.strftime("%Y%m%d")
    rows = []
    for name, g in [*b.groupby("group", sort=True), ("tous", b)]:
        clv = block_bootstrap(g["clv"].to_numpy(float), g["block"], n_boot)
        settled = g[g["profit"].notna()]
        roi = (block_bootstrap(settled["profit"].to_numpy(float), settled["block"], n_boot)
               if len(settled) else (np.nan, np.nan, np.nan))  # fmt: skip
        rows.append({"group": name, "n": len(g), "share": len(g) / len(b),
                     "clv": clv[0], "clv_low": clv[1], "clv_high": clv[2],
                     "roi": roi[0], "roi_low": roi[1], "roi_high": roi[2],
                     "hit": float(settled["won"].astype(bool).mean()) if len(settled) else np.nan,
                     "odds": float(g["price"].mean())})  # fmt: skip
    return pd.DataFrame(rows)


def elo_at_bets(predictions: pd.DataFrame, settings, engine) -> pd.Series:
    """Home Elo of every predicted match at its as_of (build_features_at)."""
    from src.features.build import FeatureParams, build_features_at
    from src.features.data import load_matches

    leagues = sorted(predictions["league"].unique())
    matches = load_matches(engine, leagues)
    as_of_by_id = pd.to_datetime(predictions.set_index("match_id")["as_of_utc"]).to_dict()
    params = FeatureParams.from_settings(settings.features)
    parts = []
    for league in leagues:
        m = matches[matches["league"] == league]
        as_of = {int(i): as_of_by_id[i].to_pydatetime() for i in m["match_id"] if i in as_of_by_id}
        f = build_features_at(m, as_of, params)
        parts.append(f.set_index("match_id")["elo_home"])
    return pd.concat(parts)


def format_table(table: pd.DataFrame, by_selection: pd.DataFrame) -> str:
    def pct(x: float) -> str:
        return f"{100 * x:+.2f} %"

    lines = [
        "Paris candidats du backtest Dixon-Coles 0.2 selon la force de l'équipe qui reçoit",
        "(mise fixe 1 unité pour chaque candidat ; IC 95 % bootstrap championnat x jour)",
        "",
    ]
    for t in (table, by_selection):
        for r in t.itertuples():
            lines.append(
                f"{r.group:<34} n={r.n:>5} ({100 * r.share:5.1f} %)  CLV {pct(r.clv)} "
                f"[{pct(r.clv_low)} ; {pct(r.clv_high)}]  ROI {pct(r.roi)} "
                f"[{pct(r.roi_low)} ; {pct(r.roi_high)}]  gagnés {100 * r.hit:.1f} %  "
                f"cote {r.odds:.2f}"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Paris contre les équipes fortes à domicile")
    parser.add_argument("--bets", type=Path, default=DEFAULT_BETS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--db-url")
    args = parser.parse_args(argv)
    from src.config import load_settings
    from src.db import get_engine

    settings = load_settings()
    bets = pd.read_csv(args.bets)
    predictions = pd.read_csv(args.predictions)
    tiers = home_tiers(predictions, elo_at_bets(predictions, settings, get_engine(args.db_url)))
    groups = classify(bets, tiers)
    table = summary(bets, groups)
    detail = (
        bets["market"]
        + " "
        + bets["selection"]
        + " / domicile "
        + bets["match_id"].map(tiers).fillna("?")
    )
    by_selection = summary(bets, detail)
    print(format_table(table, by_selection))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([table, by_selection]).to_csv(OUT_PATH, index=False)
    print(OUT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
