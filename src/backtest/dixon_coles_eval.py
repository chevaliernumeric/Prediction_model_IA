"""Tune xi and compare Dixon-Coles with the Elo model and the closing market.

Usage:
    python -m src.backtest.dixon_coles_eval          # validation season = current - 2

Walk-forward: every day at 00:00 UTC the model is refitted for the matches
whose as_of (kick-off - prediction_lead_hours) falls on that day, so a fit
never uses more than the as_of allows (sometimes slightly less).

xi is chosen on the validation season and the comparison is reported on the
same season: slightly optimistic for Dixon-Coles (one tuned parameter). The
unbiased check is the final test on the held-out season.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from src.backtest.elo_baseline import run_baseline
from src.backtest.metrics import brier_score, log_loss, outcome_index
from src.betting.implied import implied_probabilities
from src.collect.football_data import season_start_for
from src.config import PROJECT_ROOT, Settings, load_settings
from src.db import Odds, get_engine
from src.features.data import load_matches
from src.models.dixon_coles import DixonColes, DixonColesParams
from src.models.elo_model import match_outcome

OU_MARKETS = {"avgc": "Avg", "psc": "PS"}


def walk_forward(
    matches: pd.DataFrame,
    leagues: Sequence[str],
    season: str,
    params: DixonColesParams,
    lead: timedelta,
) -> pd.DataFrame:
    """Dixon-Coles predictions for every finished match of one season."""
    rows = []
    for league in leagues:
        targets = matches[
            (matches["league"] == league)
            & (matches["season"] == season)
            & matches["home_goals"].notna()
        ].copy()
        if targets.empty:
            continue
        targets["as_of_utc"] = targets["kickoff_utc"] - lead
        targets["fit_at"] = targets["as_of_utc"].dt.floor("D")
        model = DixonColes(matches, league, params)
        for fit_at, group in targets.groupby("fit_at", sort=True):
            state = model.fit(fit_at.to_pydatetime())
            for r in group.itertuples():
                lam_h, lam_a = model.lambdas(int(r.home_team_id), int(r.away_team_id))
                out = model.predict_markets(int(r.home_team_id), int(r.away_team_id))
                rows.append(
                    {
                        "match_id": r.match_id, "league": league, "season": season,
                        "kickoff_utc": r.kickoff_utc, "as_of_utc": r.as_of_utc,
                        "fit_at_utc": fit_at, "fit_converged": state.converged,
                        "lambda_home": lam_h, "lambda_away": lam_a, "rho": state.rho,
                        **out,
                    }
                )  # fmt: skip
    return pd.DataFrame(rows)


def load_closing_ou25(engine: Engine, match_ids: Sequence[int], bookmaker: str) -> pd.DataFrame:
    query = select(Odds.match_id, Odds.selection, Odds.price).where(
        Odds.source == "football_data",
        Odds.market == "OU25",
        Odds.is_closing.is_(True),
        Odds.bookmaker == bookmaker,
        Odds.match_id.in_(list(match_ids)),
    )
    with engine.connect() as conn:
        df = pd.DataFrame(conn.execute(query).all(), columns=["match_id", "selection", "price"])
    wide = df.pivot_table(index="match_id", columns="selection", values="price", aggfunc="first")
    return wide.reindex(index=list(match_ids), columns=["OVER", "UNDER"])


def _scores(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(y) == 0:
        return float("nan"), float("nan")
    return log_loss(probs, y), brier_score(probs, y)


# Core sources are compared on exactly the same matches; Pinnacle (missing on
# part of the data) on the subset of those matches where it has odds.
SOURCES = {
    "1X2": {
        "Dixon-Coles": ["dc_p_home", "dc_p_draw", "dc_p_away"],
        "Elo": ["p_home", "p_draw", "p_away"],
        "Clôture moyenne (AvgC)": ["avgc_p_home", "avgc_p_draw", "avgc_p_away"],
        "Clôture Pinnacle (PSC)": ["psc_p_home", "psc_p_draw", "psc_p_away"],
    },
    "+/- 2,5": {
        "Dixon-Coles": ["dc_p_over25", "dc_p_under25"],
        "Clôture moyenne (AvgC)": ["avgc_p_over", "avgc_p_under"],
        "Clôture Pinnacle (PSC)": ["psc_p_over", "psc_p_under"],
    },
}
OPTIONAL_SOURCES = {"Clôture Pinnacle (PSC)"}


def compare(table: pd.DataFrame) -> pd.DataFrame:
    """1X2 and O/U 2.5 scores per league + overall."""
    rows = []
    for league, group in [*table.groupby("league"), ("Tout", table)]:
        outcomes = {
            "1X2": outcome_index(group["result"]),
            "+/- 2,5": (group["total_goals"].to_numpy() < 3).astype(int),  # 0 over, 1 under
        }
        for market, sources in SOURCES.items():
            y = outcomes[market]
            core = np.ones(len(group), dtype=bool)
            for name, cols in sources.items():
                if name not in OPTIONAL_SOURCES:
                    core &= ~group[cols].isna().any(axis=1).to_numpy()
            for name, cols in sources.items():
                mask = core & ~group[cols].isna().any(axis=1).to_numpy()
                ll, br = _scores(group[cols].to_numpy(float)[mask], y[mask])
                rows.append({"league": league, "market": market, "source": name,
                             "n": int(mask.sum()), "logloss": ll, "brier": br})  # fmt: skip
    return pd.DataFrame(rows)


def evaluate(
    engine: Engine,
    settings: Settings,
    predict_start: int,
    leagues: Sequence[str],
    xi_grid: Sequence[float],
) -> tuple[pd.DataFrame, pd.DataFrame, float, pd.DataFrame]:
    """Returns (xi table, per-match table for best xi, best xi, comparison)."""
    base = DixonColesParams.from_settings(settings.models, settings.features)
    lead = timedelta(hours=float(settings.models["prediction_lead_hours"]))
    season = f"{predict_start}-{predict_start + 1}"
    matches = load_matches(engine, leagues, with_stats=True)
    matches["result"] = match_outcome(matches["home_goals"], matches["away_goals"])

    by_xi, xi_rows = {}, []
    for xi in xi_grid:
        pred = walk_forward(matches, leagues, season, replace(base, xi=xi), lead)
        pred = pred.merge(matches[["match_id", "result"]], on="match_id", validate="1:1")
        y = outcome_index(pred["result"])
        probs = pred[["p_home", "p_draw", "p_away"]].to_numpy(float)
        xi_rows.append(
            {"xi": xi, "half_life_days": np.log(2) / xi if xi else np.inf, "n": len(pred),
             "logloss": log_loss(probs, y), "brier": brier_score(probs, y),
             "not_converged": int((~pred["fit_converged"]).sum())}
        )  # fmt: skip
        by_xi[xi] = pred
    xi_table = pd.DataFrame(xi_rows)
    best_xi = float(xi_table.loc[xi_table["logloss"].idxmin(), "xi"])

    dc = by_xi[best_xi].drop(columns=["result"])
    dc = dc.rename(columns={c: f"dc_{c}" for c in dc.columns if c.startswith("p_")})
    elo, _ = run_baseline(
        engine, settings, predict_start,
        int(settings.models["elo_logit"]["train_from_season"]), leagues,
    )  # fmt: skip
    keep = ["match_id", "home_team", "away_team", "result", "p_home", "p_draw", "p_away",
            *[c for c in elo.columns if c.startswith(("avgc_", "psc_"))]]  # fmt: skip
    table = dc.merge(elo[keep], on="match_id", how="inner", validate="1:1")
    goals = matches.set_index("match_id")[["home_goals", "away_goals"]].sum(axis=1)
    table["total_goals"] = table["match_id"].map(goals).astype(float)
    for key, bookmaker in OU_MARKETS.items():
        odds = load_closing_ou25(engine, table["match_id"].tolist(), bookmaker)
        values = odds.to_numpy(float)
        implied = implied_probabilities(values)
        table[f"{key}_ou_odds_over"], table[f"{key}_ou_odds_under"] = values[:, 0], values[:, 1]
        table[f"{key}_p_over"], table[f"{key}_p_under"] = implied[:, 0], implied[:, 1]
    table["model_version"] = settings.models["dixon_coles"]["version"]
    table["xi"] = best_xi
    table["computed_at"] = datetime.now(settings.timezone).isoformat(timespec="seconds")
    return xi_table, table, best_xi, compare(table)


def _f(value: float) -> str:
    return "-" if pd.isna(value) else f"{value:.4f}".replace(".", ",")


def format_summary(xi_table: pd.DataFrame, best_xi: float, comparison: pd.DataFrame,
                   season: str, lead_hours: float) -> str:  # fmt: skip
    lines = [
        f"Dixon-Coles - saison de validation {season}",
        f"Réajusté chaque jour (00:00 UTC) ; données connues {lead_hours:g} h avant le match.",
        "",
        "Réglage de xi (log loss 1X2) :",
        f"  {'xi':>8}{'demi-vie (j)':>14}{'LL':>9}{'Brier':>9}",
    ]
    for r in xi_table.to_dict("records"):
        half = "infinie" if np.isinf(r["half_life_days"]) else f"{r['half_life_days']:.0f}"
        mark = "  <- retenu" if r["xi"] == best_xi else ""
        lines.append(f"  {r['xi']:>8.4f}{half:>14}{_f(r['logloss']):>9}{_f(r['brier']):>9}{mark}")
    for market in ("1X2", "+/- 2,5"):
        lines += ["", f"Comparaison {market} (mêmes matchs ; LL = log loss, plus bas = meilleur) :"]
        part = comparison[comparison["market"] == market]
        leagues = list(dict.fromkeys(part["league"]))
        lines.append(f"  {'Source':<26}" + "".join(f"{lg + ' LL':>10}" for lg in leagues)
                     + f"{'Brier Tout':>12}")  # fmt: skip
        for source, rows in part.groupby("source", sort=False):
            by = rows.set_index("league")
            lines.append(
                f"  {source:<26}"
                + "".join(f"{_f(by.loc[lg, 'logloss']):>10}" for lg in leagues)
                + f"{_f(by.loc['Tout', 'brier']):>12}"
            )
        total = part[part["league"] == "Tout"].set_index("source")["n"]
        lines.append(
            f"  ({total.iloc[0]} matchs, dont {total['Clôture Pinnacle (PSC)']} avec Pinnacle ;"
            " cotes de clôture : marge retirée proportionnellement)"
        )
    lines += [
        "",
        "Attention : xi est choisi sur cette même saison, ce qui flatte un peu Dixon-Coles.",
        "La mesure sans biais sera le test final sur la saison réservée.",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    current = season_start_for(datetime.now(settings.timezone).date())
    held_out = current - 1
    parser = argparse.ArgumentParser(description="Réglage et évaluation de Dixon-Coles")
    parser.add_argument("--predict-season", type=int, default=current - 2)
    parser.add_argument("--leagues", nargs="+", default=settings.history_leagues)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--db-url")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args(argv)
    if args.predict_season >= held_out and not args.final_test:
        parser.error(
            f"la saison {held_out}-{held_out + 1} est réservée au test final (--final-test)"
        )

    engine = get_engine(args.db_url)
    xi_grid = [float(x) for x in settings.models["dixon_coles"]["xi_grid"]]
    xi_table, table, best_xi, comparison = evaluate(
        engine, settings, args.predict_season, args.leagues, xi_grid
    )
    engine.dispose()

    season = f"{args.predict_season}-{args.predict_season + 1}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / f"dixon_coles_{season}.csv", index=False)
    xi_table.to_csv(args.output_dir / f"dixon_coles_xi_{season}.csv", index=False)
    comparison.to_csv(args.output_dir / f"dixon_coles_comparison_{season}.csv", index=False)
    lead = float(settings.models["prediction_lead_hours"])
    print(format_summary(xi_table, best_xi, comparison, season, lead))
    print(f"\nxi retenu : {best_xi:g} (à reporter dans config/settings.yaml)")
    print(f"Détail par match : {args.output_dir / f'dixon_coles_{season}.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
