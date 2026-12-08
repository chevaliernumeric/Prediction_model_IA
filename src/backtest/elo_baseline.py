"""Evaluate the Elo reference model on one season, against the closing market.

Usage:
    python -m src.backtest.elo_baseline              # predicts current season - 2

Default split (season starting years, current season = 2026):
    burn-in  : seasons before models.elo_logit.train_from_season (Elo only)
    training : train_from_season .. predicted season - 1
    predicted: current - 2 (2024/25)
    held out : current - 1 (2025/26), the last complete season, kept for the
               final test; refused unless --final-test is given.
Every prediction uses data known at kick-off - prediction_lead_hours (as_of).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from src.backtest.metrics import OUTCOMES, brier_score, log_loss, outcome_index
from src.betting.implied import implied_probabilities
from src.collect.football_data import season_start_for
from src.config import PROJECT_ROOT, Settings, load_settings
from src.db import Odds, Team, get_engine
from src.features.build import FeatureParams, build_features_at
from src.features.data import load_matches, season_start
from src.models.elo_model import EloLogitModel, match_outcome

MARKETS = {"avgc": "Avg", "psc": "PS"}  # closing average, Pinnacle closing
MARKET_LABELS = {"avgc": "Clôture moyenne (AvgC)", "psc": "Clôture Pinnacle (PSC)"}


def load_closing_1x2(engine: Engine, match_ids: Sequence[int], bookmaker: str) -> pd.DataFrame:
    """Closing 1X2 odds of one bookmaker: match_id, H, D, A (NaN if absent)."""
    query = select(Odds.match_id, Odds.selection, Odds.price).where(
        Odds.source == "football_data",
        Odds.market == "1X2",
        Odds.is_closing.is_(True),
        Odds.bookmaker == bookmaker,
        Odds.match_id.in_(list(match_ids)),
    )
    with engine.connect() as conn:
        rows = conn.execute(query).all()
    df = pd.DataFrame(rows, columns=["match_id", "selection", "price"])
    # One price per (match, selection) is guaranteed by uq_odds_snapshot.
    wide = df.pivot_table(index="match_id", columns="selection", values="price", aggfunc="first")
    return wide.reindex(index=list(match_ids), columns=list(OUTCOMES))


def _team_names(engine: Engine) -> dict[int, str]:
    with engine.connect() as conn:
        return dict(conn.execute(select(Team.id, Team.name)).all())


def run_baseline(
    engine: Engine,
    settings: Settings,
    predict_start: int,
    train_from: int,
    leagues: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (one row per predicted match, metrics per league)."""
    if train_from >= predict_start:
        raise ValueError("The training period must end before the predicted season")
    model_cfg = settings.models["elo_logit"]
    lead = timedelta(hours=float(settings.models["prediction_lead_hours"]))
    params = FeatureParams.from_settings(settings.features)

    matches = load_matches(engine, leagues)
    starts = matches["season"].map(season_start)
    matches["result"] = match_outcome(matches["home_goals"], matches["away_goals"])
    in_scope = (starts >= train_from) & (starts <= predict_start) & matches["result"].notna()
    targets = matches[in_scope]
    as_of = {int(r.match_id): r.kickoff_utc - lead for r in targets.itertuples()}
    features = build_features_at(matches, as_of, params)
    features = features.merge(targets[["match_id", "result"]], on="match_id", validate="1:1")

    computed_at = datetime.now(settings.timezone)
    predict_label = f"{predict_start}-{predict_start + 1}"
    predictions = []
    for league in leagues:
        league_rows = features[features["league"] == league]
        train = league_rows[league_rows["season"].map(season_start) < predict_start]
        test = league_rows[league_rows["season"] == predict_label].copy()
        if train.empty or test.empty:
            continue
        model = EloLogitModel(version=model_cfg["version"])
        model.fit(train, train["result"], predict_season=predict_label)
        test[["p_home", "p_draw", "p_away"]] = model.predict_proba(test)
        freq = train["result"].value_counts(normalize=True)
        for outcome, column in zip(
            OUTCOMES, ("naive_home", "naive_draw", "naive_away"), strict=True
        ):
            test[column] = freq.get(outcome, 0.0)
        test["trained_seasons"] = ",".join(model.trained_seasons)
        predictions.append(test)
    if not predictions:
        raise ValueError(f"No data to train and predict {predict_label}")
    pred = pd.concat(predictions, ignore_index=True)
    pred["as_of_utc"] = pred["cutoff_utc"]
    pred["model_version"] = model_cfg["version"]
    pred["computed_at"] = computed_at.isoformat(timespec="seconds")

    names = _team_names(engine)
    pred["home_team"] = pred["home_team_id"].map(names)
    pred["away_team"] = pred["away_team_id"].map(names)
    for key, bookmaker in MARKETS.items():
        odds = load_closing_1x2(engine, pred["match_id"].tolist(), bookmaker)
        values = odds.to_numpy(dtype=float)
        implied = implied_probabilities(values)
        for i, o in enumerate(("home", "draw", "away")):
            pred[f"{key}_odds_{o}"] = values[:, i]
            pred[f"{key}_p_{o}"] = implied[:, i]
    return pred, compute_metrics(pred)


def compute_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    """Log loss / Brier per league and overall, for model, naive and markets.

    Each market is scored on the matches where it has odds, together with the
    model on exactly the same matches (fair comparison)."""
    rows = []
    for league, group in [*pred.groupby("league"), ("Tout", pred)]:
        y = outcome_index(group["result"])
        model = group[["p_home", "p_draw", "p_away"]].to_numpy(dtype=float)
        ok = ~np.isnan(model).any(axis=1)
        row = {
            "league": league,
            "n": int(ok.sum()),
            "model_logloss": log_loss(model[ok], y[ok]),
            "model_brier": brier_score(model[ok], y[ok]),
            "naive_logloss": log_loss(
                group[["naive_home", "naive_draw", "naive_away"]].to_numpy(float)[ok], y[ok]
            ),
        }
        for key in MARKETS:
            market = group[[f"{key}_p_home", f"{key}_p_draw", f"{key}_p_away"]].to_numpy(float)
            both = ok & ~np.isnan(market).any(axis=1)
            row[f"{key}_n"] = int(both.sum())
            if both.any():
                row[f"{key}_logloss"] = log_loss(market[both], y[both])
                row[f"{key}_brier"] = brier_score(market[both], y[both])
                row[f"{key}_model_logloss"] = log_loss(model[both], y[both])
        rows.append(row)
    return pd.DataFrame(rows)


def _f(value: float) -> str:
    return "-" if pd.isna(value) else f"{value:.4f}".replace(".", ",")


def format_summary(
    metrics: pd.DataFrame, predict_start: int, train_from: int, version: str, lead_hours: float
) -> str:
    """User-facing summary, in French."""
    lines = [
        f"Modèle de référence Elo ({version}) - saison prédite {predict_start}-{predict_start + 1}",
        f"Entraînement : {train_from}-{train_from + 1} à {predict_start - 1}-{predict_start}"
        f" (saisons antérieures : rodage Elo uniquement).",
        f"Chaque prédiction utilise les données connues {lead_hours:g} h avant le coup d'envoi.",
        "",
        f"{'Ligue':<6}{'Matchs':>7}{'LL modèle':>11}{'Brier mod.':>12}{'LL naïf':>10}"
        f"{'LL AvgC':>10}{'Brier AvgC':>12}{'LL PSC':>10}{'n PSC':>7}",
    ]
    for r in metrics.to_dict("records"):
        lines.append(
            f"{r['league']:<6}{r['n']:>7}{_f(r['model_logloss']):>11}{_f(r['model_brier']):>12}"
            f"{_f(r['naive_logloss']):>10}{_f(r.get('avgc_logloss')):>10}"
            f"{_f(r.get('avgc_brier')):>12}{_f(r.get('psc_logloss')):>10}{r.get('psc_n', 0):>7}"
        )
    total = metrics[metrics["league"] == "Tout"].iloc[0]
    gap = total["model_logloss"] - total.get("avgc_logloss", np.nan)
    lines += [
        "",
        "LL = log loss, Brier sur les 3 issues (0 à 2). Plus bas = meilleur.",
        "Cotes de clôture : marge retirée proportionnellement.",
        f"Écart de log loss modèle - clôture moyenne : {_f(gap)}"
        + (" (le marché est meilleur)." if gap > 0 else " (le modèle est meilleur)."),
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    current = season_start_for(datetime.now(settings.timezone).date())
    held_out = current - 1
    parser = argparse.ArgumentParser(description="Évaluation du modèle de référence Elo")
    parser.add_argument(
        "--predict-season",
        type=int,
        default=current - 2,
        help="année de début de la saison prédite (défaut : %(default)s)",
    )
    parser.add_argument(
        "--train-from", type=int, default=int(settings.models["elo_logit"]["train_from_season"])
    )
    parser.add_argument("--leagues", nargs="+", default=settings.history_leagues)
    parser.add_argument(
        "--final-test",
        action="store_true",
        help=f"autorise la saison réservée au test final ({held_out})",
    )
    parser.add_argument("--db-url")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args(argv)
    if args.predict_season >= held_out and not args.final_test:
        parser.error(
            f"la saison {held_out}-{held_out + 1} est réservée au test final (--final-test)"
        )

    engine = get_engine(args.db_url)
    pred, metrics = run_baseline(
        engine, settings, args.predict_season, args.train_from, args.leagues
    )
    engine.dispose()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    label = f"{args.predict_season}-{args.predict_season + 1}"
    columns = [
        "match_id", "league", "season", "kickoff_utc", "as_of_utc", "computed_at",
        "model_version", "trained_seasons", "home_team", "away_team", "elo_home", "elo_away",
        "elo_diff", "p_home", "p_draw", "p_away", "naive_home", "naive_draw", "naive_away",
        "result",
        *[f"{k}_{kind}_{o}" for k in MARKETS for kind in ("odds", "p")
          for o in ("home", "draw", "away")],
    ]  # fmt: skip
    pred_path = args.output_dir / f"elo_baseline_{label}.csv"
    pred[columns].to_csv(pred_path, index=False)
    metrics.to_csv(args.output_dir / f"elo_baseline_{label}_metrics.csv", index=False)

    print(
        format_summary(
            metrics,
            args.predict_season,
            args.train_from,
            settings.models["elo_logit"]["version"],
            float(settings.models["prediction_lead_hours"]),
        )
    )
    print(f"\nDétail par match : {pred_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
