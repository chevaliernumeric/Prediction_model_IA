"""Data behind the Streamlit dashboard (dashboard/app.py): calibration curves
and the go-live criteria. Pure functions, tested in tests/test_dashboard.py.

Calibration sources:
- live: the predictions table (latest prediction made before kick-off for
  each match, current model version) on matches whose score is known;
- backtest: the validation predictions CSV of the latest report. The held-out
  final-test season is never read here.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from src.backtest.final_test import held_out_start
from src.db import Match, Prediction
from src.features.data import season_start

N_BINS = 10
MARKET_LABELS = {"1X2": "1X2", "OU25": "Plus/moins 2,5 buts"}


def calibration_table(p: np.ndarray, outcome: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    """Equal-width probability bins: mean predicted probability, observed
    frequency and count. Empty bins are left out."""
    p = np.asarray(p, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    ok = np.isfinite(p) & np.isfinite(outcome)
    p, outcome = p[ok], outcome[ok]
    columns = ["bin", "predicted", "observed", "n"]
    if len(p) == 0:
        return pd.DataFrame(columns=columns)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": bins, "p": p, "y": outcome})
    out = df.groupby("bin", as_index=False).agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")
    )
    return out[columns]


def outcomes_long(
    df: pd.DataFrame, market: str, prob_columns: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Stack the selections of a market: (probabilities, 0/1 outcomes).
    prob_columns: (home, draw, away) for 1X2, (over,) for OU25."""
    hg, ag = df["home_goals"].astype(float), df["away_goals"].astype(float)
    results = [hg > ag, hg == ag, hg < ag] if market == "1X2" else [hg + ag > 2.5]
    probs = np.concatenate([df[c].to_numpy(float) for c in prob_columns])
    ys = np.concatenate([r.to_numpy(float) for r in results])
    return probs, ys


def live_predictions(engine: Engine, version: str) -> pd.DataFrame:
    """Latest prediction made before kick-off per match (given model version)
    on matches with a known score."""
    query = (
        select(
            Prediction.match_id, Prediction.computed_at, Prediction.p_home, Prediction.p_draw,
            Prediction.p_away, Prediction.p_over25, Match.league, Match.kickoff_utc,
            Match.home_goals, Match.away_goals,
        )
        .join(Match, Match.id == Prediction.match_id)
        .where(
            Prediction.model_version == version,
            Match.home_goals.is_not(None),
            Match.away_goals.is_not(None),
            Prediction.computed_at < Match.kickoff_utc,
        )
    )  # fmt: skip
    with engine.connect() as conn:
        rows = conn.execute(query).all()
    columns = ["match_id", "computed_at", "p_home", "p_draw", "p_away", "p_over25", "league",
               "kickoff_utc", "home_goals", "away_goals"]  # fmt: skip
    df = pd.DataFrame(rows, columns=columns)
    if df.empty:
        return df
    df = df.sort_values("computed_at").drop_duplicates("match_id", keep="last")
    return df.reset_index(drop=True)


def live_calibration(engine: Engine, version: str, market: str) -> pd.DataFrame:
    df = live_predictions(engine, version)
    if df.empty:
        return calibration_table(np.array([]), np.array([]))
    cols = ("p_home", "p_draw", "p_away") if market == "1X2" else ("p_over25",)
    return calibration_table(*outcomes_long(df, market, cols))


BACKTEST_COLUMNS = ["season", "home_goals", "away_goals", "used_p_home", "used_p_draw",
                    "used_p_away", "used_p_over25"]  # fmt: skip


def backtest_predictions(path: Path, today: date) -> pd.DataFrame:
    """Validation predictions of a backtest CSV, without the held-out season
    (nor anything after it) and without unplayed matches."""
    if not path.exists():
        return pd.DataFrame(columns=BACKTEST_COLUMNS)
    df = pd.read_csv(path, usecols=lambda c: c in BACKTEST_COLUMNS)
    held = held_out_start(today)
    df = df[df["season"].map(season_start) < held]
    return df.dropna(subset=["home_goals", "away_goals"]).reset_index(drop=True)


def backtest_calibration(path: Path, today: date, market: str) -> pd.DataFrame:
    df = backtest_predictions(path, today)
    cols = ("used_p_home", "used_p_draw", "used_p_away") if market == "1X2" else ("used_p_over25",)
    if df.empty or not set(cols) <= set(df.columns):
        return calibration_table(np.array([]), np.array([]))
    return calibration_table(*outcomes_long(df, market, cols))


def latest_predictions_csv(backtests_dir: Path, model: str) -> Path | None:
    """Most recent validation predictions CSV of a model (never the final test)."""
    files = [
        p for p in backtests_dir.glob(f"{model}_*_predictions.csv") if "final_test" not in p.name
    ]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


# --- go-live criteria -----------------------------------------------------------------------


def _criterion(name: str, measure: str, threshold: str, passed: bool | None) -> dict:
    return {"name": name, "measure": measure, "threshold": threshold, "passed": passed}


def _pct(x: float) -> str:
    return f"{100 * x:+.2f} %".replace(".", ",")


def paper_criteria(summary, cfg: dict) -> list[dict]:
    """Criteria on the live paper bets (journal summary)."""
    minimum = int(cfg.get("min_paper_bets", 200))
    min_clv = float(cfg.get("min_mean_clv", 0.0))
    out = [
        _criterion(
            "Nombre de paris fictifs réglés",
            f"{summary.n_settled} / {minimum}",
            f"≥ {minimum}",
            summary.n_settled >= minimum,
        )
    ]
    out.append(
        _criterion(
            "CLV moyen des paris fictifs",
            f"{_pct(summary.mean_clv)} ({summary.n_clv} paris)"
            if summary.n_clv
            else "pas assez de données",
            f"> {_pct(min_clv)}",
            None if not summary.n_clv else summary.mean_clv > min_clv,
        )
    )
    out.append(
        _criterion(
            "ROI des paris fictifs",
            _pct(summary.roi) if summary.n_settled else "pas assez de données",
            "> 0",
            None if not summary.n_settled else summary.roi > 0,
        )
    )
    return out


def backtest_criteria(path: Path, version: str) -> tuple[list[dict], str]:
    """Criteria written by the backtest report, and a note (French) when the
    file is missing or comes from another model version."""
    if not path.exists():
        return (
            [
                _criterion(
                    "Critères du backtest",
                    "pas assez de données (fichier absent)",
                    "rapport requis",
                    None,
                )
            ],  # fmt: skip
            "Aucun fichier de critères : lancer `python -m src.backtest.report` "
            "(ou attendre le réentraînement du lundi).",
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    note = (
        f"Backtest du {data.get('generated_at', '?')[:10]}, saisons "
        f"{', '.join(data.get('validation_seasons', []))}."
    )
    if data.get("model_version") != version:
        note += (
            f" Attention : version {data.get('model_version')} différente de la version "
            f"actuelle {version}."
        )
    return list(data.get("criteria", [])), note


def all_passed(criteria: list[dict]) -> bool:
    return bool(criteria) and all(c["passed"] is True for c in criteria)
