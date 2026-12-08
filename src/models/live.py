"""Live predictions for upcoming matches and the live calibrator.

predict_upcoming(): the configured model (live.model) is fitted with
as_of = now, so only results known at that moment are used (kick-off + 3 h
rule), then it predicts the requested matches.

LiveCalibrator: logistic calibration fitted on out-of-sample walk-forward
predictions of completed seasons (validation seasons; the final-test season
only once it has been consulted). Saved as JSON in live.model_dir with the
model version; a calibrator of another version is never applied.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from src.backtest.calibration import MARKETS, LogisticCalibrator, market_outcomes
from src.backtest.walk_forward import PROB_COLUMNS, Schedule, make_forecaster
from src.config import PROJECT_ROOT
from src.features.data import load_matches


def model_version(settings, model: str | None = None) -> str:
    model = model or settings.live["model"]
    key = "elo_logit" if model == "elo" else model
    return settings.models[key]["version"]


@dataclass
class LiveCalibrator:
    model_version: str
    markets: dict[str, LogisticCalibrator]
    meta: dict[str, Any] = field(default_factory=dict)

    def apply(self, pred: pd.DataFrame) -> pd.DataFrame:
        out = pred.copy()
        for market, cols in MARKETS.items():
            cal_cols = [f"cal_{c}" for c in cols]
            out[cal_cols] = np.nan
            calibrator = self.markets.get(market)
            if calibrator is None or not set(cols) <= set(out.columns):
                continue
            ok = out[cols].notna().all(axis=1)
            if ok.any():
                out.loc[ok, cal_cols] = calibrator.transform(out.loc[ok, cols].to_numpy())
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model_version": self.model_version,
            "meta": self.meta,
            "markets": {m: c.to_dict() for m, c in self.markets.items()},
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LiveCalibrator:
        data = json.loads(path.read_text(encoding="utf-8"))
        markets = {m: LogisticCalibrator.from_dict(d) for m, d in data["markets"].items()}
        return cls(data["model_version"], markets, data.get("meta", {}))


def calibrator_path(settings, model: str | None = None) -> Path:
    model = model or settings.live["model"]
    return PROJECT_ROOT / settings.live["model_dir"] / f"calibrator_{model}.json"


def load_calibrator(settings, version: str) -> tuple[LiveCalibrator | None, str]:
    path = calibrator_path(settings)
    if not path.exists():
        return None, "pas encore de calibrateur (réentraînement du lundi)"
    calibrator = LiveCalibrator.load(path)
    if calibrator.model_version != version:
        return None, f"calibrateur de {calibrator.model_version}, modèle en {version}"
    return calibrator, ""


def fit_live_calibrator(
    pred: pd.DataFrame, version: str, min_predictions: int, meta: dict[str, Any]
) -> LiveCalibrator:
    """Fit on every walk-forward prediction with a known result."""
    markets = {}
    for market, cols in MARKETS.items():
        if not set(cols) <= set(pred.columns):
            continue
        y = market_outcomes(pred, market)
        ok = (y >= 0) & pred[cols].notna().all(axis=1).to_numpy()
        if ok.sum() >= min_predictions:
            markets[market] = LogisticCalibrator(len(cols)).fit(
                pred.loc[ok, cols].to_numpy(), y[ok]
            )
    return LiveCalibrator(
        version, markets, {**meta, "n": {m: c.n_train for m, c in markets.items()}}
    )


def predict_upcoming(
    engine: Engine,
    settings,
    match_ids: Sequence[int],
    now: datetime,
    calibrator: LiveCalibrator | None = None,
) -> pd.DataFrame:
    """One row per match: model probabilities (raw and calibrated) with the
    model version and computation time (rule 4)."""
    leagues = settings.history_leagues
    matches = load_matches(engine, leagues, with_stats=True)
    targets = matches[matches["match_id"].isin(list(match_ids))].copy()
    if targets.empty:
        return pd.DataFrame(columns=["match_id", *PROB_COLUMNS])
    name = settings.live["model"]
    forecaster = make_forecaster(name, matches, settings, Schedule.from_settings(settings.backtest))
    forecaster.fit(now)
    probs = forecaster.predict(targets)
    out = pd.concat([targets, probs], axis=1).reset_index(drop=True)
    out["model_version"] = forecaster.version
    out["computed_at"] = now
    if calibrator is not None:
        out = calibrator.apply(out)
    return out[out["p_home"].notna()].reset_index(drop=True)
