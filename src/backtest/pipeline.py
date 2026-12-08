"""Full backtest: walk-forward predictions, calibration, scores, paper bets,
go-live criteria. Rendering lives in src.backtest.report.

Seasons:
    validation : every complete season from `start` up to the held-out one
    final test : the last complete season, computed only when asked
                 (final_test=True) and kept apart in every output
The current (incomplete) season is never included.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from src.backtest.betting_sim import SimulationResult, screen, simulate
from src.backtest.calibration import MARKETS, calibrate_by_season, market_outcomes
from src.backtest.metrics import calibration_curve, score
from src.backtest.odds import load_odds, market_table
from src.backtest.walk_forward import Schedule, make_forecaster, season_bounds, walk_forward
from src.betting.filters import RECOMMENDED, REJECTED, REVIEW, CalibrationBin, CalibrationBins
from src.collect.football_data import season_label
from src.features.data import load_matches, season_start

METHODS = ("flat", "kelly")
# Probability sources compared on the same matches (labels shown in French).
SOURCES = {
    "model_raw": "Modèle brut",
    "model_calibrated": "Modèle calibré",
    "model_used": "Modèle retenu (paris)",
    "preclosing": "Marché avant-match",
    "closing": "Marché clôture",
}
SUFFIXES = {"1x2": ("h", "d", "a"), "ou25": ("over", "under")}


def _columns(source: str, market: str) -> list[str]:
    cols = MARKETS[market]
    if source == "model_raw":
        return cols
    if source == "model_calibrated":
        return [f"cal_{c}" for c in cols]
    if source == "model_used":
        return [f"used_{c}" for c in cols]
    prefix = "pre_p_" if source == "preclosing" else "close_p_"
    return [f"{prefix}{s}" for s in SUFFIXES[market]]


def add_used_probabilities(pred: pd.DataFrame) -> pd.DataFrame:
    """used_* = calibrated probability when available, else the raw one."""
    out = pred.copy()
    for cols in MARKETS.values():
        for c in cols:
            cal = out[f"cal_{c}"] if f"cal_{c}" in out.columns else np.nan
            out[f"used_{c}"] = pd.Series(cal, index=out.index).fillna(out[c])
    return out


def score_table(pred: pd.DataFrame, group: str) -> list[dict]:
    """Scores of every source on the matches where model, pre-closing and
    closing probabilities and the result are all known (same n for all)."""
    rows = []
    for market in MARKETS:
        y = market_outcomes(pred, market)
        common = y >= 0
        for source in ("model_raw", "preclosing", "closing"):
            common &= pred.reindex(columns=_columns(source, market)).notna().all(axis=1).to_numpy()
        for source, label in SOURCES.items():
            cols = _columns(source, market)
            probs = pred.reindex(columns=cols).to_numpy(dtype=float)[common]
            row = {
                "group": group,
                "market": market,
                "source": source,
                "label": label,
                "n": int(common.sum()),
            }
            if common.any() and not np.isnan(probs).any():
                row.update(score(probs, y[common]))
            else:
                row.update(log_loss=np.nan, brier=np.nan, ece=np.nan)
            rows.append(row)
    return rows


def reliability(pred: pd.DataFrame, market: str, source: str) -> pd.DataFrame:
    y = market_outcomes(pred, market)
    cols = _columns(source, market)
    probs = pred.reindex(columns=cols)
    ok = (y >= 0) & probs.notna().all(axis=1).to_numpy()
    if not ok.any():
        return pd.DataFrame(columns=["bin_low", "bin_high", "n", "mean_predicted", "observed"])
    return pd.DataFrame(calibration_curve(probs.to_numpy(dtype=float)[ok], y[ok]))


@dataclass
class Criterion:
    name: str
    measure: str
    threshold: str
    passed: bool | None  # None: not enough data to decide


@dataclass
class BacktestResult:
    model: str
    model_version: str
    start: datetime
    validation_seasons: list[str]
    final_test_season: str
    pred: pd.DataFrame
    scores: pd.DataFrame
    sims: dict[tuple[str, str], SimulationResult]  # (season or "continu", method)
    criteria: list[Criterion]
    calibration_n: dict[str, dict[str, int]]
    final_pred: pd.DataFrame | None = None
    final_scores: pd.DataFrame | None = None
    final_sims: dict[tuple[str, str], SimulationResult] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    bins: CalibrationBins | None = None  # pooled validation bins, for live paper betting


DB_MARKET = {"1x2": "1X2", "ou25": "OU25"}


def bins_from_predictions(
    pred: pd.DataFrame, model_version: str, meta: dict[str, Any] | None = None
) -> CalibrationBins | None:
    """Reliability bins of the probabilities used for betting (model_used)."""
    markets = {}
    for market, code in DB_MARKET.items():
        curve = reliability(pred, market, "model_used")
        if len(curve):
            markets[code] = [
                CalibrationBin(
                    bin_low=float(r.bin_low), bin_high=float(r.bin_high), n=int(r.n),
                    mean_predicted=float(r.mean_predicted), observed=float(r.observed),
                )
                for r in curve.itertuples()
            ]  # fmt: skip
    return CalibrationBins(model_version, markets, meta or {}) if markets else None


def season_bins(pred: pd.DataFrame, model_version: str) -> dict[str, CalibrationBins | None]:
    """For each season, bins from the predictions of earlier seasons only."""
    starts = pred["season"].map(season_start)
    return {
        season: bins_from_predictions(pred[starts < season_start(season)], model_version)
        for season in pred["season"].unique()
    }


def _with_markets(pred: pd.DataFrame, engine: Engine, settings: Any) -> pd.DataFrame:
    if pred.empty:
        return pred
    cfg = settings.backtest
    odds = load_odds(engine, pred["match_id"].tolist())
    table = market_table(
        odds,
        pred["match_id"].tolist(),
        exclude_from_best=cfg["best_odds_exclude"],
        closing_reference=cfg["closing_reference"],
    )
    return pred.merge(table, on="match_id", how="left", validate="one_to_one")


def _screen_counts(table: pd.DataFrame) -> dict[str, int]:
    if table.empty:
        return {"n_review": 0, "n_rejected_calibration": 0}
    calib = table["reason"].str.startswith(("tranche", "calibration"))
    return {
        "n_review": int((table["status"] == REVIEW).sum()),
        "n_rejected_calibration": int(((table["status"] == REJECTED) & calib).sum()),
    }


def _simulations(
    pred: pd.DataFrame,
    settings: Any,
    seasons: list[str],
    continuous: bool,
    bins_by_season: dict[str, CalibrationBins | None],
) -> dict[tuple[str, str], SimulationResult]:
    delay = float(settings.features["result_delay_hours"])
    sims = {}
    table = screen(pred, settings.betting, bins_by_season) if not pred.empty else pd.DataFrame()
    cands = table[table["status"] == RECOMMENDED] if len(table) else table
    if len(cands):
        cands = cands.sort_values(["placed_at", "edge"], ascending=[True, False])
    for method in METHODS:
        for season in seasons:
            part = cands[cands["season"] == season] if len(cands) else cands
            sims[(season, method)] = simulate(part, settings.betting, method, delay)
            part_table = table[table["season"] == season] if len(table) else table
            sims[(season, method)].summary.update(_screen_counts(part_table))
        if continuous:
            sims[("continu", method)] = simulate(cands, settings.betting, method, delay)
            sims[("continu", method)].summary.update(_screen_counts(table))
    return sims


def go_live_criteria(
    scores: pd.DataFrame, sims: dict, seasons: list[str], cfg: dict[str, Any]
) -> list[Criterion]:
    pooled = scores[scores["group"] == "validation"].set_index(["market", "source"])
    out = []

    def value(market, source, col):
        try:
            v = pooled.loc[(market, source), col]
        except KeyError:
            return np.nan
        return float(v)

    gap = value("1x2", "model_used", "log_loss") - value("1x2", "preclosing", "log_loss")
    limit = float(cfg["max_logloss_gap_vs_preclosing"])
    out.append(
        Criterion(
            "Log loss proche du marché avant-match",
            f"écart 1X2 = {gap:+.4f}" if not np.isnan(gap) else "indisponible",
            f"≤ {limit:+.3f}",
            None if np.isnan(gap) else gap <= limit,
        )
    )

    ece_limit = float(cfg["max_calibration_error"])
    # Only the markets the model predicts (Elo has no over/under 2.5).
    eces = {m: value(m, "model_used", "ece") for m in MARKETS}
    eces = {m: v for m, v in eces.items() if not np.isnan(v)}
    known = list(eces.values())
    out.append(
        Criterion(
            "Calibration correcte",
            " ; ".join(f"ECE {m.upper()} = {v:.4f}" for m, v in eces.items() if not np.isnan(v))
            or "indisponible",
            f"≤ {ece_limit:.3f} sur chaque marché prédit",
            None if not known else all(v <= ece_limit for v in known),
        )
    )

    need = int(cfg["min_positive_roi_seasons"])
    rois = {s: sims[(s, "flat")].summary["roi"] for s in seasons if (s, "flat") in sims}
    positive = sum(1 for r in rois.values() if not np.isnan(r) and r > 0)
    overall = sims[("continu", "flat")].summary["roi"] if ("continu", "flat") in sims else np.nan
    decided = not np.isnan(overall) and len(rois) >= need
    out.append(
        Criterion(
            "ROI positif sur plusieurs saisons (mise fixe)",
            f"{positive}/{len(rois)} saisons positives ; global {overall:+.2%}"
            if not np.isnan(overall)
            else f"{positive}/{len(rois)} saisons positives ; aucun pari",
            f"≥ {need} saisons > 0 et global > 0",
            (positive >= need and overall > 0) if decided else None,
        )
    )

    clv = sims[("continu", "flat")].summary["mean_clv"] if ("continu", "flat") in sims else np.nan
    min_clv = float(cfg["min_mean_clv"])
    out.append(
        Criterion(
            "CLV moyen positif",
            f"CLV moyen = {clv:+.2%}" if not np.isnan(clv) else "indisponible",
            f"> {min_clv:+.1%}",
            None if np.isnan(clv) else clv > min_clv,
        )
    )
    return out


def _predict(model_name, matches, settings, schedule, start, end, computed_at):
    forecaster = make_forecaster(model_name, matches, settings, schedule)
    pred = walk_forward(forecaster, matches, start, end, schedule, computed_at)
    return pred, forecaster.version


def run_backtest(
    engine: Engine,
    settings: Any,
    model_name: str,
    start: datetime,
    held_out_start: int,
    leagues: list[str],
    final_test: bool = False,
    computed_at: datetime | None = None,
) -> BacktestResult:
    schedule = Schedule.from_settings(settings.backtest)
    matches = load_matches(engine, leagues, with_stats=True)
    final_begin, final_end = season_bounds(held_out_start)
    end = final_end if final_test else final_begin
    if pd.Timestamp(start) >= pd.Timestamp(final_begin):
        raise ValueError("start must be before the held-out season")

    pred, version = _predict(model_name, matches, settings, schedule, start, end, computed_at)
    cal_cfg = settings.backtest["calibration"]
    if cal_cfg["enabled"]:
        pred = calibrate_by_season(
            pred, int(cal_cfg["min_predictions"]), cal_cfg.get("method", "logistic")
        )
    else:
        pred = calibrate_by_season(pred, min_predictions=10**12)  # cal_* stay missing
    pred = add_used_probabilities(_with_markets(pred, engine, settings))

    held = season_label(held_out_start)
    is_final = pred["season"] == held
    valid, final = pred[~is_final].reset_index(drop=True), pred[is_final].reset_index(drop=True)
    seasons = sorted(valid["season"].unique(), key=season_start)

    rows = []
    for season in seasons:
        rows += score_table(valid[valid["season"] == season], season)
    rows += score_table(valid, "validation")
    scores = pd.DataFrame(rows)
    bins_by_season = season_bins(pred, version)  # earlier seasons only: no leak
    sims = _simulations(valid, settings, seasons, True, bins_by_season)
    criteria = go_live_criteria(scores, sims, seasons, settings.backtest["go_live_criteria"])
    calibration_n = {
        s: {m: int(valid.loc[valid["season"] == s, f"cal_{m}_n"].max()) for m in MARKETS}
        for s in seasons
    }

    result = BacktestResult(
        model=model_name,
        model_version=version,
        start=start,
        validation_seasons=seasons,
        final_test_season=held,
        pred=valid,
        scores=scores,
        sims=sims,
        criteria=criteria,
        calibration_n=calibration_n,
        bins=bins_from_predictions(
            valid, version, {"model": model_name, "seasons": seasons,
                             "probabilities": "model_used (calibrées si disponibles)"},
        ),
    )  # fmt: skip
    if final_test:
        result.final_pred = final
        result.final_scores = pd.DataFrame(score_table(final, held)) if len(final) else None
        result.final_sims = _simulations(final, settings, [held], False, bins_by_season)
        result.calibration_n[held] = {
            m: int(final[f"cal_{m}_n"].max()) if len(final) else 0 for m in MARKETS
        }
    return result
