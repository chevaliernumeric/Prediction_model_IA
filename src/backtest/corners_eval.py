"""Walk-forward backtest of the corners model (src/models/corners.py).

    python -m src.backtest.corners_eval

Protocol (fixed on 09/12/2026, before any result):
- top 5 leagues; every finished match with corners of the role's seasons is
  predicted at as_of = kick-off - 24 h, the league model refitted at 00:00 UTC
  of the as_of day with only the corners known then (rule 1). The final-test
  season (held_out_start) is never predicted.
- Selection (2021/22, 2022/23): grid dispersion {poisson, negbin, split} x
  xi {0.001, 0.002, 0.004} (prior_sd 0.2 and newcomer_prior_sd 0.3 not tuned).
  Chosen: the lowest mean exact log score -log P(home corners, away corners)
  over both selection seasons.
- Validation (2023/24, 2024/25), no tuning: the chosen model against the
  league-only baseline (same settings, team_effects=False). Team effects are
  kept only if the exact log score AND the total-corners log loss are lower
  than the baseline's in EACH validation season; otherwise the live display
  uses the baseline. The 95 % block-bootstrap interval (league x matchday) of
  the pooled difference is reported.
- Calibration of every corner market (src.models.corner_markets) on the
  validation seasons, written for the dashboard; Serie B (I2) and Portugal
  (P1), also shown live, are checked the same way for information.
Corner prices: none in the history, so nothing here measures value against the
bookmakers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.goal_markets_check import verdict
from src.backtest.score_experiments import ROLES, blocks_for, check_seasons, fit_times
from src.backtest.score_metrics import block_bootstrap
from src.config import PROJECT_ROOT, Settings, load_settings
from src.db import get_engine
from src.features.data import load_matches
from src.models.corner_markets import CORNER_MARKETS, total_distribution
from src.models.corners import CORNER_COLUMNS, CornersParams, CountModel
from src.models.goal_markets import calibration

OUT_DIR = PROJECT_ROOT / "reports" / "corners"
CALIBRATION_FILE = "calibration_corners.csv"
GRID = [(d, xi) for d in ("poisson", "negbin", "split") for xi in (0.001, 0.002, 0.004)]
LEAD = timedelta(hours=24)
LINES = (8.5, 9.5, 10.5, 11.5)
EPS = 1e-15


def walk_forward(matches: pd.DataFrame, leagues: Sequence[str], seasons: Sequence[str],
                 params: CornersParams, columns: tuple[str, str] = CORNER_COLUMNS,
                 covariate: pd.Series | None = None
                 ) -> tuple[pd.DataFrame, np.ndarray]:  # fmt: skip
    """Every match of `seasons` with both counts, predicted 24 h before with
    the league model refitted daily. covariate: closeness of every match at
    its own kick-off - 24 h (needed if params.closeness)."""
    home_col, away_col = columns
    meta, mats = [], []
    for league in leagues:
        targets = matches[
            (matches["league"] == league) & matches["season"].isin(list(seasons))
            & matches[home_col].notna() & matches[away_col].notna()
        ].sort_values(["kickoff_utc", "match_id"])  # fmt: skip
        if targets.empty:
            continue
        targets = targets.assign(as_of_utc=targets["kickoff_utc"] - LEAD)
        targets["fit_at_utc"] = fit_times(targets["as_of_utc"], "daily")
        model = CountModel(matches, league, params, columns, covariate)
        for fit_at, group in targets.groupby("fit_at_utc", sort=True):
            try:
                model.fit(fit_at.to_pydatetime())
            except ValueError:
                continue  # not enough history: no prediction rather than a guess
            for r in group.itertuples():
                g = float(covariate.get(int(r.match_id))) if params.closeness else None
                try:
                    mats.append(model.predict_matrix(int(r.home_team_id), int(r.away_team_id),
                                                     g))  # fmt: skip
                except KeyError:
                    continue
                meta.append({"match_id": int(r.match_id), "league": league,
                             "season": r.season, "kickoff_utc": r.kickoff_utc,
                             home_col: int(getattr(r, home_col)),
                             away_col: int(getattr(r, away_col)),
                             **model.diagnostics()})  # fmt: skip
    if not mats:
        return pd.DataFrame(meta), np.zeros((0, 1, 1))
    return pd.DataFrame(meta), np.stack(mats)


def per_match(meta: pd.DataFrame, mats: np.ndarray, columns: tuple[str, str] = CORNER_COLUMNS,
              lines: Sequence[float] = LINES) -> pd.DataFrame:  # fmt: skip
    """Per match: exact log score, total log loss, mean log loss of the total
    over / under `lines`, log loss of which side gets more."""
    g = mats.shape[1]
    h = np.minimum(meta[columns[0]].to_numpy(int), g - 1)
    a = np.minimum(meta[columns[1]].to_numpy(int), g - 1)
    rows = np.arange(len(meta))
    totals = np.stack([total_distribution(m) for m in mats])
    t = h + a
    out = meta[["match_id", "league", "season", "kickoff_utc"]].reset_index(drop=True).copy()
    out["ls_exact"] = -np.log(np.clip(mats[rows, h, a], EPS, None))
    out["ll_total"] = -np.log(np.clip(totals[rows, t], EPS, None))
    losses = []
    for x in lines:
        p = np.clip(totals[:, int(x) + 1 :].sum(axis=1), EPS, 1 - EPS)
        losses.append(-np.where(t > x, np.log(p), np.log(1 - p)))
    out["ll_lines"] = np.mean(losses, axis=0)
    i, j = np.indices(mats.shape[1:])
    p3 = np.column_stack([mats[:, i > j].sum(1), mats[:, i == j].sum(1), mats[:, i < j].sum(1)])
    res = np.where(h > a, 0, np.where(h == a, 1, 2))
    out["ll_more"] = -np.log(np.clip(p3[rows, res], EPS, None))
    return out


METRICS = ("ls_exact", "ll_total", "ll_lines", "ll_more")


def by_season(table: pd.DataFrame) -> pd.DataFrame:
    return table.groupby("season")[list(METRICS)].mean()


def compare(model: pd.DataFrame, base: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Model minus baseline per season and pooled (negative = model better)."""
    merged = model.merge(base, on=["match_id", "league", "season", "kickoff_utc"],
                         suffixes=("", "_base"))  # fmt: skip
    rows = []
    blocks = blocks_for(merged, settings)
    for metric in METRICS:
        diff = (merged[metric] - merged[f"{metric}_base"]).to_numpy()
        mean, low, high = block_bootstrap(diff, blocks)
        row = {"mesure": metric, "ecart_total": mean, "ic_bas": low, "ic_haut": high}
        for season, sel in merged.groupby("season").groups.items():
            row[f"ecart_{season}"] = float(diff[merged.index.get_indexer(sel)].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def save_run(name: str, meta: pd.DataFrame, mats: np.ndarray, out_dir: Path) -> None:
    runs = out_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(runs / f"{name}.npz", matrices=mats.astype(np.float32))
    meta.to_csv(runs / f"{name}.csv", index=False)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest du modèle de corners")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    settings = load_settings()
    today = datetime.now(UTC).date()
    for seasons in ROLES.values():
        check_seasons(seasons, today)
    leagues = settings.model_leagues
    matches = load_matches(get_engine(), settings.history_leagues, with_stats=True)
    base = CornersParams(result_delay_hours=float(settings.features["result_delay_hours"]))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    print("Sélection", ", ".join(ROLES["selection"]), "-", ", ".join(leagues))
    grid_rows = []
    for dispersion, xi in GRID:
        params = replace(base, dispersion=dispersion, xi=xi)
        started = time.monotonic()
        meta, mats = walk_forward(matches, leagues, ROLES["selection"], params)
        table = per_match(meta, mats)
        seasons = by_season(table)
        row = {"dispersion": dispersion, "xi": xi, "n": len(table),
               **{m: float(table[m].mean()) for m in METRICS},
               **{f"ls_exact_{s}": float(v) for s, v in seasons["ls_exact"].items()},
               "minutes": (time.monotonic() - started) / 60}  # fmt: skip
        grid_rows.append(row)
        print(f"  {dispersion:7s} xi={xi:.3f} n={len(table)} exact {row['ls_exact']:.4f} "
              f"total {row['ll_total']:.4f} lignes {row['ll_lines']:.4f} "
              f"({row['minutes']:.1f} min)")  # fmt: skip
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(out / "selection.csv", index=False)
    best = grid.sort_values("ls_exact").iloc[0]
    chosen = replace(base, dispersion=str(best["dispersion"]), xi=float(best["xi"]))
    print(f"Retenu en sélection : {chosen.dispersion}, xi = {chosen.xi}")

    print("Validation", ", ".join(ROLES["validation"]))
    meta, mats = walk_forward(matches, leagues, ROLES["validation"], chosen)
    save_run("validation_model", meta, mats, out)
    model_t = per_match(meta, mats)
    bmeta, bmats = walk_forward(matches, leagues, ROLES["validation"],
                                replace(chosen, team_effects=False))  # fmt: skip
    save_run("validation_baseline", bmeta, bmats, out)
    base_t = per_match(bmeta, bmats)
    comp = compare(model_t, base_t, settings)
    comp.to_csv(out / "validation.csv", index=False)
    seasons = ROLES["validation"]
    keep = all(comp.loc[comp["mesure"] == m, f"ecart_{s}"].iloc[0] < 0
               for m in ("ls_exact", "ll_total") for s in seasons)  # fmt: skip
    with pd.option_context("display.width", 200, "display.float_format", "{:+.5f}".format):
        print(comp.to_string(index=False))
    print("Effets d'équipe", "RETENUS" if keep else "NON retenus : moyenne du championnat")

    final = chosen if keep else replace(chosen, team_effects=False)
    fmeta, fmats = (meta, mats) if keep else (bmeta, bmats)
    calib = calibration(fmats, fmeta["corners_home"], fmeta["corners_away"],
                        markets=CORNER_MARKETS)  # fmt: skip
    calib["verdict"] = calib.apply(verdict, axis=1)
    calib.to_csv(out / CALIBRATION_FILE, index=False)
    (out / (CALIBRATION_FILE + ".meta.txt")).write_text(
        f"Validation {', '.join(seasons)}, {len(fmeta)} matchs ({', '.join(leagues)}), prédits "
        f"24 h avant ; modèle {final.dispersion}, xi {final.xi}, effets d'équipe "
        f"{'oui' if final.team_effects else 'non'}.\n", encoding="utf-8")  # fmt: skip
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(calib[["cle", "predit", "observe", "z", "pire_tranche", "log_loss",
                     "log_loss_constante", "verdict"]].to_string(index=False))  # fmt: skip

    info = {}
    for league in ("I2", "P1", "E1"):
        lmeta, lmats = walk_forward(matches, [league], seasons, final)
        if lmeta.empty:
            continue
        lc = calibration(lmats, lmeta["corners_home"], lmeta["corners_away"],
                         markets=CORNER_MARKETS)  # fmt: skip
        worst = lc.loc[lc["z"].abs().idxmax()]
        info[league] = {"n": len(lmeta), "pire_z": float(worst["z"]), "issue": worst["cle"],
                        "conformes": int((lc["z"].abs() <= 2).sum()),
                        "issues": len(lc)}  # fmt: skip
        print(
            f"{league} (information) : {len(lmeta)} matchs, {info[league]['conformes']}/"
            f"{len(lc)} issues avec |z| <= 2, pire {worst['cle']} z = {worst['z']:+.1f}"
        )
    summary = {"date": datetime.now(UTC).isoformat(timespec="seconds"),
               "chosen": asdict(chosen), "team_effects_kept": keep,
               "final": asdict(final), "information": info}  # fmt: skip
    (out / "decision.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding="utf-8")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
