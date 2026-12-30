"""Backtest of corners-0.2: the expected total pulled towards the league level
(CornersParams.total_weight, src/models/corners.py), against corners-0.1.

    python -m src.backtest.corners_total_eval

Protocol (fixed on 30/12/2026 before any result, validated by the user):
- Why: live (113 matches, 09-30/12/2026), the per-match spread of the
  expected total of corners-0.1 carried no information (correlation +0.01
  with the actual total; total log loss not better than the league-only
  baseline) while "which side gets more" beat the baseline.
- Same walk-forward as src.backtest.corners_eval: top 5 leagues, every
  finished match with corners predicted at kick-off - 24 h, league model
  refitted at 00:00 UTC of the as_of day on the corners known then (rule 1);
  the final-test season is never predicted. Reference = corners-0.1 (settings
  models.corners, total_weight off); challengers = the same settings with
  total_weight w.
- Selection (2021/22, 2022/23): grid w in {0, 0.25, 0.5, 0.75}. A weight
  qualifies if its exact log score is not worse than the reference's in each
  selection season. Chosen: the qualifying weight with the lowest pooled
  total log loss. If none qualifies, or if the chosen one's pooled total log
  loss is not lower than the reference's: stop, corners-0.1 is kept and no
  validation is run.
- Validation (2023/24, 2024/25), no tuning: chosen weight against the
  reference. Retained (corners-0.2) only if the exact log score AND the total
  log loss are lower in EACH validation season AND the 95 % block-bootstrap
  interval (league x matchday) of the pooled total difference is entirely
  below 0. Otherwise corners-0.1 stays.
- Information only (no decision): log loss of the lines 8.5-11.5 and of
  "which side gets more", calibration of every corner market of the chosen
  model on the validation seasons. If retained, the dashboard calibration file
  (reports/corners/calibration_corners.csv) is rewritten for corners-0.2.
Outputs: reports/corners/total_weight/. No corner prices in the history:
nothing here measures value against the bookmakers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.backtest.corners_eval import (
    CALIBRATION_FILE,
    METRICS,
    OUT_DIR,
    by_season,
    compare,
    per_match,
    save_run,
    walk_forward,
)
from src.backtest.goal_markets_check import verdict
from src.backtest.score_experiments import ROLES, check_seasons
from src.config import load_settings
from src.db import get_engine
from src.features.data import load_matches
from src.models.corner_markets import CORNER_MARKETS
from src.models.corners import CornersParams
from src.models.goal_markets import calibration

WEIGHTS = (0.0, 0.25, 0.5, 0.75)
TOTAL_DIR = OUT_DIR / "total_weight"
NEW_VERSION = "corners-0.2"


def season_row(table: pd.DataFrame, weight: float | None, minutes: float) -> dict:
    seasons = by_season(table)
    return {"total_weight": "aucun (corners-0.1)" if weight is None else weight,
            "n": len(table), **{m: float(table[m].mean()) for m in METRICS},
            **{f"{m}_{s}": float(v) for m in ("ls_exact", "ll_total")
               for s, v in seasons[m].items()},
            "minutes": minutes}  # fmt: skip


def choose_weight(grid: pd.DataFrame, reference: dict, seasons: Sequence[str]) -> float | None:
    """Selection rule of the protocol: None = stop, corners-0.1 kept."""
    ok = grid[[all(r[f"ls_exact_{s}"] <= reference[f"ls_exact_{s}"] for s in seasons)
               for r in grid.to_dict("records")]]  # fmt: skip
    if ok.empty:
        return None
    best = ok.sort_values("ll_total").iloc[0]
    if not best["ll_total"] < reference["ll_total"]:
        return None
    return float(best["total_weight"])


def retained(comp: pd.DataFrame, seasons: Sequence[str]) -> bool:
    """Validation rule of the protocol (comp: challenger minus reference)."""
    row = comp.set_index("mesure")
    better = all(row.loc[m, f"ecart_{s}"] < 0 for m in ("ls_exact", "ll_total") for s in seasons)
    return bool(better and row.loc["ll_total", "ic_haut"] < 0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest de corners-0.2 (total ramené)")
    parser.add_argument("--out", type=Path, default=TOTAL_DIR)
    args = parser.parse_args(argv)
    settings = load_settings()
    today = datetime.now(UTC).date()
    for seasons in ROLES.values():
        check_seasons(seasons, today)
    leagues = settings.model_leagues
    matches = load_matches(get_engine(), settings.history_leagues, with_stats=True)
    reference = CornersParams.from_settings(settings.models, settings.features)
    if reference.total_weight is not None:
        raise ValueError("models.corners already has a total_weight: reference must be 0.1")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    sel = ROLES["selection"]
    print("Sélection", ", ".join(sel), "-", ", ".join(leagues))
    rows = []
    for weight in (None, *WEIGHTS):
        started = time.monotonic()
        meta, mats = walk_forward(matches, leagues, sel, replace(reference, total_weight=weight))
        row = season_row(per_match(meta, mats), weight, (time.monotonic() - started) / 60)
        rows.append(row)
        print(f"  poids {row['total_weight']!s:20s} n={row['n']} exact {row['ls_exact']:.4f} "
              f"total {row['ll_total']:.4f} lignes {row['ll_lines']:.4f} "
              f"plus de corners {row['ll_more']:.4f} ({row['minutes']:.1f} min)")  # fmt: skip
    ref_row, grid = rows[0], pd.DataFrame(rows[1:])
    pd.DataFrame(rows).to_csv(out / "selection.csv", index=False)
    weight = choose_weight(grid, ref_row, sel)
    summary = {"date": datetime.now(UTC).isoformat(timespec="seconds"),
               "reference": asdict(reference), "weights": list(WEIGHTS),
               "chosen_weight": weight}  # fmt: skip
    if weight is None:
        print("Aucun poids retenu en sélection : corners-0.1 gardé, pas de validation.")
        summary["retained"] = False
        (out / "decision.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                           encoding="utf-8")  # fmt: skip
        return 0
    print(f"Retenu en sélection : total_weight = {weight}")

    val = ROLES["validation"]
    print("Validation", ", ".join(val))
    chosen = replace(reference, total_weight=weight)
    rmeta, rmats = walk_forward(matches, leagues, val, reference)
    save_run("validation_reference", rmeta, rmats, out)
    cmeta, cmats = walk_forward(matches, leagues, val, chosen)
    save_run("validation_challenger", cmeta, cmats, out)
    comp = compare(per_match(cmeta, cmats), per_match(rmeta, rmats), settings)
    comp.to_csv(out / "validation.csv", index=False)
    keep = retained(comp, val)
    with pd.option_context("display.width", 200, "display.float_format", "{:+.5f}".format):
        print(comp.to_string(index=False))
    print(f"{NEW_VERSION} (total_weight = {weight})", "RETENU" if keep else
          "NON retenu : corners-0.1 gardé")  # fmt: skip

    calib = calibration(cmats, cmeta["corners_home"], cmeta["corners_away"],
                        markets=CORNER_MARKETS)  # fmt: skip
    calib["verdict"] = calib.apply(verdict, axis=1)
    calib.to_csv(out / "calibration_challenger.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(calib[["cle", "predit", "observe", "z", "log_loss", "log_loss_constante",
                     "verdict"]].to_string(index=False))  # fmt: skip
    if keep:  # the dashboard shows the calibration of the live model
        calib.to_csv(OUT_DIR / CALIBRATION_FILE, index=False)
        (OUT_DIR / (CALIBRATION_FILE + ".meta.txt")).write_text(
            f"Validation {', '.join(val)}, {len(cmeta)} matchs ({', '.join(leagues)}), prédits "
            f"24 h avant ; modèle {NEW_VERSION} : {chosen.dispersion}, xi {chosen.xi}, effets "
            f"d'équipe oui, total ramené vers la moyenne du championnat (poids {weight}).\n",
            encoding="utf-8")  # fmt: skip
    summary.update({"retained": keep, "chosen": asdict(chosen),
                    "validation": comp.to_dict("records")})  # fmt: skip
    (out / "decision.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding="utf-8")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
