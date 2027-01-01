"""Walk-forward backtest of the cards models (src.models.cards).

    python -m src.backtest.cards_eval

Protocol (fixed on 13/12/2026, before any result), same frame as
src.backtest.corners_eval: top 5 leagues, every finished match with cards of
the role's seasons predicted at kick-off - 24 h, league model refitted daily at
00:00 UTC with only the cards known then; the final-test season is never read.

Yellow cards:
- Selection (2021/22, 2022/23), stage 1: dispersion {poisson, negbin, split} x
  xi {0.001, 0.002, 0.004}; chosen = lowest mean exact log score.
- Stage 2, one change at a time, each kept only if the exact log score AND the
  total log loss are lower than the current model's in EACH selection season:
  (a) league level re-estimated with xi_level in {0.005, 0.01, 0.02} (the best
  of the three by mean exact log score is the one tested); (b) closeness
  covariate (|Elo difference| / 400).
- Validation (2023/24, 2024/25), no tuning: final model against the
  league-only baseline (same settings, no team effects, no closeness). Team
  effects kept only if the exact log score AND the total log loss are lower in
  EACH validation season; otherwise the live display uses the baseline.
Red cards (rare: no dispersion, level or closeness option):
- Selection: Poisson, xi {0.001, 0.002, 0.004}, lowest mean exact log score.
- Validation: against the league-only baseline; team effects kept only if the
  exact log score AND the log loss of "at least one red card" are lower in
  EACH validation season.
Calibration of every market on the validation seasons (reports/cards/, read
by the dashboard); Serie B (I2) and Portugal (P1) checked for information.
No card prices in the history: nothing here measures value.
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

from src.backtest.corners_eval import LEAD, METRICS, by_season, compare, per_match, save_run
from src.backtest.goal_markets_check import verdict
from src.backtest.score_experiments import ROLES, check_seasons
from src.config import PROJECT_ROOT, Settings, load_settings
from src.db import get_engine
from src.features.data import load_matches
from src.models.cards import RED_COLUMNS, RED_MARKETS, YELLOW_COLUMNS, YELLOW_MARKETS, closeness
from src.models.corners import CornersParams
from src.models.goal_markets import calibration

OUT_DIR = PROJECT_ROOT / "reports" / "cards"
YELLOW_CALIBRATION = "calibration_cartons_jaunes.csv"
RED_CALIBRATION = "calibration_cartons_rouges.csv"
YELLOW_GRID = [(d, xi) for d in ("poisson", "negbin", "split") for xi in (0.001, 0.002, 0.004)]
XI_LEVELS = (0.005, 0.01, 0.02)
RED_XI = (0.001, 0.002, 0.004)
YELLOW_LINES = (2.5, 3.5, 4.5, 5.5, 6.5)
RED_LINES = (0.5,)  # ll_lines = log loss of "at least one red card"
INFO_LEAGUES = ("I2", "P1", "E1")


class Runner:
    def __init__(self, matches: pd.DataFrame, covariate: pd.Series, out: Path):
        self.matches, self.covariate, self.out = matches, covariate, out

    def run(self, leagues, seasons, params, columns, lines):
        meta, mats = walk(self.matches, leagues, seasons, params, columns, self.covariate)
        return meta, mats, per_match(meta, mats, columns, lines)


def walk(matches, leagues, seasons, params, columns, covariate):
    from src.backtest.corners_eval import walk_forward

    return walk_forward(matches, leagues, seasons, params, columns,
                        covariate if params.closeness else None)  # fmt: skip


def summary_row(label: str, params: CornersParams, table: pd.DataFrame, minutes: float) -> dict:
    seasons = by_season(table)
    return {"essai": label, "dispersion": params.dispersion, "xi": params.xi,
            "xi_level": params.xi_level, "closeness": params.closeness, "n": len(table),
            **{m: float(table[m].mean()) for m in METRICS},
            **{f"{m}_{s}": float(v) for m in ("ls_exact", "ll_total")
               for s, v in seasons[m].items()},
            "minutes": minutes}  # fmt: skip


def better_each_season(challenger: dict, current: dict, seasons: Sequence[str],
                       metrics: Sequence[str] = ("ls_exact", "ll_total")) -> bool:  # fmt: skip
    return all(challenger[f"{m}_{s}"] < current[f"{m}_{s}"] for m in metrics for s in seasons)


def calibrate(meta, mats, columns, markets, out: Path, name: str, header: str) -> pd.DataFrame:
    calib = calibration(mats, meta[columns[0]], meta[columns[1]], markets=markets)
    calib["verdict"] = calib.apply(verdict, axis=1)
    calib.to_csv(out / name, index=False)
    (out / (name + ".meta.txt")).write_text(header + "\n", encoding="utf-8")
    return calib


def information(runner: Runner, params, columns, markets, seasons) -> dict:
    info = {}
    for league in INFO_LEAGUES:
        meta, mats = walk(runner.matches, [league], seasons, params, columns, runner.covariate)
        if meta.empty:
            continue
        lc = calibration(mats, meta[columns[0]], meta[columns[1]], markets=markets)
        worst = lc.loc[lc["z"].abs().idxmax()]
        info[league] = {"n": len(meta), "conformes": int((lc["z"].abs() <= 2).sum()),
                        "issues": len(lc), "pire_issue": worst["cle"],
                        "pire_z": float(worst["z"])}  # fmt: skip
        print(f"  {league} (information) : {len(meta)} matchs, {info[league]['conformes']}/"
              f"{len(lc)} issues avec |z| <= 2, pire {worst['cle']} "
              f"z = {worst['z']:+.1f}")  # fmt: skip
    return info


def show(table: pd.DataFrame, fmt: str = "{:+.5f}") -> None:
    with pd.option_context("display.width", 220, "display.float_format", fmt.format):
        print(table.to_string(index=False))


def yellows(runner: Runner, base: CornersParams, leagues, settings: Settings) -> dict:
    sel, val = ROLES["selection"], ROLES["validation"]
    out = runner.out
    print("Cartons jaunes - sélection", ", ".join(sel))
    rows, best = [], None
    for dispersion, xi in YELLOW_GRID:
        params = replace(base, dispersion=dispersion, xi=xi)
        started = time.monotonic()
        _, _, table = runner.run(leagues, sel, params, YELLOW_COLUMNS, YELLOW_LINES)
        row = summary_row(f"1 {dispersion} xi={xi}", params,
                          table, (time.monotonic() - started) / 60)  # fmt: skip
        rows.append(row)
        print(f"  {row['essai']:22s} exact {row['ls_exact']:.4f} total {row['ll_total']:.4f} "
              f"({row['minutes']:.1f} min)")  # fmt: skip
        if best is None or row["ls_exact"] < best[1]["ls_exact"]:
            best = (params, row)
    current, current_row = best
    print(f"  étape 1 retenue : {current.dispersion}, xi = {current.xi}")

    level_rows = []
    for xl in XI_LEVELS:
        params = replace(current, xi_level=xl)
        started = time.monotonic()
        _, _, table = runner.run(leagues, sel, params, YELLOW_COLUMNS, YELLOW_LINES)
        level_rows.append((params, summary_row(f"2a xi_level={xl}", params, table,
                                               (time.monotonic() - started) / 60)))  # fmt: skip
        print(f"  {level_rows[-1][1]['essai']:22s} exact {level_rows[-1][1]['ls_exact']:.4f} "
              f"total {level_rows[-1][1]['ll_total']:.4f}")  # fmt: skip
    rows += [r for _, r in level_rows]
    cand, cand_row = min(level_rows, key=lambda x: x[1]["ls_exact"])
    keep_level = better_each_season(cand_row, current_row, sel)
    print(f"  niveau du championnat (xi_level = {cand.xi_level}) :",
          "RETENU" if keep_level else "non retenu")  # fmt: skip
    if keep_level:
        current, current_row = cand, cand_row

    params = replace(current, closeness=True)
    started = time.monotonic()
    _, _, table = runner.run(leagues, sel, params, YELLOW_COLUMNS, YELLOW_LINES)
    close_row = summary_row("2b match serré", params, table, (time.monotonic() - started) / 60)
    rows.append(close_row)
    keep_close = better_each_season(close_row, current_row, sel)
    print(f"  match serré (écart Elo) : exact {close_row['ls_exact']:.4f} total "
          f"{close_row['ll_total']:.4f} :", "RETENU" if keep_close else "non retenu")  # fmt: skip
    if keep_close:
        current, current_row = params, close_row
    pd.DataFrame(rows).to_csv(out / "selection_jaunes.csv", index=False)

    print("Cartons jaunes - validation", ", ".join(val))
    meta, mats, model_t = runner.run(leagues, val, current, YELLOW_COLUMNS, YELLOW_LINES)
    save_run("validation_jaunes_modele", meta, mats, out)
    baseline = replace(current, team_effects=False, closeness=False)
    bmeta, bmats, base_t = runner.run(leagues, val, baseline, YELLOW_COLUMNS, YELLOW_LINES)
    save_run("validation_jaunes_base", bmeta, bmats, out)
    comp = compare(model_t, base_t, settings)
    comp.to_csv(out / "validation_jaunes.csv", index=False)
    show(comp)
    keep = all(comp.loc[comp["mesure"] == m, f"ecart_{s}"].iloc[0] < 0
               for m in ("ls_exact", "ll_total") for s in val)  # fmt: skip
    print("  effets d'équipe :", "RETENUS" if keep else "NON retenus : moyenne du championnat")
    final = current if keep else baseline
    fmeta, fmats = (meta, mats) if keep else (bmeta, bmats)
    header = (f"Validation {', '.join(val)}, {len(fmeta)} matchs ({', '.join(leagues)}), prédits "
              f"24 h avant ; loi {final.dispersion}, xi {final.xi}, niveau "
              f"{final.xi_level or 'non'}, match serré {'oui' if final.closeness else 'non'}, "
              f"effets d'équipe {'oui' if final.team_effects else 'non'}.")  # fmt: skip
    calib = calibrate(fmeta, fmats, YELLOW_COLUMNS, YELLOW_MARKETS, out, YELLOW_CALIBRATION,
                      header)  # fmt: skip
    show(calib[["cle", "predit", "observe", "z", "pire_tranche", "log_loss",
                "log_loss_constante", "verdict"]], "{:.4f}")  # fmt: skip
    info = information(runner, final, YELLOW_COLUMNS, YELLOW_MARKETS, val)
    return {"stage1": asdict(best[0]), "level_kept": keep_level, "closeness_kept": keep_close,
            "team_effects_kept": keep, "final": asdict(final), "information": info}  # fmt: skip


def reds(runner: Runner, base: CornersParams, leagues, settings: Settings) -> dict:
    sel, val = ROLES["selection"], ROLES["validation"]
    out = runner.out
    base = replace(base, dispersion="poisson", max_corners=8)
    print("Cartons rouges - sélection", ", ".join(sel))
    rows = []
    for xi in RED_XI:
        params = replace(base, xi=xi)
        _, _, table = runner.run(leagues, sel, params, RED_COLUMNS, RED_LINES)
        rows.append((params, summary_row(f"xi={xi}", params, table, 0.0)))
        print(f"  xi={xi} exact {rows[-1][1]['ls_exact']:.4f} au moins un rouge "
              f"{rows[-1][1]['ll_lines']:.4f}")  # fmt: skip
    pd.DataFrame([r for _, r in rows]).to_csv(out / "selection_rouges.csv", index=False)
    chosen = min(rows, key=lambda x: x[1]["ls_exact"])[0]
    print("Cartons rouges - validation", ", ".join(val))
    meta, mats, model_t = runner.run(leagues, val, chosen, RED_COLUMNS, RED_LINES)
    baseline = replace(chosen, team_effects=False)
    bmeta, bmats, base_t = runner.run(leagues, val, baseline, RED_COLUMNS, RED_LINES)
    comp = compare(model_t, base_t, settings)
    comp.to_csv(out / "validation_rouges.csv", index=False)
    show(comp)
    keep = all(comp.loc[comp["mesure"] == m, f"ecart_{s}"].iloc[0] < 0
               for m in ("ls_exact", "ll_lines") for s in val)  # fmt: skip
    print("  effets d'équipe :", "RETENUS" if keep else "NON retenus : moyenne du championnat")
    final = chosen if keep else baseline
    fmeta, fmats = (meta, mats) if keep else (bmeta, bmats)
    header = (f"Validation {', '.join(val)}, {len(fmeta)} matchs ({', '.join(leagues)}), prédits "
              f"24 h avant ; Poisson, xi {final.xi}, effets d'équipe "
              f"{'oui' if final.team_effects else 'non'}.")  # fmt: skip
    calib = calibrate(fmeta, fmats, RED_COLUMNS, RED_MARKETS, out, RED_CALIBRATION, header)
    show(calib[["cle", "predit", "observe", "z", "log_loss", "log_loss_constante", "verdict"]],
         "{:.4f}")  # fmt: skip
    info = information(runner, final, RED_COLUMNS, RED_MARKETS, val)
    return {"team_effects_kept": keep, "final": asdict(final), "information": info}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest des modèles de cartons")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    settings = load_settings()
    today = datetime.now(UTC).date()
    for seasons in ROLES.values():
        check_seasons(seasons, today)
    leagues = settings.model_leagues
    used = list(leagues) + [lg for lg in INFO_LEAGUES if lg in settings.history_leagues]
    matches = load_matches(get_engine(), used, with_stats=True)
    as_of = {int(m): (k - LEAD).to_pydatetime()
             for m, k in zip(matches["match_id"], matches["kickoff_utc"], strict=True)}  # fmt: skip
    started = time.monotonic()
    covariate = closeness(matches, as_of, settings.features)
    print(f"Écart Elo calculé pour {len(covariate)} matchs ({time.monotonic() - started:.0f} s)")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(matches, covariate, out)
    base = CornersParams(result_delay_hours=float(settings.features["result_delay_hours"]),
                         max_corners=15)  # fmt: skip
    summary = {"date": datetime.now(UTC).isoformat(timespec="seconds"),
               "jaunes": yellows(runner, base, leagues, settings),
               "rouges": reds(runner, base, leagues, settings)}  # fmt: skip
    (out / "decision.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                       encoding="utf-8")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
