"""Walk-forward backtest of the first-half goal forecasts (src.models.half_time).

    python -m src.backtest.half_time_eval

Protocol (fixed on 22/12/2026, before any result; request validated by the
user the same day):
- Top 5 leagues; every match of the role's seasons with a half-time score is
  predicted at as_of = kick-off - 24 h, refitted at 00:00 UTC of the as_of day
  with only the results known then (rule 1). The final-test season is never
  read (the score-experiment runs E01 / E02 do not contain it, and
  check_seasons refuses it).
- Candidates (selection 2021/22, 2022/23):
    share, xi in {0.001, 0.002, 0.004}: expected goals of each side from the
      Dixon-Coles 0.2 matrices of run E01 (as they are), times the league's
      first-half share of each side, independent Poisson;
    count, xi in {0.001, 0.002, 0.004}: count model on first-half goals
      (Poisson, team effects, prior_sd 0.2, newcomer_prior_sd 0.3, not tuned).
  Scored on the matches predicted by every candidate. Chosen: the lowest mean
  exact first-half log score over both selection seasons.
- Validation (2023/24, 2024/25; run E02 for "share"), no tuning: the chosen
  candidate against the league-only baseline (count model, team_effects
  False, same xi), on the matches both predicted. The chosen method is kept
  only if the exact first-half log score AND the first-half total log loss
  are lower than the baseline's in EACH validation season; otherwise the live
  display uses the baseline. The 95 % block-bootstrap interval (league x
  football-data snapshot) of the pooled difference is reported.
- Calibration of every first-half market on the validation seasons (written
  for the dashboard). Serie B (I2) and Portugal (P1), also shown live, are
  checked for information only if the retained method is a count model (no
  Dixon-Coles backtest run exists for them).
- Information only, no decision: if "share" is retained, the same shares
  applied to the matrices anchored on Pinnacle (reports/scores/market_anchor,
  variant 1x2_ou25, validation), as the live display does after the first
  snapshot.
No first-half prices in the history: nothing here measures value against the
bookmakers.

Writes reports/half_time/ (selection.csv, validation.csv, decision.json,
calibration_mi_temps.csv, runs/).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.corners_eval import METRICS, by_season, compare, per_match, save_run, walk_forward
from src.backtest.goal_markets_check import verdict
from src.backtest.score_experiments import ROLES, check_seasons, load_run
from src.config import PROJECT_ROOT, load_settings
from src.db import get_engine
from src.features.data import load_matches
from src.models.goal_markets import calibration
from src.models.half_time import (
    HT_COLUMNS,
    HT_LINES,
    HT_MARKETS,
    HalfTimeParams,
    first_half_shares,
    share_forecast,
)

OUT_DIR = PROJECT_ROOT / "reports" / "half_time"
CALIBRATION_FILE = "calibration_mi_temps.csv"
DC_RUNS = {"selection": "E01_dixon_coles_selection", "validation": "E02_dixon_coles_validation"}
ANCHORED_RUN = PROJECT_ROOT / "reports" / "scores" / "market_anchor" / "1x2_ou25_validation"
GRID = [(method, xi) for method in ("share", "count") for xi in (0.001, 0.002, 0.004)]
INFO_LEAGUES = ("I2", "P1", "E1")
KEYS = ["match_id", "league", "season", "kickoff_utc"]
MAX_WORKERS = 3  # 4 cores on the user's PC: leave one free


def share_run(matches: pd.DataFrame, dc_meta: pd.DataFrame, dc_mats: np.ndarray,
              params: HalfTimeParams) -> tuple[pd.DataFrame, np.ndarray]:  # fmt: skip
    """ "share" method on stored full-match matrices (one per match of dc_meta,
    fitted at dc_meta.fit_at_utc): the shares are computed at that same time."""
    ht = matches.set_index("match_id")[list(HT_COLUMNS)]
    meta, mats = [], []
    for (league, fit_at), group in dc_meta.groupby(["league", "fit_at_utc"], sort=True):
        try:
            shares = first_half_shares(matches, str(league), fit_at, params)
        except ValueError:
            continue
        for k, r in zip(group.index, group.itertuples(), strict=True):
            if r.match_id not in ht.index or ht.loc[r.match_id].isna().any():
                continue
            _, _, m = share_forecast(dc_mats[k], shares, params.max_goals)
            mats.append(m)
            meta.append({"match_id": int(r.match_id), "league": league, "season": r.season,
                         "kickoff_utc": r.kickoff_utc,
                         HT_COLUMNS[0]: int(ht.loc[r.match_id, HT_COLUMNS[0]]),
                         HT_COLUMNS[1]: int(ht.loc[r.match_id, HT_COLUMNS[1]]),
                         "share_home": shares.home, "share_away": shares.away})  # fmt: skip
    return pd.DataFrame(meta), np.stack(mats)


def stored_run(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_csv(path.with_suffix(".csv"), parse_dates=["kickoff_utc", "fit_at_utc"])
    data = np.load(path.with_suffix(".npz"))
    if not np.array_equal(data["match_ids"], meta["match_id"].to_numpy()):
        raise ValueError(f"{path.name}: matrices and metadata do not match")
    return meta, data["matrices"]


def run_candidate(matches: pd.DataFrame, leagues: Sequence[str], role: str,
                  params: HalfTimeParams) -> tuple[pd.DataFrame, np.ndarray]:  # fmt: skip
    if params.method == "share":
        dc_meta, dc_mats = load_run(DC_RUNS[role])
        dc_meta = dc_meta[dc_meta["league"].isin(list(leagues))]
        return share_run(matches, dc_meta, dc_mats, params)
    return walk_forward(matches, leagues, ROLES[role], params.count_params(), HT_COLUMNS)


def _job(args) -> tuple[pd.DataFrame, np.ndarray, float]:
    matches, leagues, role, params = args
    started = time.monotonic()
    meta, mats = run_candidate(matches, leagues, role, params)
    return meta, mats, (time.monotonic() - started) / 60


def restrict(meta: pd.DataFrame, mats: np.ndarray, ids: set[int]):
    keep = meta["match_id"].isin(ids).to_numpy()
    return meta[keep].reset_index(drop=True), mats[keep]


def scores(meta: pd.DataFrame, mats: np.ndarray) -> pd.DataFrame:
    return per_match(meta, mats, HT_COLUMNS, HT_LINES)


def name_of(p: HalfTimeParams) -> str:
    return f"{p.method}_xi{p.xi:.3f}" + ("" if p.team_effects else "_ligue")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest des buts de la première mi-temps")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    settings = load_settings()
    today = datetime.now(UTC).date()
    for seasons in ROLES.values():
        check_seasons(seasons, today)
    leagues = settings.model_leagues
    matches = load_matches(get_engine(), settings.history_leagues, with_stats=True)
    base = HalfTimeParams(result_delay_hours=float(settings.features["result_delay_hours"]))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    print("Sélection", ", ".join(ROLES["selection"]), "-", ", ".join(leagues))
    grid = [replace(base, method=m, xi=xi) for m, xi in GRID]
    with ProcessPoolExecutor(MAX_WORKERS) as pool:
        runs = list(pool.map(_job, [(matches, leagues, "selection", p) for p in grid]))
    common = set.intersection(*(set(meta["match_id"]) for meta, _, _ in runs))
    rows = []
    for params, (meta, mats, minutes) in zip(grid, runs, strict=True):
        save_run(f"selection_{name_of(params)}", meta, mats, out)
        table = scores(*restrict(meta, mats, common))
        seasons = by_season(table)
        rows.append({"methode": params.method, "xi": params.xi, "n": len(table),
                     **{m: float(table[m].mean()) for m in METRICS},
                     **{f"ls_exact_{s}": float(v) for s, v in seasons["ls_exact"].items()},
                     "minutes": minutes})  # fmt: skip
        r = rows[-1]
        print(f"  {params.method:5s} xi={params.xi:.3f} n={r['n']} exact {r['ls_exact']:.4f} "
              f"total {r['ll_total']:.4f} lignes {r['ll_lines']:.4f} 1N2 {r['ll_more']:.4f} "
              f"({minutes:.1f} min)")  # fmt: skip
    table = pd.DataFrame(rows)
    table.to_csv(out / "selection.csv", index=False)
    best = table.sort_values("ls_exact").iloc[0]
    chosen = replace(base, method=str(best["methode"]), xi=float(best["xi"]))
    print(f"Retenu en sélection : {chosen.method}, xi = {chosen.xi}")

    print("Validation", ", ".join(ROLES["validation"]))
    baseline = replace(chosen, method="count", team_effects=False)
    with ProcessPoolExecutor(2) as pool:
        (meta, mats, _), (bmeta, bmats, _) = pool.map(
            _job, [(matches, leagues, "validation", p) for p in (chosen, baseline)]
        )
    both = set(meta["match_id"]) & set(bmeta["match_id"])
    meta, mats = restrict(meta, mats, both)
    bmeta, bmats = restrict(bmeta, bmats, both)
    save_run(f"validation_{name_of(chosen)}", meta, mats, out)
    save_run(f"validation_{name_of(baseline)}", bmeta, bmats, out)
    model_t, base_t = scores(meta, mats), scores(bmeta, bmats)
    comp = compare(model_t, base_t, settings)
    comp.to_csv(out / "validation.csv", index=False)
    seasons = ROLES["validation"]
    keep = all(comp.loc[comp["mesure"] == m, f"ecart_{s}"].iloc[0] < 0
               for m in ("ls_exact", "ll_total") for s in seasons)  # fmt: skip
    with pd.option_context("display.width", 200, "display.float_format", "{:+.5f}".format):
        print(comp.to_string(index=False))
    print("Méthode", chosen.method, "RETENUE" if keep else "NON retenue : moyenne du championnat")
    per_season = pd.concat({"modele": by_season(model_t), "ligue": by_season(base_t)}, axis=1)
    per_season.to_csv(out / "validation_par_saison.csv")

    final = chosen if keep else baseline
    fmeta, fmats = (meta, mats) if keep else (bmeta, bmats)
    calib = calibration(fmats, fmeta[HT_COLUMNS[0]], fmeta[HT_COLUMNS[1]], markets=HT_MARKETS)
    calib["verdict"] = calib.apply(verdict, axis=1)
    calib.to_csv(out / CALIBRATION_FILE, index=False)
    (out / (CALIBRATION_FILE + ".meta.txt")).write_text(
        f"Validation {', '.join(seasons)}, {len(fmeta)} matchs ({', '.join(leagues)}), prédits "
        f"24 h avant ; méthode {final.method}, xi {final.xi}"
        + ("" if final.method == "share" else
           f", effets d'équipe {'oui' if final.team_effects else 'non'}") + ".\n",
        encoding="utf-8")  # fmt: skip
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(calib[["cle", "predit", "observe", "z", "pire_tranche", "log_loss",
                     "log_loss_constante", "verdict"]].to_string(index=False))  # fmt: skip

    info: dict[str, dict] = {}
    if final.method == "count":
        for league in INFO_LEAGUES:
            lmeta, lmats = run_candidate(matches, [league], "validation", final)
            if lmeta.empty:
                continue
            lc = calibration(lmats, lmeta[HT_COLUMNS[0]], lmeta[HT_COLUMNS[1]],
                             markets=HT_MARKETS)  # fmt: skip
            worst = lc.loc[lc["z"].abs().idxmax()]
            info[league] = {"n": len(lmeta), "conformes": int((lc["z"].abs() <= 2).sum()),
                            "issues": len(lc), "pire_z": float(worst["z"]),
                            "issue": str(worst["cle"])}  # fmt: skip
            print(
                f"{league} (information) : {len(lmeta)} matchs, {info[league]['conformes']}/"
                f"{len(lc)} issues avec |z| <= 2, pire {worst['cle']} z = {worst['z']:+.1f}"
            )
    anchored = None
    if final.method == "share" and ANCHORED_RUN.with_suffix(".npz").exists():
        ameta, amats = stored_run(ANCHORED_RUN)
        ameta = ameta[ameta["league"].isin(list(leagues))]
        hmeta, hmats = share_run(matches, ameta, amats, final)
        hmeta, hmats = restrict(hmeta, hmats, set(meta["match_id"]))
        at = scores(hmeta, hmats)
        merged = at.merge(model_t, on=KEYS, suffixes=("", "_dc"))
        anchored = {m: float((merged[m] - merged[f"{m}_dc"]).mean()) for m in METRICS}
        anchored["n"] = len(merged)
        print("Information, parts appliquées aux matrices ancrées sur Pinnacle "
              "(ancré - Dixon-Coles, < 0 = mieux) : "
              + ", ".join(f"{m} {anchored[m]:+.4f}" for m in METRICS))  # fmt: skip
    summary = {"date": datetime.now(UTC).isoformat(timespec="seconds"),
               "chosen": asdict(chosen), "method_kept": keep, "final": asdict(final),
               "validation": comp.to_dict(orient="records"),
               "information_leagues": info, "information_anchored": anchored}  # fmt: skip
    (out / "decision.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                  default=str), encoding="utf-8")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
