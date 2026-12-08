"""Tune Dixon-Coles per league: target (goals / goals_sot), sot_weight and xi.

Usage:
    python -m src.backtest.tune_dixon_coles [--leagues E0 F1 ...]

Protocol (fixed before looking at the results):
- every configuration is run with the walk-forward of the backtest (refit at
  each odds snapshot, as_of = snapshot), raw model probabilities;
- the choice is made on the tuning seasons (models.dixon_coles.tuning_seasons,
  2021/22 to 2023/24) by log loss 1X2 + log loss over/under 2.5;
- the next validation season (2024/25) is reported as an out-of-sample check
  and is never used for the choice; the held-out final-test season is never
  computed here.
Leagues are independent fits, so each (league, configuration) runs in its own
process (about 1 to 2 minutes each). Each result is appended to
reports/dixon_coles_tuning.csv as soon as it is computed; a new run skips the
configurations already in that file (--restart to start from scratch).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.metrics import log_loss
from src.backtest.walk_forward import (
    DixonColesForecaster,
    Schedule,
    season_bounds,
    walk_forward,
)
from src.collect.football_data import season_start_for
from src.config import PROJECT_ROOT, load_settings
from src.db import get_engine
from src.features.data import load_matches, season_start
from src.models.dixon_coles import DixonColesParams

_MATCHES: pd.DataFrame | None = None  # set in each worker by _init


def configurations(grid: dict) -> list[dict]:
    """Grid from settings: goals x xi, and goals_sot x sot_weight x xi."""
    configs = [{"target": "goals", "xi": xi, "sot_weight": 0.0} for xi in grid["xi"]]
    configs += [
        {"target": "goals_sot", "xi": xi, "sot_weight": w}
        for w, xi in itertools.product(grid["sot_weight"], grid["xi"])
    ]
    return configs


def outcomes(pred: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h, a = pred["home_goals"].astype(float), pred["away_goals"].astype(float)
    y1x2 = np.select([h > a, h == a], [0, 1], 2)
    you = np.where(h + a > 2.5, 0, 1)
    return y1x2, you


def score(pred: pd.DataFrame) -> dict[str, float]:
    pred = pred[pred["home_goals"].notna() & pred["p_home"].notna()]
    y1x2, you = outcomes(pred)
    ll_1x2 = log_loss(pred[["p_home", "p_draw", "p_away"]].to_numpy(float), y1x2)
    ll_ou = log_loss(pred[["p_over25", "p_under25"]].to_numpy(float), you)
    return {"n": len(pred), "ll_1x2": ll_1x2, "ll_ou25": ll_ou}


def _init(matches: pd.DataFrame) -> None:
    global _MATCHES
    _MATCHES = matches


def run_one(job: tuple) -> list[dict]:
    league, config, base, schedule, start, end, seasons = job
    matches = _MATCHES[_MATCHES["league"] == league]
    params = replace(base, **config)
    model = DixonColesForecaster(matches, params, "tuning")
    pred = walk_forward(model, matches, start, end, schedule, datetime.now(UTC))
    rows = []
    for label, chosen in seasons.items():
        part = pred[pred["season"].isin(chosen)]
        if len(part):
            rows.append({"league": league, **config, "seasons": label, **score(part)})
    return rows


def choose(table: pd.DataFrame) -> pd.DataFrame:
    """Best configuration per league on the tuning seasons, with its check score."""
    tune = table[table["seasons"] == "tuning"].copy()
    tune["total"] = tune["ll_1x2"] + tune["ll_ou25"]
    keys = ["league", "target", "xi", "sot_weight"]
    best = tune.loc[tune.groupby("league")["total"].idxmin(), keys]
    check = table[table["seasons"] == "check"]
    return best.merge(check, on=keys, how="left")


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Réglage de Dixon-Coles par championnat")
    parser.add_argument("--leagues", nargs="+", default=settings.history_leagues)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--db-url")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--restart", action="store_true", help="ignore earlier results")
    args = parser.parse_args(argv)

    dc = settings.models["dixon_coles"]
    tuning = [str(s) for s in dc["tuning_seasons"]]
    check = str(dc["tuning_check_season"])
    held_out = season_start_for(datetime.now(settings.timezone).date()) - 1
    if max(season_start(s) for s in [*tuning, check]) >= held_out:
        raise SystemExit("Les saisons de réglage doivent précéder la saison du test final.")
    start, _ = season_bounds(min(season_start(s) for s in tuning))
    _, end = season_bounds(season_start(check))
    seasons = {"tuning": tuning, "check": [check]}

    matches = load_matches(get_engine(args.db_url), args.leagues, with_stats=True)
    base = DixonColesParams.from_settings(settings.models, settings.features)
    schedule = Schedule.from_settings(settings.backtest)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "dixon_coles_tuning.csv"
    if args.restart and path.exists():
        path.unlink()
    done = set()
    if path.exists():
        old = pd.read_csv(path)
        done = {tuple(r) for r in old[["league", "target", "xi", "sot_weight"]].to_numpy()}
    jobs = [
        (league, config, base, schedule, start, end, seasons)
        for league in args.leagues
        for config in configurations(dc["tuning_grid"])
        if (league, config["target"], config["xi"], config["sot_weight"]) not in done
    ]
    print(f"{len(jobs)} calculs à faire ({len(done)} déjà faits), {args.workers} processus...")
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(matches,)) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            part = pd.DataFrame(future.result())
            part.to_csv(path, mode="a", header=not path.exists(), index=False)
            print(
                f"  {i}/{len(jobs)} {part['league'].iloc[0]} {part['target'].iloc[0]}"
                f" xi={part['xi'].iloc[0]} w={part['sot_weight'].iloc[0]}",
                flush=True,
            )
    table = pd.read_csv(path)
    table = table[table["league"].isin(args.leagues)]

    ref = table[(table["target"] == "goals") & np.isclose(table["xi"], float(dc["xi"]))]
    best = choose(table)
    print(f"\nChoix sur {', '.join(tuning)} ; contrôle sur {check} (log loss, plus bas = mieux)")
    for _, b in best.iterrows():
        r = ref[(ref["league"] == b["league"]) & (ref["seasons"] == "check")].iloc[0]
        print(
            f"  {b['league']:<4} {b['target']:<10} xi={b['xi']:<7} w={b['sot_weight']:<5}"
            f" contrôle 1X2 {b['ll_1x2']:.4f} (actuel {r['ll_1x2']:.4f})"
            f"  OU2,5 {b['ll_ou25']:.4f} (actuel {r['ll_ou25']:.4f})"
        )
    print(f"\nDétail : {args.output / 'dixon_coles_tuning.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
