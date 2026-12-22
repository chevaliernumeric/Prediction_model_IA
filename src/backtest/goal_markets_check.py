"""Reliability of every goal market of Dixon-Coles on past matches.

    python -m src.backtest.goal_markets_check [--run E02_dixon_coles_validation]

Reads the score matrices of an existing walk-forward run of the score
experiments (default: the latest Dixon-Coles validation run, 2023/24 and
2024/25, as_of = kick-off - 24 h; the final-test season is never read) and
compares, per market of src.models.goal_markets, the mean predicted
probability with the observed frequency.

Verdict (fixed before looking at the results, 09/12/2026):
- "conforme": |z| <= 2 and no probability bin (>= 100 matches) off by more
  than 5 points;
- otherwise "écart moyen" (|z| > 2) and/or "écart dans une tranche";
- "pas mieux qu'une fréquence fixe" is added when the model's log loss is not
  below that of a constant equal to the observed frequency.
Calibration only: there are no historical prices for most of these markets,
so nothing here says the model beats the bookmakers.

Writes reports/scores/calibration_marches.csv (+ .meta.txt), read by the
dashboard.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.backtest.score_experiments import REPORTS, RUNS_DIR, load_run, read_log
from src.dashboard.forecasts import CALIBRATION_FILE, META_SUFFIX
from src.models.goal_markets import calibration

MAX_Z = 2.0
MAX_BIN_GAP = 0.05


def verdict(row: pd.Series) -> str:
    parts = []
    if abs(row["z"]) > MAX_Z:
        parts.append("écart moyen")
    if row["pire_tranche"] > MAX_BIN_GAP:
        parts.append("écart dans une tranche")
    text = " + ".join(parts) if parts else "conforme"
    if row["log_loss"] >= row["log_loss_constante"]:
        text += " · pas mieux qu'une fréquence fixe"
    return text


def check_run(meta: pd.DataFrame, mats) -> pd.DataFrame:
    table = calibration(mats, meta["home_goals"], meta["away_goals"])
    for season in sorted(meta["season"].unique()):
        sel = (meta["season"] == season).to_numpy()
        part = calibration(mats[sel], meta.loc[sel, "home_goals"], meta.loc[sel, "away_goals"])
        table[f"ecart_{season}"] = part["ecart"].to_numpy()
    table["verdict"] = table.apply(verdict, axis=1)
    return table


def default_run() -> str:
    log = read_log()
    ref = log[(log["model"] == "dixon_coles") & (log["role"] == "validation")]
    if ref.empty:
        raise SystemExit("Aucun passage de validation Dixon-Coles dans reports/experiments.csv")
    return str(ref.iloc[-1]["experiment_id"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fiabilité de toutes les issues de buts")
    parser.add_argument("--run", default=None, help="identifiant du passage (reports/experiments)")
    parser.add_argument("--out", type=Path, default=REPORTS / "scores" / CALIBRATION_FILE)
    args = parser.parse_args(argv)
    run = args.run or default_run()
    meta, mats = load_run(run, RUNS_DIR)
    table = check_run(meta, mats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    seasons = ", ".join(sorted(meta["season"].unique()))
    leagues = ", ".join(sorted(meta["league"].unique()))
    header = (f"Passage {run} : {len(meta)} matchs ({leagues}), saisons {seasons}, prédits "
              f"24 h avant le coup d'envoi. Conforme = |z| <= {MAX_Z:.0f} et aucune tranche "
              f"à plus de {100 * MAX_BIN_GAP:.0f} points.")  # fmt: skip
    args.out.with_name(args.out.name + META_SUFFIX).write_text(header + "\n", encoding="utf-8")
    print(header)
    cols = ["cle", "predit", "observe", "z", "pire_tranche", "log_loss", "log_loss_constante",
            *[c for c in table.columns if c.startswith("ecart_")], "verdict"]  # fmt: skip
    with pd.option_context("display.width", 200, "display.max_rows", 100,
                           "display.float_format", "{:.4f}".format):  # fmt: skip
        print(table[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
