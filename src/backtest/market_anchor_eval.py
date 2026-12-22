"""Backtest of the score matrix anchored on Pinnacle (src.models.market_anchor).

    python -m src.backtest.market_anchor_eval

Protocol (fixed on 16/12/2026 before any result, option A validated by the
user the same day):
- Reference: Dixon-Coles 0.2 of the score experiments, runs E01 (selection,
  2021/22-2022/23) and E02 (validation, 2023/24-2024/25), top 5, as_of =
  kick-off - 24 h. Their matrices and per-match rho are reused as they are.
- Challengers: the same rho, the two expected goals chosen so that the matrix
  reproduces Pinnacle's football-data pre-match prices (PS 1X2 and P>2.5 /
  P<2.5, stored as bookmaker PS, margin removed). These prices are taken
  before the kick-off (Tuesday / Friday snapshot): no leak.
    A "1x2_ou25": 1X2 + +/-2,5 (live: top 5, first snapshot H - 90 min);
    B "1x2": 1X2 only (live: Serie B, whose snapshots have no +/-2,5).
  A match without a Pinnacle 1X2 price keeps the Dixon-Coles matrix (what the
  live display does); A without +/-2,5 price uses the 1X2 alone.
- Added on 16/12/2026, before their results (The Odds API gives Pinnacle's
  main totals line only: 2,5 in 21 % of the live answers), the live fallback
  when Pinnacle has no 2,5 line: Pinnacle 1X2 + another source's +/-2,5
  (margin removed), for every match of the run (1X2 alone when it is missing):
    C "1x2_avg_ou25": football-data market average (Avg>2.5 / Avg<2.5);
    D "1x2_b365_ou25": a single soft bookmaker (B365), closer to the live
      average of only 1 or 2 bookmakers (1xBet, Marathonbet).
  Same rule; the fallback goes live only if C AND D are "retenu". Run with
  --variants 1x2_avg_ou25,1x2_b365_ou25 --out rapport_repli.txt.
- Decision rule = that of the score experiments (compare_runs, unchanged):
  selection gate (ls_exact AND ll_total better in each selection season),
  then on validation "retenu" if both are better in each season AND the 95 %
  block-bootstrap interval (league x football-data snapshot) is entirely < 0;
  "prometteur" without the intervals; otherwise "non retenu". Only a
  "retenu" variant goes live.
- Information only (no decision): 1X2 log loss of the model, the anchored
  matrix and Pinnacle itself; other measures; calibration of every goal
  market of the anchored matrix on validation.
The final-test season is never read (E01/E02 do not contain it).

Writes reports/scores/market_anchor/ (rapport.txt, matrices, calibration).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from src.backtest.score_experiments import (
    DECISION_METRICS,
    REPORTS,
    RUNS_DIR,
    compare_runs,
    load_run,
    measures,
    passes_gate,
    save_run,
)
from src.backtest.score_metrics import LABELS, LOSS_COLUMNS
from src.betting.implied import implied_probabilities
from src.config import load_settings
from src.db import Odds, get_engine
from src.models.goal_markets import calibration
from src.models.market_anchor import anchor_matrix, poisson_start

OUT_DIR = REPORTS / "scores" / "market_anchor"
RUNS = {"selection": "E01_dixon_coles_selection", "validation": "E02_dixon_coles_validation"}
VARIANTS = {  # key -> (French label, football-data source of the +/-2,5 or None)
    "1x2_ou25": ("1X2 + plus/moins 2,5", "PS"),
    "1x2": ("1X2 seul", None),
    "1x2_avg_ou25": ("1X2 Pinnacle + plus/moins 2,5 moyen du marché", "Avg"),
    "1x2_b365_ou25": ("1X2 Pinnacle + plus/moins 2,5 de Bet365", "B365"),
}
BOOKMAKER = "PS"  # Pinnacle in football-data
OU_SOURCES = ("PS", "Avg", "B365")


def load_prices(engine: Engine, match_ids: Sequence[int]) -> pd.DataFrame:
    """Pre-match probabilities (margin removed): Pinnacle home, draw, away and
    over_<source> for each +/-2,5 source (NaN when a price is missing: never
    guessed)."""
    query = select(Odds.match_id, Odds.bookmaker, Odds.market, Odds.selection, Odds.price).where(
        Odds.source == "football_data",
        Odds.bookmaker.in_(OU_SOURCES),
        Odds.is_closing.is_(False),
        Odds.market.in_(["1X2", "OU25"]),
        Odds.match_id.in_([int(m) for m in match_ids]),
    )
    with engine.connect() as conn:
        df = pd.DataFrame(
            conn.execute(query).all(),
            columns=["match_id", "bookmaker", "market", "selection", "price"],
        )
    wide = df.pivot_table(
        index="match_id",
        columns=["bookmaker", "market", "selection"],
        values="price",
        aggfunc="first",
    )
    out = pd.DataFrame(index=pd.Index(list(match_ids), name="match_id"))
    cols_1x2 = [(BOOKMAKER, "1X2", s) for s in ("H", "D", "A")]
    cols_ou = {b: [(b, "OU25", s) for s in ("OVER", "UNDER")] for b in OU_SOURCES}
    every = cols_1x2 + [c for cols in cols_ou.values() for c in cols]
    wide = wide.reindex(index=out.index, columns=pd.MultiIndex.from_tuples(every))
    p = implied_probabilities(wide[cols_1x2].to_numpy(float))
    out["home"], out["draw"], out["away"] = p[:, 0], p[:, 1], p[:, 2]
    for b, cols in cols_ou.items():
        out[f"over_{b}"] = implied_probabilities(wide[cols].to_numpy(float))[:, 0]
    return out


def anchored_matrices(
    meta: pd.DataFrame, mats: np.ndarray, prices: pd.DataFrame, variant: str
) -> tuple[np.ndarray, pd.DataFrame]:
    """One matrix per match of the run; per-match details (anchored or not)."""
    out = mats.copy()
    g = mats.shape[1] - 1
    rows = []
    for k, r in enumerate(meta.itertuples()):
        p = prices.loc[int(r.match_id)]
        q = p[["home", "draw", "away"]].to_numpy(float)
        if not np.all(np.isfinite(q)):
            rows.append(
                {
                    "match_id": r.match_id,
                    "anchored": False,
                    "with_ou": False,
                    "lambda_home": np.nan,
                    "lambda_away": np.nan,
                    "fit_loss": np.nan,
                }
            )
            continue
        source = VARIANTS[variant][1]
        value = float(p[f"over_{source}"]) if source else float("nan")
        over = value if np.isfinite(value) else None
        res = anchor_matrix(q, over, float(r.rho), g, poisson_start(q, over))
        out[k] = res.matrix
        rows.append(
            {
                "match_id": r.match_id,
                "anchored": True,
                "with_ou": over is not None,
                "lambda_home": res.lambda_home,
                "lambda_away": res.lambda_away,
                "fit_loss": res.loss,
            }
        )
    return out, pd.DataFrame(rows)


def log_loss_1x2(meta: pd.DataFrame, probs: np.ndarray) -> np.ndarray:
    hg, ag = meta["home_goals"].to_numpy(int), meta["away_goals"].to_numpy(int)
    y = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    return -np.log(np.clip(probs[np.arange(len(y)), y], 1e-15, None))


def p1x2(mats: np.ndarray) -> np.ndarray:
    g = mats.shape[1]
    i, j = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    return np.column_stack([mats[:, i > j].sum(1), mats[:, i == j].sum(1), mats[:, i < j].sum(1)])


def _fmt(x: float, d: int = 4) -> str:
    return f"{x:+.{d}f}".replace(".", ",")


def _num(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def evaluate(
    engine: Engine, settings, n_boot: int = 2000, variants: Sequence[str] = tuple(VARIANTS)
) -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"Ancrage de la matrice des scores sur Pinnacle - {datetime.now(UTC):%d/%m/%Y %H:%M} UTC",
        "Protocole fixé le 16/12/2026 avant tout résultat (src/backtest/market_anchor_eval.py).",
        "Différences = ancré - Dixon-Coles 0.2 (< 0 = mieux). Mesures de décision : "
        + ", ".join(LABELS[m] for m in DECISION_METRICS)
        + ".",
    ]
    gate: dict[str, bool] = {}
    for role in ("selection", "validation"):
        meta, mats = load_run(RUNS[role])
        reference = measures(meta, mats)
        prices = load_prices(engine, meta["match_id"].tolist())
        has_1x2 = prices[["home", "draw", "away"]].notna().all(axis=1)
        lines += [
            "",
            f"=== {role.capitalize()} ({', '.join(sorted(meta['season'].unique()))}, "
            f"{len(meta)} matchs) ===",
            f"Cotes Pinnacle avant-match : 1X2 {int(has_1x2.sum())}, "
            f"+/-2,5 {int(prices['over_PS'].notna().sum())} (moyenne "
            f"{int(prices['over_Avg'].notna().sum())}, Bet365 "
            f"{int(prices['over_B365'].notna().sum())}) ; sans 1X2 : matrice de "
            f"Dixon-Coles gardée ({int((~has_1x2).sum())} matchs).",
        ]
        ll_dc = log_loss_1x2(meta, p1x2(mats))
        pin = prices.loc[meta["match_id"], ["home", "draw", "away"]].to_numpy(float)
        ok = np.isfinite(pin).all(axis=1)
        ll_pin = log_loss_1x2(meta[ok].reset_index(drop=True), pin[ok])
        lines.append(
            f"Log loss 1X2 (matchs avec Pinnacle, {int(ok.sum())}) : Dixon-Coles "
            f"{_num(ll_dc[ok].mean())}, Pinnacle avant-match {_num(ll_pin.mean())}"
        )
        for variant in variants:
            label = VARIANTS[variant][0]
            if role == "validation" and not gate.get(variant):
                lines += ["", f"- {label} : non passé en validation (règle de sélection)."]
                continue
            new, detail = anchored_matrices(meta, mats, prices, variant)
            save_run(f"{variant}_{role}", meta, new, OUT_DIR)
            detail.to_csv(OUT_DIR / f"{variant}_{role}_detail.csv", index=False)
            challenger = measures(meta, new)
            cmp = compare_runs(reference, challenger, settings, n_boot)
            ll_new = log_loss_1x2(meta, p1x2(new))
            lines += [
                "",
                f"- {label} : {int(detail['anchored'].sum())} matrices ancrées "
                f"(dont {int(detail['with_ou'].sum())} avec +/-2,5), écart résiduel "
                f"moyen à Pinnacle {_num(detail['fit_loss'].mean(), 5)}",
                f"  Log loss 1X2 ancrée {_num(ll_new[ok].mean())} (mêmes matchs)",
            ]
            for metric in DECISION_METRICS:
                m = cmp["metrics"][metric]
                seasons = " ; ".join(f"{s} {_fmt(v)}" for s, v in sorted(m["by_season"].items()))
                lines.append(
                    f"  {LABELS[metric]} : {_fmt(m['mean'])} [{_fmt(m['low'])} ; "
                    f"{_fmt(m['high'])}] ({seasons})"
                )
            others = [c for c in LOSS_COLUMNS if c not in DECISION_METRICS]
            lines.append(
                "  Autres (information) : "
                + " ; ".join(
                    f"{LABELS[c]} {_fmt(challenger[c].mean() - reference[c].mean())}"
                    for c in others
                )
            )
            if role == "selection":
                gate[variant] = passes_gate(reference, challenger)
                lines.append(
                    "  Règle de sélection : "
                    + ("passée -> validation" if gate[variant] else "NON passée")
                )
            else:
                lines.append(f"  DÉCISION : {cmp['status'].upper()}")
                cal = calibration(new, meta["home_goals"], meta["away_goals"])
                cal.to_csv(OUT_DIR / f"{variant}_calibration.csv", index=False)
                bad = cal[cal["z"].abs() > 2]
                lines.append(
                    f"  Calibration des {len(cal)} issues de buts : {len(cal) - len(bad)} "
                    "avec |z| <= 2"
                    + (
                        ""
                        if bad.empty
                        else " ; écarts : "
                        + ", ".join(
                            f"{r.cle} (prédit {100 * r.predit:.1f} %, observé "
                            f"{100 * r.observe:.1f} %, z {r.z:+.1f})"
                            for r in bad.itertuples()
                        )
                    )
                )
                decision = {
                    "variant": variant,
                    "status": cmp["status"],
                    "n": cmp["n"],
                    "metrics": cmp["metrics"],
                }
                (OUT_DIR / f"{variant}_decision.json").write_text(
                    json.dumps(decision, indent=2, default=float), encoding="utf-8"
                )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest de l'ancrage sur Pinnacle")
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--variants", default=",".join(VARIANTS), help="clés séparées par ,")
    parser.add_argument("--out", default="rapport.txt", help="nom du rapport")
    args = parser.parse_args(argv)
    variants = [v for v in args.variants.split(",") if v]
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"Variantes inconnues : {sorted(unknown)}")
    if not (RUNS_DIR / f"{RUNS['validation']}.npz").exists():
        raise SystemExit("Passages E01/E02 absents de reports/experiments/")
    lines = evaluate(get_engine(), load_settings(), args.boot, variants)
    text = "\n".join(lines)
    (OUT_DIR / args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
