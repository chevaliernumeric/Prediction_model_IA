"""Score-distribution experiments: walk-forward runs, log and HTML report.

    python -m src.backtest.score_experiments run --model dixon_coles --role selection
    python -m src.backtest.score_experiments run --model dixon_coles --role validation
    python -m src.backtest.score_experiments report

Protocol (same for every model): top-5 leagues (settings.model_leagues); each
finished match of the role's seasons is predicted at as_of = kick-off -
prediction_lead_hours; the league's model is refitted at 00:00 UTC of the
as_of day (refit daily) or on the Monday 00:00 UTC before it (weekly), warm
start from the previous fit, with only the results known at that time.

Seasons: selection (choose settings and the best of each family) 2021/22 and
2022/23; validation (decision only) 2023/24 and 2024/25. The final-test season
(held_out_start) is never predicted here.

Every run is a trial, recorded in reports/experiments.csv; at most MAX_TRIALS.
Predictions (score matrices) are kept in reports/experiments/<id>.npz and
<id>.csv so that every measure and paired comparison is recomputed from them.

Decision (fixed before any result, CLAUDE.md): a challenger replaces
Dixon-Coles only if the exact-score log score AND the total-goals log loss
improve in each validation season AND the 95 % block-bootstrap interval of the
pooled mean difference is entirely favourable for both. Improving both in both
seasons without such intervals = "prometteur" (shadow mode only).

Selection gate (fixed on 07/12/2026, before family (a), for trial 9 on): a
challenger is run on the validation seasons only if it improves the
exact-score log score AND the total-goals log loss in each selection season
(run_trial refuses otherwise). Family (d) showed why: a small pooled gain in
selection turned into a loss in validation.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from src.backtest.final_test import held_out_start
from src.backtest.score_metrics import (
    LABELS,
    LOSS_COLUMNS,
    SHARE_COLUMNS,
    block_bootstrap,
    calibration,
    market_log_loss,
    per_match,
    summarise,
)
from src.backtest.walk_forward import Schedule
from src.betting.implied import implied_probabilities
from src.config import PROJECT_ROOT, Settings, load_settings
from src.db import Odds, get_engine
from src.features.data import load_matches, season_start
from src.models.scores import MODELS, ModelFactory, check_matrix

ROLES = {"selection": ("2021-2022", "2022-2023"), "validation": ("2023-2024", "2024-2025")}
MAX_TRIALS = 30
GATE_FROM_TRIAL = 9  # selection gate (see module doc) applies from this trial on
SLOW_TRIAL_MINUTES = 30.0  # above this: every model moves to weekly refits
REFITS = ("daily", "weekly")
DECISION_METRICS = ("ls_exact", "ll_total")
REPORTS = PROJECT_ROOT / "reports"
LOG_PATH = REPORTS / "experiments.csv"
RUNS_DIR = REPORTS / "experiments"
HTML_PATH = REPORTS / "scores" / "rapport_scores.html"
LOG_COLUMNS = ["trial", "experiment_id", "date", "model", "params", "role", "seasons",
               "leagues", "refit", "n", "n_clipped", "duration_min", *LOSS_COLUMNS,
               *SHARE_COLUMNS, "by_season", "note"]  # fmt: skip


# --- walk-forward ---------------------------------------------------------------------------


def check_seasons(seasons: Sequence[str], today) -> None:
    held = held_out_start(today)
    late = [s for s in seasons if season_start(s) >= held]
    if late:
        raise ValueError(f"Final-test season(s) never used here: {late}")


def fit_times(as_of: pd.Series, refit: str) -> pd.Series:
    """Refit time for each as_of: 00:00 UTC that day, or the Monday 00:00 before."""
    day = as_of.dt.floor("D")
    if refit == "daily":
        return day
    if refit == "weekly":
        return day - pd.to_timedelta(day.dt.day_of_week, unit="D")
    raise ValueError(f"refit must be one of {REFITS}")


def walk_forward_scores(
    matches: pd.DataFrame,
    leagues: Sequence[str],
    seasons: Sequence[str],
    factory: ModelFactory,
    lead: timedelta,
    refit: str = "daily",
    progress=None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Score matrix of every finished match of `seasons` (rule 1: each fit only
    sees results known at its fit time, which is never after the as_of)."""
    meta, mats = [], []
    for league in leagues:
        targets = matches[
            (matches["league"] == league)
            & matches["season"].isin(list(seasons))
            & matches["home_goals"].notna()
            & matches["away_goals"].notna()
        ].sort_values(["kickoff_utc", "match_id"])
        if targets.empty:
            continue
        targets = targets.assign(as_of_utc=targets["kickoff_utc"] - lead)
        targets["fit_at_utc"] = fit_times(targets["as_of_utc"], refit)
        model = factory(matches, league)
        started = time.monotonic()
        for fit_at, group in targets.groupby("fit_at_utc", sort=True):
            model.fit(fit_at.to_pydatetime())
            diag = model.diagnostics()
            for r in group.itertuples():
                matrix = check_matrix(
                    model.predict_score_matrix(
                        int(r.home_team_id), int(r.away_team_id), match_id=int(r.match_id)
                    ),
                    1e-6,
                )
                mats.append(matrix)
                meta.append({"match_id": int(r.match_id), "league": league, "season": r.season,
                             "kickoff_utc": r.kickoff_utc, "as_of_utc": r.as_of_utc,
                             "fit_at_utc": fit_at, "home_goals": int(r.home_goals),
                             "away_goals": int(r.away_goals), **diag})  # fmt: skip
        if progress:
            progress(f"{league} : {len(targets)} matchs, {time.monotonic() - started:.0f} s")
    if not mats:
        return pd.DataFrame(meta), np.zeros((0, 1, 1))
    return pd.DataFrame(meta), np.stack(mats)


# --- trial log ------------------------------------------------------------------------------


def read_log(path: Path = LOG_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(path)


def next_trial(path: Path = LOG_PATH) -> int:
    log = read_log(path)
    trial = 1 if log.empty else int(log["trial"].max()) + 1
    if trial > MAX_TRIALS:
        raise RuntimeError(f"Budget of {MAX_TRIALS} trials used: no new experiment")
    return trial


def append_log(row: dict[str, Any], path: Path = LOG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([{c: row.get(c) for c in LOG_COLUMNS}])
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def save_run(experiment_id: str, meta: pd.DataFrame, mats: np.ndarray, runs_dir: Path) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(runs_dir / f"{experiment_id}.npz", matrices=mats,
                        match_ids=meta["match_id"].to_numpy())  # fmt: skip
    meta.to_csv(runs_dir / f"{experiment_id}.csv", index=False)


def load_run(experiment_id: str, runs_dir: Path = RUNS_DIR) -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_csv(runs_dir / f"{experiment_id}.csv",
                       parse_dates=["kickoff_utc", "as_of_utc", "fit_at_utc"])  # fmt: skip
    data = np.load(runs_dir / f"{experiment_id}.npz")
    if not np.array_equal(data["match_ids"], meta["match_id"].to_numpy()):
        raise ValueError(f"{experiment_id}: matrices and metadata do not match")
    return meta, data["matrices"]


def measures(meta: pd.DataFrame, mats: np.ndarray) -> pd.DataFrame:
    table = per_match(mats, meta["home_goals"], meta["away_goals"])
    keep = ["match_id", "league", "season", "kickoff_utc"]
    return pd.concat([meta[keep].reset_index(drop=True), table], axis=1)


def run_trial(
    engine: Engine,
    settings: Settings,
    model: str,
    role: str,
    overrides: dict[str, Any] | None = None,
    refit: str = "daily",
    note: str = "",
    log_path: Path = LOG_PATH,
    runs_dir: Path = RUNS_DIR,
    today=None,
    progress=None,
) -> dict[str, Any]:
    seasons = ROLES[role]
    check_seasons(seasons, today or datetime.now(settings.timezone).date())
    trial = next_trial(log_path)
    builder = MODELS[model]
    factory, params = builder(settings, overrides)
    params_json = json.dumps({**params, **(overrides or {})}, sort_keys=True, default=str)
    if role == "validation" and note != "référence" and trial >= GATE_FROM_TRIAL:
        check_gate(model, params_json, read_log(log_path), runs_dir)
    leagues = settings.model_leagues
    lead = timedelta(hours=float(settings.models["prediction_lead_hours"]))
    matches = load_matches(engine, leagues, with_stats=True)
    started = time.monotonic()
    meta, mats = walk_forward_scores(matches, leagues, seasons, factory, lead, refit, progress)
    duration = (time.monotonic() - started) / 60
    experiment_id = f"E{trial:02d}_{model}_{role}"
    save_run(experiment_id, meta, mats, runs_dir)
    table = measures(meta, mats)
    by_season = {s: {k: round(v, 6) for k, v in summarise(g).items()}
                 for s, g in table.groupby("season")}  # fmt: skip
    row = {
        "trial": trial, "experiment_id": experiment_id,
        "date": datetime.now(UTC).isoformat(timespec="seconds"), "model": model,
        "params": params_json,
        "role": role, "seasons": " ".join(seasons), "leagues": " ".join(leagues),
        "refit": refit, "duration_min": round(duration, 2),
        **summarise(table), "by_season": json.dumps(by_season, sort_keys=True), "note": note,
    }  # fmt: skip
    append_log(row, log_path)
    return row


# --- comparisons ----------------------------------------------------------------------------


def blocks_for(table: pd.DataFrame, settings: Settings) -> pd.Series:
    """League x matchday, a matchday being the matches of one football-data
    snapshot (Tuesday / Friday), as in the betting backtest."""
    snap = Schedule.from_settings(settings.backtest).snapshot_before(table["kickoff_utc"])
    return table["league"] + ":" + snap.dt.strftime("%Y%m%d")


def compare_runs(
    reference: pd.DataFrame, challenger: pd.DataFrame, settings: Settings, n_boot: int = 2000
) -> dict[str, Any]:
    """Paired per-match differences (challenger - reference, < 0 = better) on
    the matches both predicted; status for validation runs."""
    both = reference.merge(challenger, on="match_id", suffixes=("_ref", "_new"))
    both = both.rename(columns={"league_ref": "league", "season_ref": "season",
                                "kickoff_utc_ref": "kickoff_utc"})  # fmt: skip
    blocks = blocks_for(both, settings)
    out: dict[str, Any] = {"n": len(both), "metrics": {}}
    for metric in DECISION_METRICS:
        diff = (both[f"{metric}_new"] - both[f"{metric}_ref"]).to_numpy()
        mean, low, high = block_bootstrap(diff, blocks, n_boot)
        seasons = pd.Series(diff).groupby(both["season"].to_numpy()).mean().to_dict()
        out["metrics"][metric] = {"mean": mean, "low": low, "high": high, "by_season": seasons}
    improves = all(all(v < 0 for v in out["metrics"][m]["by_season"].values())
                   for m in DECISION_METRICS)  # fmt: skip
    significant = all(out["metrics"][m]["high"] < 0 for m in DECISION_METRICS)
    out["status"] = ("retenu" if improves and significant
                     else "prometteur" if improves else "non retenu")  # fmt: skip
    out["gate"] = improves  # selection seasons: may go to validation
    return out


def passes_gate(reference: pd.DataFrame, challenger: pd.DataFrame) -> bool:
    """Both decision measures better in each season (season means of paired
    differences; no bootstrap needed for the gate)."""
    both = reference.merge(challenger, on="match_id", suffixes=("_ref", "_new"))
    for metric in DECISION_METRICS:
        diff = both[f"{metric}_new"] - both[f"{metric}_ref"]
        if not (diff.groupby(both["season_ref"]).mean() < 0).all():
            return False
    return True


def check_gate(model: str, params_json: str, log: pd.DataFrame, runs_dir: Path) -> None:
    """A validation run needs a selection run of the same model and parameters
    that passed the gate against the selection reference."""
    sel = log[log["role"] == "selection"]
    ref = sel[(sel["model"] == "dixon_coles") & (sel["note"].fillna("") == "référence")]
    same = sel[(sel["model"] == model) & (sel["params"] == params_json)]
    if ref.empty or same.empty:
        raise RuntimeError("Validation refused: no selection run of these settings")
    reference = measures(*load_run(ref.iloc[0]["experiment_id"], runs_dir))
    if not any(passes_gate(reference, measures(*load_run(e, runs_dir)))
               for e in same["experiment_id"]):  # fmt: skip
        raise RuntimeError("Validation refused: the selection gate is not passed (both "
                           "measures must improve in each selection season)")  # fmt: skip


# --- market and home advantage --------------------------------------------------------------


def load_ou25(engine: Engine, match_ids: Sequence[int], closing: bool) -> pd.Series:
    """Market P(over 2.5): football-data average (Avg), margin removed."""
    query = select(Odds.match_id, Odds.selection, Odds.price).where(
        Odds.source == "football_data", Odds.market == "OU25", Odds.bookmaker == "Avg",
        Odds.is_closing.is_(closing), Odds.match_id.in_([int(m) for m in match_ids]),
    )  # fmt: skip
    with engine.connect() as conn:
        df = pd.DataFrame(conn.execute(query).all(), columns=["match_id", "selection", "price"])
    wide = df.pivot_table(index="match_id", columns="selection", values="price", aggfunc="first")
    wide = wide.reindex(index=list(match_ids), columns=["OVER", "UNDER"])
    return pd.Series(implied_probabilities(wide.to_numpy(float))[:, 0], index=wide.index)


def market_table(engine: Engine, table: pd.DataFrame) -> pd.DataFrame:
    """+/- 2.5 log loss: model vs pre-match and closing averages, same matches."""
    ids = table["match_id"].tolist()
    pre, close = load_ou25(engine, ids, False), load_ou25(engine, ids, True)
    t = table.assign(p_pre=table["match_id"].map(pre).to_numpy(),
                     p_close=table["match_id"].map(close).to_numpy(),
                     total=table["home_goals"] + table["away_goals"])  # fmt: skip
    rows = []
    for season, g in [*t.groupby("season"), ("ensemble", t)]:
        ok = g["p_pre"].notna() & g["p_close"].notna()
        g = g[ok]
        rows.append({"season": season, "n": len(g), "missing": int((~ok).sum()),
                     "model": market_log_loss(g["p_over_ou25"], g["total"]),
                     "pre": market_log_loss(g["p_pre"], g["total"]),
                     "close": market_log_loss(g["p_close"], g["total"])})  # fmt: skip
    return pd.DataFrame(rows)


CLOSED_DOORS = (pd.Timestamp("2020-03-08", tz="UTC"), pd.Timestamp("2021-07-01", tz="UTC"))


def realised_home_advantage(matches: pd.DataFrame, seasons: Sequence[str]) -> pd.DataFrame:
    """log(mean home goals / mean away goals) per league and period. 2019/20 is
    split at the first closed-door matches (March 2020); 2020/21 was played
    almost entirely without spectators."""
    done = matches[matches["home_goals"].notna() & matches["season"].isin(list(seasons))].copy()
    before = done["kickoff_utc"] < CLOSED_DOORS[0]
    done["period"] = np.where(
        (done["season"] == "2019-2020") & before, "2019/20 avant mars 2020",
        np.where(done["season"] == "2019-2020", "2019/20 sans public",
                 done["season"].str.replace("-20", "/", regex=False)),
    )  # fmt: skip
    rows = []
    for (league, period), g in done.groupby(["league", "period"], sort=False):
        rows.append(
            {
                "league": league,
                "period": period,
                "n": len(g),
                "log_ratio": float(np.log(g["home_goals"].mean() / g["away_goals"].mean())),
            }
        )
    wide = pd.DataFrame(rows).pivot_table(
        index="league", columns="period", values="log_ratio", aggfunc="first"
    )
    order = ["2019/20 avant mars 2020", "2019/20 sans public",
             *[s.replace("-20", "/") for s in seasons if s != "2019-2020"]]  # fmt: skip
    return wide.reindex(columns=[c for c in order if c in wide.columns])


def fitted_home_advantage(meta: pd.DataFrame) -> pd.DataFrame:
    """Fitted home advantage (log scale) at the first and last fit of each
    season, per league."""
    if "home_adv" not in meta:
        return pd.DataFrame()
    fits = meta.sort_values("fit_at_utc").groupby(["league", "season"])["home_adv"]
    both = pd.concat([fits.first().rename("début"), fits.last().rename("fin")], axis=1)
    long = both.reset_index().melt(["league", "season"], var_name="moment", value_name="h")
    return long.pivot_table(index="league", columns=["season", "moment"], values="h",
                            aggfunc="first")  # fmt: skip


def home_bias(table: pd.DataFrame) -> pd.DataFrame:
    """Predicted minus actual goals (home, away) and the log ratio of predicted
    vs actual home/away goals: early 2021/22 (August-October) vs the rest."""
    t = table.copy()
    early = (t["season"] == "2021-2022") & (t["kickoff_utc"].dt.month.isin([8, 9, 10]))
    t["period"] = np.where(early, "2021/22 août-octobre",
                           t["season"].str.replace("-20", "/", regex=False))  # fmt: skip
    t.loc[(t["season"] == "2021-2022") & ~early, "period"] = "2021/22 novembre-mai"
    rows = []
    for period, g in t.groupby("period", sort=True):
        rows.append({"period": period, "n": len(g),
                     "bias_home": float((g["exp_home"] - g["home_goals"]).mean()),
                     "bias_away": float((g["exp_away"] - g["away_goals"]).mean()),
                     "pred_log_ratio": float(np.log(g["exp_home"].mean() / g["exp_away"].mean())),
                     "real_log_ratio": float(np.log(g["home_goals"].mean()
                                                    / g["away_goals"].mean()))})  # fmt: skip
    return pd.DataFrame(rows)


# --- HTML report ----------------------------------------------------------------------------


def _n(x: float, digits: int = 4) -> str:
    return "-" if pd.isna(x) else f"{x:.{digits}f}".replace(".", ",")


def _pct(x: float, digits: int = 1) -> str:
    return "-" if pd.isna(x) else f"{100 * x:.{digits}f} %".replace(".", ",")


def _html_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


CSS = """
body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}
table{border-collapse:collapse;margin:.6em 0 1.4em;font-size:.9em}
th,td{border:1px solid #ccc;padding:.3em .6em;text-align:right}
th{background:#f2f2f2}td:first-child,th:first-child{text-align:left}
.note{color:#555;font-size:.92em}.warn{color:#a40}.ok{color:#070}
h2{margin-top:2em;border-bottom:1px solid #ddd}
.finding{font-weight:600;border-left:4px solid #a40;background:#fff6ef;padding:.6em .9em}
"""


# Closing summary of the phase (07/12/2026), shown at the top of the report.
# Main finding (07/12/2026), shown first, above the conclusions.
MAIN_FINDING = (
    "Constat principal : sur 2 384 paris candidats du backtest Dixon-Coles 0.2 (2022/23 à "
    "2024/25, 5 championnats), le CLV est négatif dans tous les groupes, autour de -3 % "
    "(-2,99 % [-3,27 ; -2,72] au total). Le modèle ne bat pas le marché sur ces championnats."
)

CONCLUSIONS = [
    "Phase close le 07/12/2026 après 13 essais sur 30. Aucun challenger ne remplace "
    "Dixon-Coles 0.2 ; aucun n'est « prometteur ».",
    "(d) lambda enrichi : écart Elo retenu en sélection (-0,0009 score exact, -0,0004 "
    "total), puis moins bon en validation (+0,0010 [-0,0001 ; +0,0022]) : non retenu. "
    "Tirs cadrés récents et repos : aucun apport. Ridge 10 moins bonne que 1.",
    "rho commun aux 5 championnats : abandonné en sélection, effet nul (-0,00014 / "
    "-0,00008, signe opposé selon la saison).",
    "(a) Poisson bivarié : abandonné en sélection sous ses deux formes (l3 constant, l3 selon "
    "l'écart de force) ; total de buts moins bon en 2022/23 (+0,0011). l3 = 0 en D1 et E0 : "
    "il retire la correction rho sans rien apporter.",
    "(b) inflation de la diagonale : supprimée sans essai (nuls bien calibrés, 0-0 déjà trop "
    "haut). (c) dispersion : non testée, écart non significatif (rapport 0,98, p = 0,44). "
    "(e) cible buts + xG : impossible (xG seulement depuis 2026/27). Correction 0-0 / 1-1 "
    "séparée : écartée (gain maximal 0,0006 par match, dans l'échantillon).",
    "Défaut restant : buts à domicile sous-estimés (+0,035 par match et par saison), "
    "concentrés sur les équipes fortes à domicile (+0,079). Explication proposée : la cible "
    "goals_sot convertit les tirs cadrés avec un taux unique par championnat ; les équipes "
    "fortes transforment mieux (35,3 % contre 31,5 %), leur cible est sous-estimée de 0,107 "
    "but par match à domicile (poids 0,5) et celle des faibles surestimée. L'écart de "
    "transformation domicile / extérieur n'explique qu'environ 0,008 but par match. "
    "L'avantage du terrain est commun aux équipes d'un championnat. Piste (non testée) : "
    "taux de transformation propre à chaque équipe, rétréci vers celui du championnat, "
    "ou xG à la place des tirs cadrés.",
    "(f) taux de transformation propre à chaque équipe, rétréci vers celui du championnat "
    "(k tirs cadrés fictifs ; essais 11-13, k = 100, 300, 1000, grille fixée d'après les "
    "saisons de rodage) : abandonné en sélection. Plus le taux est propre à l'équipe, plus "
    "c'est mauvais (k = 100 : score exact +0,0022 [+0,0003 ; +0,0041], total +0,0018 "
    "[+0,0004 ; +0,0032] ; k = 1000 : +0,0002 / +0,0002). Le biais des équipes fortes à "
    "domicile baisse (0,079 -> 0,026 avec k = 100) mais passe aux faibles (0,002 -> 0,033) ; "
    "l'écart global ne bouge presque pas (0,036 -> 0,031). Le taux de transformation d'une "
    "équipe est surtout du bruit d'une période à l'autre.",
    "Paris du backtest (Dixon-Coles 0.2, 2384 candidats 2022/23-2024/25) : 11,7 % sont contre "
    "une équipe forte à domicile (extérieur, moins de 2,5 ; aucun nul candidat), CLV -2,64 % "
    "[-3,45 ; -1,79] contre -2,89 % pour les autres : pas de fausse valeur visible contre "
    "elles. Les paris pour elles (domicile, plus de 2,5) sont les pires : CLV -3,59 %.",
    "xG : Understat est en maintenance (« We will come back soon » sur toutes les pages, "
    "robots.txt et /terms compris, 07/12/2026) ; ni conditions d'utilisation ni API "
    "lisibles : rien n'a été téléchargé. Décision : pas d'achat de données pour le moment ; "
    "les xG de football-data s'accumulent depuis 2026/27 ; Understat sera revérifié quand le "
    "site reviendra. Fin de la phase de modélisation : aucun autre challenger.",
]


def render_report(engine: Engine, settings: Settings, log: pd.DataFrame,
                  runs_dir: Path = RUNS_DIR) -> str:  # fmt: skip
    now = datetime.now(UTC)
    body = [
        "<h1>Distribution des scores : Dixon-Coles et challengers</h1>",
        f'<p class="note">Généré le {now:%d/%m/%Y à %H:%M} UTC. Championnats : '
        f"{', '.join(settings.model_leagues)}. Sélection : {', '.join(ROLES['selection'])} ; "
        f"validation : {', '.join(ROLES['validation'])}. La saison du test final n'est jamais "
        "prédite ici. Chaque match est prédit à coup d'envoi - "
        f"{settings.models['prediction_lead_hours']} h, avec les seuls résultats connus au "
        "réajustement.</p>",
    ]
    body.append(f'<p class="finding">{html.escape(MAIN_FINDING)}</p>')
    body.append("<h2>Conclusions de la phase</h2>")
    body.append("<ul>" + "".join(f"<li>{html.escape(c)}</li>" for c in CONCLUSIONS) + "</ul>")
    if log.empty:
        return _page(body + ["<p>Aucun essai enregistré.</p>"])
    slow = log[log["duration_min"] > SLOW_TRIAL_MINUTES]
    refits = sorted(log["refit"].unique())
    body.append(
        f"<p>Réajustement : {', '.join(refits)} (démarrage à chaud). "
        + (
            f'<span class="warn">{len(slow)} essai(s) au-delà de {SLOW_TRIAL_MINUTES:.0f} min : '
            "tous les modèles passent au réajustement hebdomadaire.</span>"
            if len(slow)
            else f"Aucun essai au-delà de {SLOW_TRIAL_MINUTES:.0f} min."
        )  # fmt: skip
        + f" Essais utilisés : {int(log['trial'].max())} / {MAX_TRIALS}.</p>"
    )
    tables = {e: measures(*load_run(e, runs_dir)) for e in log["experiment_id"]}

    body.append("<h2>Mesures par essai et par saison</h2>")
    body.append('<p class="note">Plus bas = meilleur, sauf « top 1 / top 3 » (indicatifs).</p>')
    header = ["Essai", "Modèle", "Saison", "n", *[LABELS[c] for c in LOSS_COLUMNS],
              "Top 1", "Top 3", "Durée (min)"]  # fmt: skip
    rows = []
    for r in log.itertuples():
        t = tables[r.experiment_id]
        for season, g in [*t.groupby("season"), ("ensemble", t)]:
            s = summarise(g)
            rows.append([html.escape(r.experiment_id), html.escape(r.model), season, str(s["n"]),
                         *[_n(s[c]) for c in LOSS_COLUMNS], _pct(s["top1"]), _pct(s["top3"]),
                         _n(r.duration_min, 1) if season == "ensemble" else ""])  # fmt: skip
    body.append(_html_table(header, rows))

    body.append("<h2>Marché +/- 2,5 buts (moyenne des bookmakers, marge retirée)</h2>")
    for r in log.itertuples():
        m = market_table(engine, tables[r.experiment_id])
        body.append(f"<h3>{html.escape(r.experiment_id)}</h3>")
        body.append(_html_table(
            ["Saison", "n", "Sans cote", "Modèle", "Avant-match", "Clôture"],
            [[x.season, str(x.n), str(x.missing), _n(x.model), _n(x.pre), _n(x.close)]
             for x in m.itertuples()]))  # fmt: skip

    body.append("<h2>Calibration (fréquence prédite contre observée)</h2>")
    body.append(
        '<p class="note">z = écart / erreur-type (matchs indépendants) ; |z| &gt; 2 '
        "signale un écart peu compatible avec le hasard.</p>"
    )
    for r in log.itertuples():
        cal = calibration(tables[r.experiment_id])
        body.append(f"<h3>{html.escape(r.experiment_id)}</h3>")
        body.append(_html_table(
            ["Événement", "n", "Prédit", "Observé", "Écart", "z"],
            [[x.item, str(x.n), _pct(x.predicted, 2), _pct(x.observed, 2), _pct(x.gap, 2),
              f'<span class="{"warn" if abs(x.z) > 2 else ""}">{_n(x.z, 2)}</span>']
             for x in cal.itertuples()]))  # fmt: skip

    body += _home_section(engine, settings, log, tables, runs_dir)
    body += _diagnostics_section(log, runs_dir)
    body += _home_goals_section(engine, settings, log, runs_dir)
    body += _bets_section()
    body += _comparison_section(settings, log, tables)
    body.append("<h2>Journal des essais</h2>")
    body.append(
        _html_table(
            ["#", "Essai", "Date", "Modèle", "Rôle", "Réajustement", "Paramètres", "Note"],
            [
                [
                    str(r.trial),
                    html.escape(r.experiment_id),
                    html.escape(str(r.date)),
                    html.escape(r.model),
                    r.role,
                    r.refit,
                    f"<code>{html.escape(str(r.params))}</code>",
                    html.escape("" if pd.isna(r.note) else str(r.note)),
                ]
                for r in log.itertuples()
            ],
        )
    )
    return _page(body)


def _home_section(engine, settings, log, tables, runs_dir) -> list[str]:
    out = ["<h2>Avantage du terrain et matchs sans public</h2>",
           '<p class="note">Une partie de 2019/20 et presque toute 2020/21 se sont jouées sans '
           "public. Avec une demi-vie de pondération de "
           f"{np.log(2) / settings.models['dixon_coles']['xi']:.0f} jours, ces matchs pèsent "
           "encore au début de 2021/22. Avantage en échelle log : log(buts domicile / buts "
           "extérieur).</p>"]  # fmt: skip
    matches = load_matches(engine, settings.model_leagues)
    seasons = ["2019-2020", "2020-2021", *ROLES["selection"], *ROLES["validation"]]
    real = realised_home_advantage(matches, seasons)
    out.append("<h3>Avantage observé (buts réels)</h3>")
    out.append(
        _html_table(
            ["Championnat", *real.columns],
            [[lg, *[_n(v, 3) for v in row]] for lg, row in real.iterrows()],
        )
    )
    for r in log[log["model"] == "dixon_coles"].itertuples():
        meta, _ = load_run(r.experiment_id, runs_dir)
        fitted = fitted_home_advantage(meta)
        if fitted.empty:
            continue
        out.append(
            f"<h3>Avantage estimé par le modèle ({html.escape(r.experiment_id)}), "
            "premier et dernier réajustement de chaque saison</h3>"
        )
        cols = list(fitted.columns)
        out.append(_html_table(["Championnat", *[f"{s} {w}" for s, w in cols]],
                               [[lg, *[_n(v, 3) for v in row]]
                                for lg, row in fitted.iterrows()]))  # fmt: skip
        bias = home_bias(tables[r.experiment_id])
        out.append(
            _html_table(
                [
                    "Période",
                    "n",
                    "Biais domicile (prédit - réel)",
                    "Biais extérieur",
                    "log ratio prédit",
                    "log ratio réel",
                ],
                [
                    [
                        x.period,
                        str(x.n),
                        _n(x.bias_home, 3),
                        _n(x.bias_away, 3),
                        _n(x.pred_log_ratio, 3),
                        _n(x.real_log_ratio, 3),
                    ]
                    for x in bias.itertuples()
                ],
            )
        )
    return out


def _diagnostics_section(log: pd.DataFrame, runs_dir: Path) -> list[str]:
    """rho, low scores, dispersion and residual correlation of the Dixon-Coles
    reference on the selection seasons (stored predictions: no new trial)."""
    from src.backtest import score_diagnostics as d

    ref = log[(log["model"] == "dixon_coles") & (log["role"] == "selection")
              & (log["note"].fillna("") == "référence")]  # fmt: skip
    if ref.empty:
        return []
    exp_id = ref.iloc[0]["experiment_id"]
    meta, mats = load_run(exp_id, runs_dir)
    lh, la = d.lambdas_from_matrix(mats)
    hg, ag = meta["home_goals"].to_numpy(), meta["away_goals"].to_numpy()
    best = {lg: d.best_rho(hg[i], ag[i], lh[i], la[i])
            for lg, i in meta.groupby("league").indices.items()}  # fmt: skip
    pooled = d.best_rho(hg, ag, lh, la)
    fitted = meta.drop_duplicates(["league", "fit_at_utc"]).groupby("league")["rho"].mean()
    out = [
        f"<h2>Diagnostics sans essai (saisons de sélection, référence {html.escape(exp_id)})</h2>",
        '<p class="note">Calculés sur les prédictions enregistrées de la référence, sans '
        "nouvel ajustement. « rho optimal » = rho qui maximise la vraisemblance des scores "
        "réels de ces saisons, lambdas fixés (dans l'échantillon : diagnostic seulement, jamais "
        "utilisé pour régler un modèle).</p>",
        "<h3>rho de Dixon-Coles par championnat</h3>",
    ]
    rot = (
        d.rho_over_time(meta)
        .reset_index()
        .pivot_table(index="quarter", columns="league", values="mean", aggfunc="first")
    )
    out.append(
        _html_table(
            ["Trimestre", *rot.columns],
            [[q, *[_n(v, 3) for v in row]] for q, row in rot.iterrows()],
        )
    )
    out.append(_html_table(
        ["Championnat", "rho ajusté (moyenne)", "rho optimal"],
        [[lg, _n(fitted[lg], 3), _n(best[lg], 3)] for lg in sorted(best)]
        + [["ensemble", _n(fitted.mean(), 3), _n(pooled, 3)]]))  # fmt: skip
    low = d.low_score_check(meta, mats, best)
    out.append("<h3>Petits scores : observé contre prédit</h3>")
    out.append(
        _html_table(
            ["Score", "Observé", "rho ajusté", "z", "rho = 0", "rho optimal par championnat"],
            [
                [
                    x.score,
                    _pct(x.observed, 2),
                    _pct(x.fitted_rho, 2),
                    _n(x.z_fitted, 2),
                    _pct(x.rho_zero, 2),
                    _pct(x.best_rho, 2),
                ]
                for x in low.itertuples()
            ],
        )
    )
    early = ((meta["season"] == "2021-2022")
             & meta["kickoff_utc"].dt.month.isin([8, 9, 10])).to_numpy()  # fmt: skip
    rows = []
    for label, mask in (
        ("Toute la sélection", ~np.zeros(len(meta), bool)),
        ("Hors août-octobre 2021", ~early),
        ("Août-octobre 2021", early),
    ):
        part = d.low_score_check(meta[mask].reset_index(drop=True), mats[mask], {})
        rows += [
            [
                label,
                str(int(mask.sum())),
                x.score,
                _pct(x.observed, 2),
                _pct(x.fitted_rho, 2),
                _n(x.z_fitted, 2),
            ]
            for x in part.itertuples()
        ]
    out.append("<h3>Petits scores sans le début de 2021/22 (avantage du terrain faussé)</h3>")
    out.append(
        '<p class="note">Le 1-0 reste sous-estimé hors août-octobre 2021 (et sur '
        "chacune des deux saisons) : ce n'est pas l'effet des matchs sans public, le "
        "défaut est durable.</p>"
    )
    out.append(_html_table(["Période", "n", "Score", "Observé", "Prédit", "z"], rows))
    disp = d.dispersion(meta, mats)
    out.append("<h3>Dispersion (erreurs au carré / variance prédite ; 1 = conforme)</h3>")
    out.append(
        "<p class=\"note\">Biaisé vers le haut par l'erreur d'estimation des lambdas : "
        "un rapport sous 1 est une preuve prudente de sous-dispersion. « Brut » = "
        "variance / moyenne des buts, sans tenir compte des forces (référence).</p>"
    )
    out.append(
        _html_table(
            [
                "Championnat",
                "n",
                "Domicile",
                "z",
                "Extérieur",
                "z",
                "Total",
                "z",
                "p (total)",
                "Brut total",
            ],
            [
                [
                    x.league,
                    str(x.n),
                    _n(x.home_ratio, 3),
                    _n(x.home_z, 2),
                    _n(x.away_ratio, 3),
                    _n(x.away_z, 2),
                    _n(x.total_ratio, 3),
                    _n(x.total_z, 2),
                    _n(x.total_p, 3),
                    _n(x.total_raw, 3),
                ]
                for x in disp.itertuples()
            ],
        )
    )
    corr = d.residual_correlation(meta, mats)
    out.append("<h3>Corrélation des résidus domicile / extérieur</h3>")
    out.append(
        _html_table(
            [
                "Championnat",
                "n",
                "Corrélation",
                "± IC 95 %",
                "Covariance observée",
                "Covariance du modèle",
            ],
            [
                [
                    x.league,
                    str(x.n),
                    _n(x.corr, 3),
                    _n(x.half_ci, 3),
                    _n(x.cov_observed, 3),
                    _n(x.cov_model, 3),
                ]
                for x in corr.itertuples()
            ],
        )
    )
    return out


def _home_goals_section(engine, settings, log: pd.DataFrame, runs_dir: Path) -> list[str]:
    """Where the home goals are under-predicted (reference, selection seasons):
    league, season, tier of the home team's pre-match Elo; and how the
    goals_sot target converts shots on target (one rate per league)."""
    from src.backtest import score_diagnostics as d
    from src.features.build import FeatureParams, build_features_at

    ref = log[(log["model"] == "dixon_coles") & (log["role"] == "selection")
              & (log["note"].fillna("") == "référence")]  # fmt: skip
    if ref.empty:
        return []
    table = measures(*load_run(ref.iloc[0]["experiment_id"], runs_dir))
    matches = load_matches(engine, settings.model_leagues, with_stats=True)
    lead = timedelta(hours=float(settings.models["prediction_lead_hours"]))
    wanted = set(table["match_id"])
    parts = []
    for league in sorted(table["league"].unique()):
        m = matches[matches["league"] == league]
        as_of = {
            int(i): k.to_pydatetime() - lead
            for i, k in zip(m["match_id"], m["kickoff_utc"], strict=True)
            if i in wanted
        }
        f = build_features_at(m, as_of, FeatureParams.from_settings(settings.features))
        parts.append(f[["match_id", "elo_home", "elo_away"]])
    t = table.merge(pd.concat(parts), on="match_id").merge(
        matches[["match_id", "shots_on_target_home", "shots_on_target_away"]], on="match_id"
    )
    t["tier_home"] = d.strength_tiers(t["elo_home"], [t["league"], t["season"]])
    t["tier_away"] = d.strength_tiers(t["elo_away"], [t["league"], t["season"]])
    w = float(settings.models["dixon_coles"].get("sot_weight", 0.5))
    feeding = matches[matches["season"].isin(["2019-2020", "2020-2021", *ROLES["selection"]])]
    out = ["<h2>Buts à domicile sous-estimés : où et pourquoi (sélection, sans essai)</h2>",
           '<p class="note">Écart = observé - prédit (buts par match). Tiers = force avant-match '
           "de l'équipe (Elo à coup d'envoi - 24 h), par championnat et saison. L'avantage du "
           "terrain de Dixon-Coles 0.2 est commun aux équipes d'un championnat (un seul h par "
           "réajustement) ; attaque et défense sont propres à chaque équipe.</p>"]  # fmt: skip
    header = ["Groupe", "n", "Domicile prédit", "Domicile observé", "Écart domicile",
              "Erreur-type", "Écart extérieur"]  # fmt: skip
    for title, by in (
        ("Par championnat", "league"),
        ("Par saison", "season"),
        ("Par tiers de force de l'équipe à domicile", "tier_home"),
        ("Championnat x tiers", ["league", "tier_home"]),
    ):
        gaps = d.goal_gaps(t, by)
        out.append(f"<h3>{title}</h3>")
        out.append(
            _html_table(
                header,
                [
                    [
                        html.escape(str(x.group)),
                        str(x.n),
                        _n(x.pred_home, 3),
                        _n(x.obs_home, 3),
                        _n(x.gap_home, 3),
                        _n(x.se_home, 3),
                        _n(x.gap_away, 3),
                    ]
                    for x in gaps.itertuples()
                ],
            )
        )
    conv = d.conversion_home_away(feeding, w)
    out.append("<h3>Transformation des tirs cadrés, domicile et extérieur (2019/20-2022/23)</h3>")
    out.append(
        '<p class="note">Décalage de la cible = poids des tirs cadrés x (taux unique x '
        "tirs cadrés - buts) : négatif = la cible sous-estime les buts.</p>"
    )
    out.append(
        _html_table(
            [
                "Championnat",
                "n",
                "Domicile",
                "Extérieur",
                "Taux unique",
                "Décalage domicile",
                "Décalage extérieur",
            ],
            [
                [
                    x.league,
                    str(x.n),
                    _pct(x.conv_home),
                    _pct(x.conv_away),
                    _pct(x.conv_pooled),
                    _n(x.shift_home, 4),
                    _n(x.shift_away, 4),
                ]
                for x in conv.itertuples()
            ],
        )
    )
    pooled = float(conv.loc[conv["league"] == "ensemble", "conv_pooled"].iloc[0])
    tiers = d.conversion_by_tier(t.dropna(subset=["shots_on_target_home"]), pooled, w)
    out.append("<h3>Transformation selon la force de l'équipe (sélection)</h3>")
    out.append(
        _html_table(
            [
                "Tiers",
                "Équipe à domicile",
                "Concédé par l'équipe à domicile",
                "Équipe à l'extérieur",
                "Décalage de la cible (buts domicile)",
            ],
            [
                [
                    x.tier,
                    _pct(x.conv_home_team),
                    _pct(x.conv_conceded_home_team),
                    _pct(x.conv_away_team),
                    _n(x.target_shift_home, 3),
                ]
                for x in tiers.itertuples()
            ],
        )
    )
    return out + _team_conversion_gaps(t, log, runs_dir)


TEAM_CONVERSION = "dixon_coles_team_conversion"


def _team_conversion_gaps(t: pd.DataFrame, log: pd.DataFrame, runs_dir: Path) -> list[str]:
    """Home-goal gap by home tier: reference vs each (f) selection run (same
    matches, same tiers). Diagnostic only, not a trial."""
    from src.backtest import score_diagnostics as d

    runs = log[(log["model"] == TEAM_CONVERSION) & (log["role"] == "selection")]
    if runs.empty:
        return []
    columns = {"Référence 0.2": t}
    for r in runs.itertuples():
        k = json.loads(r.params).get("sot_team_shrink")
        run = measures(*load_run(r.experiment_id, runs_dir))[["match_id", "exp_home", "exp_away"]]
        columns[f"(f) k = {k:g}"] = t.drop(columns=["exp_home", "exp_away"]).merge(
            run, on="match_id"
        )
    gaps = {name: d.goal_gaps(table, "tier_home").set_index("group")
            for name, table in columns.items()}  # fmt: skip
    overall = {name: float((table["home_goals"] - table["exp_home"]).mean())
               for name, table in columns.items()}  # fmt: skip
    rows = [[tier, *(_n(g.loc[tier, "gap_home"], 3) for g in gaps.values())]
            for tier in ("faible", "moyen", "fort")]  # fmt: skip
    rows.append(["ensemble", *(_n(v, 3) for v in overall.values())])
    return [
        "<h3>Écart domicile par tiers : référence et challenger (f)</h3>",
        '<p class="note">Observé - prédit, buts à domicile par match, mêmes matchs et mêmes '
        "tiers (sélection). Diagnostic sans essai.</p>",
        _html_table(["Tiers de l'équipe à domicile", *columns], rows),
    ]


BETS_TIERS = Path("reports/scores/paris_equipes_fortes.csv")


def _bets_section(path: Path = BETS_TIERS) -> list[str]:
    """Backtest bets against strong home teams (src.backtest.bet_tiers)."""
    if not path.exists():
        return []
    table = pd.read_csv(path)
    groups = ["contre fort domicile", "pour fort domicile", "autres", "tous"]
    main = table[table["group"].isin(groups)].drop_duplicates("group", keep="first")
    main = main.set_index("group").reindex(groups).dropna(how="all")

    def ci(r, name: str) -> str:
        return (f"{_pct(r[name], 2)} [{_pct(r[name + '_low'], 2)} ; "
                f"{_pct(r[name + '_high'], 2)}]")  # fmt: skip

    rows = [[html.escape(g), str(int(r["n"])), _pct(r["share"]), ci(r, "clv"), ci(r, "roi"),
             _pct(r["hit"]), _n(r["odds"], 2)] for g, r in main.iterrows()]  # fmt: skip
    return [
        "<h2>Paris du backtest contre les équipes fortes à domicile (sans essai)</h2>",
        '<p class="note">Paris candidats du backtest Dixon-Coles 0.2 (2022/23-2024/25, '
        "5 championnats), mise fixe d'une unité pour chacun, quelles que soient les règles de "
        "bankroll. « Contre » = victoire extérieure, nul ou moins de 2,5 buts quand l'équipe à "
        "domicile est dans le tiers le plus fort (Elo avant-match, par championnat et saison). "
        "IC 95 % par bootstrap championnat x jour. Détail : python -m src.backtest.bet_tiers."
        "</p>",
        _html_table(["Groupe", "Paris", "Part", "CLV", "ROI", "Gagnés", "Cote moyenne"], rows),
    ]


def _comparison_section(settings, log, tables) -> list[str]:
    out = ["<h2>Comparaisons appariées avec Dixon-Coles</h2>",
           '<p class="note">Différence moyenne challenger - référence par match (négatif = '
           "meilleur), IC 95 % par bootstrap apparié sur blocs championnat x journée. Règle : "
           "« retenu » si les deux mesures s'améliorent sur chaque saison de validation et si "
           "les deux IC sont entièrement négatifs ; « prometteur » sans IC entièrement "
           "négatif. Sélection (règle fixée avant la famille (a), essais 9 et suivants) : "
           "passage en validation seulement si les deux mesures s'améliorent sur chacune des "
           "deux saisons de sélection ; pour les essais antérieurs, le statut indique ce que "
           "la règle aurait donné.</p>"]  # fmt: skip
    rows = []
    for role in ROLES:
        same = log[log["role"] == role]
        ref = same[(same["model"] == "dixon_coles") & (same["note"].fillna("") == "référence")]
        if ref.empty:
            continue
        ref_id = ref.iloc[0]["experiment_id"]
        for r in same[same["experiment_id"] != ref_id].itertuples():
            if r.refit != ref.iloc[0]["refit"]:
                continue
            c = compare_runs(tables[ref_id], tables[r.experiment_id], settings)
            cells = []
            for m in DECISION_METRICS:
                v = c["metrics"][m]
                per = " / ".join(_n(x, 4) for x in v["by_season"].values())
                cells.append(f"{_n(v['mean'])} [{_n(v['low'])} ; {_n(v['high'])}] ({per})")
            if role == "validation":
                status = c["status"]
            else:
                status = "passe en validation" if c["gate"] else "abandonné en sélection"
                if r.trial < GATE_FROM_TRIAL:
                    status += " (règle a posteriori)"
            if not pd.isna(r.note) and str(r.note).startswith("réserve : rho commun"):
                status = "abandonné en sélection, effet nul"
            rows.append([html.escape(r.experiment_id), role, str(c["n"]), *cells, status])
    if not rows:
        return out + ["<p>Aucun challenger évalué pour l'instant.</p>"]
    return out + [_html_table(["Essai", "Rôle", "n", "Log score exact", "Log loss total",
                               "Statut"], rows)]  # fmt: skip


def _page(body: list[str]) -> str:
    return (
        '<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Distribution '
        f"des scores</title><style>{CSS}</style></head><body>{''.join(body)}</body></html>"
    )


# --- CLI ------------------------------------------------------------------------------------


def _parse_overrides(items: Sequence[str]) -> dict[str, Any]:
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key] = json.loads(value) if value[:1] in "[{0123456789-tf" else value
    return out


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Expériences sur la distribution des scores")
    parser.add_argument("--db-url")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="un essai (compte dans le budget de 30)")
    run.add_argument("--model", choices=sorted(MODELS), required=True)
    run.add_argument("--role", choices=sorted(ROLES), required=True)
    run.add_argument("--refit", choices=REFITS, default="daily")
    run.add_argument("--param", action="append", default=[], help="clé=valeur (JSON)")
    run.add_argument("--note", default="")
    sub.add_parser("report", help="rapport HTML de tous les essais")
    args = parser.parse_args(argv)
    settings = load_settings()
    engine = get_engine(args.db_url)
    if args.command == "run":
        row = run_trial(engine, settings, args.model, args.role, _parse_overrides(args.param),
                        args.refit, args.note, progress=print)  # fmt: skip
        print(
            json.dumps(
                {k: row[k] for k in ("experiment_id", "n", "duration_min", *LOSS_COLUMNS)},
                ensure_ascii=False,
            )
        )
        if row["duration_min"] > SLOW_TRIAL_MINUTES:
            print(
                f"Essai au-delà de {SLOW_TRIAL_MINUTES:.0f} min : passer tous les modèles "
                "au réajustement hebdomadaire (--refit weekly)."
            )
        return 0
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(render_report(engine, settings, read_log()), encoding="utf-8")
    print(HTML_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
