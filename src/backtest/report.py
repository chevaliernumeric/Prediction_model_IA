"""HTML backtest report.

    python -m src.backtest.report --model dixon_coles --from 2021-08-01

Writes reports/backtest_<model>_<from>.html (self-contained: charts are
embedded PNG, every chart also has its table) and the per-match predictions
and paper bets as CSV under reports/backtests/. The held-out season (last
complete season) is only computed with --final-test; its first consultation
is recorded in the database and shown in a separate section.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.backtest.final_test import (  # noqa: E402
    get_view,
    held_out_start,
    register_view,
    tuned_parameters,
)
from src.backtest.pipeline import METHODS, BacktestResult, reliability, run_backtest  # noqa: E402
from src.config import PROJECT_ROOT, load_settings  # noqa: E402
from src.db import get_engine  # noqa: E402

# Reference palette (dataviz skill), light mode: categorical slots 1-3.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
METHOD_LABEL = {"flat": "Mise fixe 1 %", "kelly": "Quart de Kelly (plafond 2 %)"}
MARKET_LABEL = {"1x2": "1X2", "ou25": "Plus/moins 2,5"}


# --- formatting -----------------------------------------------------------------------


def _num(v, fmt: str = "{:.4f}") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return "—"
    return fmt.format(v)


def _pct(v, digits: int = 1) -> str:
    return _num(v, f"{{:+.{digits}%}}").replace(".", ",")


def _dec(v, fmt: str = "{:.4f}") -> str:
    return _num(v, fmt).replace(".", ",")


def _table(headers: list[str], rows: list[list[str]], caption: str = "") -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    cap = f"<caption>{html.escape(caption)}</caption>" if caption else ""
    return f"<table>{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


# --- charts ---------------------------------------------------------------------------


def _style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NEUTRAL)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img alt="graphique" src="data:image/png;base64,{data}">'


def chart_scores(scores: pd.DataFrame, seasons: list[str]) -> str:
    """Log loss per season: model used for bets vs pre-closing and closing market."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    sources = [
        ("model_used", "Modèle retenu"),
        ("preclosing", "Marché avant-match"),
        ("closing", "Marché clôture"),
    ]
    for ax, market in zip(axes, ("1x2", "ou25"), strict=True):
        _style(ax)
        x = np.arange(len(seasons))
        for color, (source, label) in zip(SERIES, sources, strict=True):
            vals = [
                scores.loc[
                    (scores["group"] == s)
                    & (scores["market"] == market)
                    & (scores["source"] == source),
                    "log_loss",
                ].squeeze()
                for s in seasons
            ]
            ax.plot(
                x,
                np.asarray(vals, dtype=float),
                color=color,
                linewidth=2,
                marker="o",
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=2,
                label=label,
            )
        ax.set_xticks(x, [s.replace("-", "/") for s in seasons])
        ax.set_title(
            f"Log loss {MARKET_LABEL[market]} (plus bas = meilleur)",
            color=TEXT,
            fontsize=10,
            loc="left",
        )
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT)
    return _png(fig)


def chart_reliability(pred: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, market in zip(axes, ("1x2", "ou25"), strict=True):
        _style(ax)
        ax.plot(
            [0, 1], [0, 1], color=NEUTRAL, linewidth=1, linestyle="--", label="Calibration parfaite"
        )
        for color, source, label in (
            (SERIES[0], "model_raw", "Modèle brut"),
            (SERIES[1], "model_calibrated", "Modèle calibré"),
        ):
            curve = reliability(pred, market, source)
            if len(curve):
                ax.plot(
                    curve["mean_predicted"],
                    curve["observed"],
                    color=color,
                    linewidth=2,
                    marker="o",
                    markersize=8,
                    markeredgecolor="white",
                    markeredgewidth=2,
                    label=label,
                )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Probabilité prédite", color=TEXT_2, fontsize=9)
        ax.set_ylabel("Fréquence observée", color=TEXT_2, fontsize=9)
        ax.set_title(f"Calibration {MARKET_LABEL[market]}", color=TEXT, fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT)
    return _png(fig)


def chart_bankroll(sims: dict, keys: list[str], initial: float) -> str:
    """Bankroll after each settled bet, against time (one panel per period)."""
    import matplotlib.dates as mdates

    n = len(keys)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 2.8 * rows), squeeze=False)
    for ax, key in zip(axes.ravel(), keys, strict=False):
        _style(ax)
        ax.axhline(initial, color=NEUTRAL, linewidth=1, linestyle="--")
        for color, method in zip(SERIES, METHODS, strict=False):
            curve = sims[(key, method)].curve
            times = pd.to_datetime(curve["time"], utc=True)
            if times.notna().any():
                times = times.fillna(times.dropna().iloc[0])  # starting bankroll
                ax.step(
                    times,
                    curve["bankroll"],
                    where="post",
                    color=color,
                    linewidth=2,
                    label=METHOD_LABEL[method],
                )
        title = "Toutes saisons enchaînées" if key == "continu" else key.replace("-", "/")
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.tight_layout()
    return _png(fig)


# --- sections -------------------------------------------------------------------------


def _scores_section(scores: pd.DataFrame, groups: list[str]) -> str:
    out = []
    for market in ("1x2", "ou25"):
        rows = []
        for g in groups:
            part = scores[(scores["group"] == g) & (scores["market"] == market)]
            for r in part.itertuples():
                name = "Validation (toutes)" if g == "validation" else g.replace("-", "/")
                rows.append(
                    [
                        name,
                        html.escape(r.label),
                        str(r.n),
                        _dec(r.log_loss),
                        _dec(r.brier),
                        _dec(r.ece),
                    ]
                )
        out.append(
            _table(
                ["Saison", "Probabilités", "Matchs", "Log loss", "Brier", "ECE"],
                rows,
                f"Scores {MARKET_LABEL[market]} (mêmes matchs pour toutes les sources)",
            )
        )
    return "".join(out)


def _betting_section(sims: dict, keys: list[str]) -> str:
    rows = []
    for key in keys:
        for method in METHODS:
            if (key, method) not in sims:
                continue
            s = sims[(key, method)].summary
            name = "Toutes saisons enchaînées" if key == "continu" else key.replace("-", "/")
            stop = "oui" if s["stopped_at"] else "non"
            rows.append(
                [
                    name,
                    METHOD_LABEL[method],
                    str(s["n_bets"]),
                    _dec(s["staked"], "{:.2f}"),
                    _dec(s["profit"], "{:+.2f}"),
                    _pct(s["roi"]),
                    _pct(-s["max_drawdown"]),
                    _pct(s["mean_clv"], 2),
                    _num(s["share_clv_positive"], "{:.0%}"),
                    _dec(s["final_bankroll"], "{:.2f}"),
                    str(s["n_skipped_caps"]),
                    str(s.get("n_rejected_calibration", 0)),
                    str(s.get("n_review", 0)),
                    stop,
                ]
            )
    headers = [
        "Période",
        "Mise",
        "Paris",
        "Misé",
        "Gain",
        "ROI",
        "Drawdown max",
        "CLV moyen",
        "CLV > 0",
        "Bankroll finale",
        "Écartés (plafonds)",
        "Écartés (calibration)",
        "À vérifier",
        "Arrêt -20 %",
    ]
    return _table(headers, rows, "Paris fictifs (bankroll initiale 100 par période)")


def _calibration_table(result: BacktestResult) -> str:
    rows = []
    for season, counts in result.calibration_n.items():
        cells = [season.replace("-", "/")]
        for m in ("1x2", "ou25"):
            n = counts.get(m, 0)
            cells.append(f"oui ({n} prédictions)" if n else "non (historique insuffisant)")
        rows.append(cells)
    return _table(
        ["Saison", "Calibration 1X2", "Calibration +/-2,5"],
        rows,
        "Calibration isotonique entraînée sur les saisons précédentes uniquement",
    )


def _reliability_table(pred: pd.DataFrame) -> str:
    rows = []
    for market in ("1x2", "ou25"):
        for source, label in (("model_raw", "brut"), ("model_calibrated", "calibré")):
            for r in reliability(pred, market, source).itertuples():
                rows.append(
                    [
                        MARKET_LABEL[market],
                        label,
                        f"{r.bin_low:.0%}–{r.bin_high:.0%}",
                        str(r.n),
                        _dec(r.mean_predicted, "{:.3f}"),
                        _dec(r.observed, "{:.3f}"),
                    ]
                )
    return _table(
        ["Marché", "Modèle", "Tranche", "n", "Prédit moyen", "Observé"],
        rows,
        "Courbe de calibration par tranches de 10 %",
    )


def _criteria_section(result: BacktestResult) -> str:
    rows = []
    for c in result.criteria:
        status = {
            True: '<span class="ok">✔ atteint</span>',
            False: '<span class="ko">✘ non atteint</span>',
            None: '<span class="na">? indéterminé</span>',
        }[c.passed]
        rows.append([html.escape(c.name), html.escape(c.measure), html.escape(c.threshold), status])
    verdict = (
        '<p class="ok">Tous les critères sont atteints sur la validation.</p>'
        if all(c.passed for c in result.criteria)
        else '<p class="ko">Critères non tous atteints : pas de passage à l\'argent réel.</p>'
    )
    return _table(["Critère", "Mesure (validation)", "Seuil", "État"], rows) + verdict


def _final_section(result: BacktestResult, status, view, settings) -> str:
    season = result.final_test_season.replace("-", "/")
    parts = [f"<h2>Test final — saison {season}</h2>"]
    if result.final_pred is None:
        seen = (
            f"Première consultation enregistrée le {view.first_viewed_at:%d/%m/%Y à %H:%M} UTC."
            if view is not None
            else "Jamais consulté."
        )
        parts.append(
            f"<p>Saison réservée, non calculée dans ce rapport (option --final-test). {seen}</p>"
        )
        return "".join(parts)
    if status is None:
        raise ValueError("final-test results need the recorded first consultation (status)")
    when = status.first_viewed_at.astimezone(UTC)
    parts.append(
        f"<p><strong>Date de première consultation : {when:%d/%m/%Y à %H:%M} UTC"
        f"{' (maintenant)' if status.first_view_now else ''}.</strong> "
        "Aucun paramètre ne doit être ajusté après cette date.</p>"
    )
    if status.params_changed:
        parts.append(
            '<p class="alert">⚠ Les paramètres ont changé depuis la première '
            "consultation : ce test final n'est plus une mesure sans biais.</p>"
        )
    if result.final_scores is not None:
        parts.append(_scores_section(result.final_scores, [result.final_test_season]))
    keys = [result.final_test_season]
    parts.append(_betting_section(result.final_sims, keys))
    parts.append(chart_bankroll(result.final_sims, keys, settings.betting.initial_bankroll))
    return "".join(parts)


CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;max-width:1150px;
margin:24px auto;padding:0 16px;line-height:1.45}
h1{font-size:22px}h2{font-size:18px;margin-top:32px;border-bottom:1px solid #e6e6e6}
table{border-collapse:collapse;margin:12px 0;font-size:13px;font-variant-numeric:tabular-nums}
caption{text-align:left;font-weight:600;padding:4px 0;color:#191919}
th,td{border-bottom:1px solid #e6e6e6;padding:4px 8px;text-align:right}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
th{color:#666666;font-weight:600}
img{max-width:100%}
.ok{color:#008a17;font-weight:600}.ko{color:#c62828;font-weight:600}.na{color:#666666}
.alert{background:#fdecea;color:#b71c1c;border:1px solid #c62828;padding:8px 12px;font-weight:600}
.final{border:2px solid #191919;padding:4px 16px 16px;margin-top:32px}
.note{color:#666666;font-size:13px}
"""


def render_html(result: BacktestResult, settings, status=None, view=None) -> str:
    seasons = result.validation_seasons
    keys = [*seasons, "continu"]
    pred = result.pred
    b = settings.betting
    now = datetime.now(UTC)
    body = [
        f"<h1>Backtest {html.escape(result.model)} ({html.escape(result.model_version)})</h1>",
        f'<p class="note">Généré le {now:%d/%m/%Y à %H:%M} UTC. Prédictions depuis le '
        f"{result.start:%d/%m/%Y}, journée par journée : le modèle est réajusté à chaque relevé "
        "de cotes (mardi et vendredi 12:00 UTC) avec les seuls résultats connus à ce moment. "
        f"{len(pred)} matchs de validation, saisons {', '.join(seasons)}.</p>",
        f'<p class="note">Paris : avantage &gt; {b.edge_threshold:.0%} au meilleur prix '
        f"avant-match parmi les bookmakers nommés, cotes entre {b.min_odds:.2f} et "
        f"{b.max_odds:.2f}, un pari au plus par match et par marché. Les cotes « avant-match » "
        "de football-data (relevé du vendredi ou du mardi) remplacent les cotes d'ouverture, "
        "absentes de la source. CLV mesuré contre la clôture Pinnacle, sinon la moyenne de "
        "clôture, marge retirée.</p>",
        "<h2>Critères de passage à l'argent réel</h2>",
        _criteria_section(result),
        "<h2>Qualité des probabilités</h2>",
        chart_scores(result.scores, seasons),
        _scores_section(result.scores, [*seasons, "validation"]),
        "<h2>Calibration</h2>",
        chart_reliability(pred),
        _calibration_table(result),
        _reliability_table(pred),
        _bins_table(result, settings),
        "<h2>Paris fictifs par saison</h2>",
        chart_bankroll(result.sims, keys, b.initial_bankroll),
        _betting_section(result.sims, keys),
    ]
    if result.model == "dixon_coles":
        body.append(
            '<p class="note">Note : xi (décroissance temporelle de Dixon-Coles) a été '
            "choisi sur 2024/25 ; les chiffres de cette saison sont donc légèrement "
            "optimistes.</p>"
        )
    body.append(f'<div class="final">{_final_section(result, status, view, settings)}</div>')
    title = f"Backtest {result.model}"
    return (
        f'<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>{title}</title>'
        f"<style>{CSS}</style></head><body>{''.join(body)}</body></html>"
    )


def _bins_table(result: BacktestResult, settings) -> str:
    """Bins that live paper betting will accept, with the current thresholds."""
    if result.bins is None:
        return "<p>Aucune tranche : pas de prédiction de validation.</p>"
    b = settings.betting
    rows = []
    for market, bins in result.bins.markets.items():
        for x in bins:
            ok = x.is_good(b.bin_min_count, b.bin_max_gap, b.bin_z)
            state = '<span class="ok">oui</span>' if ok else '<span class="ko">non</span>'
            rows.append([
                "1X2" if market == "1X2" else "Plus/moins 2,5", x.label(), str(x.n),
                _dec(x.mean_predicted, "{:.3f}"), _dec(x.observed, "{:.3f}"),
                _dec(x.gap, "{:.3f}"), _dec(x.tolerance(b.bin_max_gap, b.bin_z), "{:.3f}"), state,
            ])  # fmt: skip
    caption = (
        f"Tranches utilisables pour les paris fictifs (n ≥ {b.bin_min_count}, écart ≤ "
        f"min({_dec(b.bin_max_gap, '{:.2f}')} ; {_dec(b.bin_z, '{:.0f}')} erreurs-types))"
    )
    headers = ["Marché", "Tranche", "n", "Prédit", "Observé", "Écart", "Tolérance", "Utilisable"]
    return _table(headers, rows, caption)


def write_bins(result: BacktestResult, out_dir: Path) -> Path | None:
    """Calibration bins read by src.betting.filters (validation seasons only)."""
    from src.betting.filters import bins_path

    if result.bins is None:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    result.bins.meta.update(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        start=f"{result.start:%Y-%m-%d}",
    )
    path = bins_path(out_dir, result.model)
    path.write_text(result.bins.to_json(), encoding="utf-8")
    return path


def criteria_path(directory: Path, model: str) -> Path:
    return directory / f"{model}_criteria.json"


def write_criteria(result: BacktestResult, out_dir: Path) -> Path:
    """Go-live criteria of the validation backtest, read by the dashboard."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": result.model,
        "model_version": result.model_version,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "validation_seasons": list(result.validation_seasons),
        "criteria": [
            {"name": c.name, "measure": c.measure, "threshold": c.threshold, "passed": c.passed}
            for c in result.criteria
        ],
    }
    path = criteria_path(out_dir, result.model)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_csv(result: BacktestResult, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}_predictions.csv"]
    result.pred.to_csv(paths[0], index=False)
    for method in METHODS:
        path = out_dir / f"{stem}_bets_{method}.csv"
        result.sims[("continu", method)].bets.to_csv(path, index=False)
        paths.append(path)
    if result.final_pred is not None:
        path = out_dir / f"{stem}_final_test_predictions.csv"
        result.final_pred.to_csv(path, index=False)
        paths.append(path)
        for (_, method), sim in result.final_sims.items():
            path = out_dir / f"{stem}_final_test_bets_{method}.csv"
            sim.bets.to_csv(path, index=False)
            paths.append(path)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Rapport de backtest glissant")
    parser.add_argument("--model", choices=["dixon_coles", "elo"], default="dixon_coles")
    parser.add_argument("--from", dest="start", default="2021-08-01", help="AAAA-MM-JJ")
    parser.add_argument("--leagues", nargs="+", default=settings.history_leagues)
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="calcule aussi la saison réservée (enregistre la consultation)",
    )
    parser.add_argument("--db-url")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args(argv)

    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    held = held_out_start(datetime.now(settings.timezone).date())
    engine = get_engine(args.db_url)
    status = None
    if args.final_test:
        # Recorded before computing: looking at the results counts as consulting.
        status = register_view(engine, held, args.model, tuned_parameters(settings))
    view = get_view(engine, held, args.model)
    result = run_backtest(
        engine, settings, args.model, start, held, args.leagues, final_test=args.final_test
    )
    result.params = tuned_parameters(settings)
    engine.dispose()

    stem = f"{args.model}_{start:%Y-%m-%d}"
    html_path = args.output_dir / f"backtest_{stem}.html"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    html_path.write_text(render_html(result, settings, status, view), encoding="utf-8")
    csvs = write_csv(result, args.output_dir / "backtests", stem)
    bins_file = write_bins(result, args.output_dir / "backtests")
    write_criteria(result, args.output_dir / "backtests")

    print(f"Rapport : {html_path}")
    for c in result.criteria:
        state = {True: "atteint", False: "NON atteint", None: "indéterminé"}[c.passed]
        print(f"  {c.name} : {c.measure} (seuil {c.threshold}) -> {state}")
    print("CSV : " + ", ".join(str(p) for p in csvs))
    if bins_file:
        print(f"Tranches de calibration pour les paris fictifs : {bins_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
