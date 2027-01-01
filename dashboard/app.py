"""Streamlit dashboard of the paper bets (texts in French).

    streamlit run dashboard/app.py

Reads the database (DATABASE_URL / settings) and the backtest reports
(reports/, or DASHBOARD_REPORTS_DIR). Read-only: it never writes anything and
never places a bet.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run` only adds dashboard/ to the path
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.alerts.telegram_bot import selection_label  # noqa: E402
from src.backtest.report import criteria_path  # noqa: E402
from src.betting.gap import RESEARCH_STRATEGY as RESEARCH  # noqa: E402
from src.betting.gap import STRATEGY as GAP  # noqa: E402
from src.betting.journal import (  # noqa: E402
    bankroll_curve,
    filter_journal,
    load_journal,
    summarize,
    weekly_clv,
)
from src.config import load_settings  # noqa: E402
from src.dashboard.data import (  # noqa: E402
    MARKET_LABELS,
    all_passed,
    backtest_calibration,
    backtest_criteria,
    latest_predictions_csv,
    live_calibration,
    paper_criteria,
)
from src.db import get_engine  # noqa: E402
from src.models.live import model_version  # noqa: E402

RESULT_LABELS = {"PENDING": "en attente", "WIN": "gagné", "LOSE": "perdu", "VOID": "annulé"}


def fr(x: float, digits: int = 2, signed: bool = False) -> str:
    if pd.isna(x):
        return "-"
    return f"{x:{'+' if signed else ''}.{digits}f}".replace(".", ",")


@st.cache_resource
def engine_for(url: str):
    return get_engine(url)


st.set_page_config(page_title="Paris fictifs", layout="wide")
settings = load_settings()
engine = engine_for(settings.database_url)
reports = Path(os.environ.get("DASHBOARD_REPORTS_DIR", ROOT / "reports"))
tz = settings.timezone
betting = settings.betting
model = settings.live["model"]
version = model_version(settings)
gap_cfg = settings.live.get("gap") or {}
STRATEGIES = {GAP: "Cotes en retard sur Pinnacle (1xBet / Linebet)", "model": "Modèle Dixon-Coles",
              RESEARCH: "Recherche : cotes en retard (Serie B, Championship)"}  # fmt: skip

st.title("Prédiction de matchs : paris fictifs")
strategy = st.radio("Stratégie", list(STRATEGIES), format_func=STRATEGIES.get, horizontal=True)
if strategy == GAP:
    cfg, crit_model, crit_version = gap_cfg, GAP, str(gap_cfg.get("version", "pinnacle_gap-0.1"))
    detail = "1xBet / Linebet (mêmes cotes) comparé au prix juste de Pinnacle, sans modèle"
else:
    cfg, crit_model, crit_version = settings.backtest["go_live_criteria"], model, version
    detail = f"modèle {version}"
st.caption(
    f"{detail} · bankroll fictive depuis le {betting.paper_start:%d/%m/%Y} · "
    f"heures de Dakar. Aucun pari réel n'est passé par ce programme."
)

journal = load_journal(engine, betting.paper_start, strategy)
summary = summarize(engine, settings, journal, strategy)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Bankroll fictive", fr(summary.bankroll), fr(summary.bankroll - betting.initial_bankroll,
                                                      signed=True))  # fmt: skip
c2.metric("Paris réglés / en attente", f"{summary.n_settled} / {summary.n_pending}")
c3.metric("ROI", f"{fr(100 * summary.roi, 1, True)} %" if summary.n_settled else "-")
c4.metric("CLV moyen", f"{fr(100 * summary.mean_clv, 2, True)} %" if summary.n_clv else "-")
if summary.stopped:
    st.error(summary.stop_message)

# --- go-live criteria ---------------------------------------------------------------------
st.header("Critères de passage à l'argent réel")
paper = paper_criteria(summary, cfg)
backtest, note = backtest_criteria(criteria_path(reports / "backtests", crit_model), crit_version)


def show(criteria: list[dict]) -> None:
    for c in criteria:
        text = f"**{c['name']}** : {c['measure']} (seuil {c['threshold']})"
        if c["passed"] is True:
            st.success(text, icon="✅")
        else:
            undecided = c["passed"] is None and "pas assez" not in c["measure"]
            extra = " (pas assez de données)" if undecided else ""
            st.error(text + extra, icon="❌")


left, right = st.columns(2)
with left:
    st.subheader("Paris fictifs (direct)")
    show(paper)
with right:
    st.subheader("Backtest de validation")
    show(backtest)
    st.caption(note)
if all_passed(paper + backtest):
    st.success("Tous les critères sont atteints.")
else:
    st.warning("Critères non tous atteints : pas de passage à l'argent réel.")

# --- bankroll -----------------------------------------------------------------------------
st.header("Bankroll fictive")
curve = bankroll_curve(journal, betting.initial_bankroll, betting.paper_start)
curve["date"] = curve["date"].dt.tz_convert(tz).dt.tz_localize(None)
if len(curve) < 2:
    st.info("Aucun pari fictif réglé pour l'instant.")
st.altair_chart(
    alt.Chart(curve)
    .mark_line(point=True)
    .encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("bankroll:Q", title="Bankroll fictive", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("bankroll:Q", format=".2f")],
    )
)

# --- journal ------------------------------------------------------------------------------
st.header("Journal des paris")
f1, f2, f3 = st.columns(3)
leagues = sorted(set(settings.live_leagues) | set(journal["league"]))
names = {
    code: settings.leagues[code].name if code in settings.leagues else code for code in leagues
}
chosen_leagues = f1.multiselect("Championnat", leagues, default=leagues, format_func=names.get)
chosen_markets = f2.multiselect(
    "Marché", list(MARKET_LABELS), default=list(MARKET_LABELS), format_func=MARKET_LABELS.get
)
today = datetime.now(UTC).astimezone(tz).date()
last_kickoff = (
    journal["kickoff_utc"].max().tz_convert(tz).date() if len(journal) else betting.paper_start
)
default_end = max(today, betting.paper_start, last_kickoff)  # pending bets included
period = f3.date_input(
    "Période (coup d'envoi)", (betting.paper_start, default_end), format="DD/MM/YYYY"
)
start, end = (
    (period[0], period[-1]) if isinstance(period, tuple | list) and period else (None, None)
)
view = filter_journal(journal, chosen_leagues, chosen_markets, start, end, tz)
if view.empty:
    st.info("Aucun pari fictif pour ces filtres.")
else:
    table = pd.DataFrame(
        {
            "Coup d'envoi": view["kickoff_utc"].dt.tz_convert(tz).dt.strftime("%d/%m/%Y %H:%M"),
            "Championnat": view["league"].map(names).fillna(view["league"]),
            "Match": view["home"] + " - " + view["away"],
            "Pari": [
                selection_label(r.market, r.selection, r.home, r.away) for r in view.itertuples()
            ],  # fmt: skip
            "Cote prise": view["price_taken"].map(fr),
            "Bookmaker": view["bookmaker"].fillna("-"),
            "Clôture de référence (AvgC juste)": view["closing_price"].map(fr),
            "Avantage": (100 * view["edge"]).map(lambda x: f"{fr(x, 1, True)} %"),
            "Mise": view["stake"].map(fr),
            "Résultat": view["result"].map(RESULT_LABELS).fillna(view["result"]),
            "Gain/perte": view["pnl"].map(lambda x: fr(x, signed=True)),
            "CLV": (100 * view["clv"]).map(lambda x: "-" if pd.isna(x) else f"{fr(x, 1, True)} %"),
        }
    )
    st.dataframe(table, hide_index=True)
    st.caption(f"{len(view)} pari(s) affiché(s).")

# --- weekly CLV ---------------------------------------------------------------------------
st.header("CLV moyen par semaine")
weekly = weekly_clv(view if not view.empty else journal.iloc[0:0], tz)
if weekly.empty:
    st.info("Aucune cote de clôture relevée pour l'instant.")
else:
    weekly["clv_pct"] = 100 * weekly["mean_clv"]
    st.altair_chart(
        alt.Chart(weekly)
        .mark_bar()
        .encode(
            x=alt.X("week:N", title="Semaine", sort=None),
            y=alt.Y("clv_pct:Q", title="CLV moyen (%)"),
            color=alt.condition("datum.clv_pct > 0", alt.value("#2e7d32"), alt.value("#c62828")),
            tooltip=[
                alt.Tooltip("week:N", title="Semaine"),
                alt.Tooltip("n:Q", title="Paris"),
                alt.Tooltip("clv_pct:Q", title="CLV (%)", format="+.2f"),
            ],  # fmt: skip
        )
    )

# --- calibration --------------------------------------------------------------------------
st.header("Calibration du modèle")
if strategy == GAP:
    st.info("Cette stratégie n'utilise pas de modèle : choisir « Modèle Dixon-Coles » en haut.")
    st.stop()
s1, s2 = st.columns(2)
source = s1.radio("Source", ["Direct", "Backtest (validation)"], horizontal=True)
market = s2.radio("Marché", list(MARKET_LABELS), format_func=MARKET_LABELS.get, horizontal=True)
if source == "Direct":
    calib = live_calibration(engine, version, market)
    origin = f"prédictions réelles du modèle {version} dont le résultat est connu"
else:
    path = latest_predictions_csv(reports / "backtests", model)
    calib = (
        backtest_calibration(path, today, market)
        if path
        else pd.DataFrame(columns=["bin", "predicted", "observed", "n"])
    )
    origin = f"fichier {path.name}" if path else "aucun fichier de backtest"
n = int(calib["n"].sum()) if len(calib) else 0
st.caption(f"Source : {origin} · {n} probabilité(s). La diagonale = calibration parfaite.")
if n == 0:
    st.info("Pas encore de données pour cette source.")
else:
    if n < 300:
        st.warning("Moins de 300 probabilités : courbe encore très bruitée.")
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]}))
        .mark_line(strokeDash=[4, 4], color="gray")
        .encode(x="x:Q", y="y:Q")
    )
    points = (
        alt.Chart(calib)
        .mark_line(point=True)
        .encode(
            x=alt.X("predicted:Q", title="Probabilité prédite", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("observed:Q", title="Fréquence observée", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("predicted:Q", title="Prédite", format=".3f"),
                alt.Tooltip("observed:Q", title="Observée", format=".3f"),
                alt.Tooltip("n:Q", title="Effectif"),
            ],  # fmt: skip
        )
    )
    st.altair_chart(diagonal + points)
