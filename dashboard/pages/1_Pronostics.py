"""Dashboard page: goal (full match and first half), corner and card forecasts
of the upcoming matches.

Read-only. Forecasts come from the score_forecasts table (7 h task or
`python -m src.models.forecasts`); the reliability tables from
reports/scores/calibration_marches.csv (`python -m src.backtest.goal_markets_check`)
reports/corners/calibration_corners.csv (`python -m src.backtest.corners_eval`) and
reports/cards/calibration_cartons_*.csv (`python -m src.backtest.cards_eval`) and
reports/half_time/calibration_mi_temps.csv (`python -m src.backtest.half_time_eval`).
Information only: never used for paper bets.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import streamlit as st  # noqa: E402

from src.alerts.forecast_messages import (  # noqa: E402
    LINE_NOTE,
    LINE_SUFFIX,
    NOTE,
    ODDS_ONLY_NOTE,
    UNTESTED,
)
from src.betting.gap import match_labels  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.dashboard.forecasts import (  # noqa: E402
    CALIBRATION_FILE,
    CORNERS_CALIBRATION_FILE,
    HALF_TIME_CALIBRATION_FILE,
    REDS_CALIBRATION_FILE,
    YELLOWS_CALIBRATION_FILE,
    calibration_view,
    card_table,
    corner_table,
    half_time_table,
    matrix_long,
    shown_table,
    total_corners,
)
from src.db import get_engine  # noqa: E402
from src.models.cards import RED_MARKETS, YELLOW_MARKETS  # noqa: E402
from src.models.corner_markets import CORNER_MARKETS  # noqa: E402
from src.models.forecasts import CORNERS, GOALS_HT, REDS, YELLOWS, latest  # noqa: E402
from src.models.goal_markets import probabilities, top_scores  # noqa: E402
from src.models.half_time import HT_MARKETS  # noqa: E402


@st.cache_resource
def engine_for(url: str):
    return get_engine(url)


st.set_page_config(page_title="Pronostics", layout="wide")
settings = load_settings()
engine = engine_for(settings.database_url)
reports = Path(os.environ.get("DASHBOARD_REPORTS_DIR", ROOT / "reports"))
tz = settings.timezone

st.title("Pronostics : buts, mi-temps, corners et cartons")
st.caption(NOTE)

hours = st.slider("Matchs des prochaines heures", 6, 72, 24, step=6)
now = datetime.now(UTC)
found = latest(engine, now - timedelta(hours=2), now + timedelta(hours=hours))
by_kind = {
    kind: {f.match_id: f for f in latest(engine, now - timedelta(hours=2),
                                         now + timedelta(hours=hours), kind)}
    for kind in (GOALS_HT, CORNERS, YELLOWS, REDS)
}  # fmt: skip
corners_by_match = by_kind[CORNERS]
if not found:
    st.info("Aucun pronostic enregistré pour cette période (calculés à 7 h, ou "
            "`python -m src.models.forecasts`).")  # fmt: skip
else:
    labels = match_labels(engine, [f.match_id for f in found])

    def label(f) -> str:
        league, kickoff, home, away = labels[f.match_id]
        name = settings.leagues[league].name if league in settings.leagues else league
        return f"{kickoff.astimezone(tz):%d/%m %H:%M} · {name} · {home} - {away}"

    choice = st.selectbox("Match", found, format_func=label)
    league, kickoff, home, away = labels[choice.match_id]
    p = probabilities(choice.matrix)
    computed = choice.computed_at.astimezone(tz)
    warning = ODDS_ONLY_NOTE if league in settings.forecast_only_leagues else UNTESTED
    st.caption(f"{choice.model_version}, calculé le {computed:%d/%m à %H:%M}"
               + ("" if league in settings.model_leagues else f" · {warning}"))  # fmt: skip
    if choice.model_version.endswith(LINE_SUFFIX):
        st.caption(LINE_NOTE)
    cols = st.columns(5)
    cols[0].metric(f"Victoire {home}", f"{100 * p['home']:.0f} %")
    cols[1].metric("Match nul", f"{100 * p['draw']:.0f} %")
    cols[2].metric(f"Victoire {away}", f"{100 * p['away']:.0f} %")
    cols[3].metric("Buts attendus", f"{p['exp_home']:.1f} - {p['exp_away']:.1f}".replace(".", ","))
    best = top_scores(choice.matrix, 1)[0]
    cols[4].metric("Score le plus probable", f"{best[0]}-{best[1]} ({100 * best[2]:.0f} %)")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Toutes les issues")
        st.dataframe(shown_table(choice.matrix, home, away), hide_index=True, height=640)
    with right:
        st.subheader("Scores exacts (%)")
        grid = matrix_long(choice.matrix, 5)
        base = alt.Chart(grid).encode(
            x=alt.X("ext:O", title=f"Buts {away}"), y=alt.Y("dom:O", title=f"Buts {home}")
        )
        heat = base.mark_rect().encode(
            color=alt.Color("pct:Q", legend=None, scale=alt.Scale(scheme="blues"))
        )
        text = base.mark_text(fontSize=12).encode(
            text=alt.Text("pct:Q", format=".1f"),
            color=alt.condition("datum.pct > 8", alt.value("white"), alt.value("black")),
        )
        st.altair_chart((heat + text).properties(height=360), width="stretch")
        st.caption("Dernière ligne / colonne : 5 buts ou plus.")

    st.subheader("Première mi-temps")
    half = by_kind[GOALS_HT].get(choice.match_id)
    if half is None:
        st.info("Pas de pronostic de première mi-temps pour ce match.")
    else:
        ph = probabilities(half.matrix, HT_MARKETS)
        st.caption(f"{half.model_version}, calculé le "
                   f"{half.computed_at.astimezone(tz):%d/%m à %H:%M}")  # fmt: skip
        hcols = st.columns(5)
        hcols[0].metric(f"{home} mène à la pause", f"{100 * ph['ht_home']:.0f} %")
        hcols[1].metric("Égalité à la pause", f"{100 * ph['ht_draw']:.0f} %")
        hcols[2].metric(f"{away} mène à la pause", f"{100 * ph['ht_away']:.0f} %")
        hcols[3].metric("Plus de 0,5 but", f"{100 * ph['ht_over_005']:.0f} %")
        hcols[4].metric("Plus de 1,5 but", f"{100 * ph['ht_over_015']:.0f} %")
        hleft, hright = st.columns([3, 2])
        with hleft:
            st.dataframe(half_time_table(half.matrix, home, away), hide_index=True, height=520)
        with hright:
            hgrid = matrix_long(half.matrix, 3)
            hbase = alt.Chart(hgrid).encode(
                x=alt.X("ext:O", title=f"Buts {away} (1re mi-temps)"),
                y=alt.Y("dom:O", title=f"Buts {home} (1re mi-temps)"),
            )
            hheat = hbase.mark_rect().encode(
                color=alt.Color("pct:Q", legend=None, scale=alt.Scale(scheme="blues"))
            )
            htext = hbase.mark_text(fontSize=12).encode(
                text=alt.Text("pct:Q", format=".1f"),
                color=alt.condition("datum.pct > 15", alt.value("white"), alt.value("black")),
            )
            st.altair_chart((hheat + htext).properties(height=300), width="stretch")
            st.caption("Score à la pause (%). Dernière ligne / colonne : 3 buts ou plus.")

    st.subheader("Corners")
    corner = corners_by_match.get(choice.match_id)
    if corner is None:
        st.info("Pas de pronostic de corners pour ce match.")
    else:
        pc = probabilities(corner.matrix, CORNER_MARKETS)
        st.caption(f"{corner.model_version}, calculé le "
                   f"{corner.computed_at.astimezone(tz):%d/%m à %H:%M}")  # fmt: skip
        ccols = st.columns(4)
        ccols[0].metric(
            "Corners attendus", f"{pc['exp_home']:.1f} - {pc['exp_away']:.1f}".replace(".", ",")
        )
        ccols[1].metric("Plus de 9,5 corners", f"{100 * pc['c_over_095']:.0f} %")
        ccols[2].metric(f"Plus de corners {home}", f"{100 * pc['c_home_more']:.0f} %")
        ccols[3].metric(f"Plus de corners {away}", f"{100 * pc['c_away_more']:.0f} %")
        cleft, cright = st.columns([3, 2])
        with cleft:
            st.dataframe(corner_table(corner.matrix, home, away), hide_index=True, height=520)
        with cright:
            totals = total_corners(corner.matrix)
            bars = (
                alt.Chart(totals)
                .mark_bar()
                .encode(
                    x=alt.X("total:N", sort=alt.SortField("ordre"), title="Total de corners"),
                    y=alt.Y("pct:Q", title="Probabilité (%)"),
                    tooltip=[alt.Tooltip("total:N"), alt.Tooltip("pct:Q", format=".1f")],
                )
            )
            st.altair_chart(bars.properties(height=360), width="stretch")

    st.subheader("Cartons (comptage football-data)")
    yellow = by_kind[YELLOWS].get(choice.match_id)
    red = by_kind[REDS].get(choice.match_id)
    if yellow is None and red is None:
        st.info("Pas de pronostic de cartons pour ce match.")
    else:
        kcols = st.columns(4)
        if yellow is not None:
            py = probabilities(yellow.matrix, YELLOW_MARKETS)
            st.caption(f"{yellow.model_version}, calculé le "
                       f"{yellow.computed_at.astimezone(tz):%d/%m à %H:%M}")  # fmt: skip
            kcols[0].metric(
                "Jaunes attendus", f"{py['exp_home']:.1f} - {py['exp_away']:.1f}".replace(".", ",")
            )
            kcols[1].metric("Plus de 4,5 jaunes", f"{100 * py['y_over_045']:.0f} %")
            kcols[2].metric(f"Plus de jaunes {away}", f"{100 * py['y_away_more']:.0f} %")
        if red is not None:
            pr = probabilities(red.matrix, RED_MARKETS)
            kcols[3].metric("Au moins un rouge", f"{100 * pr['r_any']:.0f} %")
        kleft, kright = st.columns([3, 2])
        with kleft:
            st.dataframe(card_table(yellow.matrix if yellow else None,
                                    red.matrix if red else None, home, away),
                         hide_index=True, height=480)  # fmt: skip
        if yellow is not None:
            with kright:
                ybars = alt.Chart(total_corners(yellow.matrix, 0, 8)).mark_bar().encode(
                    x=alt.X("total:N", sort=alt.SortField("ordre"), title="Total de jaunes"),
                    y=alt.Y("pct:Q", title="Probabilité (%)"),
                    tooltip=[alt.Tooltip("total:N"), alt.Tooltip("pct:Q", format=".1f")],
                )  # fmt: skip
                st.altair_chart(ybars.properties(height=360), width="stretch")

st.header("Fiabilité sur les saisons passées")
for title, path, command in (
    ("Buts", reports / "scores" / CALIBRATION_FILE, "python -m src.backtest.goal_markets_check"),
    ("Buts en première mi-temps", reports / "half_time" / HALF_TIME_CALIBRATION_FILE,
     "python -m src.backtest.half_time_eval"),
    ("Corners", reports / "corners" / CORNERS_CALIBRATION_FILE,
     "python -m src.backtest.corners_eval"),
    ("Cartons jaunes", reports / "cards" / YELLOWS_CALIBRATION_FILE,
     "python -m src.backtest.cards_eval"),
    ("Cartons rouges", reports / "cards" / REDS_CALIBRATION_FILE,
     "python -m src.backtest.cards_eval"),
):  # fmt: skip
    st.subheader(title)
    calib = calibration_view(path)
    if calib is None:
        st.info(f"Pas encore de contrôle : lancer `{command}`.")
    else:
        table, meta = calib
        st.caption(meta)
        st.dataframe(table, hide_index=True, height=520)
