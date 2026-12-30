"""Dashboard page: live reliability of the stored forecasts against the results
(src.models.forecast_review). Read-only, information only."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.alerts.forecast_messages import REVIEW_NOTE  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.dashboard.forecasts import calibration_table, comparison_table  # noqa: E402
from src.db import get_engine  # noqa: E402
from src.models.forecast_review import review  # noqa: E402


@st.cache_resource
def engine_for(url: str):
    return get_engine(url)


st.set_page_config(page_title="Fiabilité", layout="wide")
settings = load_settings()
st.title("Fiabilité des pronostics en direct")
result = review(engine_for(settings.database_url), settings, datetime.now(UTC))
rules = result.rules
if result.since is None:
    st.info("Aucun match joué avec un pronostic enregistré.")
    st.stop()

st.caption(
    f"Matchs depuis le {result.since.astimezone(settings.timezone):%d/%m/%Y}. Dernier pronostic "
    f"calculé avant le coup d'envoi. Pas de verdict sous {rules.min_matches} matchs ; « à "
    f"surveiller » si |z| >= {rules.watch_z:.0f}. {REVIEW_NOTE}"
)
if result.unmeasured:
    st.caption(f"{result.unmeasured} match(s) de compétitions sans résultats collectés : "
               "non mesuré(s).")  # fmt: skip

st.header("Buts : comparaison avec le marché")
st.caption("Log loss moyenne sur les mêmes matchs, plus bas = meilleur. Un écart plus petit que "
           "la marge n'est pas significatif.")  # fmt: skip
for title, rows, first, second in (
    ("Dernier pronostic contre clôture moyenne", result.closing, "Pronostic", "Clôture"),
    ("Ancré sur Pinnacle contre Dixon-Coles", result.anchored, "Ancré", "Dixon-Coles"),
    ("Dont total déduit d'une autre ligne de Pinnacle", result.other_lines, "Ancré", "Dixon-Coles"),
):
    st.subheader(title)
    if not rows:
        st.info("Aucun match comparable pour l'instant.")
        continue
    if rows[0].n < rules.min_matches:
        st.warning(f"Trop tôt pour conclure : {rows[0].n} / {rules.min_matches} matchs.")
    st.dataframe(comparison_table(rows, first, second), hide_index=True)

st.header("Toutes les issues : prédit contre observé")
for k in result.kinds:
    st.subheader(k.kind.name)
    late = f" · {k.missing} sans résultat publié" if k.missing else ""
    st.caption(f"{k.n} match(s) mesuré(s){late}")
    if not k.n:
        st.info("Aucun match mesuré pour l'instant.")
        continue
    if not k.enough:
        st.warning(f"Trop tôt pour conclure : {k.n} / {rules.min_matches} matchs.")
    st.dataframe(calibration_table(k.table), hide_index=True)
