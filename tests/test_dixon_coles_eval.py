"""End-to-end test of the Dixon-Coles evaluation on a fictitious league."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.backtest.dixon_coles_eval import evaluate, format_summary, main, walk_forward
from src.collect.football_data import season_start_for
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.features.data import load_matches
from src.models.dixon_coles import DixonColesParams
from tests.synthetic import league_engine


@pytest.fixture
def settings():
    return load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")


@pytest.fixture
def engine():
    eng = league_engine([2019, 2020, 2021, 2022], odds_season="2022-2023")
    yield eng
    eng.dispose()


def test_walk_forward_fits_only_before_each_as_of(engine):
    matches = load_matches(engine)
    pred = walk_forward(matches, ["E0"], "2022-2023", DixonColesParams(), pd.Timedelta(hours=24))
    assert len(pred) == 56
    assert (pred["fit_at_utc"] <= pred["as_of_utc"]).all()
    assert (pred["as_of_utc"] == pred["kickoff_utc"] - pd.Timedelta(hours=24)).all()
    np.testing.assert_allclose(pred[["p_home", "p_draw", "p_away"]].sum(axis=1), 1, atol=1e-9)


def test_evaluate_end_to_end(engine, settings):
    xi_table, table, best_xi, comparison = evaluate(
        engine, settings, 2022, ["E0"], xi_grid=[0.0, 0.004]
    )
    assert list(xi_table["xi"]) == [0.0, 0.004]
    assert best_xi == xi_table.loc[xi_table["logloss"].idxmin(), "xi"]
    assert len(table) == 56 and (table["xi"] == best_xi).all()
    total = comparison[comparison["league"] == "Tout"].set_index(["market", "source"])
    assert total.loc[("1X2", "Dixon-Coles"), "n"] == 56
    assert total.loc[("1X2", "Elo"), "n"] == 56
    assert total.loc[("+/- 2,5", "Clôture moyenne (AvgC)"), "logloss"] > 0
    # No Pinnacle odds in this league: reported as 0 matches, not guessed.
    assert total.loc[("1X2", "Clôture Pinnacle (PSC)"), "n"] == 0
    assert np.isnan(total.loc[("1X2", "Clôture Pinnacle (PSC)"), "logloss"])
    text = format_summary(xi_table, best_xi, comparison, "2022-2023", 24)
    assert "<- retenu" in text and "Comparaison +/- 2,5" in text
    assert "56 matchs, dont 0 avec Pinnacle" in text


def test_cli_refuses_the_held_out_season(settings):
    held_out = season_start_for(datetime.now(settings.timezone).date()) - 1
    with pytest.raises(SystemExit):
        main(["--predict-season", str(held_out)])
