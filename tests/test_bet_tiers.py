"""Backtest bets split by the home team's strength tier (src.backtest.bet_tiers)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import bet_tiers as bt


def _predictions():
    ids = np.arange(1, 7)
    return pd.DataFrame({"match_id": ids, "league": "E0", "season": "2022-2023"})


def test_home_tiers_are_tertiles_per_league_season():
    elo = pd.Series([1400.0, 1500, 1600, 1450, 1550, 1700], index=np.arange(1, 7))
    tiers = bt.home_tiers(_predictions(), elo)
    assert tiers.loc[1] == "faible" and tiers.loc[4] == "faible"
    assert tiers.loc[6] == "fort" and tiers.loc[3] == "fort"
    assert tiers.loc[2] == "moyen"


def test_classify_profit_and_summary_by_hand():
    tiers = pd.Series(["fort", "fort", "fort", "faible"], index=[1, 2, 3, 4])
    bets = pd.DataFrame({
        "match_id": [1, 2, 3, 4], "league": "E0",
        "placed_at": ["2022-09-02 12:00", "2022-09-02 12:00", "2022-09-06 12:00",
                      "2022-09-06 12:00"],
        "market": ["1X2", "OU25", "1X2", "1X2"], "selection": ["A", "UNDER", "H", "A"],
        "price": [4.0, 2.0, 1.5, 3.0],
        "home_goals": [0.0, 2.0, 1.0, np.nan], "away_goals": [1.0, 1.0, 0.0, np.nan],
        "clv": [0.02, -0.04, 0.0, 0.01],
    })  # fmt: skip
    groups = bt.classify(bets, tiers)
    assert groups.tolist() == ["contre fort domicile", "contre fort domicile",
                               "pour fort domicile", "autres"]  # fmt: skip
    profit = bt.flat_profit(bets)
    assert profit.iloc[:3].tolist() == [3.0, -1.0, 0.5] and np.isnan(profit.iloc[3])
    table = bt.summary(bets, groups, n_boot=200).set_index("group")
    against = table.loc["contre fort domicile"]
    assert against["n"] == 2 and against["share"] == pytest.approx(0.5)
    assert against["clv"] == pytest.approx(-0.01) and against["roi"] == pytest.approx(1.0)
    assert against["hit"] == pytest.approx(0.5)
    assert table.loc["tous", "n"] == 4
    assert table.loc["autres", "n"] == 1 and np.isnan(table.loc["autres", "roi"])
