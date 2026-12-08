"""Tests for src.backtest.skill (fictitious predictions, not real data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.skill import (
    SkillResult,
    default_seasons,
    format_results,
    selections,
    skill_by_league,
)

BETTING = {"min_odds": 1.5, "max_odds": 2.5, "edge_threshold": 0.04, "review_edge": 0.25}


def _predictions(n: int, informed: bool, seed: int = 0) -> pd.DataFrame:
    """Two-way market only (over/under). The pre-match market is noisy around
    the closing probability; the best price is the pre-match price with its
    own noise (line shopping). An informed model knows where the line will
    close; an uninformed one is the pre-match market plus noise unrelated to the
    move (random probabilities around 0.5 would not be uninformed here: they
    exploit the pre-match noise reverting to the mean)."""
    rng = np.random.default_rng(seed)
    close_over = rng.uniform(0.42, 0.58, n)
    pre_over = np.clip(close_over + rng.normal(0, 0.03, n), 0.3, 0.7)
    shop = np.exp(rng.normal(0, 0.03, (2, n)))
    price_over = shop[0] / (pre_over * 1.03)
    price_under = shop[1] / ((1 - pre_over) * 1.03)
    noise = np.clip(pre_over + rng.normal(0, 0.05, n), 0.05, 0.95)
    p_over = close_over if informed else noise
    return pd.DataFrame(
        {
            "match_id": np.arange(n),
            "league": "XX",
            "season": np.where(np.arange(n) < n // 2, "2022-2023", "2023-2024"),
            "home_goals": 1.0,
            "away_goals": 1.0,
            "used_p_over25": p_over,
            "used_p_under25": 1 - p_over,
            "best_over": price_over,
            "best_under": price_under,
            "ref_p_over": close_over,
            "ref_p_under": 1 - close_over,
            "pre_p_over": pre_over,
            "pre_p_under": 1 - pre_over,
        }
    )


def test_selections_by_hand():
    pred = pd.DataFrame(
        {
            "match_id": [1], "league": ["XX"], "season": ["2023-2024"], "home_goals": [0.0],
            "used_p_over25": [0.6], "used_p_under25": [0.4],
            "best_over": [1.9], "best_under": [3.0],  # under outside the odds range
            "ref_p_over": [0.55], "ref_p_under": [0.45],
            "pre_p_over": [0.5], "pre_p_under": [0.5],
        }
    )  # fmt: skip
    sel = selections(pred, 1.5, 2.5)
    assert len(sel) == 1 and sel["market"].iloc[0] == "OU25" and sel["selection"].iloc[0] == 0
    row = sel.iloc[0]
    assert row["edge"] == pytest.approx(0.6 * 1.9 - 1)
    assert row["clv"] == pytest.approx(1.9 * 0.55 - 1)
    assert row["advantage"] == pytest.approx(1.9 * 0.5 - 1)
    assert row["disagreement"] == pytest.approx(np.log(0.6 / 0.4))  # logit(0.5) = 0
    assert row["move"] == pytest.approx(np.log(0.55 / 0.45))


def test_informed_model_passes_and_noise_fails():
    good = skill_by_league(_predictions(4000, informed=True), BETTING, n_boot=300)
    bad = skill_by_league(_predictions(4000, informed=False, seed=1), BETTING, n_boot=300)
    g, b = good[0], bad[0]
    assert g.league == "XX" and good[-1].league == "TOTAL"
    assert g.passed and g.gain > 0.01 and g.ci_low > 0 and g.correlation > 0.5
    # Random probabilities still pick high prices (raw CLV above the universe)
    # but gain nothing against the price-matched baseline and carry no information.
    assert b.clv_picks > b.clv_universe
    assert not b.passed and abs(b.gain) < 0.005 and abs(b.correlation) < 0.05


def test_seasons_filter_and_default():
    pred = _predictions(400, informed=True)
    assert default_seasons(pred) == ["2023-2024"]
    res = skill_by_league(pred, BETTING, ["2023-2024"], n_boot=50)
    assert res[0].n_universe <= 2 * 200


def test_no_pick_never_passes():
    nan = float("nan")
    r = SkillResult("XX", 10, 0, -0.02, nan, nan, nan, nan, nan, 0.1)
    assert not r.passed
    text = format_results([r], ["2023-2024"])
    assert "XX" in text and "non" in text


def test_cli_on_a_predictions_file(tmp_path, capsys):
    from src.backtest.skill import main

    path = tmp_path / "pred.csv"
    _predictions(600, informed=True).to_csv(path, index=False)
    assert main([str(path), "--n-boot", "50"]) == 0
    out = capsys.readouterr().out
    assert "Test de compétence" in out and "TOTAL" in out
