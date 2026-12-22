"""Tests for src.backtest.pinnacle_gap (fictitious odds)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.backtest.pinnacle_gap import (
    Rules,
    Verdict,
    bootstrap_mean,
    candidates,
    per_league,
    per_league_lines,
    seasons_to_test,
    select_bets,
    verdict,
)


def _rows(match_id, book, market, prices, closing=False, goals=(1, 0), season="2022-2023"):
    sels = {"1X2": "HDA", "OU25": ("OVER", "UNDER")}[market]
    return [
        dict(
            match_id=match_id,
            bookmaker=book,
            market=market,
            selection=s,
            price=p,
            is_closing=closing,
            league="E0",
            season=season,
            home_goals=goals[0],
            away_goals=goals[1],
        )  # fmt: skip
        for s, p in zip(sels, prices, strict=True)
    ]


def _fair(prices):
    inv = np.array([1 / p for p in prices])
    return inv / inv.sum()


def test_value_clv_and_outcome_by_hand():
    rows = (
        _rows(1, "PS", "1X2", (2.0, 3.6, 4.2))
        + _rows(1, "PS", "1X2", (1.9, 3.7, 4.6), closing=True)
        + _rows(1, "B365", "1X2", (2.15, 3.4, 3.8))
        + _rows(1, "Max", "1X2", (3.0, 9.0, 9.0))  # aggregate: never a candidate
        + _rows(1, "BFE", "1X2", (2.5, 4.0, 5.0))  # exchange: never a candidate
    )
    cands = candidates(pd.DataFrame(rows))
    assert set(cands["bookmaker"]) == {"B365"}
    home = cands[cands["selection"] == "H"].iloc[0]
    fair_pre, fair_close = _fair((2.0, 3.6, 4.2))[0], _fair((1.9, 3.7, 4.6))[0]
    assert home["value"] == pytest.approx(2.15 * fair_pre - 1)
    assert home["clv"] == pytest.approx(2.15 * fair_close - 1)
    assert home["won"] == 1.0
    assert cands[cands["selection"] == "A"]["won"].iloc[0] == 0.0

    bets = select_bets(cands)
    assert len(bets) == 1 and bets["selection"].iloc[0] == "H"  # only H is above +2 %
    assert bets["pnl"].iloc[0] == pytest.approx(1.15)


def test_rules_threshold_odds_range_and_one_bet_per_market():
    rows = (
        _rows(1, "PS", "1X2", (2.0, 3.5, 4.0)) + _rows(1, "PS", "1X2", (2.0, 3.5, 4.0), True)
        + _rows(1, "B365", "1X2", (2.1, 3.9, 4.0))  # H +x %, D larger value
        + _rows(1, "WH", "1X2", (2.2, 3.5, 4.0))  # H at a better price
    )  # fmt: skip
    cands = candidates(pd.DataFrame(rows))
    bets = select_bets(cands)
    assert len(bets) == 1  # one bet per match and market
    best = cands.loc[cands["value"].idxmax()]
    assert (bets["bookmaker"].iloc[0], bets["selection"].iloc[0]) == (
        best["bookmaker"], best["selection"])  # fmt: skip
    assert select_bets(cands, Rules(min_value=0.5)).empty
    assert select_bets(cands, Rules(max_odds=2.15))["selection"].tolist() == []  # 2.2 too high


def test_missing_pinnacle_or_result_gives_no_bet():
    unplayed = (None, None)
    rows = _rows(1, "B365", "1X2", (2.5, 3.5, 3.5)) + _rows(2, "PS", "OU25", (1.9, 1.9),
                                                           goals=unplayed)  # fmt: skip
    rows += _rows(2, "PS", "OU25", (1.9, 1.9), True, goals=unplayed)
    rows += _rows(2, "B365", "OU25", (2.1, 1.7), goals=unplayed)
    cands = candidates(pd.DataFrame(rows))
    assert set(cands["match_id"]) == {2}  # match 1: no Pinnacle price
    assert select_bets(cands).empty  # match 2: unplayed


def test_held_out_season_never_tested():
    assert seasons_to_test(date(2026, 12, 5)) == [f"{y}-{y + 1}" for y in range(2019, 2025)]


def test_verdict_and_bootstrap():
    rng = np.random.default_rng(0)
    n = 600
    bets = pd.DataFrame(
        {
            "match_id": np.arange(n),
            "season": np.repeat([f"{y}-{y + 1}" for y in range(2019, 2025)], n // 6),
            "clv": rng.normal(0.02, 0.05, n),
            "pnl": rng.normal(0.02, 1.0, n),
        }
    )
    v = verdict(bets, n_boot=300)
    assert v.n_bets == n and v.ci_low < v.mean_clv < v.ci_high
    assert v.passed and v.positive_seasons == 6
    worse = bets.assign(clv=bets["clv"] - 0.03)
    assert not verdict(worse, n_boot=300).passed
    low, high = bootstrap_mean(bets.iloc[:0], "clv")
    assert np.isnan(low) and np.isnan(high)
    few = Verdict(100, 0.05, 0.01, 0.09, 6, 6, 0.0, -0.1, 0.1)
    assert not few.passed  # fewer than 300 bets


def test_per_league_interval_at_99_percent():
    rng = np.random.default_rng(1)
    n = 300
    bets = pd.DataFrame(
        {
            "match_id": np.arange(2 * n),
            "league": ["N1"] * n + ["SC0"] * n,
            "season": np.tile(np.repeat(["2022-2023", "2023-2024"], n // 2), 2),
            "clv": np.r_[rng.normal(0.04, 0.05, n), rng.normal(0.0, 0.05, n)],
            "ref_clv": np.r_[rng.normal(0.03, 0.05, n), [np.nan] * n],
        }
    )
    table = per_league(bets, n_boot=500).set_index("league")
    assert table.loc["N1", "candidate"] and not table.loc["SC0", "candidate"]
    n1 = table.loc["N1"]
    wide = bootstrap_mean(bets[bets.league == "N1"], "clv", 500, level=0.99)
    assert (n1.ci_low, n1.ci_high) == pytest.approx(wide)
    narrow = bootstrap_mean(bets[bets.league == "N1"], "clv", 500, level=0.95)
    assert n1.ci_low < narrow[0] and n1.ci_high > narrow[1]  # 99 %, wider than 95 %
    assert table.loc["SC0", "ref_n"] == 0 and np.isnan(table.loc["SC0", "ref_clv"])
    lines = per_league_lines(bets, n_boot=500)
    assert "IC 99 %" in lines[0]
    assert "CANDIDAT" in lines[1] and "non retenu" in lines[2]
