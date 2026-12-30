"""Consistency check of the other Pinnacle lines (src.backtest.total_lines_check)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from src.backtest.total_lines_check import answers, compare_event
from src.models.dixon_coles import score_matrix
from src.models.goal_markets import probabilities
from src.models.market_anchor import over_probability

M = score_matrix(1.7, 1.1, -0.05)


def _event(line, soft=True):
    p = probabilities(M)
    q = over_probability(M, line)

    def totals(point, over):
        return {"key": "totals", "outcomes": [
            {"name": "Over", "price": 1 / over, "point": point},
            {"name": "Under", "price": 1 / (1 - over), "point": point}]}  # fmt: skip

    h2h = {"key": "h2h", "outcomes": [{"name": "A", "price": 1 / p["home"]},
                                      {"name": "Draw", "price": 1 / p["draw"]},
                                      {"name": "B", "price": 1 / p["away"]}]}  # fmt: skip
    books = [{"key": "pinnacle", "markets": [h2h, totals(line, q)]},
             {"key": "betfair_ex_eu", "markets": [totals(2.5, 0.9)]}]  # fmt: skip
    if soft:
        books.append({"key": "onexbet", "markets": [totals(2.5, p["over_25"])]})
    return {"home_team": "A", "away_team": "B", "bookmakers": books}


@pytest.mark.parametrize("line", [2.25, 2.5, 3.0])
def test_consistent_markets_give_the_same_probability(line):
    row = compare_event(_event(line), -0.05, {"pinnacle", "betfair_ex_eu"})
    assert row["line"] == line and row["books"] == 1
    assert row["deduced"] == pytest.approx(row["market"], abs=1e-3)


def test_event_without_another_source_is_left_out():
    assert compare_event(_event(3.0, soft=False), -0.05, {"pinnacle", "betfair_ex_eu"}) is None


def test_answers_read_the_reception_time(tmp_path):
    (tmp_path / "odds").mkdir()
    (tmp_path / "odds" / "20261219T120000_ab.json").write_text(json.dumps([_event(3.0)]))
    [(received, event)] = list(answers(tmp_path))
    assert received == datetime(2026, 12, 19, 12, tzinfo=UTC) and event["home_team"] == "A"
