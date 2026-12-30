"""Decision rules of the corners-0.2 backtest (src/backtest/corners_total_eval.py)."""

from __future__ import annotations

import pandas as pd

from src.backtest.corners_total_eval import choose_weight, retained

SEL = ("2021-2022", "2022-2023")
VAL = ("2023-2024", "2024-2025")


def row(weight, exact, total, exact_by_season):
    return {"total_weight": weight, "ls_exact": exact, "ll_total": total,
            **{f"ls_exact_{s}": v for s, v in zip(SEL, exact_by_season, strict=True)}}  # fmt: skip


REF = row(None, 4.60, 2.60, (4.61, 4.59))


def test_choose_weight_best_total_among_those_not_worse_on_exact():
    grid = pd.DataFrame([
        row(0.0, 4.58, 2.580, (4.60, 4.595)),   # worse exact in 2022/23: excluded
        row(0.25, 4.59, 2.585, (4.605, 4.585)),
        row(0.5, 4.59, 2.590, (4.60, 4.58)),
    ])  # fmt: skip
    assert choose_weight(grid, REF, SEL) == 0.25


def test_choose_weight_stops_when_nothing_qualifies_or_no_total_gain():
    worse = pd.DataFrame([row(0.0, 4.62, 2.58, (4.62, 4.62))])
    assert choose_weight(worse, REF, SEL) is None
    no_gain = pd.DataFrame([row(0.5, 4.59, 2.60, (4.60, 4.58))])  # total equal: not lower
    assert choose_weight(no_gain, REF, SEL) is None


def comp(exact, total, total_ci_high):
    return pd.DataFrame([
        {"mesure": "ls_exact", "ecart_total": sum(exact) / 2, "ic_bas": -1.0, "ic_haut": 1.0,
         **{f"ecart_{s}": v for s, v in zip(VAL, exact, strict=True)}},
        {"mesure": "ll_total", "ecart_total": sum(total) / 2, "ic_bas": -1.0,
         "ic_haut": total_ci_high, **{f"ecart_{s}": v for s, v in zip(VAL, total, strict=True)}},
    ])  # fmt: skip


def test_retained_needs_both_seasons_and_an_interval_below_zero():
    assert retained(comp((-0.01, -0.002), (-0.004, -0.003), -0.0005), VAL)
    assert not retained(comp((-0.01, +0.001), (-0.004, -0.003), -0.0005), VAL)  # exact 24/25
    assert not retained(comp((-0.01, -0.002), (-0.004, +0.001), -0.0005), VAL)  # total 24/25
    assert not retained(comp((-0.01, -0.002), (-0.004, -0.003), +0.0001), VAL)  # interval
