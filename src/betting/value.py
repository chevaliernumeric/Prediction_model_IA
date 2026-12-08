"""Value of a price: fair probabilities, edge, best available price.

Markets and selections use the database codes: 1X2 (H, D, A) and OU25
(OVER, UNDER). Missing prices or probabilities stay missing (never guessed).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.betting.implied import bookmaker_margin, implied_probabilities

__all__ = [
    "AGGREGATE_BOOKMAKERS",
    "live_price_exclusions",
    "PROB_COLUMN",
    "SELECTIONS",
    "best_prices",
    "bookmaker_margin",
    "edge",
    "implied_probabilities",
    "value_table",
]

SELECTIONS: dict[str, tuple[str, ...]] = {"1X2": ("H", "D", "A"), "OU25": ("OVER", "UNDER")}
PROB_COLUMN = {
    ("1X2", "H"): "p_home",
    ("1X2", "D"): "p_draw",
    ("1X2", "A"): "p_away",
    ("OU25", "OVER"): "p_over25",
    ("OU25", "UNDER"): "p_under25",
}
# Market maximum / average lines and exchanges: not a price one can take.
AGGREGATE_BOOKMAKERS = ("Max", "Avg", "BFE")


def live_price_exclusions(settings) -> tuple[str, ...]:
    """Bookmakers never used as a price one can take nor in the market
    average, live: backtest.best_odds_exclude plus the The Odds API
    exchanges (sources.odds_api.exchanges, e.g. betfair_ex_eu)."""
    base = settings.backtest.get("best_odds_exclude", AGGREGATE_BOOKMAKERS)
    exchanges = (settings.sources.get("odds_api") or {}).get("exchanges") or []
    return tuple(base) + tuple(b for b in exchanges if b not in base)


def edge(p, price):
    """Expected profit per unit staked: p x price - 1 (NaN if either is missing)."""
    return np.asarray(p, dtype=float) * np.asarray(price, dtype=float) - 1


def best_prices(odds: pd.DataFrame, exclude: Sequence[str] = AGGREGATE_BOOKMAKERS) -> pd.DataFrame:
    """Best pre-closing price per (match_id, market, selection) among bookmakers.

    odds: match_id, bookmaker, market, selection, price and optionally source,
    captured_at, is_closing. Closing prices, aggregates and invalid prices
    (missing or <= 1) are ignored. Ties go to the alphabetically first
    bookmaker so the result is reproducible."""
    columns = ["match_id", "market", "selection", "price", "bookmaker", "source", "captured_at"]
    if odds.empty:
        return pd.DataFrame(columns=columns)
    data = odds.copy()
    for col in ("source", "captured_at"):
        if col not in data.columns:
            data[col] = pd.NA
    keep = ~data["bookmaker"].isin(list(exclude)) & (data["price"] > 1) & data["price"].notna()
    if "is_closing" in data.columns:
        keep &= ~data["is_closing"].astype(bool)
    data = data[keep].sort_values(["price", "bookmaker"], ascending=[False, True], kind="stable")
    best = data.drop_duplicates(["match_id", "market", "selection"])
    return best[columns].sort_values(["match_id", "market", "selection"]).reset_index(drop=True)


def value_table(predictions: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, market, selection) predicted by the model.

    predictions: match_id, p_home, p_draw, p_away and optionally p_over25,
    p_under25 and calibrated cal_<column>. The calibrated probability is used
    when present (p_source = calibrated), else the raw one."""
    rows = []
    for (market, selection), col in PROB_COLUMN.items():
        if col not in predictions.columns:
            continue
        raw = predictions[col].astype(float)
        cal_col = f"cal_{col}"
        cal = predictions[cal_col].astype(float) if cal_col in predictions.columns else None
        p = raw if cal is None else cal.fillna(raw)
        source = np.where(cal.notna(), "calibrated", "raw") if cal is not None else "raw"
        rows.append(
            pd.DataFrame(
                {
                    "match_id": predictions["match_id"].to_numpy(),
                    "market": market,
                    "selection": selection,
                    "p_model": p.to_numpy(),
                    "p_source": source,
                }
            )
        )
    if not rows:
        return pd.DataFrame()
    table = pd.concat(rows, ignore_index=True)
    table = table[table["p_model"].notna()]
    table = table.merge(best, on=["match_id", "market", "selection"], how="left")
    table["edge"] = edge(table["p_model"], table["price"])
    return table.reset_index(drop=True)
