"""Market odds per match for backtests (football-data.co.uk prices).

football-data has no true opening odds: its "pre-closing" prices are a
snapshot taken on Friday (weekend games) or Tuesday (midweek games)
afternoon. They are used as the earliest market reference.

Columns produced, one row per match, for selections h, d, a (1X2) and
over, under (over/under 2.5):
    best_<s>, best_<s>_bookmaker : best pre-closing price among named bookmakers
    pre_p_<s>   : pre-closing market average (Avg), margin removed
    close_p_<s> : closing market average (AvgC), margin removed
    ref_p_<s>, ref_<market>_bookmaker : fair closing probability for CLV
                  (first bookmaker of closing_reference with a full market)
Missing prices stay missing.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from src.betting.implied import implied_probabilities
from src.db import Odds

SELECTIONS = {"1X2": ("H", "D", "A"), "OU25": ("OVER", "UNDER")}
SUFFIX = {"H": "h", "D": "d", "A": "a", "OVER": "over", "UNDER": "under"}
MARKET_KEY = {"1X2": "1x2", "OU25": "ou25"}


def load_odds(engine: Engine, match_ids: Sequence[int] | None = None) -> pd.DataFrame:
    """football-data prices: match_id, bookmaker, market, selection, price, is_closing."""
    query = select(
        Odds.match_id, Odds.bookmaker, Odds.market, Odds.selection, Odds.price, Odds.is_closing
    ).where(Odds.source == "football_data")
    if match_ids is not None:
        query = query.where(Odds.match_id.in_(list(match_ids)))
    with engine.connect() as conn:
        rows = conn.execute(query).all()
    columns = ["match_id", "bookmaker", "market", "selection", "price", "is_closing"]
    return pd.DataFrame(rows, columns=columns)


def _wide(prices: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Long (match_id, selection, price) -> one column per selection."""
    if prices.empty:
        return pd.DataFrame()
    wide = prices.pivot_table(index="match_id", columns="selection", values="price", aggfunc="max")
    return wide.rename(columns={s: f"{prefix}{SUFFIX[s]}" for s in wide.columns})


def _fair(wide: pd.DataFrame, market: str, price_prefix: str, out_prefix: str) -> pd.DataFrame:
    cols = [f"{price_prefix}{SUFFIX[s]}" for s in SELECTIONS[market]]
    values = wide.reindex(columns=cols).to_numpy(dtype=float)
    probs = implied_probabilities(values) if len(values) else values
    return pd.DataFrame(
        probs, index=wide.index, columns=[f"{out_prefix}{SUFFIX[s]}" for s in SELECTIONS[market]]
    )


def market_table(
    odds: pd.DataFrame,
    match_ids: Sequence[int],
    exclude_from_best: Sequence[str] = ("Max", "Avg", "BFE"),
    closing_reference: Sequence[str] = ("PS", "Avg"),
) -> pd.DataFrame:
    """One row per match with best prices, market probabilities and CLV reference."""
    out = pd.DataFrame(index=pd.Index(list(match_ids), name="match_id"))
    for market, selections in SELECTIONS.items():
        m = odds[odds["market"] == market]
        pre, close = m[~m["is_closing"]], m[m["is_closing"]]

        # Best pre-closing price among named bookmakers, with its bookmaker.
        named = pre[~pre["bookmaker"].isin(exclude_from_best)]
        if not named.empty:
            top = named.sort_values("price", ascending=False, kind="stable").drop_duplicates(
                ["match_id", "selection"]
            )
            for s in selections:
                rows = top[top["selection"] == s].set_index("match_id")
                out[f"best_{SUFFIX[s]}"] = rows["price"].reindex(out.index)
                out[f"best_{SUFFIX[s]}_bookmaker"] = rows["bookmaker"].reindex(out.index)

        # Market average, pre-closing and closing, margin removed.
        for frame, prefix in ((pre, "pre_"), (close, "close_")):
            avg = _wide(frame[frame["bookmaker"] == "Avg"], "o_")
            fair = _fair(avg.reindex(out.index), market, "o_", f"{prefix}p_")
            out = out.join(fair)

        # Closing reference for CLV: first bookmaker with the full market.
        key = MARKET_KEY[market]
        ref = pd.DataFrame(
            np.nan, index=out.index, columns=[f"ref_p_{SUFFIX[s]}" for s in selections]
        )
        ref_name = pd.Series(pd.NA, index=out.index, dtype="object")
        for bookmaker in closing_reference:
            wide = _wide(close[close["bookmaker"] == bookmaker], "o_").reindex(out.index)
            fair = _fair(wide, market, "o_", "ref_p_")
            fill = ref.isna().all(axis=1) & fair.notna().all(axis=1)
            ref.loc[fill] = fair.loc[fill].to_numpy()
            ref_name[fill] = bookmaker
        out = out.join(ref)
        out[f"ref_{key}_bookmaker"] = ref_name
    return out.reset_index()
