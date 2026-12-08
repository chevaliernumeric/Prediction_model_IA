"""Paper-betting simulation on walk-forward predictions, with exactly the
rules of live paper betting (src.betting: value, filters, staking).

screen(): every priced selection gets a status (recommandé / à vérifier /
écarté) from src.betting.filters. The calibration-bin rule uses, for season
S, bins computed from the predictions of seasons before S only (no leak);
without earlier seasons nothing is recommended, as in live use.

simulate(): bets are placed at the snapshot (as_of_utc) at the best named-
bookmaker pre-closing price and settled kickoff + result_delay_hours. Events
run in time order: settlements first, then placements. Stakes, day/week caps
and the permanent -20 % stop come from src.betting.staking.

CLV = fair closing probability (ref_p_*, margin removed) x price taken - 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.betting.filters import RECOMMENDED, CalibrationBins, FilterRules, apply_filters
from src.betting.staking import (
    SKIP_DAY,
    SKIP_STOP,
    SKIP_WEEK,
    SKIP_ZERO,
    STAKED,
    BankrollState,
    ExposureCaps,
    allocate,
    stop_level,
    stop_message,
)
from src.betting.value import edge
from src.config import BettingSettings

__all__ = ["PLACED", "SKIP_DAY", "SKIP_STOP", "SKIP_WEEK", "SKIP_ZERO"]

PLACED = STAKED
# Backtest column suffix of each (market, selection), database codes.
SUFFIX = {
    ("1X2", "H"): "h",
    ("1X2", "D"): "d",
    ("1X2", "A"): "a",
    ("OU25", "OVER"): "over",
    ("OU25", "UNDER"): "under",
}
PROB_COLUMN = {"h": "p_home", "d": "p_draw", "a": "p_away", "over": "p_over25",
               "under": "p_under25"}  # fmt: skip


def _won(selection: str, hg: float, ag: float) -> bool:
    return {
        "H": hg > ag,
        "D": hg == ag,
        "A": hg < ag,
        "OVER": hg + ag > 2.5,
        "UNDER": hg + ag < 2.5,
    }[selection]


def _long(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (market, selection), s in SUFFIX.items():
        raw, cal = PROB_COLUMN[s], f"cal_{PROB_COLUMN[s]}"
        if raw not in data.columns or f"best_{s}" not in data.columns:
            continue
        p_cal = data[cal] if cal in data.columns else pd.Series(np.nan, index=data.index)
        ref = data[f"ref_p_{s}"] if f"ref_p_{s}" in data.columns else np.nan
        rows.append(
            pd.DataFrame(
                {
                    "match_id": data["match_id"],
                    "league": data["league"],
                    "season": data["season"],
                    "kickoff_utc": data["kickoff_utc"],
                    "placed_at": data["as_of_utc"],
                    "home_goals": data["home_goals"],
                    "away_goals": data["away_goals"],
                    "market": market,
                    "selection": selection,
                    "p_model": p_cal.fillna(data[raw]),
                    "p_source": np.where(p_cal.notna(), "calibrated", "raw"),
                    "price": data[f"best_{s}"],
                    "bookmaker": data[f"best_{s}_bookmaker"],
                    "p_ref_close": ref,
                }
            )
        )
    if not rows:
        return pd.DataFrame()
    table = pd.concat(rows, ignore_index=True)
    table = table[table["p_model"].notna()].reset_index(drop=True)
    table["edge"] = edge(table["p_model"], table["price"])
    return table


def screen(
    data: pd.DataFrame,
    betting: BettingSettings,
    bins_by_season: dict[str, CalibrationBins | None] | None = None,
) -> pd.DataFrame:
    """Status of every priced selection. bins_by_season=None skips the
    calibration-bin rule (used by tests of the other rules)."""
    table = _long(data)
    if table.empty:
        return table
    rules = FilterRules.from_betting(betting)
    parts = []
    for season, rows in table.groupby("season", sort=True):
        bins = None if bins_by_season is None else bins_by_season.get(season)
        parts.append(
            apply_filters(
                rows,
                rules,
                bins,
                "aucune saison antérieure pour juger la calibration",
                check_calibration=bins_by_season is not None,
            )
        )
    out = pd.concat(parts, ignore_index=True)
    out["clv"] = out["p_ref_close"] * out["price"] - 1
    return out


def candidate_bets(
    data: pd.DataFrame,
    betting: BettingSettings,
    bins_by_season: dict[str, CalibrationBins | None] | None = None,
) -> pd.DataFrame:
    """Recommended selections only, in placement order."""
    table = screen(data, betting, bins_by_season)
    if table.empty:
        return table
    cands = table[table["status"] == RECOMMENDED]
    return cands.sort_values(["placed_at", "edge"], ascending=[True, False]).reset_index(drop=True)


@dataclass
class SimulationResult:
    bets: pd.DataFrame  # every candidate with status, stake, profit
    curve: pd.DataFrame  # time, bankroll after each settlement
    summary: dict


def simulate(
    cands: pd.DataFrame,
    betting: BettingSettings,
    method: str,
    result_delay_hours: float = 3.0,
) -> SimulationResult:
    bets = cands.copy().reset_index(drop=True)
    bets["status"] = ""
    bets["stake"] = 0.0
    bets["profit"] = np.nan
    bets["won"] = pd.Series([pd.NA] * len(bets), dtype="object")
    bets["bankroll_before"] = np.nan
    delay = pd.Timedelta(hours=result_delay_hours)
    bets["settled_at"] = bets["kickoff_utc"] + delay if len(bets) else pd.Series(dtype=object)

    bankroll = peak = betting.initial_bankroll
    curve = [(None, bankroll)]
    stop: tuple | None = None  # (time, message) once the stop level is reached
    caps = ExposureCaps(betting)
    pending: list[int] = []

    def settle_until(t) -> None:
        nonlocal bankroll, peak, stop
        due = sorted(
            (i for i in pending if t is None or bets.loc[i, "settled_at"] <= t),
            key=lambda i: (bets.loc[i, "settled_at"], i),
        )
        for i in due:
            pending.remove(i)
            hg, ag = bets.loc[i, "home_goals"], bets.loc[i, "away_goals"]
            if pd.isna(hg) or pd.isna(ag):
                bets.loc[i, "status"] = "result_missing"  # stake returned, never guessed
                bets.loc[i, "profit"] = 0.0
                continue
            won = _won(bets.loc[i, "selection"], float(hg), float(ag))
            stake = bets.loc[i, "stake"]
            profit = stake * (bets.loc[i, "price"] - 1) if won else -stake
            bets.loc[i, "won"] = won
            bets.loc[i, "profit"] = profit
            bankroll += profit
            peak = max(peak, bankroll)
            curve.append((bets.loc[i, "settled_at"], bankroll))
            if stop is None and bankroll <= stop_level(betting, peak) + 1e-9:
                stop = (bets.loc[i, "settled_at"], stop_message(bankroll, betting, peak))

    for _, group in bets.groupby("placed_at", sort=True):
        settle_until(group["placed_at"].iloc[0])
        message = stop[1] if stop else ""
        state = BankrollState(betting.initial_bankroll, bankroll, peak, stop is not None, message)
        staked = allocate(group, method, state, betting, caps)
        bets.loc[group.index, "bankroll_before"] = bankroll
        bets.loc[group.index, "stake"] = staked["stake"]
        bets.loc[group.index, "status"] = staked["stake_status"]
        pending.extend(staked.index[staked["stake_status"] == STAKED])
    settle_until(None)

    curve_df = pd.DataFrame(curve, columns=["time", "bankroll"])
    stopped_at = stop[0] if stop else None
    return SimulationResult(bets, curve_df, summarize(bets, curve_df, betting, stopped_at))


def max_drawdown(bankrolls: pd.Series | np.ndarray) -> float:
    """Largest fall from a running peak, as a fraction of that peak."""
    values = np.asarray(bankrolls, dtype=float)
    if len(values) == 0:
        return 0.0
    peaks = np.maximum.accumulate(values)
    return float(np.max((peaks - values) / peaks))


def summarize(
    bets: pd.DataFrame, curve: pd.DataFrame, betting: BettingSettings, stopped_at=None
) -> dict:
    placed = bets[bets["status"] == PLACED] if len(bets) else bets
    staked = float(placed["stake"].sum()) if len(placed) else 0.0
    profit = float(placed["profit"].sum()) if len(placed) else 0.0
    clv = placed["clv"].dropna() if len(placed) else pd.Series(dtype=float)
    return {
        "n_candidates": int(len(bets)),
        "n_bets": int(len(placed)),
        "n_skipped_caps": int(bets["status"].isin([SKIP_DAY, SKIP_WEEK]).sum()) if len(bets) else 0,
        "n_skipped_stop": int((bets["status"] == SKIP_STOP).sum()) if len(bets) else 0,
        "staked": staked,
        "profit": profit,
        "roi": profit / staked if staked > 0 else np.nan,
        "hit_rate": float(placed["won"].astype(float).mean()) if len(placed) else np.nan,
        "mean_price": float(placed["price"].mean()) if len(placed) else np.nan,
        "final_bankroll": float(curve["bankroll"].iloc[-1]),
        "max_drawdown": max_drawdown(curve["bankroll"]),
        "n_clv": int(len(clv)),
        "mean_clv": float(clv.mean()) if len(clv) else np.nan,
        "share_clv_positive": float((clv > 0).mean()) if len(clv) else np.nan,
        "stopped_at": None if stopped_at is None else pd.Timestamp(stopped_at).isoformat(),
        "initial_bankroll": betting.initial_bankroll,
    }
