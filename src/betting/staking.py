"""Stakes, loss limits and the -20 % stop, shared by the backtest and paper
betting so both follow exactly the same rules.

    flat  : flat_stake_fraction x initial bankroll (a fixed amount)
    kelly : kelly_fraction x full Kelly, capped at kelly_cap, x current bankroll
            full Kelly = (p x price - 1) / (price - 1)
Loss limits are stake caps: the stakes on one kick-off day may not exceed
max_daily_loss x bankroll, nor those of one ISO week max_weekly_loss x
bankroll, so the worst case stays within the limits. Bets are considered
by decreasing edge: the lowest edges are dropped first.
Stop: once the paper bankroll reaches (1 - stop_loss_drawdown) x reference
(initial or peak), no further bet is proposed, for good: restarting is a
deliberate decision (new betting.paper_start date).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from src.config import BettingSettings

STAKED = "staked"
SKIP_DAY = "skipped_daily_cap"
SKIP_WEEK = "skipped_weekly_cap"
SKIP_STOP = "skipped_stop_loss"
SKIP_ZERO = "skipped_zero_stake"
_EPS = 1e-9


def _num(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def kelly_fraction(p: float, price: float) -> float:
    """Full Kelly fraction (p x price - 1) / (price - 1); negative = no bet."""
    if price <= 1:
        raise ValueError("price must be > 1")
    return (p * price - 1) / (price - 1)


def stake_fraction(method: str, p: float, price: float, betting: BettingSettings) -> float:
    """Fraction of the bankroll the method stakes (flat: of the initial one)."""
    if method == "flat":
        return betting.flat_stake_fraction
    if method == "kelly":
        return max(0.0, min(betting.kelly_fraction * kelly_fraction(p, price), betting.kelly_cap))
    raise ValueError(f"Unknown staking method {method!r} (flat, kelly)")


def stake_amount(
    method: str, p: float, price: float, bankroll: float, betting: BettingSettings
) -> float:
    base = betting.initial_bankroll if method == "flat" else bankroll
    return stake_fraction(method, p, price, betting) * base


# --- Bankroll and stop ------------------------------------------------------------------


@dataclass(frozen=True)
class BankrollState:
    initial: float
    current: float
    peak: float
    stopped: bool
    message: str = ""


def stop_level(betting: BettingSettings, peak: float) -> float:
    reference = betting.initial_bankroll if betting.stop_loss_reference == "initial" else peak
    return (1 - betting.stop_loss_drawdown) * reference


def stop_message(bankroll: float, betting: BettingSettings, peak: float) -> str:
    reference = betting.initial_bankroll if betting.stop_loss_reference == "initial" else peak
    drop = 1 - bankroll / reference
    what = "initiale" if betting.stop_loss_reference == "initial" else "maximale"
    return (
        f"Arrêt complet : la bankroll fictive a baissé de {_num(drop * 100, 1)} % "
        f"({_num(bankroll)} contre {_num(reference)}, bankroll {what}). "
        "Aucun pari ne sera proposé avant une reprise décidée manuellement "
        "(nouvelle date betting.paper_start dans config/settings.yaml)."
    )


def bankroll_state(pnls: Iterable[float], betting: BettingSettings) -> BankrollState:
    """Replay settled profits/losses in order. Stopped if the bankroll ever
    reached the stop level (the stop is permanent)."""
    bankroll = peak = betting.initial_bankroll
    stopped_at: tuple[float, float] | None = None
    for pnl in pnls:
        bankroll += float(pnl)
        peak = max(peak, bankroll)
        if stopped_at is None and bankroll <= stop_level(betting, peak) + _EPS:
            stopped_at = (bankroll, peak)
    message = stop_message(stopped_at[0], betting, stopped_at[1]) if stopped_at else ""
    return BankrollState(betting.initial_bankroll, bankroll, peak, stopped_at is not None, message)


# --- Caps -------------------------------------------------------------------------------


@dataclass
class ExposureCaps:
    """Running stake totals per kick-off day and per ISO week."""

    betting: BettingSettings
    day_staked: dict[date, float] = field(default_factory=dict)
    week_staked: dict[tuple[int, int], float] = field(default_factory=dict)

    @staticmethod
    def keys(kickoff) -> tuple[date, tuple[int, int]]:
        ts = pd.Timestamp(kickoff)
        iso = ts.isocalendar()
        return ts.date(), (int(iso[0]), int(iso[1]))

    def add_existing(self, kickoff, stake: float) -> None:
        day, week = self.keys(kickoff)
        self.day_staked[day] = self.day_staked.get(day, 0.0) + stake
        self.week_staked[week] = self.week_staked.get(week, 0.0) + stake

    def check(self, kickoff, stake: float, bankroll: float) -> str | None:
        """None if the stake fits both caps, else the status explaining why not."""
        day, week = self.keys(kickoff)
        if self.day_staked.get(day, 0.0) + stake > self.betting.max_daily_loss * bankroll + _EPS:
            return SKIP_DAY
        limit = self.betting.max_weekly_loss * bankroll
        if self.week_staked.get(week, 0.0) + stake > limit + _EPS:
            return SKIP_WEEK
        return None


REASONS = {
    SKIP_DAY: "limite journalière atteinte (mises du jour ≤ {day} de la bankroll)",
    SKIP_WEEK: "limite hebdomadaire atteinte (mises de la semaine ≤ {week} de la bankroll)",
    SKIP_ZERO: "mise nulle",
}


def allocate(
    candidates: pd.DataFrame,
    method: str,
    bankroll: BankrollState | float,
    betting: BettingSettings,
    caps: ExposureCaps | None = None,
) -> pd.DataFrame:
    """Stake each candidate (columns kickoff_utc, p_model, price, edge) by
    decreasing edge. Adds stake, stake_status and stake_reason; caps is
    updated in place with the accepted stakes."""
    state = bankroll if isinstance(bankroll, BankrollState) else None
    current = state.current if state else float(bankroll)
    caps = caps if caps is not None else ExposureCaps(betting)
    out = candidates.copy()
    out["stake"] = 0.0
    out["stake_status"] = ""
    out["stake_reason"] = ""
    day, week = f"{betting.max_daily_loss:.0%}", f"{betting.max_weekly_loss:.0%}"
    for i in out.sort_values("edge", ascending=False, kind="stable").index:
        if state is not None and state.stopped:
            out.loc[i, ["stake_status", "stake_reason"]] = [SKIP_STOP, state.message]
            continue
        row = out.loc[i]
        stake = stake_amount(method, row["p_model"], row["price"], current, betting)
        if not np.isfinite(stake) or stake <= 0:
            out.loc[i, ["stake_status", "stake_reason"]] = [SKIP_ZERO, REASONS[SKIP_ZERO]]
            continue
        refused = caps.check(row["kickoff_utc"], stake, current)
        if refused:
            reason = REASONS[refused].format(day=day, week=week)
            out.loc[i, ["stake_status", "stake_reason"]] = [refused, reason]
            continue
        caps.add_existing(row["kickoff_utc"], stake)
        out.loc[i, ["stake", "stake_status"]] = [stake, STAKED]
    return out
