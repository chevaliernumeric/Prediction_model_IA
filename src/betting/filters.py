"""Which priced selections become paper-bet recommendations.

Every row of a value table gets a status and a reason (French, shown to the
user):
    recommended : edge > edge_threshold, min_odds <= price <= max_odds, and
                  the model's probability falls in a well-calibrated bin
    review      : same, but edge > review_edge: "à vérifier", never staked
                  (a large edge usually means missing news: injury, rotation)
    rejected    : anything else, with the reason
Only single bets exist (no accumulators): at most one recommendation per
match and market, the one with the highest edge.

Calibration bins come from the latest backtest report
(reports/backtests/<model>_calibration_bins.json), computed on validation
seasons only. A bin is good when it holds at least min_count predictions and
|observed - predicted| <= min(max_gap, z x standard error). Without bins for
the model version in use, nothing is recommended.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import BettingSettings

RECOMMENDED, REVIEW, REJECTED = "recommended", "review", "rejected"
STATUS_LABEL = {RECOMMENDED: "recommandé", REVIEW: "à vérifier", REJECTED: "écarté"}


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f} %".replace(".", ",")


def _dec(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


# --- Calibration bins -------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationBin:
    bin_low: float
    bin_high: float
    n: int
    mean_predicted: float
    observed: float

    @property
    def gap(self) -> float:
        return abs(self.observed - self.mean_predicted)

    def tolerance(self, max_gap: float, z: float) -> float:
        p = min(max(self.mean_predicted, 1e-6), 1 - 1e-6)
        return min(max_gap, z * math.sqrt(p * (1 - p) / self.n))

    def is_good(self, min_count: int, max_gap: float, z: float) -> bool:
        return self.n >= min_count and self.gap <= self.tolerance(max_gap, z)

    def label(self) -> str:
        return f"{self.bin_low * 100:.0f}–{self.bin_high * 100:.0f} %"


@dataclass
class CalibrationBins:
    """Reliability bins per market (database codes 1X2, OU25)."""

    model_version: str
    markets: dict[str, list[CalibrationBin]]
    meta: dict[str, Any] = field(default_factory=dict)

    def lookup(self, market: str, p: float) -> CalibrationBin | None:
        for b in self.markets.get(market, []):
            last = b.bin_high >= 1.0
            if b.bin_low <= p < b.bin_high or (last and p == 1.0):
                return b
        return None

    def to_json(self) -> str:
        data = {
            **self.meta,
            "model_version": self.model_version,
            "markets": {m: [b.__dict__ for b in bins] for m, bins in sorted(self.markets.items())},
        }
        return json.dumps(data, ensure_ascii=False, indent=2, default=str)

    @classmethod
    def from_json(cls, text: str) -> CalibrationBins:
        data = json.loads(text)
        markets = {
            m: [CalibrationBin(**b) for b in bins] for m, bins in data.pop("markets").items()
        }
        return cls(model_version=data.pop("model_version"), markets=markets, meta=data)


def bins_path(directory: Path, model: str) -> Path:
    return directory / f"{model}_calibration_bins.json"


def load_bins(
    directory: Path, model: str, model_version: str
) -> tuple[CalibrationBins | None, str]:
    """Bins of the latest backtest report, or (None, reason) if unusable."""
    path = bins_path(directory, model)
    if not path.exists():
        return None, f"aucun rapport de backtest trouvé ({path.name})"
    bins = CalibrationBins.from_json(path.read_text(encoding="utf-8"))
    if bins.model_version != model_version:
        return None, (
            f"le dernier rapport porte sur {bins.model_version}, pas sur {model_version} : "
            "relancer le backtest"
        )
    return bins, ""


# --- Filters ----------------------------------------------------------------------------


@dataclass(frozen=True)
class FilterRules:
    edge_threshold: float
    min_odds: float
    max_odds: float
    review_edge: float
    bin_min_count: int
    bin_max_gap: float
    bin_z: float

    @classmethod
    def from_betting(cls, betting: BettingSettings) -> FilterRules:
        return cls(
            edge_threshold=betting.edge_threshold,
            min_odds=betting.min_odds,
            max_odds=betting.max_odds,
            review_edge=betting.review_edge,
            bin_min_count=betting.bin_min_count,
            bin_max_gap=betting.bin_max_gap,
            bin_z=betting.bin_z,
        )


def _judge(row, rules: FilterRules, bins: CalibrationBins | None, no_bins: str, check: bool):
    if pd.isna(row.price):
        return REJECTED, "cote absente"
    if pd.isna(row.edge) or row.edge <= rules.edge_threshold:
        return REJECTED, (
            f"avantage {_pct(row.edge)} ≤ seuil {_pct(rules.edge_threshold, 0)}"
            if not pd.isna(row.edge)
            else "probabilité absente"
        )
    if not rules.min_odds <= row.price <= rules.max_odds:
        return REJECTED, (
            f"cote {_dec(row.price)} hors plage {_dec(rules.min_odds)}–{_dec(rules.max_odds)}"
        )
    if not check:
        pass
    elif bins is None:
        return REJECTED, f"calibration inconnue : {no_bins}"
    else:
        b = bins.lookup(row.market, row.p_model)
        if b is None:
            return REJECTED, "calibration inconnue pour cette tranche de probabilité"
        if not b.is_good(rules.bin_min_count, rules.bin_max_gap, rules.bin_z):
            if b.n < rules.bin_min_count:
                return REJECTED, f"tranche {b.label()} trop peu testée (n = {b.n})"
            return REJECTED, (
                f"tranche {b.label()} mal calibrée (écart {_dec(b.gap, 3)}, "
                f"tolérance {_dec(b.tolerance(rules.bin_max_gap, rules.bin_z), 3)}, n = {b.n})"
            )
    if row.edge > rules.review_edge:
        return REVIEW, (
            f"avantage {_pct(row.edge)} > {_pct(rules.review_edge, 0)} : à vérifier "
            "(blessure, rotation, information manquante ?)"
        )
    return RECOMMENDED, ""


def apply_filters(
    values: pd.DataFrame,
    rules: FilterRules,
    bins: CalibrationBins | None,
    no_bins_reason: str = "aucun rapport de backtest",
    check_calibration: bool = True,
) -> pd.DataFrame:
    """Add status, status_label and reason to a value table.

    check_calibration=False skips the calibration-bin rule (tests and the
    "without this filter" backtest variant only)."""
    out = values.copy().reset_index(drop=True)
    judged = [
        _judge(r, rules, bins, no_bins_reason, check_calibration)
        for r in out.itertuples(index=False)
    ]
    out["status"] = [j[0] for j in judged]
    out["reason"] = [j[1] for j in judged]

    # Single bets only: one recommendation per match and market (highest edge).
    rec = out[out["status"] == RECOMMENDED].sort_values("edge", ascending=False, kind="stable")
    dropped = rec.index[rec.duplicated(["match_id", "market"])]
    out.loc[dropped, "status"] = REJECTED
    out.loc[dropped, "reason"] = "un seul pari par match et par marché (avantage plus faible)"
    out["status_label"] = out["status"].map(STATUS_LABEL)
    return out


def assert_single_bets(bets: pd.DataFrame) -> None:
    """Refuse anything that is not a set of single bets (no accumulators):
    one match per bet and at most one bet per match and market."""
    if "legs" in bets.columns or "match_ids" in bets.columns:
        raise ValueError("Accumulators are not allowed: single bets only")
    if bets.duplicated(["match_id", "market"]).any():
        raise ValueError("At most one bet per match and market")
    if not np.issubdtype(bets["match_id"].dtype, np.integer) and len(bets):
        raise ValueError("Each bet must reference exactly one match")
