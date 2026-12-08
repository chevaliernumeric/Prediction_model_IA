"""Final-test bookkeeping: the last complete season is held out.

The first time its results are computed for a model, the date and a
fingerprint of every parameter that could be tuned (models, features,
backtest, betting) are stored in final_test_views. Later runs report the
first consultation date and whether the parameters changed since then (a
change after looking at the final test makes it optimistic).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import Engine, select

from src.collect.football_data import season_label, season_start_for
from src.db import FinalTestView, session_scope


def held_out_start(today: date) -> int:
    """Start year of the last complete season (2026-12-04 -> 2025)."""
    return season_start_for(today) - 1


def tuned_parameters(settings: Any) -> dict[str, Any]:
    """Every setting that could be adjusted while looking at results."""
    return {
        "models": settings.models,
        "features": settings.features,
        "backtest": settings.backtest,
        "betting": asdict(settings.betting),
    }


def params_fingerprint(params: dict[str, Any]) -> tuple[str, str]:
    text = json.dumps(params, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest(), text


@dataclass(frozen=True)
class FinalTestStatus:
    season: str
    model: str
    first_viewed_at: datetime
    first_view_now: bool
    params_changed: bool


def register_view(
    engine: Engine,
    season_start_year: int,
    model: str,
    params: dict[str, Any],
    now: datetime | None = None,
) -> FinalTestStatus:
    """Record the first consultation (idempotent) and compare parameters."""
    season = season_label(season_start_year)
    digest, text = params_fingerprint(params)
    now = now or datetime.now(UTC)
    with session_scope(engine) as s:
        row = s.scalars(
            select(FinalTestView).where(
                FinalTestView.season == season, FinalTestView.model == model
            )
        ).one_or_none()
        if row is None:
            s.add(
                FinalTestView(
                    season=season,
                    model=model,
                    first_viewed_at=now,
                    params_hash=digest,
                    params_json=text,
                )
            )
            return FinalTestStatus(season, model, now, True, False)
        return FinalTestStatus(season, model, row.first_viewed_at, False, row.params_hash != digest)


def get_view(engine: Engine, season_start_year: int, model: str) -> FinalTestView | None:
    """First consultation already recorded, without recording a new one."""
    with session_scope(engine) as s:
        row = s.scalars(
            select(FinalTestView).where(
                FinalTestView.season == season_label(season_start_year),
                FinalTestView.model == model,
            )
        ).one_or_none()
        if row is not None:
            s.expunge(row)
        return row
