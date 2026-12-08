"""Reference model: Elo difference (home bonus included) -> 1X2 probabilities
through a multinomial logistic regression, trained on earlier seasons only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.backtest.metrics import OUTCOMES
from src.features.data import season_start

FEATURE = "elo_diff"


def match_outcome(home_goals: pd.Series, away_goals: pd.Series) -> pd.Series:
    """'H' / 'D' / 'A', or missing when the score is unknown."""
    hg, ag = home_goals.astype("Float64"), away_goals.astype("Float64")
    out = pd.Series(pd.NA, index=hg.index, dtype="string")
    known = hg.notna() & ag.notna()
    out[known & (hg > ag)] = "H"
    out[known & (hg == ag)] = "D"
    out[known & (hg < ag)] = "A"
    return out


@dataclass
class EloLogitModel:
    version: str
    scale: float = 100.0  # elo_diff is divided by this for numerical conditioning
    trained_seasons: tuple[str, ...] = ()
    _model: LogisticRegression | None = field(default=None, repr=False)

    def fit(self, features: pd.DataFrame, outcomes: pd.Series, predict_season: str | None):
        """Fit on matches of seasons strictly before predict_season.

        predict_season=None skips the season guard: the caller (walk-forward)
        then guarantees that every training result was known at its as_of."""
        starts = features["season"].map(season_start)
        if predict_season is not None and (starts >= season_start(predict_season)).any():
            raise ValueError(
                f"Training data must come from seasons before {predict_season} (no leakage)"
            )
        usable = features[FEATURE].notna() & outcomes.notna()
        if usable.sum() == 0:
            raise ValueError("No training rows with an Elo difference and a known result")
        x = features.loc[usable, [FEATURE]].to_numpy(dtype=float) / self.scale
        y = outcomes[usable].astype(str).to_numpy()
        if set(y) != set(OUTCOMES):
            raise ValueError(f"Training outcomes must contain {OUTCOMES}, got {sorted(set(y))}")
        self._model = LogisticRegression(max_iter=1000).fit(x, y)
        self.trained_seasons = tuple(sorted(features.loc[usable, "season"].unique()))
        return self

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """p_home, p_draw, p_away (NaN where the Elo difference is missing)."""
        if self._model is None:
            raise RuntimeError("Model is not fitted")
        out = pd.DataFrame(np.nan, index=features.index, columns=["p_home", "p_draw", "p_away"])
        usable = features[FEATURE].notna()
        if usable.any():
            x = features.loc[usable, [FEATURE]].to_numpy(dtype=float) / self.scale
            probs = self._model.predict_proba(x)
            order = [list(self._model.classes_).index(o) for o in OUTCOMES]
            out.loc[usable, ["p_home", "p_draw", "p_away"]] = probs[:, order]
        return out
