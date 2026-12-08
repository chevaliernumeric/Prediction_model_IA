"""Recalibration of walk-forward predictions, season by season.

The calibrator applied to season S is trained only on out-of-sample
predictions of seasons strictly before S (their results are all known before
S starts). Below min_predictions training rows a season stays uncalibrated
(cal_* columns missing) and is flagged as such.

method="logistic" (default): multinomial logistic regression on the log
probabilities (1X2), logistic regression on logit(p_over25) (over/under).
Smooth, so it never produces the 0/1 steps that made the isotonic version
lose log loss on ~760 matches (measured 04/12/2026).
method="isotonic": one isotonic regression per outcome (one-vs-rest), then
renormalised; over/under on p_over25 only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.features.data import season_start

# Isotonic steps can reach 0 or 1; a bounded value keeps log loss finite.
PROB_FLOOR = 1e-3

MARKETS: dict[str, list[str]] = {
    "1x2": ["p_home", "p_draw", "p_away"],
    "ou25": ["p_over25", "p_under25"],
}


def market_outcomes(pred: pd.DataFrame, market: str) -> np.ndarray:
    """Index of the observed selection (order of MARKETS[market]), -1 if unknown."""
    hg = pd.to_numeric(pred["home_goals"], errors="coerce").to_numpy(dtype=float)
    ag = pd.to_numeric(pred["away_goals"], errors="coerce").to_numpy(dtype=float)
    y = np.full(len(pred), -1, dtype=int)
    known = ~(np.isnan(hg) | np.isnan(ag))
    if market == "1x2":
        y[known & (hg > ag)] = 0
        y[known & (hg == ag)] = 1
        y[known & (hg < ag)] = 2
    elif market == "ou25":
        y[known & (hg + ag > 2.5)] = 0
        y[known & (hg + ag < 2.5)] = 1
    else:
        raise ValueError(f"Unknown market {market!r}")
    return y


@dataclass
class IsotonicCalibrator:
    n_classes: int
    models: list[IsotonicRegression] = field(default_factory=list)
    n_train: int = 0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        probs, y = np.asarray(probs, dtype=float), np.asarray(y, dtype=int)
        fitted = range(self.n_classes) if self.n_classes > 2 else range(1)
        self.models = [
            IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
                probs[:, k], (y == k).astype(float)
            )
            for k in fitted
        ]
        self.n_train = len(y)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs, dtype=float)
        if not self.models:
            raise RuntimeError("Calibrator is not fitted")
        if self.n_classes == 2:
            first = np.clip(self.models[0].predict(probs[:, 0]), PROB_FLOOR, 1 - PROB_FLOOR)
            return np.column_stack([first, 1 - first])
        out = np.column_stack([m.predict(probs[:, k]) for k, m in enumerate(self.models)])
        out = np.clip(out, PROB_FLOOR, 1.0)
        return out / out.sum(axis=1, keepdims=True)


@dataclass
class LogisticCalibrator:
    """Multinomial (or binary) logistic regression on log probabilities.
    Coefficients are kept as plain arrays so the calibrator can be saved as
    JSON (src.models.live) and applied without scikit-learn internals."""

    n_classes: int
    c: float = 100.0  # weak L2 penalty: close to maximum likelihood
    coef: np.ndarray | None = None  # (n_out, n_features)
    intercept: np.ndarray | None = None  # (n_out,)
    n_train: int = 0

    def _features(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
        if self.n_classes == 2:
            return np.log(p[:, [0]] / (1 - p[:, [0]]))
        return np.log(p)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> LogisticCalibrator:
        y = np.asarray(y, dtype=int)
        if sorted(np.unique(y)) != list(range(self.n_classes)):
            raise ValueError("Every outcome must appear in the calibration data")
        model = LogisticRegression(C=self.c, max_iter=2000).fit(self._features(probs), y)
        self.coef, self.intercept = model.coef_.copy(), model.intercept_.copy()
        self.n_train = len(y)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if self.coef is None or self.intercept is None:
            raise RuntimeError("Calibrator is not fitted")
        z = self._features(probs) @ self.coef.T + self.intercept
        if self.n_classes == 2:
            # Binary: sklearn models P(class 1) = sigmoid(z); class 0 is the first column.
            p1 = 1 / (1 + np.exp(-z[:, 0]))
            return np.column_stack([1 - p1, p1])
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def to_dict(self) -> dict:
        return {"n_classes": self.n_classes, "c": self.c, "n_train": self.n_train,
                "coef": self.coef.tolist(), "intercept": self.intercept.tolist()}  # fmt: skip

    @classmethod
    def from_dict(cls, data: dict) -> LogisticCalibrator:
        return cls(
            n_classes=int(data["n_classes"]), c=float(data["c"]), n_train=int(data["n_train"]),
            coef=np.asarray(data["coef"], dtype=float),
            intercept=np.asarray(data["intercept"], dtype=float),
        )  # fmt: skip


CALIBRATORS = {"logistic": LogisticCalibrator, "isotonic": IsotonicCalibrator}


def calibrate_by_season(
    pred: pd.DataFrame, min_predictions: int = 500, method: str = "logistic"
) -> pd.DataFrame:
    """Add cal_<prob> columns and, per market, cal_<market>_n (training rows,
    0 when the season is left uncalibrated)."""
    if method not in CALIBRATORS:
        raise ValueError(f"Unknown calibration method {method!r} ({', '.join(CALIBRATORS)})")
    out = pred.copy()
    starts = out["season"].map(season_start)
    for market, cols in MARKETS.items():
        cal_cols = [f"cal_{c}" for c in cols]
        out[cal_cols] = np.nan
        out[f"cal_{market}_n"] = 0
        if not set(cols) <= set(out.columns):
            continue
        y = market_outcomes(out, market)
        has_probs = out[cols].notna().all(axis=1).to_numpy()
        for start in sorted(starts.unique()):
            train = has_probs & (y >= 0) & (starts < start).to_numpy()
            if train.sum() < min_predictions:
                continue
            calibrator = CALIBRATORS[method](len(cols)).fit(
                out.loc[train, cols].to_numpy(), y[train]
            )
            target = has_probs & (starts == start).to_numpy()
            if target.any():
                out.loc[target, cal_cols] = calibrator.transform(out.loc[target, cols].to_numpy())
                out.loc[target, f"cal_{market}_n"] = int(train.sum())
    return out
