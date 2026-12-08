"""Quality of score distributions (exact scores, total goals, derived markets).

Input: one score matrix per match, P(home = i, away = j) for i, j in
0..max_goals, and the actual score. Everything is computed match by match
(per_match) so that seasons, leagues and paired differences between models
(block bootstrap) come from the same table.

Measures (lower is better unless stated):
- ls_exact: exact-score log score, -log P(actual score). Main measure.
- ll_total: log loss of the total goals in 6 classes (0, 1, 2, 3, 4, 5+).
- ll_ou15 / ll_ou25 / ll_ou35: log loss of over/under 1.5, 2.5, 3.5 goals.
- ll_btts: log loss of "both teams score".
- rps_1x2, rps_total: ranked probability score (ordered classes: home, draw,
  away; 0..5+ goals), sum of squared cumulative differences / (K - 1).
- top1 / top3 (higher is better, indicative only): actual score is the most
  likely one / among the three most likely.
A score beyond max_goals (never seen in the data) is counted in n_clipped and
scored on the last row/column: reported, never hidden.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

EPS = 1e-15
TOTAL_CLASSES = 6  # 0, 1, 2, 3, 4, 5+
OU_LINES = {"ou15": 1.5, "ou25": 2.5, "ou35": 3.5}
CALIBRATED_SCORES = ((0, 0), (1, 0), (1, 1), (2, 1))
LOSS_COLUMNS = ["ls_exact", "ll_total", "ll_ou15", "ll_ou25", "ll_ou35", "ll_btts",
                "rps_1x2", "rps_total"]  # fmt: skip
SHARE_COLUMNS = ["top1", "top3"]
LABELS = {
    "ls_exact": "Log score du score exact",
    "ll_total": "Log loss du total de buts (0-5+)",
    "ll_ou15": "Log loss +/- 1,5",
    "ll_ou25": "Log loss +/- 2,5",
    "ll_ou35": "Log loss +/- 3,5",
    "ll_btts": "Log loss deux équipes marquent",
    "rps_1x2": "RPS 1X2",
    "rps_total": "RPS total de buts",
    "top1": "Score réel = le plus probable",
    "top3": "Score réel dans le top 3",
}


def _binary_loss(p: np.ndarray, happened: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -np.where(happened, np.log(p), np.log(1 - p))


def _rps(probs: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """probs (n, K) over ordered classes, outcome (n,) class index."""
    k = probs.shape[1]
    observed = np.zeros_like(probs)
    observed[np.arange(len(outcome)), outcome] = 1.0
    diff = np.cumsum(probs, axis=1) - np.cumsum(observed, axis=1)
    return (diff[:, :-1] ** 2).sum(axis=1) / (k - 1)


def total_distribution(matrices: np.ndarray) -> np.ndarray:
    """(n, G, G) score matrices -> (n, 6) P(total = 0, 1, 2, 3, 4, 5+)."""
    g = matrices.shape[1]
    totals = np.add.outer(np.arange(g), np.arange(g))
    out = np.stack([matrices[:, totals == k].sum(axis=1) for k in range(TOTAL_CLASSES - 1)], 1)
    return np.column_stack([out, 1.0 - out.sum(axis=1)])


def per_match(matrices: np.ndarray, home_goals, away_goals) -> pd.DataFrame:
    """One row per match: losses and the probabilities used for calibration."""
    m = np.asarray(matrices, dtype=float)
    if m.ndim != 3 or m.shape[1] != m.shape[2]:
        raise ValueError(f"Expected (n, G, G) score matrices, got {m.shape}")
    if not np.allclose(m.sum(axis=(1, 2)), 1.0, atol=1e-6):
        raise ValueError("Every score matrix must sum to 1")
    hg = np.asarray(home_goals, dtype=int)
    ag = np.asarray(away_goals, dtype=int)
    n, g = len(m), m.shape[1]
    clipped = (hg > g - 1) | (ag > g - 1)
    hi, ai = np.minimum(hg, g - 1), np.minimum(ag, g - 1)
    rows = np.arange(n)
    i, j = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    totals = i + j
    total = hg + ag

    out = pd.DataFrame(index=rows)
    p_exact = m[rows, hi, ai]
    out["ls_exact"] = -np.log(np.clip(p_exact, EPS, None))
    p_total = total_distribution(m)
    total_class = np.minimum(total, TOTAL_CLASSES - 1)
    out["ll_total"] = -np.log(np.clip(p_total[rows, total_class], EPS, None))
    for key, line in OU_LINES.items():
        p_over = m[:, totals > line].sum(axis=1)
        out[f"p_over_{key}"] = p_over
        out[f"ll_{key}"] = _binary_loss(p_over, total > line)
    p_btts = m[:, 1:, 1:].sum(axis=(1, 2))
    out["p_btts"] = p_btts
    out["ll_btts"] = _binary_loss(p_btts, (hg > 0) & (ag > 0))
    p_1x2 = np.column_stack([m[:, i > j].sum(axis=1), m[:, i == j].sum(axis=1),
                             m[:, i < j].sum(axis=1)])  # fmt: skip
    result = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    out["rps_1x2"] = _rps(p_1x2, result)
    out["rps_total"] = _rps(p_total, total_class)

    flat = m.reshape(n, -1)
    rank = (flat > p_exact[:, None]).sum(axis=1)  # cells strictly more likely
    out["top1"] = (rank == 0).astype(float)
    out["top3"] = (rank < 3).astype(float)

    for k in range(TOTAL_CLASSES):
        out[f"p_total_{k}"] = p_total[:, k]
        out[f"y_total_{k}"] = (total_class == k).astype(float)
    out["p_draw"], out["y_draw"] = p_1x2[:, 1], (result == 1).astype(float)
    for h, a in CALIBRATED_SCORES:
        out[f"p_score_{h}{a}"] = m[:, h, a]
        out[f"y_score_{h}{a}"] = ((hg == h) & (ag == a)).astype(float)
    out["exp_home"] = (m * i).sum(axis=(1, 2))
    out["exp_away"] = (m * j).sum(axis=(1, 2))
    out["home_goals"], out["away_goals"] = hg, ag
    out["clipped"] = clipped
    return out


def summarise(table: pd.DataFrame) -> dict[str, float]:
    """Mean of every measure; n and n_clipped."""
    result = {c: float(table[c].mean()) for c in LOSS_COLUMNS + SHARE_COLUMNS}
    result["n"] = len(table)
    result["n_clipped"] = int(table["clipped"].sum())
    return result


def calibration(table: pd.DataFrame) -> pd.DataFrame:
    """Predicted vs observed frequency: each total (0..5+), draws, and the
    scores 0-0, 1-0, 1-1, 2-1. se = sqrt(sum p(1-p)) / n (independent matches);
    z = (observed - predicted) / se."""
    items = [(f"{k if k < TOTAL_CLASSES - 1 else '5+'} but(s)", f"total_{k}")
             for k in range(TOTAL_CLASSES)]  # fmt: skip
    items += [("Nul", "draw")] + [(f"Score {h}-{a}", f"score_{h}{a}") for h, a in CALIBRATED_SCORES]
    rows = []
    n = len(table)
    for label, key in items:
        p, y = table[f"p_{key}"].to_numpy(float), table[f"y_{key}"].to_numpy(float)
        se = float(np.sqrt((p * (1 - p)).sum()) / n) if n else float("nan")
        predicted, observed = float(p.mean()), float(y.mean())
        rows.append({"item": label, "n": n, "predicted": predicted, "observed": observed,
                     "gap": observed - predicted,
                     "z": (observed - predicted) / se if se > 0 else float("nan")})  # fmt: skip
    return pd.DataFrame(rows)


def market_log_loss(p_over: np.ndarray, total_goals: np.ndarray, line: float = 2.5) -> float:
    """Mean log loss of an over/under probability (market or model)."""
    if len(p_over) == 0:
        return float("nan")
    return float(_binary_loss(np.asarray(p_over, float), np.asarray(total_goals) > line).mean())


def block_bootstrap(
    diff: np.ndarray, blocks: Sequence, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of paired per-match differences and its 95 % interval, resampling
    whole blocks (league x matchday): matches of the same block are correlated."""
    diff = np.asarray(diff, dtype=float)
    codes, index = np.unique(np.asarray(blocks, dtype=str), return_inverse=True)
    sums = np.bincount(index, weights=diff, minlength=len(codes))
    counts = np.bincount(index, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(codes), size=(n_boot, len(codes)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)
