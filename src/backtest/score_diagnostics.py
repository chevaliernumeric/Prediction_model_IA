"""Diagnostics of a score-model run (no new fit, not a trial).

Computed from the stored predictions of a run (score_experiments.load_run),
on the selection seasons only:

- rho: fitted Dixon-Coles rho per league over time, and what the same
  predictions give with rho = 0 (independent Poisson, same lambdas) or with
  the rho that best fits the realised scores of those seasons (profile
  likelihood of the tau term, lambdas held fixed; in-sample, diagnostic only).
- dispersion: observed squared errors of home, away and total goals against
  the variance the model predicts (moments of the score matrix). Ratio > 1 =
  over-dispersion, < 1 = under-dispersion. Out of sample, the error of the
  estimated lambdas adds variance, so the ratio is biased upwards: a ratio
  below 1 is conservative evidence of under-dispersion.

Lambdas are recovered exactly from a Dixon-Coles matrix: outside the four
low-score cells, P(i, 0) / P(i - 1, 0) = lambda_home / i (i >= 2), so
lambda_home = 3 P(3, 0) / P(2, 0), and likewise for the away team.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm, poisson

LOW_SCORES = ((0, 0), (1, 0), (0, 1), (1, 1))


def lambdas_from_matrix(mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, G, G) Dixon-Coles matrices -> lambda_home, lambda_away (G >= 4)."""
    return 3 * mats[:, 3, 0] / mats[:, 2, 0], 3 * mats[:, 0, 3] / mats[:, 0, 2]


def tau(x: np.ndarray, y: np.ndarray, lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """Dixon-Coles low-score factor for actual scores (x, y)."""
    out = np.ones_like(lh, dtype=float)
    for (i, j), value in {
        (0, 0): 1 - lh * la * rho, (0, 1): 1 + lh * rho, (1, 0): 1 + la * rho, (1, 1): 1 - rho,
    }.items():  # fmt: skip
        cell = (x == i) & (y == j)
        out[cell] = value[cell] if np.ndim(value) else value
    return out


def best_rho(x, y, lh, la, bounds=(-0.5, 0.5)) -> float:
    """rho maximising the likelihood of the realised scores, lambdas fixed (the
    tau factors keep the distribution summing to 1, so only tau depends on rho)."""
    x, y = np.asarray(x), np.asarray(y)

    def nll(rho: float) -> float:
        return -float(np.log(np.maximum(tau(x, y, lh, la, rho), 1e-12)).sum())

    return float(minimize_scalar(nll, bounds=bounds, method="bounded").x)


def rho_over_time(meta: pd.DataFrame) -> pd.DataFrame:
    """Fitted rho per league and quarter (one value per refit, then summarised)."""
    fits = meta.drop_duplicates(["league", "fit_at_utc"]).copy()
    fits["quarter"] = fits["fit_at_utc"].dt.tz_localize(None).dt.to_period("Q").astype(str)
    return fits.groupby(["league", "quarter"])["rho"].agg(["mean", "min", "max", "size"])


def low_score_check(meta: pd.DataFrame, mats: np.ndarray, rhos: dict[str, float]) -> pd.DataFrame:
    """Observed frequency of 0-0, 1-0, 0-1, 1-1 vs the probability given with
    the fitted rho, with rho = 0, and with a fixed rho per league (rhos)."""
    lh, la = lambdas_from_matrix(mats)
    base = poisson.pmf(0, lh), poisson.pmf(1, lh), poisson.pmf(0, la), poisson.pmf(1, la)
    pois = {(0, 0): base[0] * base[2], (1, 0): base[1] * base[2], (0, 1): base[0] * base[3],
            (1, 1): base[1] * base[3]}  # fmt: skip
    rho_fixed = meta["league"].map(rhos).to_numpy(float)
    factor = {(0, 0): 1 - lh * la * rho_fixed, (1, 0): 1 + la * rho_fixed,
              (0, 1): 1 + lh * rho_fixed, (1, 1): 1 - rho_fixed}  # fmt: skip
    hg, ag = meta["home_goals"].to_numpy(), meta["away_goals"].to_numpy()
    rows = []
    for i, j in LOW_SCORES:
        y = (hg == i) & (ag == j)
        p_fit = mats[:, i, j]
        p_zero = pois[(i, j)]
        p_best = pois[(i, j)] * factor[(i, j)]
        se = np.sqrt((p_fit * (1 - p_fit)).sum()) / len(y)
        rows.append({"score": f"{i}-{j}", "observed": y.mean(), "fitted_rho": p_fit.mean(),
                     "z_fitted": (y.mean() - p_fit.mean()) / se, "rho_zero": p_zero.mean(),
                     "best_rho": p_best.mean()})  # fmt: skip
    return pd.DataFrame(rows)


def dispersion(meta: pd.DataFrame, mats: np.ndarray) -> pd.DataFrame:
    """Per league: sum of squared errors / sum of predicted variances for home,
    away and total goals (ratio 1 under the model), with a z score from the
    Poisson approximation var((y - m)^2) ~ 2 v^2 + v; plus the raw variance /
    mean of goals (mixes team strengths, shown for reference only)."""
    g = mats.shape[1]
    i, j = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    moments = {}
    for name, k in (("home", i), ("away", j), ("total", i + j)):
        mean = (mats * k).sum(axis=(1, 2))
        var = (mats * k**2).sum(axis=(1, 2)) - mean**2
        moments[name] = (mean, var)
    actual = {
        "home": meta["home_goals"].to_numpy(float),
        "away": meta["away_goals"].to_numpy(float),
    }
    actual["total"] = actual["home"] + actual["away"]
    rows = []
    for league in [*sorted(meta["league"].unique()), "ensemble"]:
        mask = np.ones(len(meta), bool) if league == "ensemble" else (meta["league"] == league)
        mask = np.asarray(mask)
        row = {"league": league, "n": int(mask.sum())}
        for name, (mean, var) in moments.items():
            y, m, v = actual[name][mask], mean[mask], var[mask]
            sse, expected = float(((y - m) ** 2).sum()), float(v.sum())
            sd = float(np.sqrt((2 * v**2 + v).sum()))
            row[f"{name}_ratio"] = sse / expected
            row[f"{name}_z"] = (sse - expected) / sd
            row[f"{name}_raw"] = float(y.var(ddof=1) / y.mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    out["total_p"] = 2 * norm.sf(np.abs(out["total_z"]))
    return out


def residual_correlation(meta: pd.DataFrame, mats: np.ndarray) -> pd.DataFrame:
    """Correlation of home and away goal residuals (actual - predicted mean) per
    league, with the model's own covariance: what a bivariate Poisson (which
    only adds positive covariance) could capture."""
    g = np.arange(mats.shape[1])
    mh, ma = (mats * g[:, None]).sum((1, 2)), (mats * g[None, :]).sum((1, 2))
    cov_model = (mats * np.outer(g, g)).sum((1, 2)) - mh * ma
    rh = meta["home_goals"].to_numpy(float) - mh
    ra = meta["away_goals"].to_numpy(float) - ma
    rows = []
    for league in [*sorted(meta["league"].unique()), "ensemble"]:
        m = np.ones(len(meta), bool) if league == "ensemble" else (meta["league"] == league)
        m = np.asarray(m)
        rows.append({"league": league, "n": int(m.sum()),
                     "corr": float(np.corrcoef(rh[m], ra[m])[0, 1]),
                     "half_ci": 1.96 / np.sqrt(m.sum()),
                     "cov_observed": float((rh[m] * ra[m]).mean()),
                     "cov_model": float(cov_model[m].mean())})  # fmt: skip
    return pd.DataFrame(rows)


def strength_tiers(values: pd.Series, groups: list[pd.Series]) -> pd.Series:
    """Tertiles (faible / moyen / fort) of a pre-match strength within groups."""
    return values.groupby(groups).transform(
        lambda x: pd.qcut(x, 3, labels=["faible", "moyen", "fort"]).astype(str)
    )


def goal_gaps(table: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Observed minus predicted goals (home, away) per group, with the
    standard error of the observed home mean."""
    rows = []
    for key, g in table.groupby(by, sort=True):
        n = len(g)
        rows.append({"group": key if isinstance(key, str) else " / ".join(map(str, key)),
                     "n": n, "pred_home": g["exp_home"].mean(), "obs_home": g["home_goals"].mean(),
                     "gap_home": g["home_goals"].mean() - g["exp_home"].mean(),
                     "se_home": g["home_goals"].std() / np.sqrt(n),
                     "gap_away": g["away_goals"].mean() - g["exp_away"].mean()})  # fmt: skip
    return pd.DataFrame(rows)


def _ratio(num: float, den: float) -> float:
    """num / den, NaN when there is no shot on target (no rate, not 0)."""
    return float(num) / float(den) if den else float("nan")


def conversion_by_tier(table: pd.DataFrame, pooled: float, sot_weight: float) -> pd.DataFrame:
    """Goals per shot on target by tier of the home / away team, and the mean
    shift of the goals_sot target for home goals: w (c SOT - goals), with c the
    pooled league rate (negative = the target under-states the goals)."""
    rows = []
    for tier in ("faible", "moyen", "fort"):
        h, a = table[table["tier_home"] == tier], table[table["tier_away"] == tier]
        shift = sot_weight * (pooled * h["shots_on_target_home"] - h["home_goals"])
        rows.append({"tier": tier,
                     "conv_home_team": _ratio(h["home_goals"].sum(),
                                              h["shots_on_target_home"].sum()),
                     "conv_conceded_home_team": _ratio(h["away_goals"].sum(),
                                                       h["shots_on_target_away"].sum()),
                     "conv_away_team": _ratio(a["away_goals"].sum(),
                                              a["shots_on_target_away"].sum()),
                     "target_shift_home": float(shift.mean())})  # fmt: skip
    return pd.DataFrame(rows)


def conversion_home_away(matches: pd.DataFrame, sot_weight: float) -> pd.DataFrame:
    """Goals per shot on target at home and away per league, and the mean
    target shift w (c SOT - goals) for home and away goals."""
    done = matches[matches["home_goals"].notna() & matches["shots_on_target_home"].notna()
                   & matches["shots_on_target_away"].notna()]  # fmt: skip
    rows = []
    for league, g in [*done.groupby("league"), ("ensemble", done)]:
        hg, ag = g["home_goals"].astype(float), g["away_goals"].astype(float)
        sh, sa = g["shots_on_target_home"], g["shots_on_target_away"]
        c = _ratio(hg.sum() + ag.sum(), sh.sum() + sa.sum())
        rows.append({"league": league, "n": len(g), "conv_home": _ratio(hg.sum(), sh.sum()),
                     "conv_away": _ratio(ag.sum(), sa.sum()), "conv_pooled": c,
                     "shift_home": float((sot_weight * (c * sh - hg)).mean()),
                     "shift_away": float((sot_weight * (c * sa - ag)).mean())})  # fmt: skip
    return pd.DataFrame(rows)
