"""Corners model: expected corners of each side, then a joint distribution.

log E[home corners] = mu + h + att[home] - dfn[away]
log E[away corners] = mu + att[away] - dfn[home]

att = how many corners a team wins, dfn = how few it concedes. Fitted per
league on the matches whose result is known at as_of (kick-off +
result_delay_hours, CLAUDE.md rule 1), Poisson quasi-likelihood with time
weights exp(-xi x days). Every team parameter has a gaussian prior N(0,
prior_sd) (shrinks noisy teams to the league and makes mu identifiable);
promoted teams (in the as_of season, not in the previous one) are pulled
towards the mean of the relegated teams instead (newcomer_prior_sd), as in
Dixon-Coles.

Distribution (params.dispersion):
- "poisson": independent Poisson counts;
- "negbin": independent negative binomials with variance phi x mean, phi
  estimated on the training matches (weighted Pearson statistic; Poisson if
  phi <= 1);
- "split": the total is a negative binomial (mean lam_h + lam_a, variance
  phi_total x mean, estimated on the totals) and the home share of a total t
  is beta-binomial (mean lam_h / (lam_h + lam_a), extra-binomial variance
  split_icc estimated by moments; binomial if <= 0). This gives the two sides
  the negative correlation seen in the data (residual correlation about -0.2
  in the top 5 leagues, after team strengths), which independent counts miss.
The residual correlation of the training matches is kept in the state.
The matrix runs 0..max_corners, the last row / column holding the tail.

team_effects=False gives the league-only baseline (mu and h only).

The same count model serves the cards (src.models.cards): `columns` names the
home / away counts (default corners). Two options, off by default (corners-0.1
unchanged):
- xi_level: after the fit, the league level mu is re-estimated with faster
  time weights exp(-xi_level x days), team effects held fixed (closed-form
  Poisson shift): follows league-wide changes (e.g. refereeing guidelines)
  faster than team strengths;
- closeness: log lambda of both sides += beta x g, g = |Elo difference| / 400
  of the match, computed before it (src.features.build_features_at, given in
  `covariate`, indexed by match_id); beta has a N(0, 1) prior.
A third option, total_weight = w in [0, 1] (None = off, same as 1): after the
fit, the expected total of every match is pulled towards the league level L
in log scale, total = L^(1 - w) x (lam_h + lam_a)^w, the home share
lam_h / (lam_h + lam_a) unchanged; L = time-weighted mean total of the
training matches (the total of the league-only baseline). Dispersions are
estimated on these pulled means. Reason (30/12/2026): live, the per-match
spread of the expected total carried no information (correlation +0.01 with
the actual total over 113 matches) while the share beat the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import betabinom, binom, nbinom, poisson

from src.features.data import season_start, to_ns

DISPERSIONS = ("poisson", "negbin", "split")
MAX_TOTAL = 45  # total corners considered by "split" (beyond: negligible)
CORNER_COLUMNS = ("corners_home", "corners_away")
_DAY_NS = 86_400 * 10**9


@dataclass(frozen=True)
class CornersParams:
    xi: float = 0.002  # per day
    prior_sd: float = 0.2
    newcomer_prior_sd: float = 0.3
    dispersion: str = "negbin"
    team_effects: bool = True
    max_corners: int = 25  # matrix size (any count, not only corners)
    result_delay_hours: float = 3.0
    min_matches: int = 100
    xi_level: float | None = None  # faster decay for the league level (None = off)
    closeness: bool = False
    total_weight: float | None = None  # pull of the total towards the league level (None = off)

    def __post_init__(self) -> None:
        if self.xi < 0:
            raise ValueError("xi must be >= 0")
        if self.prior_sd <= 0 or self.newcomer_prior_sd <= 0:
            raise ValueError("prior standard deviations must be > 0")
        if self.dispersion not in DISPERSIONS:
            raise ValueError(f"dispersion must be one of {DISPERSIONS}")
        if self.max_corners < 5:
            raise ValueError("max_corners must be >= 5")
        if self.xi_level is not None and self.xi_level <= 0:
            raise ValueError("xi_level must be > 0 (or None)")
        if self.total_weight is not None and not 0.0 <= self.total_weight <= 1.0:
            raise ValueError("total_weight must be in [0, 1] (or None)")

    @classmethod
    def from_settings(cls, models: dict, features: dict, key: str = "corners") -> CornersParams:
        c = dict(models[key])
        level = c.get("xi_level")
        weight = c.get("total_weight")
        return cls(xi_level=None if level is None else float(level),
                   total_weight=None if weight is None else float(weight),
                   closeness=bool(c.get("closeness", False)),
                   xi=float(c["xi"]), prior_sd=float(c["prior_sd"]),
                   newcomer_prior_sd=float(c["newcomer_prior_sd"]),
                   dispersion=str(c["dispersion"]), max_corners=int(c["max_corners"]),
                   team_effects=bool(c["team_effects"]),
                   result_delay_hours=float(features["result_delay_hours"]))  # fmt: skip


@dataclass
class CornersState:
    as_of: datetime
    season: str
    mu: float
    h: float
    attack: dict[int, float]
    defence: dict[int, float]
    phi: float  # variance / mean of each side (1 = Poisson)
    phi_total: float  # variance / mean of the total
    split_icc: float  # extra-binomial variance of the home share (0 = binomial)
    residual_corr: float
    n_matches: int
    newcomers: list[int] = field(default_factory=list)
    beta: float = 0.0  # closeness coefficient
    level_shift: float = 0.0  # xi_level re-estimation of mu
    total_level: float | None = None  # league level L of the total (total_weight only)


class CountModel:
    def __init__(self, matches: pd.DataFrame, league: str, params: CornersParams | None = None,
                 columns: tuple[str, str] = CORNER_COLUMNS,
                 covariate: pd.Series | None = None):  # fmt: skip
        self.params = params or CornersParams()
        self.league = league
        self.columns = tuple(columns)
        if not set(self.columns) <= set(matches.columns):
            raise ValueError(f"The count model needs the columns {self.columns}")
        if self.params.closeness and covariate is None:
            raise ValueError("closeness=True needs the covariate (|Elo difference| / 400)")
        self.covariate = covariate
        self.matches = matches[matches["league"] == league].reset_index(drop=True)
        self.state: CornersState | None = None

    # -- season context (schedule information, not outcomes) --
    def _season_at(self, as_of_ns: int) -> str:
        kickoff = to_ns(self.matches["kickoff_utc"])
        upcoming = self.matches.loc[kickoff >= as_of_ns, "season"]
        if not upcoming.empty:
            return upcoming.iloc[0]
        return max(self.matches["season"], key=season_start)

    def _participants(self, season: str) -> set[int]:
        rows = self.matches[self.matches["season"] == season]
        return set(rows["home_team_id"]) | set(rows["away_team_id"])

    def fit(self, as_of: datetime) -> CornersState:
        """Fit on matches whose counts are known at as_of (and nothing else)."""
        p = self.params
        as_of_ns = int(to_ns(as_of))
        delay = int(p.result_delay_hours * 3600 * 10**9)
        kickoff = to_ns(self.matches["kickoff_utc"])
        known = (
            (kickoff + delay <= as_of_ns)
            & self.matches[self.columns[0]].notna()
            & self.matches[self.columns[1]].notna()
        )
        train = self.matches[known]
        if len(train) < p.min_matches:
            raise ValueError(f"{self.league}: {len(train)} matches with counts before {as_of}")
        season = self._season_at(as_of_ns)
        seasons = sorted(self.matches["season"].unique(), key=season_start)
        current = self._participants(season)
        index = seasons.index(season)
        previous = self._participants(seasons[index - 1]) if index else set()
        newcomers = sorted(current - previous) if previous else []
        relegated = sorted(previous - current)

        teams = sorted(set(train["home_team_id"]) | set(train["away_team_id"]) | current)
        pos = {t: k for k, t in enumerate(teams)}
        n = len(teams)
        hi = train["home_team_id"].map(pos).to_numpy()
        ai = train["away_team_id"].map(pos).to_numpy()
        yh = train[self.columns[0]].to_numpy(float)
        ya = train[self.columns[1]].to_numpy(float)
        age = (as_of_ns - to_ns(train["kickoff_utc"]).to_numpy()) / _DAY_NS
        w = np.exp(-p.xi * age)
        new_idx = np.array([pos[t] for t in newcomers], dtype=int)
        rel_idx = np.array([pos[t] for t in relegated if t in pos], dtype=int)
        is_new = np.zeros(n, dtype=bool)
        is_new[new_idx] = True
        ridge = 1.0 / p.prior_sd**2
        ridge_new = 1.0 / p.newcomer_prior_sd**2
        use_teams = p.team_effects
        g = self._closeness(train["match_id"]) if p.closeness else np.zeros(len(train))
        n_team = 2 * n if use_teams else 0

        def unpack(theta):
            mu, h = theta[0], theta[1]
            beta = theta[-1] if p.closeness else 0.0
            if not use_teams:
                return mu, h, np.zeros(n), np.zeros(n), beta
            return mu, h, theta[2 : 2 + n], theta[2 + n : 2 + 2 * n], beta

        def objective(theta):
            mu, h, att, dfn, beta = unpack(theta)
            eta_h = mu + h + att[hi] - dfn[ai] + beta * g
            eta_a = mu + att[ai] - dfn[hi] + beta * g
            lam_h, lam_a = np.exp(eta_h), np.exp(eta_a)
            rh, ra = w * (lam_h - yh), w * (lam_a - ya)  # d nll / d eta
            nll = float(np.sum(w * (lam_h - yh * eta_h)) + np.sum(w * (lam_a - ya * eta_a)))
            grad = np.zeros_like(theta)
            grad[0] = rh.sum() + ra.sum()
            grad[1] = rh.sum()
            if p.closeness:
                nll += 0.5 * beta**2  # N(0, 1) prior
                grad[-1] = float(((rh + ra) * g).sum()) + beta
            if not use_teams:
                return nll, grad
            g_att = np.bincount(hi, rh, n) + np.bincount(ai, ra, n)
            g_dfn = -np.bincount(ai, rh, n) - np.bincount(hi, ra, n)
            old = ~is_new
            nll += 0.5 * ridge * float(np.sum(att[old] ** 2) + np.sum(dfn[old] ** 2))
            g_att[old] += ridge * att[old]
            g_dfn[old] += ridge * dfn[old]
            if new_idx.size:
                t_att = att[rel_idx].mean() if rel_idx.size else 0.0
                t_def = dfn[rel_idx].mean() if rel_idx.size else 0.0
                d_att, d_def = att[new_idx] - t_att, dfn[new_idx] - t_def
                nll += 0.5 * ridge_new * float(np.sum(d_att**2) + np.sum(d_def**2))
                g_att[new_idx] += ridge_new * d_att
                g_dfn[new_idx] += ridge_new * d_def
                if rel_idx.size:
                    g_att[rel_idx] -= ridge_new * d_att.sum() / rel_idx.size
                    g_dfn[rel_idx] -= ridge_new * d_def.sum() / rel_idx.size
            grad[2 : 2 + n], grad[2 + n : 2 + 2 * n] = g_att, g_dfn
            return nll, grad

        theta0 = np.zeros(2 + n_team + (1 if p.closeness else 0))
        theta0[0] = np.log(max((yh.mean() + ya.mean()) / 2, 0.1))
        theta0[1] = np.log(max(yh.mean(), 0.1) / max(ya.mean(), 0.1))
        res = minimize(objective, theta0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 2000})  # fmt: skip
        mu, h, att, dfn, beta = unpack(res.x)
        lam_h = np.exp(mu + h + att[hi] - dfn[ai] + beta * g)
        lam_a = np.exp(mu + att[ai] - dfn[hi] + beta * g)
        shift = 0.0
        w_level = w
        if p.xi_level is not None:  # league level from recent matches, teams held fixed
            w_level = np.exp(-p.xi_level * age)
            shift = float(np.log((w_level * (yh + ya)).sum() / (w_level * (lam_h + lam_a)).sum()))
            mu, lam_h, lam_a = mu + shift, lam_h * np.exp(shift), lam_a * np.exp(shift)
        total_level = None
        if p.total_weight is not None:  # total pulled towards the league level, share kept
            total_level = float((w_level * (yh + ya)).sum() / w_level.sum())
            lam_h, lam_a = shrink_total(lam_h, lam_a, total_level, p.total_weight)
        pearson = (w * ((yh - lam_h) ** 2 / lam_h)).sum() + (w * ((ya - lam_a) ** 2 / lam_a)).sum()
        dof = max(2 * w.sum() * (1 - (len(theta0) / (2 * len(train)))), 1.0)
        phi = float(pearson / dof)
        tot, lam_t = yh + ya, lam_h + lam_a
        phi_total = float((w * (tot - lam_t) ** 2 / lam_t).sum() / (dof / 2))
        share = lam_h / lam_t
        base = tot * share * (1 - share)
        extra = (w * ((yh - tot * share) ** 2 - base)).sum()
        icc = float(max(extra / max((w * base * (tot - 1)).sum(), 1e-9), 0.0))
        zh, za = (yh - lam_h) / np.sqrt(lam_h), (ya - lam_a) / np.sqrt(lam_a)
        corr = float(np.sum(w * zh * za) / np.sqrt(np.sum(w * zh**2) * np.sum(w * za**2)))
        self.state = CornersState(
            as_of=as_of, season=season, mu=float(mu), h=float(h),
            attack={t: float(att[k]) for t, k in pos.items()},
            defence={t: float(dfn[k]) for t, k in pos.items()},
            phi=phi, phi_total=phi_total, split_icc=icc, residual_corr=corr,
            n_matches=len(train), newcomers=newcomers, beta=float(beta), level_shift=shift,
            total_level=total_level,
        )  # fmt: skip
        return self.state

    def _closeness(self, match_ids) -> np.ndarray:
        values = self.covariate.reindex(pd.Index(match_ids, dtype="int64")).to_numpy(float)
        if np.isnan(values).any():
            raise ValueError(f"{self.league}: closeness covariate missing for some matches")
        return values

    def _fitted(self) -> CornersState:
        if self.state is None:
            raise RuntimeError("Model is not fitted: call fit(as_of) first")
        return self.state

    def lambdas(self, home: int, away: int, closeness: float | None = None
                ) -> tuple[float, float]:  # fmt: skip
        """closeness: |Elo difference| / 400 of the match (required if the
        model uses it, never guessed)."""
        s = self._fitted()
        for team in (home, away):
            if team not in s.attack:
                raise KeyError(f"Team {team} unknown to the {self.league} count fit")
        extra = 0.0
        if self.params.closeness:
            if closeness is None or np.isnan(closeness):
                raise ValueError("This model needs the match closeness (|Elo difference| / 400)")
            extra = s.beta * float(closeness)
        lam_h = np.exp(s.mu + s.h + s.attack[home] - s.defence[away] + extra)
        lam_a = np.exp(s.mu + s.attack[away] - s.defence[home] + extra)
        if self.params.total_weight is not None:
            lam_h, lam_a = shrink_total(lam_h, lam_a, s.total_level, self.params.total_weight)
        return float(lam_h), float(lam_a)

    def predict_matrix(self, home: int, away: int, closeness: float | None = None) -> np.ndarray:
        lam_h, lam_a = self.lambdas(home, away, closeness)
        s, d, top = self._fitted(), self.params.dispersion, self.params.max_corners
        if d == "split":
            return split_matrix(lam_h, lam_a, s.phi_total, s.split_icc, top)
        return corner_matrix(lam_h, lam_a, s.phi if d == "negbin" else 1.0, top)

    def diagnostics(self) -> dict[str, float]:
        s = self._fitted()
        return {"mu": s.mu, "h": s.h, "phi": s.phi, "phi_total": s.phi_total,
                "split_icc": s.split_icc, "residual_corr": s.residual_corr,
                "beta": s.beta, "level_shift": s.level_shift,
                "total_level": np.nan if s.total_level is None else s.total_level,
                "n_matches": float(s.n_matches)}  # fmt: skip


CornersModel = CountModel  # corners: the default columns


def shrink_total(lam_h, lam_a, level: float, weight: float):
    """Expected counts with the total pulled towards `level` in log scale:
    total = level^(1 - weight) x (lam_h + lam_a)^weight, same home share.
    weight 1: unchanged; weight 0: every match gets the league level."""
    factor = (level / (lam_h + lam_a)) ** (1.0 - weight)
    return lam_h * factor, lam_a * factor


def marginal(lam: float, phi: float, max_count: int) -> np.ndarray:
    """P(X = 0..max_count - 1) and P(X >= max_count) in the last cell."""
    k = np.arange(max_count)
    if phi <= 1.0 + 1e-9:
        pmf, tail = poisson.pmf(k, lam), poisson.sf(max_count - 1, lam)
    else:
        size = lam / (phi - 1.0)
        prob = size / (size + lam)
        pmf, tail = nbinom.pmf(k, size, prob), nbinom.sf(max_count - 1, size, prob)
    return np.append(pmf, tail)


def corner_matrix(lam_h: float, lam_a: float, phi: float = 1.0, max_corners: int = 25):
    m = np.outer(marginal(lam_h, phi, max_corners), marginal(lam_a, phi, max_corners))
    return m / m.sum()


def split_matrix(lam_h: float, lam_a: float, phi_total: float, icc: float,
                 max_corners: int = 25) -> np.ndarray:  # fmt: skip
    """Total ~ negative binomial (or Poisson), home share ~ beta-binomial."""
    total = marginal(lam_h + lam_a, phi_total, MAX_TOTAL)
    share = lam_h / (lam_h + lam_a)
    m = np.zeros((max_corners + 1, max_corners + 1))
    for t in range(MAX_TOTAL + 1):
        h = np.arange(t + 1)
        if icc > 1e-9:
            kappa = 1.0 / icc - 1.0
            split = betabinom.pmf(h, t, share * kappa, (1 - share) * kappa)
        else:
            split = binom.pmf(h, t, share)
        np.add.at(m, (np.minimum(h, max_corners), np.minimum(t - h, max_corners)),
                  total[t] * split)  # fmt: skip
    return m / m.sum()
