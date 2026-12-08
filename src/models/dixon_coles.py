"""Dixon-Coles model (Dixon & Coles, 1997), one fit per league.

Expected goals:
    lambda_home = exp(mu + h + att[home] - def[away])
    lambda_away = exp(mu + att[away] - def[home])
Identifiability: sum(att) = 0 AND sum(def) = 0. With mu in both formulas the
defences are otherwise not identified (adding c to every def and to mu leaves
the lambdas unchanged). The last team's att/def is minus the sum of the others.

Low-score correction (rho): tau(0,0) = 1 - lh*la*rho, tau(0,1) = 1 + lh*rho,
tau(1,0) = 1 + la*rho, tau(1,1) = 1 - rho, 1 otherwise.

Fit: weighted maximum likelihood (L-BFGS-B, analytic gradient), each match
weighted by exp(-xi * t), t = age in days at as_of. Only matches whose result
is known at as_of (kick-off + result delay) are used.

Promoted teams (and teams back after an absence) - documented choice:
a Gaussian prior pulls their att/def towards the mean att/def of the teams
that left the league (relegated) the same summer, with standard deviation
newcomer_prior_sd. With no match played they equal that mean exactly; as they
play, their own (time-weighted) matches take over. Same idea as the Elo
newcomer rule, inside a single model (no blending with another model).

target='xg': att/def/mu/h are fitted on xG with a Poisson quasi-likelihood
(non-integer counts); rho has no meaning for xG and is then fitted on the
actual scores with the lambdas held fixed. Matches without xG are excluded,
never imputed.

target='goals_sot': same quasi-likelihood on a blend of goals and shots on
target converted to goals: x = (1 - w) * goals + w * c * shots_on_target,
w = sot_weight, c = the league's goals per shot on target over the training
matches (time-weighted, so known at as_of). Shots on target are far less noisy
than goals. A match without shots on target keeps its goals only (w = 0 for
that match, nothing imputed). rho is then fitted on the actual scores.
With sot_team_shrink = k (pseudo shots on target), each team's shots on target
are converted with its own rate instead: c_team = (G_team + k c) / (S_team + k),
G / S = the team's time-weighted goals / shots on target over the same training
matches (shrunk toward the league rate c; k -> infinity gives back c; a team
without known shots gets c).

Match covariates (params.features, empty by default = plain Dixon-Coles):
    log lambda_home += beta . f_home(match), log lambda_away += beta . f_away(match)
with one coefficient per feature shared by both teams, a ridge penalty
feature_ridge * |beta|^2 / 2, and the features given per match (columns
<name>_h / <name>_a of the table passed to DixonColes) by the caller, built
from data known before each match (src.models.scores.enriched).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from src.features.data import season_start, to_ns

_DAY_NS = 86_400 * 10**9
_TAU_FLOOR = 1e-10
_RIDGE = 1e-6  # negligible; keeps the problem strictly convex in degenerate cases
TARGETS = ("goals", "xg", "goals_sot")
SOT_COLUMNS = ("shots_on_target_home", "shots_on_target_away")


@dataclass(frozen=True)
class DixonColesParams:
    xi: float = 0.002  # per day
    target: str = "goals"
    max_goals: int = 10
    newcomer_prior_sd: float = 0.3
    rho_bounds: tuple[float, float] = (-0.2, 0.2)
    result_delay_hours: float = 3.0
    sot_weight: float = 0.5  # target='goals_sot' only
    sot_team_shrink: float | None = None  # per-team conversion (see module doc)
    features: tuple[str, ...] = ()  # match covariates in log lambda (see module doc)
    feature_ridge: float = 1.0  # ridge penalty on their coefficients

    def __post_init__(self) -> None:
        if self.xi < 0:
            raise ValueError("xi must be >= 0")
        if self.target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}")
        if self.max_goals < 1:
            raise ValueError("max_goals must be >= 1")
        if self.newcomer_prior_sd <= 0:
            raise ValueError("newcomer_prior_sd must be > 0")
        if not self.rho_bounds[0] <= 0 <= self.rho_bounds[1]:
            raise ValueError("rho_bounds must contain 0")
        if not 0 <= self.sot_weight <= 1:
            raise ValueError("sot_weight must be in [0, 1]")
        if self.sot_team_shrink is not None and self.sot_team_shrink <= 0:
            raise ValueError("sot_team_shrink must be > 0 (None = league rate only)")
        if self.feature_ridge < 0:
            raise ValueError("feature_ridge must be >= 0")

    @classmethod
    def from_settings(
        cls, models: dict[str, Any], features: dict[str, Any], league: str | None = None
    ) -> DixonColesParams:
        """Global parameters, overridden by models.dixon_coles.leagues[league]."""
        dc = dict(models["dixon_coles"])
        if league is not None:
            dc.update((dc.get("leagues") or {}).get(league) or {})
        return cls(
            xi=float(dc["xi"]),
            target=dc.get("target", "goals"),
            max_goals=int(dc["max_goals"]),
            newcomer_prior_sd=float(dc["newcomer_prior_sd"]),
            rho_bounds=tuple(float(b) for b in dc["rho_bounds"]),
            result_delay_hours=float(features["result_delay_hours"]),
            sot_weight=float(dc.get("sot_weight", 0.5)),
        )


# --- Score matrix and derived markets ----------------------------------------------


def score_matrix(lam_home: float, lam_away: float, rho: float, max_goals: int = 10) -> np.ndarray:
    """P(home = i, away = j) for i, j in 0..max_goals, normalised to sum to 1."""
    goals = np.arange(max_goals + 1)
    matrix = np.outer(poisson.pmf(goals, lam_home), poisson.pmf(goals, lam_away))
    matrix[0, 0] *= 1 - lam_home * lam_away * rho
    matrix[0, 1] *= 1 + lam_home * rho
    matrix[1, 0] *= 1 + lam_away * rho
    matrix[1, 1] *= 1 - rho
    matrix = np.clip(matrix, 0.0, None)
    return matrix / matrix.sum()  # truncation beyond max_goals is negligible


def markets(matrix: np.ndarray) -> dict[str, float]:
    """1X2, double chance, over/under 2.5 and both teams to score."""
    home = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    away = float(np.triu(matrix, 1).sum())
    totals = np.add.outer(np.arange(matrix.shape[0]), np.arange(matrix.shape[1]))
    over = float(matrix[totals >= 3].sum())
    btts = float(matrix[1:, 1:].sum())
    return {
        "p_home": home,
        "p_draw": draw,
        "p_away": away,
        "p_1x": home + draw,
        "p_x2": draw + away,
        "p_12": home + away,
        "p_over25": over,
        "p_under25": 1.0 - over,
        "p_btts_yes": btts,
        "p_btts_no": 1.0 - btts,
    }


# --- Likelihood ----------------------------------------------------------------------


@dataclass
class _Data:
    home: np.ndarray  # team indices
    away: np.ndarray
    x: np.ndarray  # home target (goals or xG)
    y: np.ndarray
    weight: np.ndarray
    n_teams: int
    newcomers: np.ndarray  # team indices
    relegated: np.ndarray
    prior_sd: float
    use_tau: bool
    feat_h: np.ndarray | None = None  # (matches, features), added to log lambda_home
    feat_a: np.ndarray | None = None
    ridge: float = 0.0  # penalty on the feature coefficients

    @property
    def n_features(self) -> int:
        return 0 if self.feat_h is None else self.feat_h.shape[1]


def _unpack(theta: np.ndarray, n: int) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    mu, h, rho = theta[0], theta[1], theta[2]
    att = np.append(theta[3 : 3 + n - 1], -theta[3 : 3 + n - 1].sum())
    dfn = np.append(theta[3 + n - 1 :], -theta[3 + n - 1 :].sum())
    return mu, h, rho, att, dfn


def _neg_log_likelihood(theta: np.ndarray, d: _Data) -> tuple[float, np.ndarray]:
    """Weighted negative log-likelihood (+ newcomer prior) and its gradient."""
    n, k = d.n_teams, d.n_features
    core, beta = (theta[:-k], theta[-k:]) if k else (theta, theta[:0])
    mu, h, rho, att, dfn = _unpack(core, n)
    eta_h = mu + h + att[d.home] - dfn[d.away]
    eta_a = mu + att[d.away] - dfn[d.home]
    if k:
        eta_h = eta_h + d.feat_h @ beta
        eta_a = eta_a + d.feat_a @ beta
    lam_h, lam_a = np.exp(eta_h), np.exp(eta_a)

    ll = d.x * eta_h - lam_h + d.y * eta_a - lam_a  # log x! terms are constant
    g_eh = d.x - lam_h
    g_ea = d.y - lam_a
    g_rho = np.zeros_like(lam_h)
    if d.use_tau:
        tau = np.ones_like(lam_h)
        dtau_h, dtau_a, dtau_r = np.zeros_like(lam_h), np.zeros_like(lam_h), np.zeros_like(lam_h)
        s00 = (d.x == 0) & (d.y == 0)
        s01 = (d.x == 0) & (d.y == 1)
        s10 = (d.x == 1) & (d.y == 0)
        s11 = (d.x == 1) & (d.y == 1)
        prod = lam_h * lam_a
        tau[s00] = 1 - prod[s00] * rho
        dtau_h[s00] = dtau_a[s00] = -prod[s00] * rho  # d tau / d eta
        dtau_r[s00] = -prod[s00]
        tau[s01] = 1 + lam_h[s01] * rho
        dtau_h[s01] = lam_h[s01] * rho
        dtau_r[s01] = lam_h[s01]
        tau[s10] = 1 + lam_a[s10] * rho
        dtau_a[s10] = lam_a[s10] * rho
        dtau_r[s10] = lam_a[s10]
        tau[s11] = 1 - rho
        dtau_r[s11] = -1.0
        tau = np.maximum(tau, _TAU_FLOOR)
        ll = ll + np.log(tau)
        g_eh = g_eh + dtau_h / tau
        g_ea = g_ea + dtau_a / tau
        g_rho = dtau_r / tau

    w = d.weight
    value = -float(np.sum(w * ll))
    g_eh, g_ea = w * g_eh, w * g_ea
    grad_att = np.bincount(d.home, g_eh, n) + np.bincount(d.away, g_ea, n)
    grad_def = -np.bincount(d.away, g_eh, n) - np.bincount(d.home, g_ea, n)
    grad = np.empty_like(theta)
    grad[0] = -(g_eh.sum() + g_ea.sum())
    grad[1] = -g_eh.sum()
    grad[2] = -float(np.sum(w * g_rho))
    grad_att, grad_def = -grad_att, -grad_def  # gradients of the negative LL

    # Penalties: newcomer prior + tiny ridge.
    pen_att = 2 * _RIDGE * att
    pen_def = 2 * _RIDGE * dfn
    value += _RIDGE * float(att @ att + dfn @ dfn)
    if d.newcomers.size:
        target_att = att[d.relegated].mean() if d.relegated.size else 0.0
        target_def = dfn[d.relegated].mean() if d.relegated.size else 0.0
        var = d.prior_sd**2
        diff_att = att[d.newcomers] - target_att
        diff_def = dfn[d.newcomers] - target_def
        value += float(diff_att @ diff_att + diff_def @ diff_def) / (2 * var)
        np.add.at(pen_att, d.newcomers, diff_att / var)
        np.add.at(pen_def, d.newcomers, diff_def / var)
        if d.relegated.size:
            np.add.at(pen_att, d.relegated, -diff_att.sum() / var / d.relegated.size)
            np.add.at(pen_def, d.relegated, -diff_def.sum() / var / d.relegated.size)
    grad_att = grad_att + pen_att
    grad_def = grad_def + pen_def
    # Chain rule for the sum-to-zero parametrisation.
    grad[3 : 3 + n - 1] = grad_att[:-1] - grad_att[-1]
    grad[3 + n - 1 : 3 + 2 * (n - 1)] = grad_def[:-1] - grad_def[-1]
    if k:
        value += 0.5 * d.ridge * float(beta @ beta)
        grad[-k:] = -(d.feat_h.T @ g_eh + d.feat_a.T @ g_ea) + d.ridge * beta
    return value, grad


def _team_conversion(
    teams: np.ndarray, goals: np.ndarray, shots: np.ndarray, weight: np.ndarray,
    league_rate: float, shrink: float,
) -> np.ndarray:  # fmt: skip
    """Shrunk goals per shot on target of the team of each row (see module doc)."""
    frame = pd.DataFrame({"team": teams, "g": weight * goals, "s": weight * shots})
    sums = frame.groupby("team")[["g", "s"]].sum()
    rate = (sums["g"] + shrink * league_rate) / (sums["s"] + shrink)
    return pd.Series(teams).map(rate).to_numpy(float)


def _goals_sot_target(
    train: pd.DataFrame, time_weight: np.ndarray, sot_weight: float,
    team_shrink: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Blend of goals and shots on target converted to goals (see module doc)."""
    goals_h = train["home_goals"].to_numpy(float)
    goals_a = train["away_goals"].to_numpy(float)
    sot_h = train["shots_on_target_home"].to_numpy(float)
    sot_a = train["shots_on_target_away"].to_numpy(float)
    has = ~(np.isnan(sot_h) | np.isnan(sot_a))
    shots = float(np.sum(time_weight[has] * (sot_h[has] + sot_a[has])))
    if not has.any() or shots <= 0:
        return goals_h, goals_a  # no shot data known at as_of: goals only
    conversion = float(np.sum(time_weight[has] * (goals_h[has] + goals_a[has]))) / shots
    conv_h = conv_a = conversion
    if team_shrink is not None:
        tw = time_weight[has]
        teams = np.concatenate([train["home_team_id"].to_numpy()[has],
                                train["away_team_id"].to_numpy()[has]])  # fmt: skip
        rates = _team_conversion(
            teams, np.concatenate([goals_h[has], goals_a[has]]),
            np.concatenate([sot_h[has], sot_a[has]]), np.concatenate([tw, tw]),
            conversion, team_shrink,
        )  # fmt: skip
        by_team = dict(zip(teams, rates, strict=True))
        conv_h = train["home_team_id"].map(by_team).fillna(conversion).to_numpy(float)
        conv_a = train["away_team_id"].map(by_team).fillna(conversion).to_numpy(float)
    w = np.where(has, sot_weight, 0.0)
    x = (1 - w) * goals_h + w * conv_h * np.nan_to_num(sot_h)
    y = (1 - w) * goals_a + w * conv_a * np.nan_to_num(sot_a)
    return x, y


# --- Model -----------------------------------------------------------------------------


@dataclass
class FittedState:
    as_of: datetime
    season: str
    teams: list[int]
    mu: float
    h: float
    rho: float
    attack: dict[int, float]
    defence: dict[int, float]
    newcomers: list[int]
    relegated: list[int]
    n_matches: int
    converged: bool
    theta: np.ndarray = field(repr=False)
    beta: dict[str, float] = field(default_factory=dict)


class DixonColes:
    """Dixon-Coles for one league. matches: DataFrame from src.features.data
    (plus xg_home / xg_away columns when target='xg')."""

    def __init__(
        self,
        matches: pd.DataFrame,
        league: str,
        params: DixonColesParams | None = None,
        features: pd.DataFrame | None = None,
    ):
        self.params = params or DixonColesParams()
        self.league = league
        self.matches = matches[matches["league"] == league].reset_index(drop=True)
        self.features = None
        if self.params.features:
            cols = [f"{f}_{s}" for f in self.params.features for s in ("h", "a")]
            if features is None or not set(cols) <= set(features.columns):
                raise ValueError(f"features {self.params.features} need the columns {cols}")
            self.features = features[cols]  # indexed by match_id
        if self.params.target == "xg" and not {"xg_home", "xg_away"} <= set(self.matches):
            raise ValueError("target='xg' needs xg_home and xg_away columns")
        if self.params.target == "goals_sot" and not set(SOT_COLUMNS) <= set(self.matches):
            raise ValueError("target='goals_sot' needs shots_on_target_home/away columns")
        self.state: FittedState | None = None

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

    def fit(self, as_of: datetime, warm_start: bool = True) -> FittedState:
        """Fit on matches whose result is known at as_of (and nothing else)."""
        as_of_ns = int(to_ns(as_of))
        p = self.params
        delay_ns = int(p.result_delay_hours * 3600 * 1e9)
        kickoff = to_ns(self.matches["kickoff_utc"])
        known = (
            self.matches["home_goals"].notna()
            & self.matches["away_goals"].notna()
            & (kickoff + delay_ns <= as_of_ns)
        )
        train = self.matches[known]
        if p.target == "xg":
            train = train[train["xg_home"].notna() & train["xg_away"].notna()]
        if len(train) < 2:
            raise ValueError(f"Not enough known matches before {as_of} to fit {self.league}")

        season = self._season_at(as_of_ns)
        current = self._participants(season)
        seasons = sorted(self.matches["season"].unique(), key=season_start)
        index = seasons.index(season)
        previous = self._participants(seasons[index - 1]) if index else set()
        newcomers = sorted(current - previous) if previous else []
        relegated = sorted(previous - current)

        teams = sorted(set(train["home_team_id"]) | set(train["away_team_id"]) | current)
        if len(teams) < 2:
            raise ValueError("At least two teams are needed")
        pos = {t: i for i, t in enumerate(teams)}
        age_days = (as_of_ns - to_ns(train["kickoff_utc"]).to_numpy()) / _DAY_NS
        time_weight = np.exp(-p.xi * age_days)
        if p.target == "xg":
            x = train["xg_home"].to_numpy(float)
            y = train["xg_away"].to_numpy(float)
        elif p.target == "goals_sot":
            x, y = _goals_sot_target(train, time_weight, p.sot_weight, p.sot_team_shrink)
        else:
            x = train["home_goals"].to_numpy(float)
            y = train["away_goals"].to_numpy(float)
        data = _Data(
            home=train["home_team_id"].map(pos).to_numpy(),
            away=train["away_team_id"].map(pos).to_numpy(),
            x=x,
            y=y,
            weight=time_weight,
            n_teams=len(teams),
            newcomers=np.array([pos[t] for t in newcomers], dtype=int),
            relegated=np.array([pos[t] for t in relegated if t in pos], dtype=int),
            prior_sd=p.newcomer_prior_sd,
            use_tau=p.target == "goals",
        )
        if p.features:
            data.feat_h, data.feat_a = self._feature_matrices(train["match_id"])
            data.ridge = p.feature_ridge

        theta0 = self._initial_theta(teams, x, y, warm_start)
        rho_bounds = p.rho_bounds if data.use_tau else (0.0, 0.0)
        bounds = [(None, None), (None, None), rho_bounds] + [(None, None)] * (
            2 * len(teams) - 2 + len(p.features)
        )
        result = minimize(
            _neg_log_likelihood, theta0, args=(data,), jac=True, method="L-BFGS-B",
            bounds=bounds, options={"maxiter": 2000},
        )  # fmt: skip
        theta = result.x
        if p.target != "goals":
            theta = self._fit_rho_on_goals(theta, train, pos, data)

        k = len(p.features)
        mu, h, rho, att, dfn = _unpack(theta[:-k] if k else theta, len(teams))
        self.state = FittedState(
            as_of=as_of, season=season, teams=teams, mu=float(mu), h=float(h), rho=float(rho),
            attack=dict(zip(teams, att.tolist(), strict=True)),
            defence=dict(zip(teams, dfn.tolist(), strict=True)),
            newcomers=newcomers, relegated=relegated, n_matches=len(train),
            converged=bool(result.success), theta=theta,
            beta=dict(zip(p.features, theta[-k:].tolist(), strict=True)) if k else {},
        )  # fmt: skip
        return self.state

    def _feature_matrices(self, match_ids) -> tuple[np.ndarray, np.ndarray]:
        rows = self.features.reindex(list(match_ids))
        if rows.isna().any().any():
            missing = rows.index[rows.isna().any(axis=1)].tolist()
            raise ValueError(f"Missing features for matches {missing[:10]}")
        names = self.params.features
        return (rows[[f"{f}_h" for f in names]].to_numpy(float),
                rows[[f"{f}_a" for f in names]].to_numpy(float))  # fmt: skip

    def _initial_theta(self, teams: list[int], x: np.ndarray, y: np.ndarray, warm: bool):
        k = len(self.params.features)
        theta = np.zeros(3 + 2 * (len(teams) - 1) + k)
        theta[0] = np.log(max((x.mean() + y.mean()) / 2, 0.1))
        theta[1] = 0.25
        if warm and self.state is not None:
            att, dfn = self.state.attack, self.state.defence
            theta[:3] = [self.state.mu, self.state.h, self.state.rho]
            theta[3 : 3 + len(teams) - 1] = [att.get(t, 0.0) for t in teams[:-1]]
            theta[3 + len(teams) - 1 : 3 + 2 * (len(teams) - 1)] = [
                dfn.get(t, 0.0) for t in teams[:-1]
            ]
            if k:
                theta[-k:] = [self.state.beta.get(f, 0.0) for f in self.params.features]
        return theta

    def _fit_rho_on_goals(self, theta, train, pos, data: _Data) -> np.ndarray:
        """xG / goals_sot targets: estimate rho on actual scores, lambdas held fixed."""
        n, k, weight = len(pos), data.n_features, data.weight
        mu, h, _, att, dfn = _unpack(theta[:-k] if k else theta, n)
        hi, ai = (
            train["home_team_id"].map(pos).to_numpy(),
            train["away_team_id"].map(pos).to_numpy(),
        )
        eta_h, eta_a = mu + h + att[hi] - dfn[ai], mu + att[ai] - dfn[hi]
        if k:
            beta = theta[-k:]
            eta_h, eta_a = eta_h + data.feat_h @ beta, eta_a + data.feat_a @ beta
        lam_h, lam_a = np.exp(eta_h), np.exp(eta_a)
        x, y = train["home_goals"].to_numpy(float), train["away_goals"].to_numpy(float)

        def nll(rho: float) -> float:
            tau = np.ones_like(lam_h)
            tau[(x == 0) & (y == 0)] = 1 - (lam_h * lam_a * rho)[(x == 0) & (y == 0)]
            tau[(x == 0) & (y == 1)] = 1 + (lam_h * rho)[(x == 0) & (y == 1)]
            tau[(x == 1) & (y == 0)] = 1 + (lam_a * rho)[(x == 1) & (y == 0)]
            tau[(x == 1) & (y == 1)] = 1 - rho
            return -float(np.sum(weight * np.log(np.maximum(tau, _TAU_FLOOR))))

        rho = minimize_scalar(nll, bounds=self.params.rho_bounds, method="bounded").x
        theta = theta.copy()
        theta[2] = rho
        return theta

    # -- prediction --
    def lambdas(self, home: int, away: int, match_id: int | None = None) -> tuple[float, float]:
        """match_id is needed when the model uses match covariates."""
        s = self._fitted()
        for team in (home, away):
            if team not in s.attack:
                raise KeyError(f"Team {team} unknown to the {self.league} fit at {s.as_of}")
        eta_h = s.mu + s.h + s.attack[home] - s.defence[away]
        eta_a = s.mu + s.attack[away] - s.defence[home]
        if self.params.features:
            if match_id is None:
                raise ValueError("This model uses match covariates: match_id is required")
            f_h, f_a = self._feature_matrices([match_id])
            beta = np.array([s.beta[f] for f in self.params.features])
            eta_h, eta_a = eta_h + float(f_h[0] @ beta), eta_a + float(f_a[0] @ beta)
        return float(np.exp(eta_h)), float(np.exp(eta_a))

    def predict_score_matrix(self, home: int, away: int, match_id: int | None = None) -> np.ndarray:
        lam_h, lam_a = self.lambdas(home, away, match_id)
        return score_matrix(lam_h, lam_a, self._fitted().rho, self.params.max_goals)

    def predict_markets(
        self, home: int, away: int, match_id: int | None = None
    ) -> dict[str, float]:
        return markets(self.predict_score_matrix(home, away, match_id))

    def _fitted(self) -> FittedState:
        if self.state is None:
            raise RuntimeError("Model is not fitted: call fit(as_of) first")
        return self.state
