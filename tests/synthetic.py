"""Synthetic (fictitious) leagues for feature tests. Not real data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from itertools import permutations

import numpy as np
import pandas as pd

from src.features.data import MATCH_COLUMNS, prepare_matches


def make_league(
    teams_by_season: dict[int, list[int]],
    league: str = "XX",
    seed: int = 0,
    first_id: int = 1,
) -> pd.DataFrame:
    """Double round robin per season, one round per week from 1 August.

    In each round one match kicks off at 17:30 and the others at 15:00 the
    same Saturday (to test the result delay); goals are random (seeded).
    """
    rng = np.random.default_rng(seed)
    rows, match_id = [], first_id
    for start_year, teams in sorted(teams_by_season.items()):
        strength = {t: rng.normal(0, 0.3) for t in teams}
        fixtures = list(permutations(teams, 2))
        rng.shuffle(fixtures)
        per_round = len(teams) // 2
        day = datetime(start_year, 8, 1, 15, 0, tzinfo=UTC)
        for i in range(0, len(fixtures), per_round):
            for j, (home, away) in enumerate(fixtures[i : i + per_round]):
                kickoff = day + (timedelta(hours=2, minutes=30) if j == 0 else timedelta())
                lam_home = np.exp(0.3 + strength[home] - strength[away])
                lam_away = np.exp(strength[away] - strength[home])
                rows.append(
                    {
                        "match_id": match_id,
                        "league": league,
                        "season": f"{start_year}-{start_year + 1}",
                        "kickoff_utc": kickoff,
                        "home_team_id": home,
                        "away_team_id": away,
                        "home_goals": int(rng.poisson(lam_home)),
                        "away_goals": int(rng.poisson(lam_away)),
                        "status": "FINISHED",
                    }
                )
                match_id += 1
            day += timedelta(days=7)
    return prepare_matches(pd.DataFrame(rows, columns=MATCH_COLUMNS))


def two_season_league() -> pd.DataFrame:
    """Season 2020: teams 1-6. Season 2021: team 6 relegated, team 7 promoted."""
    return make_league({2020: [1, 2, 3, 4, 5, 6], 2021: [1, 2, 3, 4, 5, 7]})


def simulate_dixon_coles(
    n_teams: int,
    seasons: list[int],
    mu: float,
    h: float,
    rho: float,
    seed: int = 0,
    league: str = "XX",
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Fictitious league drawn from the exact Dixon-Coles distribution.

    Returns (matches, attack, defence) with attack/defence summing to 0.
    """
    from scipy.stats import poisson

    rng = np.random.default_rng(seed)
    attack = rng.normal(0, 0.3, n_teams)
    defence = rng.normal(0, 0.3, n_teams)
    attack -= attack.mean()
    defence -= defence.mean()
    teams = list(range(1, n_teams + 1))
    matches = make_league({s: teams for s in seasons}, league=league, seed=seed)
    hi = matches["home_team_id"].to_numpy() - 1
    ai = matches["away_team_id"].to_numpy() - 1
    lam_h = np.exp(mu + h + attack[hi] - defence[ai])
    lam_a = np.exp(mu + attack[ai] - defence[hi])
    goals = np.arange(11)
    probs = (
        poisson.pmf(goals, lam_h[:, None])[:, :, None]
        * poisson.pmf(goals, lam_a[:, None])[:, None, :]
    )
    probs[:, 0, 0] *= 1 - lam_h * lam_a * rho
    probs[:, 0, 1] *= 1 + lam_h * rho
    probs[:, 1, 0] *= 1 + lam_a * rho
    probs[:, 1, 1] *= 1 - rho
    flat = probs.reshape(len(matches), -1)
    flat /= flat.sum(axis=1, keepdims=True)
    draws = (flat.cumsum(axis=1) < rng.random(len(matches))[:, None]).sum(axis=1)
    matches["home_goals"] = pd.array(draws // 11, dtype="Float64")
    matches["away_goals"] = pd.array(draws % 11, dtype="Float64")
    return matches, attack, defence


def league_engine(seasons: list[int], odds_season: str, n_teams: int = 8, seed: int = 7):
    """In-memory SQLite database with a fictitious E0 league and fixed closing
    odds (Avg, 1X2 and over/under 2.5) for odds_season."""
    from src.db import Match, Odds, Team, create_schema, get_engine, session_scope

    teams = list(range(1, n_teams + 1))
    m = make_league({y: teams for y in seasons}, league="E0", seed=seed)
    engine = get_engine("sqlite://")
    create_schema(engine)
    prices = {("1X2", "H"): 2.2, ("1X2", "D"): 3.4, ("1X2", "A"): 3.6,
              ("OU25", "OVER"): 1.9, ("OU25", "UNDER"): 1.95}  # fmt: skip
    with session_scope(engine) as s:
        s.add_all(Team(id=t, name=f"Equipe {t}") for t in teams)
        s.flush()
        for r in m.itertuples():
            s.add(
                Match(
                    id=r.match_id, league="E0", season=r.season,
                    kickoff_utc=r.kickoff_utc.to_pydatetime(), home_team_id=r.home_team_id,
                    away_team_id=r.away_team_id, home_goals=int(r.home_goals),
                    away_goals=int(r.away_goals), status="FINISHED",
                )
            )  # fmt: skip
            if r.season == odds_season:
                for (market, selection), price in prices.items():
                    s.add(
                        Odds(
                            match_id=r.match_id, source="football_data", bookmaker="Avg",
                            market=market, selection=selection, price=price, is_closing=True,
                        )
                    )  # fmt: skip
    return engine


def backtest_engine(seasons: list[int], n_teams: int = 10, seed: int = 3, url: str = "sqlite://"):
    """Database with a fictitious E0 league and fictitious odds for every match:
    pre-closing (B365, PS, Max, Avg) and closing (PS, Avg), 1X2 and over/under
    2.5. Prices are noisy around arbitrary probabilities. Not real data."""
    from src.db import Match, Odds, Team, create_schema, get_engine, session_scope

    rng = np.random.default_rng(seed)
    teams = list(range(1, n_teams + 1))
    m = make_league({y: teams for y in seasons}, league="E0", seed=seed)
    engine = get_engine(url)
    create_schema(engine)
    with session_scope(engine) as s:
        s.add_all(Team(id=t, name=f"Equipe {t}") for t in teams)
        s.flush()
        for r in m.itertuples():
            s.add(
                Match(
                    id=r.match_id, league="E0", season=r.season,
                    kickoff_utc=r.kickoff_utc.to_pydatetime(), home_team_id=r.home_team_id,
                    away_team_id=r.away_team_id, home_goals=int(r.home_goals),
                    away_goals=int(r.away_goals), status="FINISHED",
                )
            )  # fmt: skip
        s.flush()
        for r in m.itertuples():
            p_home = rng.uniform(0.3, 0.55)
            p_over = rng.uniform(0.4, 0.6)
            fair = {("1X2", "H"): p_home, ("1X2", "D"): 0.26, ("1X2", "A"): 0.74 - p_home,
                    ("OU25", "OVER"): p_over, ("OU25", "UNDER"): 1 - p_over}  # fmt: skip
            quotes = [("B365", False), ("PS", False), ("Max", False), ("Avg", False),
                      ("PS", True), ("Avg", True)]  # fmt: skip
            for bookmaker, closing in quotes:
                for (market, selection), p in fair.items():
                    price = 1 / (p * 1.05) * float(np.exp(rng.normal(0, 0.05)))
                    s.add(
                        Odds(
                            match_id=r.match_id, source="football_data", bookmaker=bookmaker,
                            market=market, selection=selection, price=round(max(price, 1.01), 2),
                            is_closing=closing,
                        )
                    )  # fmt: skip
    return engine
