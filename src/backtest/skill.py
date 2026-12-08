"""Skill test: do the model's value bets beat random bets on closing line value?

Usage:
    python -m src.backtest.skill reports/backtests/dixon_coles_2021-08-01_predictions.csv

For every league, on the given seasons (default: validation seasons from the
second one on, so that calibrated probabilities exist):
- universe = every selection (1X2 and over/under 2.5) whose best pre-match
  price lies in [min_odds, max_odds] and has a closing reference;
- picks = the selections the betting filters would keep: edge (probability
  used x best price - 1) above edge_threshold and at most review_edge;
- CLV = best price x closing reference probability (margin removed) - 1.

The edge grows mechanically with the price, so picking high edges partly picks
prices above the market, which lifts CLV without any knowledge (a model with
random probabilities passed a naive version of this test). The baseline is
therefore price-matched: selections are grouped in deciles of price advantage
(best price x pre-match market probability - 1) and the baseline CLV is the
universe mean of each decile, weighted like the picks.

Criteria, fixed on 04/12/2026 before looking at the lower divisions:
1. gain = mean CLV of the picks - price-matched baseline >= +1.0 point;
2. the 95 % bootstrap interval of the gain (matches resampled) is > 0;
3. information: correlation between the model's disagreement with the
   pre-match market, logit(p) - logit(pre), and the market move to the
   close, logit(close) - logit(pre), is > 0.
A league passes only if all three hold.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_settings
from src.features.data import season_start

MIN_GAIN = 0.01  # criterion 1: +1.0 point of CLV
N_BINS = 10  # deciles of price advantage for the price-matched baseline
MARKETS = {  # model probability, best price, closing reference, pre-match market
    "1X2": (
        ["used_p_home", "used_p_draw", "used_p_away"],
        ["best_h", "best_d", "best_a"],
        ["ref_p_h", "ref_p_d", "ref_p_a"],
        ["pre_p_h", "pre_p_d", "pre_p_a"],
    ),
    "OU25": (
        ["used_p_over25", "used_p_under25"],
        ["best_over", "best_under"],
        ["ref_p_over", "ref_p_under"],
        ["pre_p_over", "pre_p_under"],
    ),
}
_COLUMNS = ["match_id", "league", "season", "market", "selection", "p", "price", "ref", "pre",
            "edge", "clv", "advantage", "disagreement", "move"]  # fmt: skip


def _logit(p: pd.Series) -> pd.Series:
    p = p.clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def selections(pred: pd.DataFrame, min_odds: float, max_odds: float) -> pd.DataFrame:
    """One row per (match, selection) in the odds range with closing and
    pre-match references."""
    parts = []
    for market, (p_cols, price_cols, ref_cols, pre_cols) in MARKETS.items():
        if not set(p_cols + price_cols + ref_cols + pre_cols) <= set(pred.columns):
            continue
        for k in range(len(p_cols)):
            part = pd.DataFrame(
                {
                    "match_id": pred["match_id"].to_numpy(),
                    "league": pred["league"].to_numpy(),
                    "season": pred["season"].to_numpy(),
                    "market": market,
                    "selection": k,
                    "p": pred[p_cols[k]].to_numpy(float),
                    "price": pred[price_cols[k]].to_numpy(float),
                    "ref": pred[ref_cols[k]].to_numpy(float),
                    "pre": pred[pre_cols[k]].to_numpy(float),
                }
            )
            parts.append(part)
    if not parts:
        return pd.DataFrame(columns=_COLUMNS)
    out = pd.concat(parts, ignore_index=True)
    out = out[
        out["price"].between(min_odds, max_odds) & out[["p", "ref", "pre"]].notna().all(axis=1)
    ]
    out = out.assign(
        edge=out["p"] * out["price"] - 1,
        clv=out["price"] * out["ref"] - 1,
        advantage=out["price"] * out["pre"] - 1,
        disagreement=_logit(out["p"]) - _logit(out["pre"]),
        move=_logit(out["ref"]) - _logit(out["pre"]),
    )
    return out[_COLUMNS].reset_index(drop=True)


@dataclass(frozen=True)
class SkillResult:
    league: str
    n_universe: int
    n_picks: int
    clv_universe: float
    clv_baseline: float  # price-matched
    clv_picks: float
    gain: float
    ci_low: float
    ci_high: float
    correlation: float

    @property
    def passed(self) -> bool:
        return (
            self.n_picks > 0 and self.gain >= MIN_GAIN and self.ci_low > 0 and self.correlation > 0
        )


def _bins(advantage: np.ndarray) -> np.ndarray:
    edges = np.unique(np.quantile(advantage, np.linspace(0, 1, N_BINS + 1)[1:-1]))
    return np.searchsorted(edges, advantage, side="right")


def _tables(universe: pd.DataFrame, picked: np.ndarray) -> list[np.ndarray]:
    """Per (match, bin) sums and counts of CLV, for all selections and for picks."""
    _, match = np.unique(universe["match_id"].to_numpy(), return_inverse=True)
    bins = _bins(universe["advantage"].to_numpy(float))
    n, k = match.max() + 1, N_BINS
    clv = universe["clv"].to_numpy(float)
    tables = []
    for values in (clv, np.ones_like(clv), clv * picked, picked.astype(float)):
        t = np.zeros((n, k))
        np.add.at(t, (match, bins), values)
        tables.append(t)
    return tables


def _gain(sum_all, cnt_all, sum_pick, cnt_pick) -> tuple[float, float]:
    """(mean CLV of the picks, price-matched baseline) from per-bin totals."""
    picks = cnt_pick.sum()
    if picks == 0:
        return float("nan"), float("nan")
    mean_bin = np.divide(sum_all, cnt_all, out=np.zeros_like(sum_all), where=cnt_all > 0)
    return float(sum_pick.sum() / picks), float((cnt_pick / picks) @ mean_bin)


def bootstrap_gain(
    universe: pd.DataFrame, picked: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95 % interval of the gain over the price-matched baseline, matches resampled."""
    sum_all, cnt_all, sum_pick, cnt_pick = _tables(universe, picked)
    n = len(sum_all)
    rng = np.random.default_rng(seed)
    gains = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        picks, base = _gain(w @ sum_all, w @ cnt_all, w @ sum_pick, w @ cnt_pick)
        gains[b] = picks - base
    low, high = np.nanpercentile(gains, [2.5, 97.5])
    return float(low), float(high)


def skill_by_league(
    pred: pd.DataFrame,
    betting: dict,
    seasons: Sequence[str] | None = None,
    n_boot: int = 2000,
) -> list[SkillResult]:
    if seasons is not None:
        pred = pred[pred["season"].isin(list(seasons))]
    pred = pred[pred["home_goals"].notna()]
    sel = selections(pred, float(betting["min_odds"]), float(betting["max_odds"]))
    results = []
    groups = [(lg, sel[sel["league"] == lg]) for lg in sorted(sel["league"].unique())]
    for league, universe in [*groups, ("TOTAL", sel)]:
        if universe.empty:
            continue
        picked = (
            (universe["edge"] > float(betting["edge_threshold"]))
            & (universe["edge"] <= float(betting["review_edge"]))
        ).to_numpy()
        clv = universe["clv"].to_numpy(float)
        clv_picks, baseline = _gain(*[t.sum(axis=0) for t in _tables(universe, picked)])
        if picked.any():
            low, high = bootstrap_gain(universe, picked, n_boot)
        else:
            low = high = float("nan")
        corr = (
            float(np.corrcoef(universe["disagreement"], universe["move"])[0, 1])
            if len(universe) > 2
            else float("nan")
        )
        results.append(
            SkillResult(
                league=league,
                n_universe=len(universe),
                n_picks=int(picked.sum()),
                clv_universe=float(clv.mean()),
                clv_baseline=baseline,
                clv_picks=clv_picks,
                gain=clv_picks - baseline,
                ci_low=low,
                ci_high=high,
                correlation=corr,
            )
        )
    return results


def default_seasons(pred: pd.DataFrame) -> list[str]:
    """Every season but the first (no calibration data before it)."""
    seasons = sorted(pred["season"].dropna().unique(), key=season_start)
    return seasons[1:]


def format_results(results: Sequence[SkillResult], seasons: Sequence[str]) -> str:
    def pct(x: float) -> str:
        return "    -" if np.isnan(x) else f"{100 * x:+5.2f}".replace(".", ",")

    lines = [
        f"Test de compétence (CLV des paris du modèle contre paris au hasard de même "
        f"avance de cote), saisons {', '.join(seasons)}",
        "Critères : gain >= +1,00 point, intervalle 95 % > 0, corrélation "
        "désaccord modèle/marché -> mouvement vers la clôture > 0",
        "",
        f"{'Ligue':<6}{'Univers':>8}{'Paris':>7}{'CLV tous':>10}{'CLV hasard':>12}"
        f"{'CLV paris':>11}{'Gain':>8}{'IC 95 %':>18}{'Corr.':>8}  Verdict",
    ]
    for r in results:
        ci = f"[{pct(r.ci_low)} ; {pct(r.ci_high)}]"
        corr = "    -" if np.isnan(r.correlation) else f"{r.correlation:+.3f}".replace(".", ",")
        lines.append(
            f"{r.league:<6}{r.n_universe:>8}{r.n_picks:>7}{pct(r.clv_universe):>10}"
            f"{pct(r.clv_baseline):>12}{pct(r.clv_picks):>11}{pct(r.gain):>8}{ci:>18}{corr:>8}  "
            f"{'RETENU' if r.passed else 'non'}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Test de compétence par championnat (CLV)")
    parser.add_argument("predictions", type=Path, help="CSV de prédictions du backtest")
    parser.add_argument("--seasons", nargs="+", help="par défaut : toutes sauf la première")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)
    pred = pd.read_csv(args.predictions)
    seasons = args.seasons or default_seasons(pred)
    betting = dataclasses.asdict(settings.betting)
    print(format_results(skill_by_league(pred, betting, seasons, args.n_boot), seasons))
    return 0


if __name__ == "__main__":
    sys.exit(main())
