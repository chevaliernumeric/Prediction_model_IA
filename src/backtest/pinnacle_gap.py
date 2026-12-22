"""Backtest "cote en retard sur Pinnacle": bet at a soft bookmaker when its
pre-match price is above Pinnacle's fair price at the same snapshot.

    python -m src.backtest.pinnacle_gap

No prediction model: the fair probability is Pinnacle's pre-match price,
margin removed proportionally (CLAUDE.md convention). Decisions use only the
pre-match snapshot of football-data (taken at the same time for every
bookmaker); closing prices and results are used only to evaluate.

Rules and criteria fixed on 05/12/2026 BEFORE looking at any result:
- seasons 2019/20 to the last season before the held-out one (2024/25 today);
  the held-out final-test season is never read;
- primary universe: the 5 live leagues (verdict); the lower divisions are
  reported separately (no verdict, not followed live);
- markets 1X2 and over/under 2.5; Pinnacle (PS) must quote every selection;
- soft bookmakers: named bookmakers other than Pinnacle, aggregates (Max, Avg)
  and exchanges (BFE, BF, BFD);
- value = soft price x Pinnacle fair probability - 1; bet when value >= 2 %
  and price in [1.30, 4.00]; at most one bet per match and market (highest
  value, then highest price, then bookmaker name);
- CLV = price x Pinnacle closing fair probability - 1;
- verdict (all required): at least 300 bets; mean CLV > 0 with a 95 %
  bootstrap interval (matches resampled) entirely > 0; mean CLV > 0 in at
  least 4 of the 6 seasons.
Other thresholds, bookmakers and odds ranges are reported for information
only: they cannot change the verdict.

Added on 07/12/2026 (information, does not change the verdict): the CLV
against the reference closing price used live (football-data closing
average AvgC, margin removed proportionally), for 1xBet (1XB, only in
football-data from 2024/25) and for the other bookmakers, and a note on how
1xBet was chosen for the live strategy.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from src.backtest.final_test import held_out_start
from src.betting.gap import pick_best
from src.betting.implied import implied_probabilities
from src.config import PROJECT_ROOT, load_settings
from src.db import Match, Odds, get_engine
from src.features.data import season_start

FIRST_SEASON = 2019
SHARP = "PS"
REFERENCE = "Avg"  # live reference closing price (src.betting.closing): AvgC, margin removed
USER_BOOK = "1XB"  # the user's bookmaker (1xBet / Linebet), followed live
NOT_SOFT = ("PS", "Max", "Avg", "BFE", "BF", "BFD")
SELECTIONS = {"1X2": ("H", "D", "A"), "OU25": ("OVER", "UNDER")}
MIN_VALUE = 0.02
MIN_ODDS, MAX_ODDS = 1.30, 4.00
MIN_BETS = 300
MIN_POSITIVE_SEASONS = 4
OUT_DIR = PROJECT_ROOT / "reports" / "research_pinnacle"
CRITERIA_PATH = PROJECT_ROOT / "reports" / "backtests" / "pinnacle_gap_criteria.json"


@dataclass(frozen=True)
class Rules:
    min_value: float = MIN_VALUE
    min_odds: float = MIN_ODDS
    max_odds: float = MAX_ODDS


def seasons_to_test(today) -> list[str]:
    """2019-2020 up to the season before the held-out one."""
    return [f"{y}-{y + 1}" for y in range(FIRST_SEASON, held_out_start(today))]


def load_odds(engine: Engine, leagues: Sequence[str], seasons: Sequence[str]) -> pd.DataFrame:
    query = (
        select(
            Odds.match_id, Odds.bookmaker, Odds.market, Odds.selection, Odds.price,
            Odds.is_closing, Match.league, Match.season, Match.home_goals, Match.away_goals,
        )
        .join(Match, Match.id == Odds.match_id)
        .where(
            Odds.source == "football_data",
            Match.league.in_(list(leagues)),
            Match.season.in_(list(seasons)),
        )
    )  # fmt: skip
    with engine.connect() as conn:
        rows = conn.execute(query).all()
    columns = ["match_id", "bookmaker", "market", "selection", "price", "is_closing", "league",
               "season", "home_goals", "away_goals"]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


def _fair(odds: pd.DataFrame, market: str, closing: bool, bookmaker: str = SHARP
          ) -> pd.DataFrame:  # fmt: skip
    """Fair probabilities of `bookmaker` (Pinnacle by default), one row per
    match, one column per selection."""
    sels = list(SELECTIONS[market])
    part = odds[(odds["bookmaker"] == bookmaker) & (odds["market"] == market)
                & (odds["is_closing"] == closing)]  # fmt: skip
    wide = part.pivot_table(index="match_id", columns="selection", values="price", aggfunc="last")
    if not set(sels) <= set(wide.columns):
        return pd.DataFrame(columns=sels)
    wide = wide[sels]
    probs = pd.DataFrame(implied_probabilities(wide.to_numpy()), index=wide.index, columns=sels)
    return probs.dropna()


def _won(market: str, selection: str, hg: pd.Series, ag: pd.Series) -> pd.Series:
    return {
        ("1X2", "H"): hg > ag,
        ("1X2", "D"): hg == ag,
        ("1X2", "A"): hg < ag,
        ("OU25", "OVER"): hg + ag > 2.5,
        ("OU25", "UNDER"): hg + ag < 2.5,
    }[(market, selection)]


def candidates(odds: pd.DataFrame) -> pd.DataFrame:
    """Every soft pre-match price with Pinnacle pre-match and closing fair
    probabilities: value, CLV, outcome; ref_clv = CLV against the closing
    average AvgC with the margin removed (live reference; NaN when missing).
    One row per (match, bookmaker, market, selection)."""
    parts = []
    soft = odds[~odds["bookmaker"].isin(NOT_SOFT) & ~odds["is_closing"].astype(bool)
                & (odds["price"] > 1)]  # fmt: skip
    info = odds.drop_duplicates("match_id").set_index("match_id")[
        ["league", "season", "home_goals", "away_goals"]
    ]
    for market, sels in SELECTIONS.items():
        pre, close = _fair(odds, market, False), _fair(odds, market, True)
        ref = _fair(odds, market, True, REFERENCE)
        for sel in sels:
            rows = soft[(soft["market"] == market) & (soft["selection"] == sel)]
            rows = rows[["match_id", "bookmaker", "price"]].copy()
            rows["market"], rows["selection"] = market, sel
            rows["fair_p"] = rows["match_id"].map(pre[sel]) if sel in pre else np.nan
            rows["close_p"] = rows["match_id"].map(close[sel]) if sel in close else np.nan
            rows["ref_p"] = rows["match_id"].map(ref[sel]) if sel in ref else np.nan
            parts.append(rows)
    columns = ["match_id", "league", "season", "bookmaker", "market", "selection", "price",
               "fair_p", "close_p", "value", "clv", "ref_clv", "won"]  # fmt: skip
    if not parts:
        return pd.DataFrame(columns=columns)
    out = pd.concat(parts, ignore_index=True).dropna(subset=["fair_p", "close_p"])
    out = out.join(info, on="match_id")
    out["value"] = out["price"] * out["fair_p"] - 1
    out["clv"] = out["price"] * out["close_p"] - 1
    out["ref_clv"] = out["price"] * out["ref_p"] - 1
    won = pd.Series(np.nan, index=out.index)
    played = out["home_goals"].notna() & out["away_goals"].notna()
    for (market, sel), idx in out[played].groupby(["market", "selection"]).groups.items():
        won.loc[idx] = _won(market, sel, out.loc[idx, "home_goals"],
                            out.loc[idx, "away_goals"]).astype(float)  # fmt: skip
    out["won"] = won
    return out[columns].reset_index(drop=True)


def select_bets(cands: pd.DataFrame, rules: Rules = Rules()) -> pd.DataFrame:
    """At most one bet per match and market: the highest value above the threshold."""
    played = cands[cands["won"].notna()]
    bets = pick_best(played, rules.min_value, rules.min_odds, rules.max_odds).copy()
    bets["pnl"] = np.where(bets["won"] == 1, bets["price"] - 1, -1.0)
    return bets.sort_values(["season", "match_id", "market"]).reset_index(drop=True)


def bootstrap_mean(bets: pd.DataFrame, column: str, n_boot: int = 2000, seed: int = 0,
                   level: float = 0.95):  # fmt: skip
    """`level` interval (95 % by default) of the mean of `column`, matches resampled."""
    if bets.empty:
        return float("nan"), float("nan")
    per_match = bets.groupby("match_id")[column].agg(["sum", "size"])
    sums, sizes = per_match["sum"].to_numpy(), per_match["size"].to_numpy(float)
    rng = np.random.default_rng(seed)
    n = len(sums)
    means = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        means[b] = (w @ sums) / (w @ sizes)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


@dataclass(frozen=True)
class Verdict:
    n_bets: int
    mean_clv: float
    ci_low: float
    ci_high: float
    positive_seasons: int
    n_seasons: int
    roi: float
    roi_low: float
    roi_high: float

    @property
    def passed(self) -> bool:
        return (
            self.n_bets >= MIN_BETS
            and self.mean_clv > 0
            and self.ci_low > 0
            and self.positive_seasons >= MIN_POSITIVE_SEASONS
        )


def verdict(bets: pd.DataFrame, n_boot: int = 2000) -> Verdict:
    by_season = bets.groupby("season")["clv"].mean()
    low, high = bootstrap_mean(bets, "clv", n_boot)
    r_low, r_high = bootstrap_mean(bets, "pnl", n_boot)
    return Verdict(
        n_bets=len(bets),
        mean_clv=float(bets["clv"].mean()) if len(bets) else float("nan"),
        ci_low=low,
        ci_high=high,
        positive_seasons=int((by_season > 0).sum()),
        n_seasons=len(by_season),
        roi=float(bets["pnl"].mean()) if len(bets) else float("nan"),
        roi_low=r_low,
        roi_high=r_high,
    )


PER_LEAGUE_LEVEL = 0.99  # several leagues tested at once: 95 % / 5 (Bonferroni), 22/12/2026


def per_league(bets: pd.DataFrame, n_boot: int = 2000, level: float = PER_LEAGUE_LEVEL
               ) -> pd.DataFrame:  # fmt: skip
    """One row per league: bets, mean CLV (Pinnacle closing) with its `level`
    interval, positive seasons, and the reference CLV (AvgC) with its interval.
    candidate = CLV interval entirely > 0 (rule fixed on 22/12/2026 before the
    results, when several leagues are tested together)."""
    rows = []
    for league, part in bets.groupby("league"):
        low, high = bootstrap_mean(part, "clv", n_boot, level=level)
        ref = part.dropna(subset=["ref_clv"]) if "ref_clv" in part else part.iloc[:0]
        r_low, r_high = bootstrap_mean(ref, "ref_clv", n_boot, level=level)
        seasons = part.groupby("season")["clv"].mean()
        rows.append(dict(
            league=league, n_bets=len(part), mean_clv=float(part["clv"].mean()),
            ci_low=low, ci_high=high, positive_seasons=int((seasons > 0).sum()),
            n_seasons=len(seasons), ref_n=len(ref),
            ref_clv=float(ref["ref_clv"].mean()) if len(ref) else float("nan"),
            ref_low=r_low, ref_high=r_high, candidate=bool(low > 0),
        ))  # fmt: skip
    return pd.DataFrame(rows)


# --- report ---------------------------------------------------------------------------------


def per_league_lines(bets: pd.DataFrame, n_boot: int, level: float = PER_LEAGUE_LEVEL
                     ) -> list[str]:  # fmt: skip
    pct = f"{100 * level:.0f} %"
    lines = [f"Par championnat, IC {pct} (plusieurs championnats testés ensemble ; candidat "
             f"au direct si l'IC {pct} du CLV Pinnacle est entièrement > 0) :"]  # fmt: skip
    for r in per_league(bets, n_boot, level).itertuples():
        lines.append(
            f"  {r.league:5} {r.n_bets:4} paris  CLV {_p(r.mean_clv)} [{_p(r.ci_low)} ; "
            f"{_p(r.ci_high)}]  saisons + {r.positive_seasons}/{r.n_seasons}  "
            f"AvgC {_p(r.ref_clv)} [{_p(r.ref_low)} ; {_p(r.ref_high)}]  "
            f"{'CANDIDAT' if r.candidate else 'non retenu'}"
        )
    return lines


def _p(x: float, digits: int = 2) -> str:
    return "-" if pd.isna(x) else f"{100 * x:+.{digits}f} %".replace(".", ",")


def _table(bets: pd.DataFrame, by: str) -> list[str]:
    if bets.empty:
        return ["  (aucun pari)"]
    g = bets.groupby(by).agg(n=("clv", "size"), clv=("clv", "mean"), roi=("pnl", "mean"),
                             cote=("price", "mean"))  # fmt: skip
    return [
        f"  {str(k):<12}{int(r.n):>6} paris  CLV {_p(r.clv):>9}  ROI {_p(r.roi):>9}  "
        f"cote moy. {r.cote:.2f}".replace(f"{r.cote:.2f}", f"{r.cote:.2f}".replace(".", ","))
        for k, r in g.iterrows()
    ]


def report(cands: pd.DataFrame, title: str, with_verdict: bool, n_boot: int) -> list[str]:
    bets = select_bets(cands)
    v = verdict(bets, n_boot)
    lines = [f"=== {title} ===", f"Prix comparés : {len(cands)} ; paris retenus : {v.n_bets}"]
    lines.append(f"CLV moyen (clôture Pinnacle) : {_p(v.mean_clv)}  IC 95 % [{_p(v.ci_low)} ; "
                 f"{_p(v.ci_high)}]")  # fmt: skip
    lines.append(f"ROI réel (mise fixe) : {_p(v.roi)}  IC 95 % [{_p(v.roi_low)} ; "
                 f"{_p(v.roi_high)}]")  # fmt: skip
    lines.append(f"Saisons à CLV positif : {v.positive_seasons} / {v.n_seasons}")
    if with_verdict:
        state = "RETENU" if v.passed else "NON retenu"
        lines.append(
            f"Verdict (>= {MIN_BETS} paris, CLV > 0 avec IC > 0, >= {MIN_POSITIVE_SEASONS} "
            f"saisons positives) : {state}"
        )
    lines.append("Par saison :")
    lines += _table(bets, "season")
    lines.append("Par bookmaker :")
    lines += _table(bets, "bookmaker")
    lines.append("Par marché :")
    lines += _table(bets, "market")
    lines.append("Par championnat :")
    lines += _table(bets, "league")
    lines.append("Sensibilité (information seulement, ne change pas le verdict) :")
    for t in (0.0, 0.01, 0.02, 0.03, 0.05):
        b = select_bets(cands, Rules(min_value=t))
        lines.append(f"  avantage >= {100 * t:.0f} % : {len(b):>6} paris  CLV "
                     f"{_p(b['clv'].mean()):>9}  ROI {_p(b['pnl'].mean()):>9}")  # fmt: skip
    for lo, hi in ((1.30, 2.00), (2.00, 3.00), (3.00, 4.00), (4.00, 10.0)):
        b = select_bets(cands, Rules(min_odds=lo, max_odds=hi))
        lines.append(f"  cotes {lo:.2f}-{hi:.2f} : {len(b):>6} paris  CLV "
                     f"{_p(b['clv'].mean()):>9}  ROI {_p(b['pnl'].mean()):>9}")  # fmt: skip
    lines += reference_lines(bets, n_boot, with_verdict)
    return lines


WIDE = 0.999  # level of the live alert rule (src.betting.alert_gate)
WIDE_BOOT = 20000  # enough resamples for its 0.05 % tails


def _ref_line(label: str, bets: pd.DataFrame, n_boot: int) -> tuple[str, tuple, tuple]:
    known = bets[bets["ref_clv"].notna()]
    ci95 = bootstrap_mean(known, "ref_clv", n_boot)
    wide = bootstrap_mean(known, "ref_clv", max(n_boot, WIDE_BOOT), level=WIDE)
    mean = float(known["ref_clv"].mean()) if len(known) else float("nan")
    seasons = ", ".join(sorted(known["season"].unique())) if len(known) else "-"
    return (f"  {label:<30}{len(known):>5} paris  CLV {_p(mean):>9}  IC 95 % [{_p(ci95[0])} ; "
            f"{_p(ci95[1])}]  IC 99,9 % [{_p(wide[0])} ; {_p(wide[1])}]  saisons : {seasons}",
            ci95, wide)  # fmt: skip


def reference_lines(bets: pd.DataFrame, n_boot: int, with_note: bool) -> list[str]:
    """CLV against the live reference closing price (AvgC, margin removed):
    1xBet vs the other bookmakers (information, not the verdict)."""
    lines = ["CLV de référence (clôture moyenne AvgC, marge retirée, comme en direct ; "
             "information, ne change pas le verdict) :"]  # fmt: skip
    others = bets[bets["bookmaker"] != USER_BOOK]
    groups = [("tous les paris", bets),
              ("1xBet (bookmaker suivi)", bets[bets["bookmaker"] == USER_BOOK]),
              ("autres bookmakers", others),
              ("autres bookmakers, 1X2", others[others["market"] == "1X2"]),
              ("autres bookmakers, +/-2,5", others[others["market"] == "OU25"])]  # fmt: skip
    results = {}
    for label, part in groups:
        line, ci95, wide = _ref_line(label, part, n_boot)
        lines.append(line)
        results[label] = (part, ci95, wide)
    if with_note:
        user = results["1xBet (bookmaker suivi)"][0]
        u_markets = "/".join(sorted(user["market"].unique())) or "-"
        u_seasons = ", ".join(sorted(user["season"].unique())) or "aucune"

        def sig(ci: tuple) -> str:
            return "IC > 0" if ci[0] > 0 else "IC < 0" if ci[1] < 0 else "IC contient 0"

        def summary(label: str) -> str:
            part, ci95, wide = results[label]
            return (f"{_p(part['ref_clv'].mean())} (95 % : {sig(ci95)} ; 99,9 % : "
                    f"{sig(wide)})")  # fmt: skip

        # Computed, not written by hand: the 22/12/2026 run on other leagues
        # showed the top-5 wording ("only 1xBet stands out") is not general.
        above = [label for label, (_, _, wide) in results.items() if wide[0] > 0]
        lines += [
            "Note (07/12/2026) : en CLV de référence, 1xBet "
            f"({u_markets}), présent dans football-data seulement en {u_seasons} : "
            f"{summary('1xBet (bookmaker suivi)')}. Avec les autres bookmakers : 1X2 "
            f"{summary('autres bookmakers, 1X2')} ; +/-2,5 {summary('autres bookmakers, +/-2,5')}"
            f" ; ensemble {summary('autres bookmakers')}. Au seuil de la règle du direct "
            f"(99,9 %), IC > 0 : {' ; '.join(above) if above else 'aucun groupe'}.",
            "Les règles (avantage >= 2 %, cotes 1,30 à 4,00, tous les bookmakers hors "
            "Pinnacle, agrégats et bourses) ont été fixées le 05/12/2026 avant tout résultat, "
            "sur les 6 saisons. En revanche, 1xBet a été retenu pour le direct (bookmaker de "
            "l'utilisateur, cotes identiques à Linebet) après avoir vu son résultat sur "
            f"{u_seasons} : ce sous-groupe, choisi a posteriori sur une seule saison, est "
            "optimiste et reste à confirmer par les paris fictifs en direct.",
        ]
    return lines


def criteria(v: Verdict) -> list[dict]:
    """Backtest criteria in the dashboard format (name, measure, threshold, passed)."""
    return [
        {"name": "Nombre de paris du backtest", "measure": str(v.n_bets),
         "threshold": f">= {MIN_BETS}", "passed": v.n_bets >= MIN_BETS},
        {"name": "CLV moyen contre la clôture Pinnacle",
         "measure": f"{_p(v.mean_clv)} [IC {_p(v.ci_low)} ; {_p(v.ci_high)}]",
         "threshold": "> 0 avec IC > 0", "passed": bool(v.mean_clv > 0 and v.ci_low > 0)},
        {"name": "Saisons à CLV positif", "measure": f"{v.positive_seasons} / {v.n_seasons}",
         "threshold": f">= {MIN_POSITIVE_SEASONS}",
         "passed": v.positive_seasons >= MIN_POSITIVE_SEASONS},
    ]  # fmt: skip


def write_criteria(v: Verdict, seasons: Sequence[str], path: Path) -> Path:
    payload = {
        "model": "pinnacle_gap",
        "model_version": "pinnacle_gap-0.1",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "validation_seasons": list(seasons),
        "criteria": criteria(v),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Backtest des cotes en retard sur Pinnacle")
    parser.add_argument("--db-url")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument(
        "--leagues",
        nargs="+",
        choices=settings.history_leagues,
        help="évalue seulement ces championnats (rapport séparé, critères du direct inchangés)",
    )
    args = parser.parse_args(argv)
    today = datetime.now(UTC).astimezone(settings.timezone).date()
    seasons = seasons_to_test(today)
    held = held_out_start(today)
    assert all(season_start(s) < held for s in seasons)  # never the final-test season
    engine = get_engine(args.db_url)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"Saisons {seasons[0]} à {seasons[-1]} (saison du test final jamais lue)", ""]
    if args.leagues:
        # A league considered for live betting: same rules and criteria, its own
        # report; the criteria file of the live strategy is left untouched.
        tag = "_".join(sorted(args.leagues))
        groups = [(f"Championnats {', '.join(sorted(args.leagues))}", sorted(args.leagues), tag)]
    else:
        live = [c for c in settings.gap_leagues if c in settings.history_leagues]
        # Research leagues (gap_research, e.g. I2) stay with the lower divisions.
        betting_live = set(settings.live_leagues) - set(settings.research_leagues)
        lower = sorted(set(settings.history_leagues) - betting_live)
        groups = [
            ("Championnats suivis en direct", live, "live"),
            ("Divisions inférieures (information)", lower, "lower"),
        ]
    for title, leagues, tag in groups:
        cands = candidates(load_odds(engine, leagues, seasons))
        select_bets(cands).to_csv(OUT_DIR / f"bets_{tag}.csv", index=False)
        lines += report(cands, title, tag != "lower", args.n_boot) + [""]
        if args.leagues and len(args.leagues) > 1:
            lines += per_league_lines(select_bets(cands), args.n_boot) + [""]
        if tag == "live":
            write_criteria(verdict(select_bets(cands), args.n_boot), seasons, CRITERIA_PATH)
    text = "\n".join(lines)
    name = "rapport.txt" if not args.leagues else f"rapport_{groups[0][2]}.txt"
    (OUT_DIR / name).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
