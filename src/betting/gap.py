"""Strategy "cote en retard sur Pinnacle" (pinnacle_gap): paper-bet at the
user's bookmaker when its price is above Pinnacle's fair price.

No prediction model. At a snapshot, Pinnacle's prices of a market (every
selection quoted) give fair probabilities, margin removed proportionally.
value = bookmaker price x fair probability - 1. A selection is a candidate
when value >= min_value and the price lies in [min_odds, max_odds]; at most
one bet per match and market (highest value, then highest price, then
bookmaker name). These are exactly the rules of the backtest
(src/backtest/pinnacle_gap.py, criteria fixed on 05/12/2026), which imports
pick_best from here.

Each recorded gap stores a Prediction (model_version = live.gap.version,
Pinnacle fair probabilities, the bookmaker's prices used) and a PENDING paper
bet with strategy = "pinnacle_gap", or "gap_research" in the research leagues
(CLAUDE.md rule 4). Its reference closing
price is the football-data closing average with the margin removed, like the
model's bets (src.betting.closing, since 07/12/2026). Never places a real bet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd
from sqlalchemy import Engine, select

from src.betting.implied import implied_probabilities
from src.betting.staking import STAKED, BankrollState, ExposureCaps, allocate, bankroll_state
from src.db import Bet, Match, Prediction, session_scope

STRATEGY = "pinnacle_gap"
# Same rules in the research leagues (live_mode research): separate strategy,
# own bankroll, caps and alert gate.
RESEARCH_STRATEGY = "gap_research"
GAP_STRATEGIES = (STRATEGY, RESEARCH_STRATEGY)
SELECTIONS = {"1X2": ("H", "D", "A"), "OU25": ("OVER", "UNDER")}
PREDICTION_FIELDS = {"H": "p_home", "D": "p_draw", "A": "p_away", "OVER": "p_over25"}
ODDS_FIELDS = {"H": "odds_home", "D": "odds_draw", "A": "odds_away", "OVER": "odds_over25",
               "UNDER": "odds_under25"}  # fmt: skip


@dataclass(frozen=True)
class GapRules:
    version: str = "pinnacle_gap-0.1"
    sharp: str = "pinnacle"
    bookmakers: tuple[str, ...] = ("onexbet",)
    min_value: float = 0.02
    min_odds: float = 1.30
    max_odds: float = 4.00

    @classmethod
    def from_settings(cls, settings) -> GapRules:
        raw = settings.live.get("gap") or {}
        rules = cls(
            version=str(raw.get("version", cls.version)),
            sharp=str(raw.get("sharp", cls.sharp)),
            bookmakers=tuple(raw.get("bookmakers", cls.bookmakers)),
            min_value=float(raw.get("min_value", cls.min_value)),
            min_odds=float(raw.get("min_odds", cls.min_odds)),
            max_odds=float(raw.get("max_odds", cls.max_odds)),
        )
        if not rules.bookmakers or rules.sharp in rules.bookmakers:
            raise ValueError("live.gap.bookmakers: au moins un bookmaker, hors référence")
        if not (0 <= rules.min_value < 1 and 1 < rules.min_odds < rules.max_odds):
            raise ValueError("live.gap : min_value ou plage de cotes invalide")
        return rules


def enabled(settings) -> bool:
    return bool((settings.live.get("gap") or {}).get("enabled", False))


def fair_probabilities(odds: pd.DataFrame, sharp: str) -> pd.DataFrame:
    """Sharp fair probability per (match_id, market, selection), margin removed
    proportionally; a market is skipped unless every selection is quoted."""
    columns = ["match_id", "market", "selection", "fair_p"]
    parts = []
    data = odds[odds["bookmaker"] == sharp]
    for market, sels in SELECTIONS.items():
        part = data[data["market"] == market]
        if part.empty:
            continue
        wide = part.pivot_table(index="match_id", columns="selection", values="price",
                                aggfunc="last")  # fmt: skip
        if not set(sels) <= set(wide.columns):
            continue
        wide = wide[list(sels)]
        probs = pd.DataFrame(implied_probabilities(wide.to_numpy()), index=wide.index,
                             columns=list(sels)).dropna()  # fmt: skip
        long = probs.reset_index().melt(id_vars="match_id", var_name="selection",
                                        value_name="fair_p")  # fmt: skip
        long["market"] = market
        parts.append(long[columns])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def pick_best(cands: pd.DataFrame, min_value: float, min_odds: float, max_odds: float):
    """The selection rule shared with the backtest: value and price filters,
    then one row per (match_id, market)."""
    keep = (cands["value"] >= min_value) & cands["price"].between(min_odds, max_odds)
    out = cands[keep].sort_values(
        ["value", "price", "bookmaker"], ascending=[False, False, True], kind="stable"
    )
    return out.drop_duplicates(["match_id", "market"])


def find_gaps(odds: pd.DataFrame, rules: GapRules) -> pd.DataFrame:
    """Gaps in a set of current prices (columns match_id, bookmaker, market,
    selection, price and optionally source, captured_at, is_closing).
    Adds fair_p, value and min_price = lowest price still worth min_value."""
    columns = ["match_id", "market", "selection", "bookmaker", "price", "fair_p", "value",
               "min_price", "source", "captured_at"]  # fmt: skip
    if odds is None or odds.empty:
        return pd.DataFrame(columns=columns)
    data = odds.copy()
    for col in ("source", "captured_at"):
        if col not in data.columns:
            data[col] = pd.NA
    if "is_closing" in data.columns:
        data = data[~data["is_closing"].astype(bool)]
    data = data[data["price"].notna() & (data["price"] > 1)]
    fair = fair_probabilities(data, rules.sharp)
    soft = data[data["bookmaker"].isin(rules.bookmakers)]
    cands = soft.merge(fair, on=["match_id", "market", "selection"], how="inner")
    if cands.empty:
        return pd.DataFrame(columns=columns)
    cands["value"] = cands["price"] * cands["fair_p"] - 1
    cands["min_price"] = (1 + rules.min_value) / cands["fair_p"]
    best = pick_best(cands, rules.min_value, rules.min_odds, rules.max_odds)
    return best[columns].sort_values(["match_id", "market"]).reset_index(drop=True)


def minimum_prices(odds: pd.DataFrame, rules: GapRules) -> pd.DataFrame:
    """Lowest price worth betting at ANY bookmaker, per selection:
    min_price = (1 + min_value) / Pinnacle fair probability. Only selections
    whose minimum lies in [min_odds, max_odds] (the backtest's range): above
    max_odds no bookmaker price can qualify under the rules."""
    columns = ["match_id", "market", "selection", "fair_p", "min_price"]
    if odds is None or odds.empty:
        return pd.DataFrame(columns=columns)
    data = odds
    if "is_closing" in data.columns:
        data = data[~data["is_closing"].astype(bool)]
    data = data[data["price"].notna() & (data["price"] > 1)]
    fair = fair_probabilities(data, rules.sharp)
    if fair.empty:
        return pd.DataFrame(columns=columns)
    fair["min_price"] = (1 + rules.min_value) / fair["fair_p"]
    fair = fair[fair["min_price"].between(rules.min_odds, rules.max_odds)]
    return fair[columns].sort_values(["match_id", "market"]).reset_index(drop=True)


# --- paper bets -----------------------------------------------------------------------------


@dataclass
class GapRun:
    table: pd.DataFrame  # gaps with stake, stake_status, stake_reason, kickoff_utc
    fair: pd.DataFrame  # sharp fair probabilities of the matches
    prices: pd.DataFrame  # the user's bookmaker prices of the matches
    bankroll: BankrollState
    rules: GapRules
    strategy: str = STRATEGY
    recorded_bet_ids: list[int] = field(default_factory=list)

    @property
    def staked(self) -> pd.DataFrame:
        if self.table.empty:
            return self.table
        return self.table[self.table["stake_status"] == STAKED]


def _existing(engine: Engine, since, strategy: str = STRATEGY) -> pd.DataFrame:
    """Gap paper bets since `since` (bankroll, caps, one bet per match and market)."""
    from src.betting.paper import load_paper_bets

    return load_paper_bets(engine, since, strategy)


def propose_gaps(engine: Engine, odds: pd.DataFrame, kickoffs: pd.Series, settings,
                 strategy: str = STRATEGY) -> GapRun:  # fmt: skip
    """Gaps among the matches of `kickoffs` (match_id -> kick-off), staked with
    the flat paper stake and the daily/weekly caps of this strategy."""
    if strategy not in GAP_STRATEGIES:
        raise ValueError(f"Stratégie inconnue : {strategy}")
    rules = GapRules.from_settings(settings)
    betting = settings.betting
    odds = odds[odds["match_id"].isin(kickoffs.index)] if len(odds) else odds
    gaps = find_gaps(odds, rules)
    fair = fair_probabilities(odds, rules.sharp) if len(odds) else pd.DataFrame()
    prices = odds[odds["bookmaker"].isin(rules.bookmakers)] if len(odds) else odds
    every = _existing(engine, date.min, strategy)
    done = set(zip(every["match_id"], every["market"], strict=True))
    if len(gaps):
        gaps = gaps[[(m, k) not in done for m, k in zip(gaps["match_id"], gaps["market"],
                                                        strict=True)]]  # fmt: skip
    since = _existing(engine, betting.paper_start, strategy)
    settled = since[since["result"] != "PENDING"]
    state = bankroll_state(settled["pnl"].astype(float).tolist(), betting)
    caps = ExposureCaps(betting)
    for r in since.itertuples():
        caps.add_existing(r.kickoff_utc, r.stake)
    gaps = gaps.assign(
        kickoff_utc=gaps["match_id"].map(kickoffs),
        p_model=gaps["fair_p"],
        edge=gaps["value"],
    )
    table = allocate(gaps, "flat", state, betting, caps) if len(gaps) else gaps.assign(
        stake=0.0, stake_status="", stake_reason="")  # fmt: skip
    return GapRun(table.reset_index(drop=True), fair, prices, state, rules, strategy)


def _prediction_values(run: GapRun, match_id: int) -> dict | None:
    """Pinnacle fair probabilities and the user's bookmaker prices (rule 4).
    None when Pinnacle's 1X2 is missing (a prediction row needs it)."""
    fair = run.fair[run.fair["match_id"] == match_id]
    f1x2 = fair[fair["market"] == "1X2"].set_index("selection")["fair_p"]
    if not {"H", "D", "A"} <= set(f1x2.index):
        return None
    values: dict = {PREDICTION_FIELDS[s]: float(f1x2[s]) for s in ("H", "D", "A")}
    over = fair[(fair["market"] == "OU25") & (fair["selection"] == "OVER")]["fair_p"]
    values["p_over25"] = float(over.iloc[0]) if len(over) else None
    prices = run.prices[run.prices["match_id"] == match_id]
    captured = []
    for sel, field_name in ODDS_FIELDS.items():
        hit = prices[prices["selection"] == sel]
        values[field_name] = float(hit["price"].max()) if len(hit) else None
        if len(hit) and "captured_at" in hit and hit["captured_at"].notna().any():
            captured.append(pd.Timestamp(hit["captured_at"].max()))
    books = sorted(set(prices["bookmaker"])) if len(prices) else []
    values["odds_bookmaker"] = books[0] if len(books) == 1 else ("best_of" if books else None)
    values["odds_captured_at"] = max(captured).to_pydatetime() if captured else None
    return values


def record_gaps(engine: Engine, run: GapRun, now: datetime) -> list[int]:
    """One prediction per staked match (idempotent) and one paper bet per gap."""
    ids: list[int] = []
    staked = run.staked
    if staked.empty:
        return ids
    with session_scope(engine) as s:
        for match_id in sorted({int(m) for m in staked["match_id"]}):
            values = _prediction_values(run, match_id)
            if values is None:
                continue
            pred = s.scalars(
                select(Prediction).where(
                    Prediction.match_id == match_id,
                    Prediction.model_version == run.rules.version,
                    Prediction.computed_at == now,
                )
            ).one_or_none()
            if pred is None:
                pred = Prediction(match_id=match_id, model_version=run.rules.version,
                                  computed_at=now, **values)  # fmt: skip
                s.add(pred)
                s.flush()
            for r in staked[staked["match_id"] == match_id].itertuples():
                taken = s.scalars(
                    select(Bet.id).where(
                        Bet.match_id == match_id,
                        Bet.market == r.market,
                        Bet.strategy == run.strategy,
                    )  # fmt: skip
                ).first()
                if taken is not None:
                    continue
                captured = None if pd.isna(r.captured_at) else pd.Timestamp(r.captured_at)
                bet = Bet(
                    match_id=match_id, prediction_id=pred.id, market=r.market,
                    selection=r.selection, price_taken=float(r.price), stake=float(r.stake),
                    edge=float(r.value), result="PENDING", created_at=now,
                    bookmaker=r.bookmaker, odds_source=None if pd.isna(r.source) else r.source,
                    odds_captured_at=None if captured is None else captured.to_pydatetime(),
                    p_model=float(r.fair_p), p_source="pinnacle", staking_method="flat",
                    strategy=run.strategy,
                )  # fmt: skip
                s.add(bet)
                s.flush()
                ids.append(bet.id)
    run.recorded_bet_ids = ids
    return ids


def match_labels(engine: Engine, match_ids) -> dict[int, tuple]:
    """match_id -> (league, kickoff_utc, home, away)."""
    from sqlalchemy.orm import aliased

    from src.db import Team

    home, away = aliased(Team), aliased(Team)
    with engine.connect() as conn:
        rows = conn.execute(
            select(Match.id, Match.league, Match.kickoff_utc, home.name, away.name)
            .join(home, home.id == Match.home_team_id)
            .join(away, away.id == Match.away_team_id)
            .where(Match.id.in_([int(m) for m in match_ids]))
        ).all()
    return {r[0]: tuple(r[1:]) for r in rows}
