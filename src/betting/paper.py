"""Paper betting: turn predictions and current prices into recommendations
and record them as fictitious bets. Never places a real bet (CLAUDE.md rule 7).

    run = propose(engine, predictions, odds, settings, bins, bins_reason, now)
    record(engine, run, now)

predictions: one row per match with match_id, model_version, computed_at
(timezone-aware), p_home, p_draw, p_away and optionally p_over25, p_under25
and calibrated cal_<column>. odds: match_id, bookmaker, market, selection,
price and optionally source, captured_at, is_closing.

Every prediction is stored in `predictions` with the model version, the
computation time and the best prices used (rule 4); every staked
recommendation becomes a PENDING row in `bets` with the price taken and its
bookmaker. Closing price, result and profit are filled in later. Recording
is idempotent: a match and market already bet on is never bet again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time

import pandas as pd
from sqlalchemy import Engine, select

from src.betting.filters import (
    RECOMMENDED,
    REJECTED,
    CalibrationBins,
    FilterRules,
    apply_filters,
    assert_single_bets,
)
from src.betting.staking import STAKED, BankrollState, ExposureCaps, allocate, bankroll_state
from src.betting.value import best_prices, live_price_exclusions, value_table
from src.db import Bet, Match, Prediction, session_scope

ODDS_FIELD = {
    ("1X2", "H"): "odds_home",
    ("1X2", "D"): "odds_draw",
    ("1X2", "A"): "odds_away",
    ("OU25", "OVER"): "odds_over25",
    ("OU25", "UNDER"): "odds_under25",
}


def _start(day: date) -> datetime:
    return datetime.combine(day, time(0, 0), tzinfo=UTC)


MODEL = "model"  # strategy of the prediction model's bets


def load_paper_bets(engine: Engine, since: date, strategy: str = MODEL) -> pd.DataFrame:
    """Paper bets of one strategy created since `since`, with their match kick-off.
    Each strategy has its own paper bankroll and exposure caps."""
    query = (
        select(
            Bet.id, Bet.match_id, Bet.market, Bet.selection, Bet.stake, Bet.result, Bet.pnl,
            Bet.created_at, Match.kickoff_utc,
        )
        .join(Match, Match.id == Bet.match_id)
        .where(Bet.created_at >= _start(since), Bet.strategy == strategy)
        .order_by(Match.kickoff_utc, Bet.id)
    )  # fmt: skip
    with engine.connect() as conn:
        rows = conn.execute(query).all()
    columns = ["id", "match_id", "market", "selection", "stake", "result", "pnl",
               "created_at", "kickoff_utc"]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


def paper_bankroll(engine: Engine, settings, strategy: str = MODEL) -> BankrollState:
    bets = load_paper_bets(engine, settings.betting.paper_start, strategy)
    settled = bets[bets["result"] != "PENDING"] if len(bets) else bets
    return bankroll_state(settled["pnl"].astype(float).tolist() if len(settled) else [],
                          settings.betting)  # fmt: skip


@dataclass
class PaperRun:
    table: pd.DataFrame  # every priced selection: status, reason, stake
    predictions: pd.DataFrame
    best: pd.DataFrame
    bankroll: BankrollState
    method: str
    recorded_bet_ids: list[int] = field(default_factory=list)

    @property
    def staked(self) -> pd.DataFrame:
        return self.table[self.table["stake_status"] == STAKED]

    @property
    def to_review(self) -> pd.DataFrame:
        return self.table[self.table["status"] == "review"]


def propose(
    engine: Engine,
    predictions: pd.DataFrame,
    odds: pd.DataFrame,
    settings,
    bins: CalibrationBins | None,
    bins_reason: str = "",
    method: str | None = None,
) -> PaperRun:
    betting = settings.betting
    method = method or betting.staking_method
    best = best_prices(odds, live_price_exclusions(settings))
    values = value_table(predictions, best)
    kickoffs = predictions.set_index("match_id")["kickoff_utc"]
    values["kickoff_utc"] = values["match_id"].map(kickoffs)
    table = apply_filters(values, FilterRules.from_betting(betting), bins,
                          bins_reason or "aucun rapport de backtest")  # fmt: skip

    existing = load_paper_bets(engine, date.min)
    done = set(zip(existing["match_id"], existing["market"], strict=True))
    already = table.apply(lambda r: (r["match_id"], r["market"]) in done, axis=1)
    if len(table):
        hit = already & (table["status"] == RECOMMENDED)
        table.loc[hit, "status"] = REJECTED
        table.loc[hit, "status_label"] = "écarté"
        table.loc[hit, "reason"] = "déjà parié sur ce match et ce marché"

    state = paper_bankroll(engine, settings)
    caps = ExposureCaps(betting)
    since = load_paper_bets(engine, betting.paper_start)
    for r in since.itertuples():
        caps.add_existing(r.kickoff_utc, r.stake)
    recs = table[table["status"] == RECOMMENDED]
    staked = allocate(recs, method, state, betting, caps)
    table = table.join(staked[["stake", "stake_status", "stake_reason"]])
    table["stake"] = table["stake"].fillna(0.0)
    table[["stake_status", "stake_reason"]] = table[["stake_status", "stake_reason"]].fillna("")
    return PaperRun(table, predictions, best, state, method)


def _prediction_row(pred, best: pd.DataFrame) -> dict:
    """Used probabilities (calibrated when available) and the best prices."""
    values = {}
    for col in ("p_home", "p_draw", "p_away", "p_over25"):
        cal = pred.get(f"cal_{col}")
        raw = pred.get(col)
        v = cal if cal is not None and not pd.isna(cal) else raw
        values[col] = None if v is None or pd.isna(v) else float(v)
    prices = best[best["match_id"] == pred["match_id"]]
    bookmakers = set()
    captured = []
    for (market, selection), field_name in ODDS_FIELD.items():
        hit = prices[(prices["market"] == market) & (prices["selection"] == selection)]
        if len(hit):
            values[field_name] = float(hit["price"].iloc[0])
            bookmakers.add(hit["bookmaker"].iloc[0])
            if not pd.isna(hit["captured_at"].iloc[0]):
                captured.append(pd.Timestamp(hit["captured_at"].iloc[0]))
        else:
            values[field_name] = None
    values["odds_bookmaker"] = (
        None if not bookmakers else next(iter(bookmakers)) if len(bookmakers) == 1 else "best_of"
    )
    values["odds_captured_at"] = max(captured).to_pydatetime() if captured else None
    return values


def record(engine: Engine, run: PaperRun, now: datetime) -> list[int]:
    """Store every prediction (idempotent) and every staked recommendation."""
    staked = run.staked
    assert_single_bets(staked)
    ids: list[int] = []
    with session_scope(engine) as s:
        pred_ids: dict[int, int] = {}
        for pred in run.predictions.to_dict("records"):
            computed_at = pd.Timestamp(pred["computed_at"]).to_pydatetime()
            found = s.scalars(
                select(Prediction).where(
                    Prediction.match_id == int(pred["match_id"]),
                    Prediction.model_version == pred["model_version"],
                    Prediction.computed_at == computed_at,
                )
            ).one_or_none()
            if found is None:
                found = Prediction(
                    match_id=int(pred["match_id"]), model_version=pred["model_version"],
                    computed_at=computed_at, **_prediction_row(pred, run.best),
                )  # fmt: skip
                s.add(found)
                s.flush()
            pred_ids[int(pred["match_id"])] = found.id

        for r in staked.itertuples():
            taken = s.scalars(
                select(Bet.id).where(
                    Bet.match_id == int(r.match_id), Bet.market == r.market, Bet.strategy == MODEL
                )
            ).first()
            if taken is not None:
                continue  # never bet twice on the same match and market
            captured = None if pd.isna(r.captured_at) else pd.Timestamp(r.captured_at)
            bet = Bet(
                match_id=int(r.match_id), prediction_id=pred_ids[int(r.match_id)],
                market=r.market, selection=r.selection, price_taken=float(r.price),
                stake=float(r.stake), edge=float(r.edge), result="PENDING", created_at=now,
                bookmaker=r.bookmaker, odds_source=None if pd.isna(r.source) else r.source,
                odds_captured_at=None if captured is None else captured.to_pydatetime(),
                p_model=float(r.p_model), p_source=r.p_source, staking_method=run.method,
            )  # fmt: skip
            s.add(bet)
            s.flush()
            ids.append(bet.id)
    run.recorded_bet_ids = ids
    return ids


def summary_lines(run: PaperRun, with_bets: bool = True) -> list[str]:
    """Short French summary for alerts and the console. with_bets=False leaves
    out the staked bets (sent one message each by the Telegram formatter)."""
    lines = []
    if run.bankroll.stopped:
        lines.append(run.bankroll.message)
    lines.append(f"Bankroll fictive : {run.bankroll.current:.2f}".replace(".", ","))
    labels = {("1X2", "H"): "1", ("1X2", "D"): "N", ("1X2", "A"): "2",
              ("OU25", "OVER"): "+2,5", ("OU25", "UNDER"): "-2,5"}  # fmt: skip
    if not with_bets and len(run.staked):
        lines.append(f"{len(run.staked)} pari(s) de valeur, un message par pari.")
    for r in run.staked.itertuples() if with_bets else ():
        lines.append(
            f"Pari fictif match {r.match_id} {labels[(r.market, r.selection)]} à "
            f"{r.price:.2f} ({r.bookmaker}), avantage {r.edge:.1%}, mise {r.stake:.2f}".replace(
                ".", ","
            )
        )
    for r in run.to_review.itertuples():
        lines.append(
            f"À vérifier : match {r.match_id} {labels[(r.market, r.selection)]} — {r.reason}"
        )
    return lines
