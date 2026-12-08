"""Tests for src.betting: value, filters, staking and paper bets.
All matches, odds and probabilities are fictitious."""

from __future__ import annotations

import dataclasses
import math
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from src.betting.filters import (
    RECOMMENDED,
    REJECTED,
    REVIEW,
    CalibrationBin,
    CalibrationBins,
    FilterRules,
    apply_filters,
    assert_single_bets,
    bins_path,
    load_bins,
)
from src.betting.paper import paper_bankroll, propose, record, summary_lines
from src.betting.staking import (
    SKIP_DAY,
    SKIP_STOP,
    SKIP_WEEK,
    SKIP_ZERO,
    STAKED,
    ExposureCaps,
    allocate,
    bankroll_state,
    kelly_fraction,
    stake_amount,
    stake_fraction,
)
from src.betting.value import best_prices, edge, implied_probabilities, value_table
from src.config import DEFAULT_SETTINGS_PATH, load_settings
from src.db import Bet, Match, Prediction, Team, session_scope

SETTINGS = load_settings(DEFAULT_SETTINGS_PATH, env_path=DEFAULT_SETTINGS_PATH.parent / "none")
BETTING = SETTINGS.betting
RULES = FilterRules.from_betting(BETTING)


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def good_bins(version: str = "dc-test") -> CalibrationBins:
    """Perfectly calibrated bins with plenty of predictions."""
    bins = [CalibrationBin(i / 10, (i + 1) / 10, 1000, i / 10 + 0.05, i / 10 + 0.05)
            for i in range(10)]  # fmt: skip
    return CalibrationBins(version, {"1X2": bins, "OU25": bins})


# --- value ------------------------------------------------------------------------------


def test_reference_example_edge_and_kelly():
    # p = 0.55 at 2.00: edge 10 %, full Kelly 10 %, quarter Kelly 2.5 %, capped at 2 %.
    assert edge(0.55, 2.00) == pytest.approx(0.10)
    assert kelly_fraction(0.55, 2.00) == pytest.approx(0.10)
    assert BETTING.kelly_fraction * kelly_fraction(0.55, 2.00) == pytest.approx(0.025)
    assert stake_fraction("kelly", 0.55, 2.00, BETTING) == pytest.approx(0.02)
    assert stake_amount("kelly", 0.55, 2.00, 100.0, BETTING) == pytest.approx(2.0)


def test_implied_probabilities_remove_margin_proportionally():
    probs = implied_probabilities(np.array([[2.0, 3.5, 4.0]]))[0]
    inv = np.array([0.5, 1 / 3.5, 0.25])  # sum 1.0357: margin 3.57 %
    np.testing.assert_allclose(probs, inv / inv.sum())
    assert probs.sum() == pytest.approx(1.0)
    assert probs[0] == pytest.approx(0.4828, abs=1e-4)
    assert np.isnan(implied_probabilities(np.array([[2.0, np.nan, 4.0]]))).all()


def test_edge_examples():
    assert edge(0.50, 2.10) == pytest.approx(0.05)
    assert edge(0.40, 2.40) == pytest.approx(-0.04)
    assert np.isnan(edge(0.5, np.nan))


def _odds(rows):
    return pd.DataFrame(rows, columns=["match_id", "bookmaker", "market", "selection", "price",
                                       "is_closing", "source", "captured_at"])  # fmt: skip


def test_best_prices():
    t0 = ts("2026-12-05 09:00")
    odds = _odds([
        (1, "B365", "1X2", "H", 2.05, False, "odds_api", t0),
        (1, "PS", "1X2", "H", 2.10, False, "odds_api", t0),
        (1, "WH", "1X2", "H", 2.10, False, "odds_api", t0),  # tie: PS first alphabetically
        (1, "Max", "1X2", "H", 2.40, False, "football_data", None),  # aggregate: excluded
        (1, "PS", "1X2", "H", 2.30, True, "football_data", None),  # closing: excluded
        (1, "B365", "1X2", "D", 1.00, False, "odds_api", t0),  # invalid: excluded
        (1, "B365", "OU25", "OVER", 1.95, False, "odds_api", t0),
    ])  # fmt: skip
    best = best_prices(odds).set_index(["match_id", "market", "selection"])
    assert best.loc[(1, "1X2", "H"), "price"] == 2.10
    assert best.loc[(1, "1X2", "H"), "bookmaker"] == "PS"
    assert (1, "1X2", "D") not in best.index  # missing, not guessed
    assert best.loc[(1, "OU25", "OVER"), "price"] == 1.95


def test_value_table_prefers_calibrated_probability():
    pred = pd.DataFrame(
        {"match_id": [1], "p_home": [0.50], "p_draw": [0.25], "p_away": [0.25],
         "cal_p_home": [0.55], "cal_p_draw": [0.24], "cal_p_away": [0.21]}
    )  # fmt: skip
    best = pd.DataFrame(
        {"match_id": [1], "market": ["1X2"], "selection": ["H"], "price": [2.0],
         "bookmaker": ["PS"], "source": ["odds_api"], "captured_at": [None]}
    )  # fmt: skip
    v = value_table(pred, best).set_index("selection")
    assert v.loc["H", "p_model"] == 0.55 and v.loc["H", "p_source"] == "calibrated"
    assert v.loc["H", "edge"] == pytest.approx(0.10)
    assert np.isnan(v.loc["D", "price"]) and np.isnan(v.loc["D", "edge"])


# --- filters ----------------------------------------------------------------------------


def test_calibration_bin_rule_by_hand():
    # n = 400, p = 0.5: standard error 0.025, 2 SE = 0.05 -> tolerance min(0.05, 0.05).
    ok = CalibrationBin(0.4, 0.5, 400, 0.50, 0.53)
    assert ok.tolerance(0.05, 2.0) == pytest.approx(0.05)
    assert ok.is_good(100, 0.05, 2.0)
    assert not CalibrationBin(0.4, 0.5, 400, 0.50, 0.56).is_good(100, 0.05, 2.0)
    # n = 2500: 2 SE = 0.02 < 0.05, so a 0.03 gap is too large.
    big = CalibrationBin(0.4, 0.5, 2500, 0.50, 0.53)
    assert big.tolerance(0.05, 2.0) == pytest.approx(0.02)
    assert not big.is_good(100, 0.05, 2.0)
    assert not CalibrationBin(0.4, 0.5, 50, 0.50, 0.50).is_good(100, 0.05, 2.0)


def _values(rows):
    """(match_id, market, selection, p_model, price)."""
    df = pd.DataFrame(rows, columns=["match_id", "market", "selection", "p_model", "price"])
    df["edge"] = edge(df["p_model"], df["price"])
    df["p_source"] = "raw"
    return df


def test_filters_statuses_and_reasons():
    v = _values([
        (1, "1X2", "H", 0.55, 2.00),  # edge 10 %: recommended
        (2, "1X2", "H", 0.51, 2.00),  # edge 2 %: below threshold
        (3, "1X2", "H", 0.45, 2.80),  # edge 26 % but price above 2.50
        (4, "1X2", "H", 0.40, 1.40),  # price below 1.50 (edge < 0 anyway)
        (5, "1X2", "H", 0.64, 2.00),  # edge 28 %: to review
        (6, "1X2", "H", np.nan, 2.0),  # no probability
        (7, "1X2", "H", 0.55, np.nan),  # no price
    ])  # fmt: skip
    out = apply_filters(v, RULES, good_bins()).set_index("match_id")
    assert out.loc[1, "status"] == RECOMMENDED and out.loc[1, "status_label"] == "recommandé"
    assert out.loc[2, "status"] == REJECTED and "≤ seuil 4 %" in out.loc[2, "reason"]
    assert out.loc[3, "status"] == REJECTED and "hors plage 1,50–2,50" in out.loc[3, "reason"]
    assert out.loc[4, "status"] == REJECTED
    assert out.loc[5, "status"] == REVIEW and out.loc[5, "status_label"] == "à vérifier"
    assert "28,0 %" in out.loc[5, "reason"] and "blessure" in out.loc[5, "reason"]
    assert out.loc[6, "reason"] == "probabilité absente"
    assert out.loc[7, "reason"] == "cote absente"


def test_odds_range_is_inclusive():
    v = _values([(1, "1X2", "H", 0.75, 1.50), (2, "1X2", "A", 0.45, 2.50)])
    out = apply_filters(v, RULES, good_bins())
    assert (out["status"] == RECOMMENDED).all()  # edges 12.5 % at both bounds


def test_filters_require_good_calibration_bin():
    bins = good_bins()
    bins.markets["1X2"][5] = CalibrationBin(0.5, 0.6, 800, 0.55, 0.47)  # badly calibrated
    bins.markets["1X2"][4] = CalibrationBin(0.4, 0.5, 30, 0.45, 0.45)  # too few
    v = _values([(1, "1X2", "H", 0.55, 2.0), (2, "1X2", "H", 0.45, 2.4)])
    out = apply_filters(v, RULES, bins).set_index("match_id")
    assert out.loc[1, "status"] == REJECTED and "50–60 % mal calibrée" in out.loc[1, "reason"]
    assert out.loc[2, "status"] == REJECTED and "trop peu testée (n = 30)" in out.loc[2, "reason"]
    unknown = apply_filters(v, RULES, None, "aucun rapport de backtest trouvé")
    assert (unknown["status"] == REJECTED).all()
    assert unknown["reason"].str.startswith("calibration inconnue").all()


def test_one_single_bet_per_match_and_market():
    v = _values([
        (1, "1X2", "H", 0.55, 2.00),  # edge 10 %
        (1, "1X2", "A", 0.50, 2.20),  # edge 10 %
        (1, "1X2", "D", 0.46, 2.40),  # edge 10.4 %: the highest -> kept
        (1, "OU25", "OVER", 0.55, 2.00),  # other market: kept too
    ])  # fmt: skip
    out = apply_filters(v, RULES, good_bins())
    rec = out[out["status"] == RECOMMENDED]
    assert sorted(zip(rec["market"], rec["selection"], strict=True)) == [
        ("1X2", "D"), ("OU25", "OVER")
    ]  # fmt: skip
    assert (
        out["reason"] == "un seul pari par match et par marché (avantage plus faible)"
    ).sum() == 2
    assert_single_bets(rec)


def test_accumulators_are_refused():
    with pytest.raises(ValueError, match="single bets"):
        assert_single_bets(pd.DataFrame({"match_id": [1], "market": ["1X2"], "legs": [2]}))
    with pytest.raises(ValueError, match="one bet per match"):
        assert_single_bets(pd.DataFrame({"match_id": [1, 1], "market": ["1X2", "1X2"]}))


def test_load_bins(tmp_path):
    assert load_bins(tmp_path, "dixon_coles", "dc-1")[0] is None
    bins = good_bins("dc-1")
    bins_path(tmp_path, "dixon_coles").write_text(bins.to_json(), encoding="utf-8")
    loaded, reason = load_bins(tmp_path, "dixon_coles", "dc-1")
    assert reason == "" and loaded.lookup("1X2", 0.55).bin_low == 0.5
    assert loaded.lookup("1X2", 1.0).bin_high == 1.0
    other, reason = load_bins(tmp_path, "dixon_coles", "dc-2")
    assert other is None and "relancer le backtest" in reason


# --- staking ----------------------------------------------------------------------------


def test_flat_stake_is_fixed_on_initial_bankroll():
    assert stake_amount("flat", 0.55, 2.0, 150.0, BETTING) == pytest.approx(1.0)
    assert stake_amount("flat", 0.55, 2.0, 60.0, BETTING) == pytest.approx(1.0)


def test_kelly_stakes_by_hand():
    # p = 0.45 at 2.40: edge 8 %, Kelly 0.08 / 1.4 = 5.71 %, quarter 1.43 % (under the cap).
    assert stake_fraction("kelly", 0.45, 2.40, BETTING) == pytest.approx(0.25 * 0.08 / 1.4)
    assert stake_amount("kelly", 0.45, 2.40, 120.0, BETTING) == pytest.approx(
        120 * 0.0142857, rel=1e-4
    )
    assert stake_fraction("kelly", 0.40, 2.40, BETTING) == 0.0  # negative edge: no stake
    with pytest.raises(ValueError):
        stake_fraction("martingale", 0.5, 2.0, BETTING)


def test_stop_after_20_percent_loss_is_permanent():
    state = bankroll_state([-10.0, -10.0], BETTING)
    assert state.current == pytest.approx(80.0) and state.stopped
    assert "Arrêt complet" in state.message and "20,0 %" in state.message
    assert "80,00 contre 100,00" in state.message
    recovered = bankroll_state([-20.0, 30.0], BETTING)
    assert recovered.current == pytest.approx(110.0) and recovered.stopped
    assert not bankroll_state([-19.0], BETTING).stopped


def test_stop_relative_to_peak():
    peak = dataclasses.replace(BETTING, stop_loss_reference="peak")
    state = bankroll_state([50.0, -30.0], peak)  # 150 then 120 = 80 % of 150
    assert state.stopped and "bankroll maximale" in state.message
    assert not bankroll_state([50.0, -30.0], BETTING).stopped  # 120 > 80 % of 100


def _cands(rows):
    """(kickoff, p, price) -> candidates with edge."""
    df = pd.DataFrame(rows, columns=["kickoff_utc", "p_model", "price"])
    df["kickoff_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    df["edge"] = edge(df["p_model"], df["price"])
    return df


def test_daily_limit_drops_lowest_edges():
    rows = [("2026-12-05 15:00", 0.53 + i / 100, 2.0) for i in range(7)]  # edges 6 % to 18 %
    out = allocate(_cands(rows), "flat", 100.0, BETTING)
    assert (out["stake_status"] == STAKED).sum() == 5
    skipped = out[out["stake_status"] == SKIP_DAY]
    assert sorted(skipped["edge"].round(2)) == [0.06, 0.08]
    assert "limite journalière" in skipped["stake_reason"].iloc[0]


def test_weekly_limit_counts_existing_stakes():
    caps = ExposureCaps(BETTING)
    for day in ("2026-11-30", "2026-12-01", "2026-12-02"):  # same ISO week, 3 x 3 units
        for _ in range(3):
            caps.add_existing(ts(f"{day} 19:00"), 1.0)
    rows = [("2026-12-05 15:00", 0.56, 2.0), ("2026-12-06 15:00", 0.55, 2.0)]
    out = allocate(_cands(rows), "flat", 100.0, BETTING, caps)
    assert list(out["stake_status"]) == [STAKED, SKIP_WEEK]  # 9 + 1 = 10 units = 10 %


def test_stopped_bankroll_stakes_nothing():
    state = bankroll_state([-25.0], BETTING)
    out = allocate(_cands([("2026-12-05 15:00", 0.55, 2.0)]), "kelly", state, BETTING)
    assert out.loc[0, "stake_status"] == SKIP_STOP and out.loc[0, "stake"] == 0
    assert out.loc[0, "stake_reason"].startswith("Arrêt complet")


def test_zero_kelly_stake_is_skipped():
    out = allocate(_cands([("2026-12-05 15:00", 0.45, 2.0)]), "kelly", 100.0, BETTING)
    assert out.loc[0, "stake_status"] == SKIP_ZERO


# --- paper ------------------------------------------------------------------------------

NOW = datetime(2026, 12, 5, 9, 0, tzinfo=UTC)


def _setup_matches(engine):
    with session_scope(engine) as s:
        s.add_all([Team(id=i, name=f"Equipe {i}") for i in range(1, 7)])
        s.flush()
        for mid, (home, away) in enumerate([(1, 2), (3, 4), (5, 6)], start=1):
            s.add(Match(id=mid, league="E0", season="2026-2027",
                        kickoff_utc=datetime(2026, 12, 6, 15, tzinfo=UTC),
                        home_team_id=home, away_team_id=away, status="SCHEDULED"))  # fmt: skip


def _paper_inputs():
    pred = pd.DataFrame({
        "match_id": [1, 2, 3], "model_version": "dc-test", "computed_at": NOW,
        "kickoff_utc": ts("2026-12-06 15:00"),
        "p_home": [0.55, 0.40, 0.30], "p_draw": [0.25, 0.30, 0.30], "p_away": [0.20, 0.30, 0.40],
        "p_over25": [0.50, 0.50, 0.50], "p_under25": [0.50, 0.50, 0.50],
    })  # fmt: skip
    rows = []
    for mid, prices in {1: (2.00, 3.4, 4.5), 2: (2.4, 3.2, 3.0), 3: (3.4, 3.3, 2.1)}.items():
        for sel, price in zip(("H", "D", "A"), prices, strict=True):
            rows.append((mid, "B365", "1X2", sel, price, False, "odds_api", NOW))
            rows.append((mid, "PS", "1X2", sel, round(price - 0.05, 2), False, "odds_api", NOW))
        rows.append((mid, "PS", "OU25", "OVER", 1.90, False, "odds_api", NOW))
        rows.append((mid, "PS", "OU25", "UNDER", 1.95, False, "odds_api", NOW))
    return pred, _odds(rows)


def test_paper_records_recommendations_once(engine):
    _setup_matches(engine)
    pred, odds = _paper_inputs()
    run = propose(engine, pred, odds, SETTINGS, good_bins(), method="kelly")
    staked = run.staked
    # Match 1 home: 0.55 x 2.00 - 1 = 10 % -> quarter Kelly 2.5 % capped at 2 % of 100.
    # Match 3 away: 0.40 x 2.10 - 1 = -16 %: nothing. Match 2: no positive edge.
    assert list(zip(staked["match_id"], staked["selection"], strict=True)) == [(1, "H")]
    assert staked["stake"].iloc[0] == pytest.approx(2.0)
    assert staked["bookmaker"].iloc[0] == "B365"

    ids = record(engine, run, NOW)
    assert len(ids) == 1
    with session_scope(engine) as s:
        bet = s.scalars(select(Bet)).one()
        assert (bet.price_taken, bet.stake, bet.result) == (2.0, 2.0, "PENDING")
        assert bet.closing_price is None and bet.pnl is None
        assert (bet.bookmaker, bet.odds_source, bet.p_source) == ("B365", "odds_api", "raw")
        assert bet.staking_method == "kelly" and bet.edge == pytest.approx(0.10)
        assert bet.created_at == NOW and bet.odds_captured_at == NOW
        preds = s.scalars(select(Prediction).order_by(Prediction.match_id)).all()
        assert len(preds) == 3  # every prediction is stored (rule 4)
        assert preds[0].model_version == "dc-test" and preds[0].computed_at == NOW
        assert preds[0].odds_home == 2.0 and preds[0].odds_bookmaker == "best_of"

    again = propose(engine, pred, odds, SETTINGS, good_bins(), method="kelly")
    assert again.staked.empty
    row = again.table[(again.table["match_id"] == 1) & (again.table["selection"] == "H")]
    assert row["reason"].iloc[0] == "déjà parié sur ce match et ce marché"
    assert record(engine, again, NOW) == []
    with session_scope(engine) as s:
        assert len(s.scalars(select(Bet)).all()) == 1
        assert len(s.scalars(select(Prediction)).all()) == 3


def test_paper_without_calibration_bins_recommends_nothing(engine):
    _setup_matches(engine)
    pred, odds = _paper_inputs()
    run = propose(engine, pred, odds, SETTINGS, None, "aucun rapport de backtest trouvé")
    assert run.staked.empty
    reason = run.table[run.table["match_id"] == 1]["reason"]
    assert reason.str.contains("aucun rapport de backtest trouvé").any()


def test_paper_stop_after_losses(engine):
    _setup_matches(engine)
    with session_scope(engine) as s:
        s.add(Prediction(id=99, match_id=3, model_version="old", computed_at=NOW,
                         p_home=0.4, p_draw=0.3, p_away=0.3))  # fmt: skip
        s.flush()
        s.add(Bet(match_id=3, prediction_id=99, market="OU25", selection="OVER",
                  price_taken=2.0, stake=20.0, edge=0.05, result="LOSE", pnl=-20.0,
                  created_at=NOW))  # fmt: skip
    state = paper_bankroll(engine, SETTINGS)
    assert state.stopped and state.current == pytest.approx(80.0)
    pred, odds = _paper_inputs()
    run = propose(engine, pred, odds, SETTINGS, good_bins())
    assert run.staked.empty
    lines = summary_lines(run)
    assert lines[0].startswith("Arrêt complet : la bankroll fictive a baissé de 20,0 %")


def test_paper_bankroll_ignores_bets_before_paper_start(engine):
    _setup_matches(engine)
    with session_scope(engine) as s:
        s.add(Prediction(id=98, match_id=2, model_version="old", computed_at=NOW,
                         p_home=0.4, p_draw=0.3, p_away=0.3))  # fmt: skip
        s.flush()
        s.add(Bet(match_id=2, prediction_id=98, market="1X2", selection="H", price_taken=2.0,
                  stake=30.0, edge=0.05, result="LOSE", pnl=-30.0,
                  created_at=datetime(2026, 11, 1, tzinfo=UTC)))  # fmt: skip
    assert BETTING.paper_start == date(2026, 12, 4)
    state = paper_bankroll(engine, SETTINGS)
    assert not state.stopped and state.current == pytest.approx(100.0)
    assert math.isclose(state.peak, 100.0)
