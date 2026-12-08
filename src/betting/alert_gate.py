"""Alert gate: a market sends Telegram bet alerts only once its paper bets
have shown a positive closing line value AND the user has turned it on.

A market = one strategy (model, pinnacle_gap, gap_research) x one betting
market (1X2, OU25). Paper bets are always proposed and recorded the same way;
only the bet messages depend on the gate. Live only: the betting backtest and
src.betting.filters are unchanged.

Weekly decision (Monday after the 6 h results, jobs.tasks.job_decision; rule
validated on 07/12/2026), from the paper bets created since
betting.paper_start (no reset per season: they accumulate), settled and with a
known reference CLV (price / football-data closing average with the margin
removed - 1, src.betting.closing):
- fewer than alerts.market_gate.min_bets (50): "observation";
- else percentile bootstrap CI (alerts.market_gate.confidence = 99.9 %,
  resampling blocks league x football-data batch: Tuesday batch = Tuesday-
  Thursday kick-offs, Friday batch = Friday-Monday) of the mean CLV:
  lower bound > 0 -> "active"; upper bound < 0 -> "abandoned"; otherwise
  "observation". "active" falls back to "observation" when the lower bound is
  no longer above 0. "abandoned" is final (paper bets still recorded).
The wide 99.9 % interval pays for the weekly repeated looks (simulated on the
backtest: about 0.2-0.3 % of seasons wrongly activated when the true mean
CLV is 0, against 1.5-4 % at 99 %).

A market that becomes "active" sends one message (n, mean, CI, persistence of
the gaps at + 5 / + 15 min when measured); its bet alerts start only after the
user's /activer <code> (stored in app_state, cleared when the state leaves
"active"). /desactiver <code> turns them off again.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select

from src.betting.journal import load_journal
from src.betting.paper import MODEL
from src.config import ConfigError
from src.db import AppState, MarketDecision, session_scope

GAP = "pinnacle_gap"  # = src.betting.gap.STRATEGY (checked by the tests)
RESEARCH = "gap_research"  # = src.betting.gap.RESEARCH_STRATEGY
MARKETS = ("1X2", "OU25")
# Every gated strategy x market and its code for /activer and /desactiver.
CODES = {
    (GAP, "1X2"): "gap-1x2",
    (GAP, "OU25"): "gap-ou25",
    (MODEL, "1X2"): "modele-1x2",
    (MODEL, "OU25"): "modele-ou25",
    (RESEARCH, "1X2"): "recherche-1x2",
}
STRATEGY_LABELS = {GAP: "Cotes en retard sur Pinnacle", MODEL: "Modèle Dixon-Coles",
                   RESEARCH: "Recherche : cotes en retard sur Pinnacle"}  # fmt: skip
MARKET_LABELS = {"1X2": "1X2", "OU25": "+/-2,5 buts"}
STATE_LABELS = {"observation": "en observation", "active": "actif", "abandoned": "abandonné"}
ENABLED_KEY = "alerts_on:{strategy}:{market}"
WEEKDAY_CODES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")  # = jobs.planning


@dataclass(frozen=True)
class GateRules:
    min_bets: int  # settled bets with a reference CLV
    confidence: float  # two-sided bootstrap interval, e.g. 0.999
    samples: int  # bootstrap resamples
    seed: int = 20261207

    @classmethod
    def from_settings(cls, settings) -> GateRules:
        cfg = (settings.alerts or {}).get("market_gate")
        keys = ("min_bets", "confidence", "bootstrap_samples")
        if not isinstance(cfg, dict) or any(k not in cfg for k in keys):
            raise ConfigError("Missing required setting 'alerts.market_gate' "
                              "(min_bets, confidence, bootstrap_samples)")  # fmt: skip
        min_bets, samples = cfg["min_bets"], cfg["bootstrap_samples"]
        for name, value, low in (("min_bets", min_bets, 2), ("bootstrap_samples", samples, 100)):
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ConfigError(f"'alerts.market_gate.{name}' must be an integer >= {low}")
        conf = cfg["confidence"]
        if isinstance(conf, bool) or not isinstance(conf, int | float) or not 0.5 < conf < 1:
            raise ConfigError("'alerts.market_gate.confidence' must be between 0.5 and 1")
        return cls(min_bets=min_bets, confidence=float(conf), samples=samples)


# --- statistics -------------------------------------------------------------------------------


def batch_day(kickoff: datetime) -> date:
    """football-data batch of a kick-off: Tuesday for Tuesday-Thursday,
    Friday for Friday-Monday (UTC date = Africa/Dakar date)."""
    day = kickoff.astimezone(UTC).date()
    back = {1: 0, 2: 1, 3: 2, 4: 0, 5: 1, 6: 2, 0: 3}[day.weekday()]
    return day - timedelta(days=back)


def clv_sample(journal: pd.DataFrame, market: str) -> pd.DataFrame:
    """Settled bets of `market` with a reference CLV, with their block."""
    rows = journal[(journal["market"] == market) & (journal["result"] != "PENDING")]
    rows = rows[rows["clv"].notna()]
    blocks = [f"{lg}:{batch_day(k):%Y%m%d}" for lg, k in zip(rows["league"], rows["kickoff_utc"],
                                                              strict=True)]  # fmt: skip
    return pd.DataFrame({"clv": rows["clv"].astype(float).to_numpy(), "block": blocks})


def bootstrap_ci(clv: np.ndarray, blocks: Iterable[str], confidence: float, samples: int,
                 seed: int) -> tuple[float, float]:  # fmt: skip
    """Percentile bootstrap CI of the mean, resampling whole blocks."""
    codes, inv = np.unique(np.asarray(list(blocks)), return_inverse=True)
    sums = np.bincount(inv, weights=clv)
    counts = np.bincount(inv).astype(float)
    k = len(codes)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, samples, 2000):  # chunks: memory stays small
        idx = rng.integers(0, k, size=(min(2000, samples - start), k))
        means.append(sums[idx].sum(axis=1) / counts[idx].sum(axis=1))
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(np.concatenate(means), [alpha, 1 - alpha])
    return float(lo), float(hi)


@dataclass(frozen=True)
class Evaluation:
    n: int
    mean: float  # NaN without bets
    ci_low: float | None  # None below min_bets
    ci_high: float | None
    verdict: str  # observation | active | abandoned


def evaluate(sample: pd.DataFrame, rules: GateRules) -> Evaluation:
    n = len(sample)
    mean = float(sample["clv"].mean()) if n else float("nan")
    if n < rules.min_bets or sample["block"].nunique() < 2:
        return Evaluation(n, mean, None, None, "observation")
    lo, hi = bootstrap_ci(sample["clv"].to_numpy(), sample["block"], rules.confidence,
                          rules.samples, rules.seed)  # fmt: skip
    verdict = "active" if lo > 0 else "abandoned" if hi < 0 else "observation"
    return Evaluation(n, mean, lo, hi, verdict)


def gated(settings) -> list[tuple[str, str]]:
    """Strategy x market pairs followed (research only with research leagues)."""
    research = bool(getattr(settings, "research_leagues", []))
    return [key for key in CODES if key[0] != RESEARCH or research]


def evaluations(engine: Engine, settings, pairs: Iterable[tuple[str, str]] | None = None
                ) -> dict[tuple[str, str], tuple[Evaluation, int]]:  # fmt: skip
    """Current evaluation and number of recorded bets per pair."""
    rules = GateRules.from_settings(settings)
    pairs = list(pairs if pairs is not None else gated(settings))
    journals = {s: load_journal(engine, settings.betting.paper_start, s) for s, _ in pairs}
    out = {}
    for strategy, market in pairs:
        journal = journals[strategy]
        recorded = int((journal["market"] == market).sum())
        out[(strategy, market)] = (evaluate(clv_sample(journal, market), rules), recorded)
    return out


# --- decisions and switches -------------------------------------------------------------------


def iso_week(now: datetime, tz) -> str:
    year, week, _ = now.astimezone(tz).isocalendar()
    return f"{year}-W{week:02d}"


def latest_decision(engine: Engine, strategy: str, market: str) -> MarketDecision | None:
    with session_scope(engine) as s:
        return s.scalars(
            select(MarketDecision)
            .where(MarketDecision.strategy == strategy, MarketDecision.market == market)
            .order_by(MarketDecision.decided_at.desc(), MarketDecision.id.desc())
        ).first()


def current_state(engine: Engine, strategy: str, market: str) -> str:
    row = latest_decision(engine, strategy, market)
    return row.state if row is not None else "observation"


def is_enabled(engine: Engine, strategy: str, market: str) -> bool:
    with session_scope(engine) as s:
        return s.get(AppState, ENABLED_KEY.format(strategy=strategy, market=market)) is not None


def set_enabled(engine: Engine, strategy: str, market: str, on: bool, now: datetime) -> None:
    key = ENABLED_KEY.format(strategy=strategy, market=market)
    with session_scope(engine) as s:
        row = s.get(AppState, key)
        if on and row is None:
            s.add(AppState(key=key, value=now.isoformat(), updated_at=now))
        elif not on and row is not None:
            s.delete(row)


def active_markets(engine: Engine, settings, strategy: str) -> set[str]:
    """Markets of a strategy whose bets are sent as alerts: decided "active"
    and turned on by the user (/activer)."""
    return {
        market for (strat, market) in CODES if strat == strategy
        and current_state(engine, strategy, market) == "active"
        and is_enabled(engine, strategy, market)
    }  # fmt: skip


@dataclass(frozen=True)
class Transition:
    strategy: str
    market: str
    before: str
    after: str
    evaluation: Evaluation


def decision_planned(settings, now: datetime) -> datetime:
    """This week's planned decision (live.jobs.decision_day at live.jobs.decision)."""
    jobs = settings.live["jobs"]
    tz = settings.timezone
    local = now.astimezone(tz).date()
    day = local - timedelta(days=(local.weekday() - WEEKDAY_CODES.index(jobs["decision_day"])) % 7)
    hour, minute = (int(x) for x in str(jobs["decision"]).split(":"))
    return datetime.combine(day, time(hour, minute), tzinfo=tz)


def decision_due(engine: Engine, settings, now: datetime) -> bool:
    """This week's decision time has passed and nothing was decided this week."""
    if now < decision_planned(settings, now):
        return False
    week = iso_week(now, settings.timezone)
    with session_scope(engine) as s:
        done = s.scalars(select(MarketDecision.id).where(MarketDecision.week == week)).first()
    return done is None


def decide(engine: Engine, settings, now: datetime) -> list[Transition]:
    """This week's decision for every pair not decided yet this week;
    returns the state changes. Leaving "active" turns the alerts off."""
    week = iso_week(now, settings.timezone)
    with session_scope(engine) as s:
        done = set(s.execute(select(MarketDecision.strategy, MarketDecision.market)
                             .where(MarketDecision.week == week)).all())  # fmt: skip
    pairs = [p for p in gated(settings) if p not in done]
    if not pairs:
        return []
    current = evaluations(engine, settings, pairs)
    changes = []
    for strategy, market in pairs:
        ev, _ = current[(strategy, market)]
        before = current_state(engine, strategy, market)
        after = "abandoned" if before == "abandoned" else ev.verdict
        with session_scope(engine) as s:
            s.add(MarketDecision(strategy=strategy, market=market, week=week, decided_at=now,
                                 n_bets=ev.n, mean_clv=None if math.isnan(ev.mean) else ev.mean,
                                 ci_low=ev.ci_low, ci_high=ev.ci_high, state=after))  # fmt: skip
        if after != "active":
            set_enabled(engine, strategy, market, False, now)
        if after != before:
            changes.append(Transition(strategy, market, before, after, ev))
    return changes


def code_pair(code: str) -> tuple[str, str] | None:
    code = code.strip().lower()
    return next((pair for pair, c in CODES.items() if c == code), None)


def _codes_text(settings) -> str:
    return ", ".join(CODES[p] for p in gated(settings))


def activate(engine: Engine, settings, code: str | None, now: datetime) -> str:
    """/activer <code>: alerts of an "active" market start."""
    pair = code_pair(code or "")
    if pair is None or pair not in gated(settings):
        return f"Marché inconnu. Codes : {_codes_text(settings)} (exemple : /activer gap-1x2)."
    name = market_name(*pair)
    state = current_state(engine, *pair)
    if state != "active":
        why = (
            "abandonné (définitif)"
            if state == "abandoned"
            else "en observation : la borne basse de l'IC 99,9 % du CLV n'est pas au-dessus de 0"
        )
        return f"{name} : activation refusée, marché {why}."  # fmt: skip
    set_enabled(engine, *pair, True, now)
    return (f"{name} : alertes activées. Les paris restent fictifs (aucun pari réel n'est "
            f"passé). /desactiver {CODES[pair]} pour les couper.")  # fmt: skip


def deactivate(engine: Engine, settings, code: str | None, now: datetime) -> str:
    pair = code_pair(code or "")
    if pair is None or pair not in gated(settings):
        return f"Marché inconnu. Codes : {_codes_text(settings)} (exemple : /desactiver gap-1x2)."
    set_enabled(engine, *pair, False, now)
    return f"{market_name(*pair)} : alertes coupées (paris fictifs toujours enregistrés)."


# --- texts ------------------------------------------------------------------------------------


def _fr(x: float, digits: int = 1) -> str:
    return f"{x:+.{digits}f}".replace(".", ",")


def market_name(strategy: str, market: str) -> str:
    return f"{STRATEGY_LABELS.get(strategy, strategy)} · {MARKET_LABELS.get(market, market)}"


def ci_text(ev: Evaluation, rules: GateRules) -> str:
    conf = f"{100 * rules.confidence:.1f}".replace(".", ",")
    if ev.ci_low is None:
        return f"IC {conf} % : à partir de {rules.min_bets} paris"
    return f"IC {conf} % [{_fr(100 * ev.ci_low, 2)} ; {_fr(100 * ev.ci_high, 2)}]"


def stats_text(ev: Evaluation, rules: GateRules) -> str:
    mean = "aucun" if math.isnan(ev.mean) else f"{_fr(100 * ev.mean, 2)} %"
    return (f"{ev.n} pari(s) réglé(s) avec CLV de référence / {rules.min_bets} · "
            f"CLV moyen {mean} · {ci_text(ev, rules)}")  # fmt: skip


def observed_line(staked: pd.DataFrame, active: set[str]) -> str | None:
    """Summary line for staked paper bets recorded without an alert."""
    if staked.empty:
        return None
    quiet = staked[~staked["market"].isin(active)]
    if quiet.empty:
        return None
    labels = ", ".join(MARKET_LABELS.get(m, m) for m in sorted(quiet["market"].unique()))
    return (f"{len(quiet)} pari(s) fictif(s) enregistré(s) sans alerte (alertes non "
            f"activées : {labels}).")  # fmt: skip


def transition_message(t: Transition, rules: GateRules, persistence: list[str]) -> str:
    name = market_name(t.strategy, t.market)
    code = CODES[(t.strategy, t.market)]
    lines = [f"{name} : {STATE_LABELS[t.before]} -> {STATE_LABELS[t.after]}",
             stats_text(t.evaluation, rules), *persistence]  # fmt: skip
    if t.after == "active":
        lines.append(f"Les alertes ne partent pas encore. Pour les démarrer : /activer {code}")
    elif t.after == "abandoned":
        lines.append("Décision définitive (borne haute de l'IC sous 0) ; les paris fictifs "
                     "continuent d'être enregistrés.")  # fmt: skip
    elif t.before == "active":
        lines.append("Borne basse de l'IC revenue sous 0 : alertes coupées. Une nouvelle "
                     "activation sera nécessaire si le marché redevient actif.")  # fmt: skip
    return "\n".join(lines)


def _state_text(engine: Engine, strategy: str, market: str) -> str:
    row = latest_decision(engine, strategy, market)
    if row is None:
        return "en observation (aucune décision encore)"
    when = f"décision du {row.decided_at:%d/%m}"
    code = CODES[(strategy, market)]
    if row.state == "active":
        on = is_enabled(engine, strategy, market)
        switch = (f"alertes activées (/desactiver {code})" if on else
                  f"alertes non activées : /activer {code}")  # fmt: skip
        return f"actif ({when}), {switch}"
    if row.state == "abandoned":
        return f"abandonné ({when}, définitif)"
    return f"en observation ({when})"


def gate_lines(engine: Engine, settings) -> list[str]:
    """/bilan block: state (weekly decision) and current figures of every market."""
    rules = GateRules.from_settings(settings)
    conf = f"{100 * rules.confidence:.1f}".replace(".", ",")
    lines = [f"Alertes par marché (décision chaque lundi : IC {conf} % du CLV de référence, "
             f"au moins {rules.min_bets} paris réglés ; alertes seulement après "
             "/activer)"]  # fmt: skip
    current = None
    for (strategy, market), (ev, recorded) in evaluations(engine, settings).items():
        if strategy != current:
            current = strategy
            lines.append(STRATEGY_LABELS.get(strategy, strategy))
        lines.append(f"- {MARKET_LABELS.get(market, market)} : "
                     f"{_state_text(engine, strategy, market)} · {stats_text(ev, rules)} · "
                     f"{recorded} enregistré(s)")  # fmt: skip
    return lines
