"""Tests for src.collect.meetings (repeated meetings of a pair in one season)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.collect.meetings import MAX_GAP, assign, next_meeting
from src.db import Match

T0 = datetime(2026, 8, 15, 15, 0, tzinfo=UTC)


def _match(days: float, status: str = "FINISHED", meeting: int = 1) -> Match:
    return Match(kickoff_utc=T0 + timedelta(days=days), status=status, meeting=meeting)


def test_closest_meeting_first_each_used_once():
    aug, nov, feb = _match(0), _match(90, meeting=2), _match(180, "SCHEDULED", 3)
    rows = [T0 + timedelta(days=d) for d in (181, 1, 92)]
    assert assign(rows, [aug, nov, feb]) == [feb, aug, nov]
    # Two rows near the same meeting: the closer one takes it, the other is new.
    assert assign([T0 + timedelta(days=2), T0], [aug]) == [None, aug]


def test_finished_meeting_never_taken_from_afar():
    aug = _match(0)
    assert assign([T0 + MAX_GAP], [aug]) == [aug]
    assert assign([T0 + MAX_GAP + timedelta(hours=1)], [aug]) == [None]


def test_single_open_meeting_kept_whatever_the_gap():
    # A postponed match keeps its row (behaviour before repeated meetings).
    postponed = _match(0, "SCHEDULED")
    assert assign([T0 + timedelta(days=120)], [postponed]) == [postponed]
    # Not when there are several rows or several meetings.
    other = _match(10, "SCHEDULED", 2)
    assert assign([T0 + timedelta(days=120)], [postponed, other]) == [None]


def test_no_meeting_and_next_number():
    assert assign([T0], []) == [None]
    assert next_meeting([]) == 1
    assert next_meeting([_match(0), _match(90, meeting=3)]) == 4
