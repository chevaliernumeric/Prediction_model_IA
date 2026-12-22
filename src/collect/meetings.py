"""Repeated meetings: the same home and away teams twice or more in one season.

Scottish split, Belgian and Greek play-offs, Dutch European play-offs: a match
is identified by (league, season, home, away, meeting), meeting = 1, 2, 3...
in the order the meetings are created (added on 22/12/2026, migration 0013).

A row of a source (a football-data line, a The Odds API event) is tied to an
existing meeting of the same pair when their kick-offs are at most MAX_GAP
apart, closest pairs first. One row and one meeting not finished yet are tied
whatever the gap (a postponed match keeps its row), as before this module. A
finished meeting is never taken by a row more than MAX_GAP away: that row is
a new meeting. In leagues without repeated meetings nothing changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from src.db import Match

MAX_GAP = timedelta(days=30)


def assign(kickoffs: Sequence[datetime], matches: Sequence[Match]) -> list[Match | None]:
    """For each kick-off of one pair's rows, the existing meeting it belongs to,
    or None (a new meeting). Each meeting is used at most once."""
    single = len(kickoffs) == 1 and len(matches) == 1 and matches[0].status != "FINISHED"
    pairs = sorted(
        (abs(k - m.kickoff_utc), i, j)
        for i, k in enumerate(kickoffs)
        for j, m in enumerate(matches)
        if single or abs(k - m.kickoff_utc) <= MAX_GAP
    )
    out: list[Match | None] = [None] * len(kickoffs)
    used: set[int] = set()
    for _, i, j in pairs:
        if out[i] is None and j not in used:
            out[i] = matches[j]
            used.add(j)
    return out


def next_meeting(matches: Sequence[Match]) -> int:
    return max((m.meeting for m in matches), default=0) + 1
