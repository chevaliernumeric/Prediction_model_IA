"""Telegram notifier: retries, outbox of failed messages and its flush."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import requests

from src.alerts.notify import Notifier
from src.alerts.state import Outbox

T0 = datetime(2026, 12, 9, 16, 30, tzinfo=UTC)


class FlakyPost:
    """Fails the first `fail` calls (or while down), then succeeds."""

    def __init__(self, fail: int = 0):
        self.fail, self.down, self.calls, self.texts = fail, False, 0, []

    def post(self, url, data=None, timeout=None):
        self.calls += 1
        if self.down or self.calls <= self.fail:
            raise requests.ConnectTimeout("timeout")
        self.texts.append(data["text"])
        return SimpleNamespace(raise_for_status=lambda: None)


def _notifier(post, engine=None, clock=None, **kw):
    clock = clock or {"now": T0}
    sleeps = []
    n = Notifier("TOKEN", "42", session=post, sleep=sleeps.append,
                 clock=lambda: clock["now"], outbox=Outbox(engine) if engine else None,
                 **kw)  # fmt: skip
    return n, sleeps, clock


def test_retries_until_success():
    post = FlakyPost(fail=2)
    n, sleeps, _ = _notifier(post, retry_seconds=3)
    n.info("bilan")
    assert post.texts == ["bilan"] and post.calls == 3 and sleeps == [3, 3]


def test_failed_message_waits_then_goes_out_marked_late(engine):
    post = FlakyPost()
    post.down = True
    n, sleeps, clock = _notifier(post, engine)
    n.alert("panne 1")
    assert post.calls == 3 and Outbox(engine).size() == 1
    clock["now"] = T0 + timedelta(seconds=20)
    n.info("pari")  # within a minute of the failure: a single attempt
    assert post.calls == 4 and Outbox(engine).size() == 2
    post.down = False
    clock["now"] = T0 + timedelta(minutes=30)
    n.info("bilan")  # success, then the waiting messages, oldest first
    assert post.texts[0] == "bilan"
    assert post.texts[1] == "(envoi différé : message du 09/12 à 16:30 UTC)\n⚠️ panne 1"
    assert post.texts[2].endswith("\npari")
    assert Outbox(engine).size() == 0


def test_flush_puts_back_on_failure_and_respects_pause(engine):
    post = FlakyPost()
    paused = {"on": False}
    n, _, clock = _notifier(post, engine, paused=lambda: paused["on"])
    box = Outbox(engine)
    box.push("a", False, T0)
    box.push("b", True, T0)
    post.down = True
    assert n.flush() == 0 and box.size() == 2  # nothing lost
    post.down = False
    paused["on"] = True
    assert n.flush() == 1 and post.texts[-1].endswith("\na")
    assert box.size() == 0  # info dropped during /pause, like a live message


def test_outbox_age_and_size_limits(engine):
    box = Outbox(engine, max_items=2, max_age_hours=24)
    box.push("vieux", False, T0 - timedelta(hours=30))
    box.push("x", False, T0)
    box.push("y", True, T0)
    assert box.size() == 2  # oldest dropped
    box.push("vieux", False, T0 - timedelta(hours=30))
    assert [t for t, _, _ in box.take(T0)] == ["y"]
    assert box.size() == 0


def test_without_token_nothing_is_queued(engine):
    n = Notifier(outbox=Outbox(engine))
    n.alert("x")
    assert n.sent == ["⚠️ x"] and Outbox(engine).size() == 0 and n.flush() == 0
