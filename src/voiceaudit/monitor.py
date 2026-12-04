"""Per-call monitor: the unit of streaming state.

A monitor holds one call's events until the call terminates, then evaluates and
releases.  Retention is therefore bounded by *call concurrency*, not by daily
volume: a million calls a day leaves no residue once their verdicts are emitted.

Duplicate and out-of-order delivery are handled explicitly, because at-least-once
transport is the norm and a duplicate must never become a second violation:

* events are keyed by ``(call_id, seq)``; a repeat is discarded
* evaluation sorts by ``seq``, so arrival order cannot change the verdict
"""

from __future__ import annotations

from typing import Iterable

from .context import CallContext
from .events import CallEvent
from .policy import Policy
from .rules import evaluate
from .verdict import Verdict, build_verdict

__all__ = ["CallMonitor"]


class CallMonitor:
    """Accumulates one call and produces exactly one verdict."""

    __slots__ = ("call_id", "policy", "engine_version", "_events", "_verdict", "_duplicates")

    def __init__(self, call_id: str, policy: Policy, engine_version: str) -> None:
        self.call_id = call_id
        self.policy = policy
        self.engine_version = engine_version
        self._events: dict[int, CallEvent] = {}
        self._verdict: Verdict | None = None
        self._duplicates = 0

    @property
    def duplicates(self) -> int:
        return self._duplicates

    @property
    def event_count(self) -> int:
        return len(self._events)

    def ingest(self, event: CallEvent) -> bool:
        """Add an event.  Returns ``False`` when it was a duplicate."""
        if event.call_id != self.call_id:
            raise ValueError(f"{self.call_id}: received event for {event.call_id}")
        if self._verdict is not None:
            raise RuntimeError(f"{self.call_id}: monitor already finalised")
        if event.seq in self._events:
            self._duplicates += 1
            return False
        self._events[event.seq] = event
        return True

    def ingest_all(self, events: Iterable[CallEvent]) -> None:
        for event in events:
            self.ingest(event)

    def finalize(self) -> Verdict:
        """Evaluate and seal the verdict.  Idempotent."""
        if self._verdict is not None:
            return self._verdict
        if not self._events:
            raise RuntimeError(f"{self.call_id}: cannot finalise an empty call")
        ctx = CallContext(self.call_id, self.policy, self._events.values())
        findings = evaluate(ctx)
        verdict = build_verdict(
            call_id=self.call_id,
            policy_version=self.policy.version,
            engine_version=self.engine_version,
            event_count=len(self._events),
            findings=findings,
        )
        self._verdict = verdict
        self._events.clear()
        return verdict
