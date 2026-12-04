"""Audit engine: bounded-memory streaming ingestion with parallel evaluation.

Two concurrency rules keep multi-threading from affecting results:

1. **A call is owned by exactly one monitor.**  No call state is shared, so no
   lock is needed and no interleaving is possible.
2. **Output is sorted by** ``call_id`` **before it leaves the engine.**  Thread
   completion order is therefore invisible downstream, and byte-for-byte
   identical output is achievable at any worker count.

Ingestion is deliberately the cheap path (a dict insert per event); evaluation --
normalisation plus regex -- is the expensive path and is what gets parallelised.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .events import CallEvent, iter_jsonl
from .monitor import CallMonitor
from .policy import Policy
from .verdict import Verdict

__all__ = ["AuditEngine", "AuditRun"]


@dataclass
class AuditRun:
    """Result of one audit pass."""

    verdicts: list[Verdict] = field(default_factory=list)
    events_ingested: int = 0
    duplicates: int = 0
    incomplete_calls: int = 0
    elapsed_s: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.verdicts)

    @property
    def violations(self) -> int:
        return sum(1 for v in self.verdicts if v.status == "fail")

    @property
    def events_per_second(self) -> float:
        return self.events_ingested / self.elapsed_s if self.elapsed_s else 0.0

    @property
    def calls_per_second(self) -> float:
        return self.calls / self.elapsed_s if self.elapsed_s else 0.0

    def digests(self) -> list[tuple[str, str]]:
        return [(v.call_id, v.digest) for v in self.verdicts]


class AuditEngine:
    """Runs the policy over call transcripts."""

    def __init__(self, policy: Policy, engine_version: str, workers: int = 1) -> None:
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self.policy = policy
        self.engine_version = engine_version
        self.workers = workers

    # -- single call -----------------------------------------------------
    def audit_call(self, events: Iterable[CallEvent]) -> Verdict:
        materialised = list(events)
        if not materialised:
            raise ValueError("cannot audit an empty call")
        monitor = CallMonitor(materialised[0].call_id, self.policy, self.engine_version)
        monitor.ingest_all(materialised)
        return monitor.finalize()

    # -- batches ---------------------------------------------------------
    def audit_groups(
        self, groups: Iterable[Sequence[CallEvent]], workers: int | None = None
    ) -> AuditRun:
        pool_size = workers or self.workers
        run = AuditRun()
        started = time.perf_counter()

        with ThreadPoolExecutor(max_workers=pool_size) as pool:
            futures = []
            for group in groups:
                events = list(group)
                if not events:
                    continue
                run.events_ingested += len(events)
                monitor = CallMonitor(events[0].call_id, self.policy, self.engine_version)
                for event in events:
                    if not monitor.ingest(event):
                        run.duplicates += 1
                futures.append(pool.submit(self._finish, monitor))
            for future in futures:
                verdict, latency_ms, duplicates = future.result()
                run.verdicts.append(verdict)
                run.latencies_ms.append(latency_ms)
                run.duplicates += duplicates

        run.verdicts.sort(key=lambda v: v.call_id)
        run.elapsed_s = time.perf_counter() - started
        return run

    def _finish(self, monitor: CallMonitor) -> tuple[Verdict, float, int]:
        started = time.perf_counter()
        verdict = monitor.finalize()
        latency_ms = (time.perf_counter() - started) * 1000.0
        return verdict, latency_ms, 0

    # -- streaming from disk --------------------------------------------
    def audit_file(self, path: str | Path, workers: int | None = None) -> AuditRun:
        """Stream a JSONL transcript file; a call is finalised when it hangs up.

        Memory holds only calls that are still open.  Calls that never emit a
        hangup are swept at end-of-stream and counted as ``incomplete_calls`` --
        an operational reality that must be visible, not silently dropped.
        """
        return self.audit_stream(iter_jsonl(path), workers=workers)

    def audit_stream(
        self, events: Iterable[CallEvent], workers: int | None = None
    ) -> AuditRun:
        pool_size = workers or self.workers
        run = AuditRun()
        started = time.perf_counter()
        monitors: dict[str, CallMonitor] = {}

        with ThreadPoolExecutor(max_workers=pool_size) as pool:
            futures = []
            for event in events:
                run.events_ingested += 1
                monitor = monitors.get(event.call_id)
                if monitor is None:
                    monitor = CallMonitor(event.call_id, self.policy, self.engine_version)
                    monitors[event.call_id] = monitor
                if not monitor.ingest(event):
                    run.duplicates += 1
                if event.kind == "hangup":
                    del monitors[event.call_id]
                    futures.append(pool.submit(self._finish, monitor))
            for monitor in monitors.values():
                futures.append(pool.submit(self._finish, monitor))
            run.incomplete_calls = len(monitors)
            for future in futures:
                verdict, latency_ms, _ = future.result()
                run.verdicts.append(verdict)
                run.latencies_ms.append(latency_ms)

        run.verdicts.sort(key=lambda v: v.call_id)
        run.elapsed_s = time.perf_counter() - started
        return run


def group_by_call(events: Iterable[CallEvent]) -> Iterator[list[CallEvent]]:
    """Convenience grouping for tests; requires call-sorted input."""
    current: list[CallEvent] = []
    current_id: str | None = None
    for event in events:
        if current_id is not None and event.call_id != current_id:
            yield current
            current = []
        current.append(event)
        current_id = event.call_id
    if current:
        yield current
