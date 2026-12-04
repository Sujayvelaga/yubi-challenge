"""Transcript event model.

A call is an append-only stream of :class:`CallEvent` records keyed by
``(call_id, seq)``.  That key is the system's identity for a fact about a call,
which is what makes duplicate delivery safe: the second copy of ``(C7, 12)`` is
the same fact, not a new one.

Wire format is line-delimited JSON, one event per line::

    {"call_id":"C0001","seq":0,"ts":"2026-11-30T10:00:00.000Z",
     "speaker":"agent","kind":"speech","text":"Hello, this is ..."}

Only ``speech`` events carry ``text``; ``action`` events carry ``action``; the
rest carry neither.  Parsing is strict: an unknown ``kind`` is an error rather
than a silently ignored event, because a dropped event is a dropped violation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

__all__ = ["CallEvent", "EventError", "parse_jsonl", "iter_jsonl"]

SPEAKERS = ("agent", "borrower", "system")
KINDS = ("speech", "action", "transfer", "hangup")

#: Action vocabulary the rules understand.  Anything else is accepted and
#: ignored, so a new action type never breaks ingestion.
ACTIONS = (
    "recording_notice",
    "ai_disclosure",
    "pii_requested",
    "payment_requested",
    "payment_captured",
    "commitment_accepted",
    "consent_captured",
    "optout_acknowledged",
    "hardship_flag",
    "escalated",
    "disclosure_skipped",
)


class EventError(ValueError):
    """Raised for a structurally invalid transcript event."""


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        raise EventError(f"ts must be an ISO string or epoch number, got {value!r}")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise EventError(f"invalid timestamp {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


@dataclass(frozen=True, slots=True)
class CallEvent:
    call_id: str
    seq: int
    ts: float
    speaker: str
    kind: str
    text: str = ""
    action: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.call_id:
            raise EventError("call_id must be non-empty")
        if self.seq < 0:
            raise EventError(f"{self.call_id}: seq must be >= 0")
        if self.speaker not in SPEAKERS:
            raise EventError(f"{self.call_id}: unknown speaker {self.speaker!r}")
        if self.kind not in KINDS:
            raise EventError(f"{self.call_id}: unknown kind {self.kind!r}")
        if self.kind == "action" and not self.action:
            raise EventError(f"{self.call_id}: action event without action name")

    @property
    def is_agent_speech(self) -> bool:
        return self.kind == "speech" and self.speaker == "agent"

    @property
    def is_borrower_speech(self) -> bool:
        return self.kind == "speech" and self.speaker == "borrower"

    def key(self) -> tuple[str, int]:
        return (self.call_id, self.seq)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CallEvent":
        try:
            call_id = raw["call_id"]
            seq = int(raw["seq"])
            ts = _parse_timestamp(raw.get("ts", 0))
            speaker = raw["speaker"]
            kind = raw["kind"]
        except KeyError as exc:
            raise EventError(f"event missing required field {exc.args[0]!r}") from exc
        return cls(
            call_id=call_id,
            seq=seq,
            ts=ts,
            speaker=speaker,
            kind=kind,
            text=raw.get("text") or "",
            action=raw.get("action"),
            meta=raw.get("meta") or {},
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "call_id": self.call_id,
            "seq": self.seq,
            "ts": datetime.fromtimestamp(self.ts, tz=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "speaker": self.speaker,
            "kind": self.kind,
        }
        if self.text:
            payload["text"] = self.text
        if self.action:
            payload["action"] = self.action
        if self.meta:
            payload["meta"] = dict(self.meta)
        return payload


def iter_jsonl(path: str | Path) -> Iterator[CallEvent]:
    """Stream events from a JSONL file without loading it whole."""
    with Path(path).open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield CallEvent.from_dict(json.loads(line))
            except (json.JSONDecodeError, EventError) as exc:
                raise EventError(f"{path}:{lineno}: {exc}") from exc


def parse_jsonl(lines: Iterable[str]) -> list[CallEvent]:
    return [CallEvent.from_dict(json.loads(line)) for line in lines if line.strip()]
