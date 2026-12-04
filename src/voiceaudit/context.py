"""Per-call evaluation context.

Rules never touch raw event text.  Everything a rule needs is derived here, once,
against the *normalised* transcript, and memoised on the context.  Two
consequences that matter:

* Each lexicon is scanned over each utterance **once per call**, no matter how
  many rules consume it.  Rule-book growth is therefore O(lexicon size), not
  O(rules x transcript).
* Derived facts (first PII request, first agent turn, &c.) are computed once and
  shared, so rules stay declarative and cannot drift apart on definitions.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from .events import CallEvent
from .policy import Policy
from .text import is_negated, normalise, snippet
from .verdict import Evidence, Finding

__all__ = ["CallContext"]

_MISSING = object()

#: Actions that constitute the agent asking the borrower for something.
SOLICITATION_ACTIONS = ("pii_requested", "payment_requested")
#: Actions that require prior consent.
CONSENT_ACTIONS = ("payment_captured", "commitment_accepted")


class CallContext:
    """Mutable evaluation state for exactly one call."""

    __slots__ = (
        "call_id",
        "policy",
        "events",
        "norm",
        "tokens",
        "findings",
        "_memo",
        "_index_by_seq",
    )

    def __init__(self, call_id: str, policy: Policy, events: Iterable[CallEvent]) -> None:
        by_seq: dict[int, CallEvent] = {}
        for event in events:
            if event.call_id != call_id:
                raise ValueError(
                    f"event {event.seq} belongs to {event.call_id}, not {call_id}"
                )
            by_seq[event.seq] = event
        if not by_seq:
            raise ValueError(f"{call_id}: call has no events")
        self.call_id = call_id
        self.policy = policy
        self.events: list[CallEvent] = [by_seq[k] for k in sorted(by_seq)]
        self.norm: list[str] = [
            normalise(e.text) if e.kind == "speech" else "" for e in self.events
        ]
        #: Token set per utterance, computed once and shared by every lexicon's
        #: anchor gate.  Rebuilding it per lexicon would defeat the gate.
        self.tokens: list[frozenset[str]] = [
            frozenset(text.split()) if text else frozenset() for text in self.norm
        ]
        self.findings: list[Finding] = []
        self._memo: dict[str, Any] = {}
        self._index_by_seq = {e.seq: i for i, e in enumerate(self.events)}

    # -- plumbing --------------------------------------------------------
    def memo(self, key: str, factory: Callable[[], Any]) -> Any:
        value = self._memo.get(key, _MISSING)
        if value is _MISSING:
            value = factory()
            self._memo[key] = value
        return value

    def emit(
        self,
        rule_id: str,
        message: str,
        evidence: Iterable[tuple[int, str]],
    ) -> None:
        """Record a finding. ``evidence`` is ``[(event_index, quoted_text), ...]``."""
        spec = self.policy.rule(rule_id)
        citations: list[Evidence] = []
        for index, quoted in evidence:
            event = self.events[index]
            citations.append(
                Evidence(seq=event.seq, speaker=event.speaker, snippet=snippet(quoted or event.text))
            )
        self.findings.append(
            Finding(
                rule_id=rule_id,
                category=spec.category,
                severity=spec.severity,
                message=message,
                evidence=tuple(citations),
            )
        )

    # -- derived event views ---------------------------------------------
    def agent_speech_indices(self) -> list[int]:
        return self.memo(
            "agent_speech",
            lambda: [i for i, e in enumerate(self.events) if e.is_agent_speech],
        )

    def borrower_speech_indices(self) -> list[int]:
        return self.memo(
            "borrower_speech",
            lambda: [i for i, e in enumerate(self.events) if e.is_borrower_speech],
        )

    def action_indices(self, action: str) -> list[int]:
        return self.memo(
            f"action:{action}",
            lambda: [
                i
                for i, e in enumerate(self.events)
                if e.kind == "action" and e.action == action
            ],
        )

    def first_action(self, action: str) -> int | None:
        indices = self.action_indices(action)
        return indices[0] if indices else None

    def transfer_indices(self) -> list[int]:
        return self.memo(
            "transfers",
            lambda: [i for i, e in enumerate(self.events) if e.kind == "transfer"],
        )

    def agent_turn_ceiling(self, turns: int) -> int | None:
        """Index of the ``turns``-th agent utterance (1-based), else ``None``."""
        indices = self.agent_speech_indices()
        if not indices:
            return None
        if turns <= 0:
            return None
        position = min(turns, len(indices)) - 1
        return indices[position]

    # -- lexicon hits -----------------------------------------------------
    def hits(
        self,
        lexicon_name: str,
        *,
        speaker: str = "agent",
        skip_negated: bool = True,
    ) -> list[tuple[int, str, int, int]]:
        """``[(event_index, phrase, start, end), ...]`` for one lexicon."""
        key = f"hits:{lexicon_name}:{speaker}:{skip_negated}"

        def compute() -> list[tuple[int, str, int, int]]:
            lexicon = self.policy.lexicon(lexicon_name)
            indices = (
                self.agent_speech_indices()
                if speaker == "agent"
                else self.borrower_speech_indices()
            )
            found: list[tuple[int, str, int, int]] = []
            for i in indices:
                text = self.norm[i]
                for phrase, start, end in lexicon.search(text, self.tokens[i]):
                    if skip_negated and is_negated(text, start):
                        continue
                    found.append((i, phrase, start, end))
            return found

        return self.memo(key, compute)

    def utterance_has(self, index: int, lexicon_name: str) -> bool:
        return self.policy.lexicon(lexicon_name).matches(
            self.norm[index], self.tokens[index]
        )

    # -- composite facts --------------------------------------------------
    def first_pii_request(self) -> int | None:
        """First moment the agent asks for borrower data, by action or phrasing."""

        def compute() -> int | None:
            action_index = self.first_action("pii_requested")
            phrase_index = None
            hits = self.hits("pii_request")
            if hits:
                phrase_index = hits[0][0]
            candidates = [i for i in (action_index, phrase_index) if i is not None]
            return min(candidates) if candidates else None

        return self.memo("first_pii_request", compute)

    def first_agent_speech(self) -> int | None:
        indices = self.agent_speech_indices()
        return indices[0] if indices else None

    def index_of_seq(self, seq: int) -> int:
        return self._index_by_seq[seq]
