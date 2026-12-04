"""Verdict and finding records.

A **finding** is a violation claim.  It is only ever constructed with at least one
:class:`Evidence` span, which is enforced here rather than by convention: an
audit verdict a human cannot trace back to the transcript is not admissible, so
the type refuses to exist without a citation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable

from .policy import SEVERITY_RANK

__all__ = ["Evidence", "Finding", "Verdict", "canonical_digest"]

PASS = "pass"
FAIL = "fail"


@dataclass(frozen=True, slots=True)
class Evidence:
    """A citation into the transcript."""

    seq: int
    speaker: str
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "speaker": self.speaker, "snippet": self.snippet}


@dataclass(frozen=True, slots=True)
class Finding:
    rule_id: str
    category: str
    severity: str
    message: str
    evidence: tuple[Evidence, ...]

    def __post_init__(self) -> None:
        if not self.evidence:
            raise ValueError(f"{self.rule_id}: a finding must cite evidence")
        if self.severity not in SEVERITY_RANK:
            raise ValueError(f"{self.rule_id}: unknown severity {self.severity!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity,
            "message": self.message,
            "evidence": [e.to_dict() for e in self.evidence],
        }


@dataclass(frozen=True, slots=True)
class Verdict:
    """The complete, replayable result of auditing one call."""

    call_id: str
    policy_version: str
    engine_version: str
    event_count: int
    status: str
    findings: tuple[Finding, ...]
    digest: str

    @property
    def violated_rules(self) -> frozenset[str]:
        return frozenset(f.rule_id for f in self.findings)

    @property
    def max_severity(self) -> str | None:
        if not self.findings:
            return None
        return max(
            (f.severity for f in self.findings), key=lambda s: SEVERITY_RANK[s]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "policy_version": self.policy_version,
            "engine_version": self.engine_version,
            "event_count": self.event_count,
            "status": self.status,
            "max_severity": self.max_severity,
            "findings": [f.to_dict() for f in self.findings],
            "digest": self.digest,
        }


def build_verdict(
    call_id: str,
    policy_version: str,
    engine_version: str,
    event_count: int,
    findings: Iterable[Finding],
) -> Verdict:
    """Assemble a verdict and seal it with a content digest.

    The digest covers everything except itself, so two runs that disagree by a
    single character in any finding produce different digests.  Determinism then
    becomes a one-line equality check rather than an assertion about behaviour.
    """
    ordered = tuple(
        sorted(
            findings,
            key=lambda f: (
                min(e.seq for e in f.evidence),
                f.rule_id,
                f.message,
            ),
        )
    )
    status = FAIL if ordered else PASS
    payload = {
        "call_id": call_id,
        "policy_version": policy_version,
        "engine_version": engine_version,
        "event_count": event_count,
        "status": status,
        "findings": [f.to_dict() for f in ordered],
    }
    return Verdict(
        call_id=call_id,
        policy_version=policy_version,
        engine_version=engine_version,
        event_count=event_count,
        status=status,
        findings=ordered,
        digest=canonical_digest(payload),
    )


def canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
