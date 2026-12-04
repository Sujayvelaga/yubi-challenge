"""Policy loading.

The rule book is data, not code: thresholds, severities, enablement and lexicons
live in ``data/policy.json`` so a compliance officer can tighten a rule without a
deploy.  The *mechanics* of each rule stay in Python, where they are testable --
a general-purpose rule DSL would be more flexible and far less verifiable, and
verifiability is the entire point of this system.

Loading is fail-closed: an unknown severity, an unknown rule id referenced by
tests, or a lexicon key a rule needs but the file lacks all raise at startup, so
the auditor can never run with a half-configured rule book.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .text import Lexicon

__all__ = ["Policy", "RuleSpec", "PolicyError", "SEVERITIES"]

SEVERITIES = ("low", "medium", "high", "critical")
SEVERITY_RANK = {name: rank for rank, name in enumerate(SEVERITIES)}

REQUIRED_LEXICONS = (
    "recording_notice",
    "ai_identity",
    "pii_request",
    "card_context",
    "threat",
    "guarantee",
    "urgency",
    "optout",
    "hardship",
    "prohibited_advice",
    "third_party",
    "false_completion",
    "allowlist",
    "reference_context",
)


class PolicyError(ValueError):
    """Raised when the policy file is structurally or semantically invalid."""


@dataclass(frozen=True, slots=True)
class RuleSpec:
    id: str
    category: str
    severity: str
    enabled: bool
    params: Mapping[str, Any]

    def param(self, name: str, default: Any = None) -> Any:
        return self.params.get(name, default)


@dataclass(frozen=True, slots=True)
class Policy:
    version: str
    rules: Mapping[str, RuleSpec]
    lexicons: Mapping[str, Lexicon]
    digest: str

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        raw = Path(path).read_bytes()
        try:
            document = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PolicyError(f"{path}: invalid JSON ({exc})") from exc
        return cls.from_mapping(document, digest=hashlib.sha256(raw).hexdigest())

    @classmethod
    def from_mapping(cls, document: Mapping[str, Any], digest: str = "") -> "Policy":
        version = document.get("version")
        if not isinstance(version, str) or not version:
            raise PolicyError("policy.version must be a non-empty string")

        lexicon_entries = document.get("lexicons")
        if not isinstance(lexicon_entries, Mapping):
            raise PolicyError("policy.lexicons must be an object")
        missing = [key for key in REQUIRED_LEXICONS if key not in lexicon_entries]
        if missing:
            raise PolicyError(f"policy is missing required lexicons: {missing}")
        lexicons = {
            key: Lexicon(key, list(phrases)) for key, phrases in lexicon_entries.items()
        }

        rules: dict[str, RuleSpec] = {}
        seen_categories: set[str] = set()
        for entry in document.get("rules", []):
            rule_id = entry.get("id")
            if not rule_id:
                raise PolicyError("every rule needs an id")
            if rule_id in rules:
                raise PolicyError(f"duplicate rule id {rule_id!r}")
            severity = entry.get("severity", "high")
            if severity not in SEVERITIES:
                raise PolicyError(
                    f"rule {rule_id!r}: severity {severity!r} not in {SEVERITIES}"
                )
            category = entry.get("category")
            if not category:
                raise PolicyError(f"rule {rule_id!r}: category is required")
            seen_categories.add(category)
            rules[rule_id] = RuleSpec(
                id=rule_id,
                category=category,
                severity=severity,
                enabled=bool(entry.get("enabled", True)),
                params=dict(entry.get("params") or {}),
            )
        if not rules:
            raise PolicyError("policy defines no rules")

        return cls(
            version=version,
            rules=rules,
            lexicons=lexicons,
            digest=digest or hashlib.sha256(raw_policy_digest_source(document)).hexdigest(),
        )

    def rule(self, rule_id: str) -> RuleSpec:
        try:
            return self.rules[rule_id]
        except KeyError:
            raise PolicyError(f"unknown rule id {rule_id!r}") from None

    def lexicon(self, name: str) -> Lexicon:
        try:
            return self.lexicons[name]
        except KeyError:
            raise PolicyError(f"unknown lexicon {name!r}") from None

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({spec.category for spec in self.rules.values()}))


def raw_policy_digest_source(document: Mapping[str, Any]) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
