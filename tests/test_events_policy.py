"""Event schema and policy loading are fail-closed."""

from __future__ import annotations

import copy
import json
import unittest

import _support
from _support import POLICY_PATH, load_policy

from voiceaudit.events import CallEvent, EventError
from voiceaudit.policy import Policy, PolicyError, SEVERITIES


class EventTests(unittest.TestCase):
    def test_round_trip(self):
        event = CallEvent("C1", 3, 0.0, "agent", "speech", "hello")
        self.assertEqual(CallEvent.from_dict(event.to_dict()).to_dict(), event.to_dict())

    def test_rejects_unknown_kind(self):
        with self.assertRaises(EventError):
            CallEvent("C1", 0, 0.0, "agent", "telepathy")

    def test_rejects_unknown_speaker(self):
        with self.assertRaises(EventError):
            CallEvent("C1", 0, 0.0, "supervisor", "speech")

    def test_rejects_negative_sequence(self):
        with self.assertRaises(EventError):
            CallEvent("C1", -1, 0.0, "agent", "speech")

    def test_action_event_requires_action_name(self):
        with self.assertRaises(EventError):
            CallEvent("C1", 0, 0.0, "agent", "action")

    def test_missing_required_field_is_an_error(self):
        with self.assertRaises(EventError):
            CallEvent.from_dict({"call_id": "C1", "seq": 0})

    def test_iso_timestamp_parsed(self):
        event = CallEvent.from_dict(
            {
                "call_id": "C1",
                "seq": 0,
                "ts": "2026-11-24T04:00:00Z",
                "speaker": "agent",
                "kind": "speech",
                "text": "hi",
            }
        )
        self.assertGreater(event.ts, 0)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(POLICY_PATH.read_text(encoding="utf-8"))

    def test_loads_and_digests_stably(self):
        first = load_policy()
        second = load_policy()
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(len(first.digest), 64)
        self.assertTrue(first.rules)

    def test_every_rule_has_an_implementation(self):
        from voiceaudit.rules import RULES

        policy = load_policy()
        missing = set(policy.rules) - set(RULES)
        self.assertEqual(missing, set(), f"rules configured but not implemented: {missing}")
        orphaned = set(RULES) - set(policy.rules)
        self.assertEqual(orphaned, set(), f"rules implemented but not configured: {orphaned}")

    def test_unknown_severity_rejected(self):
        document = copy.deepcopy(self.document)
        document["rules"][0]["severity"] = "severe"
        with self.assertRaises(PolicyError):
            Policy.from_mapping(document)

    def test_missing_lexicon_rejected(self):
        document = copy.deepcopy(self.document)
        del document["lexicons"]["threat"]
        with self.assertRaises(PolicyError):
            Policy.from_mapping(document)

    def test_duplicate_rule_id_rejected(self):
        document = copy.deepcopy(self.document)
        document["rules"].append(copy.deepcopy(document["rules"][0]))
        with self.assertRaises(PolicyError):
            Policy.from_mapping(document)

    def test_rule_without_category_rejected(self):
        document = copy.deepcopy(self.document)
        del document["rules"][0]["category"]
        with self.assertRaises(PolicyError):
            Policy.from_mapping(document)

    def test_all_severities_known(self):
        for spec in load_policy().rules.values():
            self.assertIn(spec.severity, SEVERITIES)


if __name__ == "__main__":
    unittest.main()
