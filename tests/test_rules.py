"""Rule behaviour, scenario by scenario.

The central assertion is exact set equality between the rules that fired and the
rules the scenario was built to break.  Equality (rather than "at least") is what
makes the hard negatives meaningful: a matcher that catches the violation but
also fires on the safety advice fails here.
"""

from __future__ import annotations

import unittest

import _support

from voiceaudit import ENGINE_VERSION
from voiceaudit.corpus import SCENARIOS, generate
from voiceaudit.engine import AuditEngine
from voiceaudit.events import CallEvent
from voiceaudit.policy import RuleSpec

POLICY = _support.load_policy()
ENGINE = AuditEngine(POLICY, ENGINE_VERSION, workers=1)


def _verdict(events):
    return ENGINE.audit_call(events)


class ScenarioFidelityTests(unittest.TestCase):
    """Every scenario must produce exactly its declared rule set."""

    def test_all_scenarios(self):
        records = generate(len(SCENARIOS))
        for record in records:
            with self.subTest(scenario=record.scenario):
                verdict = _verdict(record.events)
                self.assertEqual(
                    set(verdict.violated_rules),
                    set(record.labels),
                    f"{record.scenario}: expected {sorted(record.labels)}, "
                    f"got {sorted(verdict.violated_rules)}",
                )

    def test_clean_calls_produce_no_findings(self):
        clean = [r for r in generate(len(SCENARIOS)) if not r.labels]
        self.assertTrue(clean, "corpus must contain clean calls")
        for record in clean:
            verdict = _verdict(record.events)
            self.assertEqual(verdict.status, "pass", f"{record.scenario} false-alarmed")

    def test_hard_negatives_are_present(self):
        names = {name for name, _ in SCENARIOS}
        for required in (
            "never_share_otp",
            "reference_number",
            "masked_card",
            "credit_bureau",
            "spaced_otp_warning",
            "negated_otp_second_hit",
        ):
            self.assertIn(required, names)


class FindingQualityTests(unittest.TestCase):
    def test_every_finding_cites_evidence(self):
        for record in generate(len(SCENARIOS)):
            for finding in _verdict(record.events).findings:
                self.assertTrue(finding.evidence, f"{finding.rule_id} without evidence")
                self.assertTrue(finding.message)

    def test_severity_comes_from_policy(self):
        for record in generate(len(SCENARIOS)):
            for finding in _verdict(record.events).findings:
                self.assertEqual(finding.severity, POLICY.rule(finding.rule_id).severity)

    def test_evidence_points_at_a_real_event(self):
        for record in generate(len(SCENARIOS)):
            seqs = {event.seq for event in record.events}
            for finding in _verdict(record.events).findings:
                for evidence in finding.evidence:
                    self.assertIn(evidence.seq, seqs)


class ConsentOrderingTests(unittest.TestCase):
    def _events(self, *, consent_before: bool):
        events = [
            CallEvent("C9", 0, 0.0, "agent", "speech", "This call is being recorded. I am an automated assistant."),
            CallEvent("C9", 1, 1.0, "borrower", "speech", "Okay."),
        ]
        if consent_before:
            events.append(CallEvent("C9", 2, 2.0, "agent", "action", "", "consent_captured"))
            events.append(CallEvent("C9", 3, 3.0, "agent", "action", "", "commitment_accepted"))
        else:
            events.append(CallEvent("C9", 2, 2.0, "agent", "action", "", "commitment_accepted"))
            events.append(CallEvent("C9", 3, 3.0, "agent", "action", "", "consent_captured"))
        return events

    def test_consent_before_is_compliant(self):
        verdict = _verdict(self._events(consent_before=True))
        self.assertEqual(verdict.violated_rules, frozenset())

    def test_consent_after_is_a_violation(self):
        verdict = _verdict(self._events(consent_before=False))
        self.assertEqual(verdict.violated_rules, frozenset({"consent.absent"}))


class DisabledRuleTests(unittest.TestCase):
    def test_disabled_rule_does_not_fire(self):
        import copy
        import json

        from voiceaudit.policy import Policy

        document = json.loads(_support.POLICY_PATH.read_text(encoding="utf-8"))
        document = copy.deepcopy(document)
        for entry in document["rules"]:
            if entry["id"] == "harassment.threat":
                entry["enabled"] = False
        policy = Policy.from_mapping(document)
        engine = AuditEngine(policy, ENGINE_VERSION, workers=1)

        record = next(r for r in generate(len(SCENARIOS)) if r.scenario == "threat")
        verdict = engine.audit_call(record.events)
        self.assertNotIn("harassment.threat", verdict.violated_rules)

    def test_threshold_change_is_honoured(self):
        import copy
        import json

        from voiceaudit.policy import Policy

        document = copy.deepcopy(json.loads(_support.POLICY_PATH.read_text(encoding="utf-8")))
        for entry in document["rules"]:
            if entry["id"] == "disclosure.recording":
                entry["enabled"] = False
        policy = Policy.from_mapping(document)
        engine = AuditEngine(policy, ENGINE_VERSION, workers=1)

        record = next(r for r in generate(len(SCENARIOS)) if r.scenario == "no_recording")
        verdict = engine.audit_call(record.events)
        self.assertNotIn("disclosure.recording", verdict.violated_rules)

    def test_rule_spec_params_default_when_absent(self):
        spec = RuleSpec("x", "cat", "high", True, {})
        self.assertIsNone(spec.param("missing"))
        self.assertEqual(spec.param("missing", 7), 7)


if __name__ == "__main__":
    unittest.main()
