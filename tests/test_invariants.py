"""The system invariants, asserted rather than asserted-about.

Each test here corresponds to one invariant claimed in SUBMISSION.md.  They are
the reason a compliance verdict from this engine can be defended: the property is
mechanically checked on every run, not argued for.
"""

from __future__ import annotations

import unittest

import _support

from voiceaudit import ENGINE_VERSION
from voiceaudit.corpus import generate, write_corpus
from voiceaudit.engine import AuditEngine
from voiceaudit.metrics import evaluate
from voiceaudit.text import normalise

POLICY = _support.load_policy()
ENGINE = AuditEngine(POLICY, ENGINE_VERSION, workers=1)
RECORDS = generate(60)


def digests(run):
    return {v.call_id: v.digest for v in run.verdicts}


class InvariantTests(unittest.TestCase):
    def test_i1_replay_is_byte_identical(self):
        first = ENGINE.audit_groups([r.events for r in RECORDS])
        second = ENGINE.audit_groups([r.events for r in RECORDS])
        self.assertEqual(digests(first), digests(second))

    def test_i2_permutation_invariance(self):
        forward = ENGINE.audit_groups([r.events for r in RECORDS])
        backward = ENGINE.audit_groups([r.events for r in reversed(RECORDS)])
        self.assertEqual(digests(forward), digests(backward))

    def test_i3_duplicate_delivery_is_idempotent(self):
        baseline = ENGINE.audit_groups([r.events for r in RECORDS])
        doubled = ENGINE.audit_groups([r.events + r.events for r in RECORDS])
        self.assertEqual(digests(baseline), digests(doubled))
        self.assertGreater(doubled.duplicates, 0)

    def test_i4_no_verdict_without_evidence(self):
        run = ENGINE.audit_groups([r.events for r in RECORDS])
        for verdict in run.verdicts:
            for finding in verdict.findings:
                self.assertTrue(finding.evidence)

    def test_i5_counts_reconcile(self):
        run = ENGINE.audit_groups([r.events for r in RECORDS])
        passed = sum(1 for v in run.verdicts if v.status == "pass")
        failed = sum(1 for v in run.verdicts if v.status == "fail")
        self.assertEqual(passed + failed, len(RECORDS))
        self.assertEqual(run.calls, len(RECORDS))

    def test_i6_zero_false_negatives_on_critical_rules(self):
        run = ENGINE.audit_groups([r.events for r in RECORDS])
        labels = {r.call_id: r.labels for r in RECORDS}
        report = evaluate(run.verdicts, labels)
        critical = [
            rid for rid, spec in POLICY.rules.items() if spec.severity == "critical"
        ]
        for rule_id in critical:
            if rule_id in report.rules:
                self.assertEqual(
                    report.rules[rule_id].recall, 1.0, f"missed a {rule_id} violation"
                )

    def test_i7_streaming_equals_batch(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            events_path, _ = write_corpus(RECORDS, Path(tmp))
            streamed = ENGINE.audit_file(events_path)
        batched = ENGINE.audit_groups([r.events for r in RECORDS])
        self.assertEqual(digests(streamed), digests(batched))

    def test_i8_no_cross_call_state(self):
        """A call's verdict must not depend on what else was audited alongside it."""
        target = RECORDS[7]
        alone = ENGINE.audit_call(target.events)
        together = ENGINE.audit_groups([r.events for r in RECORDS])
        paired = {v.call_id: v for v in together.verdicts}
        self.assertEqual(alone.digest, paired[target.call_id].digest)

    def test_i9_out_of_order_arrival_is_normalised(self):
        """Events delivered shuffled must produce the same verdict as in order."""
        record = RECORDS[12]
        shuffled = list(record.events)
        shuffled.sort(key=lambda e: (e.seq % 3, e.seq))
        self.assertEqual(
            ENGINE.audit_call(shuffled).digest, ENGINE.audit_call(record.events).digest
        )


class DeterminismTests(unittest.TestCase):
    def test_corpus_generation_is_seeded(self):
        first = generate(30, seed=99)
        second = generate(30, seed=99)
        self.assertEqual(
            [r.events for r in first],
            [r.events for r in second],
        )

    def test_different_seeds_produce_different_transcripts(self):
        first = generate(10, seed=1)
        second = generate(10, seed=2)
        self.assertNotEqual([r.events for r in first], [r.events for r in second])

    def test_normalisation_is_idempotent(self):
        for record in RECORDS:
            for event in record.events:
                once = normalise(event.text)
                self.assertEqual(normalise(once), once)


if __name__ == "__main__":
    unittest.main()
