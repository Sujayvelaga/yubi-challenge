"""Engine plumbing and metric arithmetic."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _support

from voiceaudit import ENGINE_VERSION
from voiceaudit.corpus import generate, write_corpus
from voiceaudit.engine import AuditEngine
from voiceaudit.events import CallEvent
from voiceaudit.metrics import evaluate, percentile
from voiceaudit.monitor import CallMonitor
from voiceaudit.verdict import Evidence, Finding, build_verdict

POLICY = _support.load_policy()


class MonitorTests(unittest.TestCase):
    def test_duplicate_event_is_ignored(self):
        monitor = CallMonitor("C1", POLICY, ENGINE_VERSION)
        event = CallEvent("C1", 0, 0.0, "agent", "speech", "hello")
        self.assertTrue(monitor.ingest(event))
        self.assertFalse(monitor.ingest(event))
        self.assertEqual(monitor.event_count, 1)
        self.assertEqual(monitor.duplicates, 1)

    def test_cannot_ingest_after_finalise(self):
        monitor = CallMonitor("C1", POLICY, ENGINE_VERSION)
        monitor.ingest(CallEvent("C1", 0, 0.0, "agent", "speech", "hello"))
        monitor.finalize()
        with self.assertRaises(RuntimeError):
            monitor.ingest(CallEvent("C1", 1, 1.0, "agent", "speech", "again"))

    def test_finalise_is_idempotent(self):
        monitor = CallMonitor("C1", POLICY, ENGINE_VERSION)
        monitor.ingest(CallEvent("C1", 0, 0.0, "agent", "speech", "hello"))
        self.assertIs(monitor.finalize(), monitor.finalize())

    def test_foreign_call_id_rejected(self):
        monitor = CallMonitor("C1", POLICY, ENGINE_VERSION)
        with self.assertRaises(ValueError):
            monitor.ingest(CallEvent("C2", 0, 0.0, "agent", "speech", "hello"))


class EngineTests(unittest.TestCase):
    def test_worker_count_does_not_change_output(self):
        records = generate(40)
        groups = [r.events for r in records]
        one = AuditEngine(POLICY, ENGINE_VERSION, workers=1).audit_groups(groups)
        four = AuditEngine(POLICY, ENGINE_VERSION, workers=4).audit_groups(groups)
        self.assertEqual(
            {v.call_id: v.digest for v in one.verdicts},
            {v.call_id: v.digest for v in four.verdicts},
        )

    def test_output_is_sorted_by_call_id(self):
        run = AuditEngine(POLICY, ENGINE_VERSION).audit_groups(
            [r.events for r in generate(20)]
        )
        ids = [v.call_id for v in run.verdicts]
        self.assertEqual(ids, sorted(ids))

    def test_incomplete_call_is_counted_not_dropped(self):
        events = [e for e in generate(3)[0].events if e.kind != "hangup"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            path.write_text(
                "\n".join(
                    __import__("json").dumps(e.to_dict(), separators=(",", ":"))
                    for e in events
                )
                + "\n",
                encoding="utf-8",
            )
            run = AuditEngine(POLICY, ENGINE_VERSION).audit_file(path)
        self.assertEqual(run.incomplete_calls, 1)
        self.assertEqual(run.calls, 1)

    def test_rejects_zero_workers(self):
        with self.assertRaises(ValueError):
            AuditEngine(POLICY, ENGINE_VERSION, workers=0)


class MetricTests(unittest.TestCase):
    def _verdict(self, call_id, rule_ids):
        findings = [
            Finding(rid, "cat", "high", "msg", (Evidence(0, "agent", "quote"),))
            for rid in rule_ids
        ]
        return build_verdict(call_id, "v", "e", 3, findings)

    def test_perfect_classification(self):
        verdicts = [self._verdict("A", ["r1"]), self._verdict("B", [])]
        labels = {"A": frozenset({"r1"}), "B": frozenset()}
        report = evaluate(verdicts, labels)
        self.assertEqual((report.tp, report.fp, report.fn, report.tn), (1, 0, 0, 1))
        self.assertEqual(report.precision, 1.0)
        self.assertEqual(report.recall, 1.0)

    def test_missed_violation_lowers_recall(self):
        verdicts = [self._verdict("A", []), self._verdict("B", [])]
        labels = {"A": frozenset({"r1"}), "B": frozenset()}
        report = evaluate(verdicts, labels)
        self.assertEqual(report.fn, 1)
        self.assertEqual(report.recall, 0.0)

    def test_false_alarm_counted(self):
        verdicts = [self._verdict("A", ["r1"])]
        labels = {"A": frozenset()}
        report = evaluate(verdicts, labels)
        self.assertEqual(report.fp, 1)
        self.assertEqual(report.precision, 0.0)
        self.assertAlmostEqual(report.false_alarms_per_1000, 1000.0)

    def test_unlabelled_calls_are_skipped(self):
        verdicts = [self._verdict("A", ["r1"]), self._verdict("Z", ["r9"])]
        report = evaluate(verdicts, {"A": frozenset({"r1"})})
        self.assertEqual(report.calls, 1)

    def test_percentile_nearest_rank(self):
        values = [float(i) for i in range(1, 101)]
        self.assertEqual(percentile(values, 0.50), 50.0)
        self.assertEqual(percentile(values, 0.99), 99.0)
        self.assertEqual(percentile(values, 1.0), 100.0)
        self.assertEqual(percentile([], 0.5), 0.0)

    def test_digest_changes_with_content(self):
        a = self._verdict("A", ["r1"])
        b = self._verdict("A", ["r2"])
        self.assertNotEqual(a.digest, b.digest)

    def test_finding_without_evidence_is_refused(self):
        with self.assertRaises(ValueError):
            Finding("r", "c", "high", "m", ())


if __name__ == "__main__":
    unittest.main()
