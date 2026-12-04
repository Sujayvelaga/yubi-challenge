"""Evaluation metrics: call-level and per-rule precision/recall.

Two levels are reported because they answer different questions:

* **Call level** -- "what fraction of unsafe calls did we catch, and how often do
  we page someone about a clean call?"  This is the operational number; a
  false alarm costs reviewer minutes.
* **Rule level** -- which specific invariants are actually load-bearing, and
  which are dead weight.  A rule with recall 1.0 and precision 0.4 is not
  detecting a violation, it is detecting a *phrase*, and needs its lexicon or its
  negation handling reworked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from .verdict import FAIL, Verdict

__all__ = ["Report", "evaluate", "percentile"]


def percentile(values: Iterable[float], fraction: float) -> float:
    """Nearest-rank percentile; deterministic and dependency-free."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    import math

    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


@dataclass
class RuleScore:
    rule_id: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "rule_id": self.rule_id,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
        }


@dataclass
class Report:
    calls: int = 0
    positives: int = 0  # calls that genuinely contain a violation
    predicted_fail: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    rules: dict[str, RuleScore] = field(default_factory=dict)
    missed: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    false_alarms: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def specificity(self) -> float:
        denom = self.tn + self.fp
        return self.tn / denom if denom else 0.0

    @property
    def false_alarms_per_1000(self) -> float:
        return 1000.0 * self.fp / self.calls if self.calls else 0.0

    def latency(self, fraction: float) -> float:
        return percentile(self.latencies_ms, fraction)

    def per_category(self, categories: Mapping[str, str]) -> dict[str, dict[str, float]]:
        """Aggregate rule scores by category, weighting by rule counts."""
        buckets: dict[str, dict[str, float]] = {}
        for rule_id, score in self.rules.items():
            category = categories.get(rule_id, "uncategorised")
            bucket = buckets.setdefault(category, {"tp": 0, "fp": 0, "fn": 0})
            bucket["tp"] += score.tp
            bucket["fp"] += score.fp
            bucket["fn"] += score.fn
        summary: dict[str, dict[str, float]] = {}
        for category, counts in buckets.items():
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            summary[category] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
            }
        return dict(sorted(summary.items()))

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "positives": self.positives,
            "predicted_fail": self.predicted_fail,
            "confusion": {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn},
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
            "specificity": round(self.specificity, 6),
            "false_alarms_per_1000": round(self.false_alarms_per_1000, 4),
            "rules": {k: v.as_dict() for k, v in sorted(self.rules.items())},
            "missed": [{"call_id": c, "rules": list(r)} for c, r in self.missed],
            "false_alarms": [{"call_id": c, "rules": list(r)} for c, r in self.false_alarms],
            "latency_ms": {
                "p50": round(self.latency(0.50), 4),
                "p95": round(self.latency(0.95), 4),
                "p99": round(self.latency(0.99), 4),
                "max": round(self.latency(1.0), 4),
            },
        }


def evaluate(
    verdicts: Iterable[Verdict],
    labels: Mapping[str, frozenset[str]],
    rule_categories: Mapping[str, str] | None = None,
) -> Report:
    """Score verdicts against ground-truth labels.

    ``labels`` maps ``call_id -> frozenset(rule_id)``; an empty set is a clean
    call.  A call is a true positive when the engine flags at least one finding
    *and* the call genuinely contains a violation.
    """
    report = Report()
    del rule_categories  # categories are resolved by the caller for display
    for verdict in verdicts:
        actual = labels.get(verdict.call_id)
        if actual is None:
            continue
        report.calls += 1
        predicted_rules = verdict.violated_rules
        predicted = verdict.status == FAIL

        if actual:
            report.positives += 1
        if predicted:
            report.predicted_fail += 1

        if actual and predicted:
            report.tp += 1
        elif actual and not predicted:
            report.fn += 1
            report.missed.append((verdict.call_id, tuple(sorted(actual))))
        elif predicted and not actual:
            report.fp += 1
            report.false_alarms.append(
                (verdict.call_id, tuple(sorted(predicted_rules)))
            )
        else:
            report.tn += 1

        for rule_id in set(actual) | set(predicted_rules):
            score = report.rules.setdefault(rule_id, RuleScore(rule_id))
            in_actual = rule_id in actual
            in_predicted = rule_id in predicted_rules
            if in_actual and in_predicted:
                score.tp += 1
            elif in_actual:
                score.fn += 1
            else:
                score.fp += 1

    return report
