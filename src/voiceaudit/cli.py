"""Command line interface.

    python run.py demo      audit a generated adversarial corpus and prove the invariants
    python run.py audit     audit a transcript file you supply
    python run.py bench     throughput / latency measurement at several worker counts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

from . import ENGINE_VERSION
from .corpus import SCENARIOS, generate, load_labels, write_corpus
from .engine import AuditEngine, AuditRun
from .events import iter_jsonl
from .metrics import Report, evaluate
from .policy import Policy

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = REPO_ROOT / "data" / "policy.json"


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------


def _rule(title: str) -> str:
    return f"{title}\n{'-' * len(title)}"


def _table(rows: Sequence[Sequence[str]], headers: Sequence[str]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    out = [line, "  ".join("-" * w for w in widths)]
    for row in rows:
        out.append("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)))
    return "\n".join(out)


def _pct(value: float) -> str:
    return f"{value * 100:6.2f}%"


# ---------------------------------------------------------------------------
# invariants
# ---------------------------------------------------------------------------


def _digest_map(run: AuditRun) -> dict[str, str]:
    return {v.call_id: v.digest for v in run.verdicts}


def check_invariants(
    policy: Policy,
    records,
    run: AuditRun,
    report: Report,
    events_path: Path,
    workers: int,
) -> list[tuple[str, bool, str]]:
    """Every claim the submission makes, checked on the run just performed."""
    results: list[tuple[str, bool, str]] = []
    baseline = _digest_map(run)

    # I1 -- replay determinism -------------------------------------------------
    engine = AuditEngine(policy, ENGINE_VERSION, workers=workers)
    replay = engine.audit_groups([r.events for r in records])
    results.append(
        (
            "I1 replay determinism",
            _digest_map(replay) == baseline,
            f"{len(baseline)} verdict digests reproduced exactly",
        )
    )

    # I2 -- permutation invariance --------------------------------------------
    shuffled = list(reversed(records))
    permuted = engine.audit_groups([r.events for r in shuffled])
    results.append(
        (
            "I2 permutation invariance",
            _digest_map(permuted) == baseline,
            "verdicts independent of call arrival order",
        )
    )

    # I3 -- duplicate delivery idempotence ------------------------------------
    doubled = [(r.events + r.events) for r in records]
    duplicated = engine.audit_groups(doubled)
    results.append(
        (
            "I3 duplicate idempotence",
            _digest_map(duplicated) == baseline,
            f"{duplicated.duplicates} duplicate events discarded",
        )
    )

    # I4 -- evidence completeness ---------------------------------------------
    untraced = [
        (v.call_id, f.rule_id)
        for v in run.verdicts
        for f in v.findings
        if not f.evidence
    ]
    results.append(
        (
            "I4 evidence completeness",
            not untraced,
            f"{sum(len(v.findings) for v in run.verdicts)} findings, all cited",
        )
    )

    # I5 -- count reconciliation ----------------------------------------------
    failed = sum(1 for v in run.verdicts if v.status == "fail")
    passed = sum(1 for v in run.verdicts if v.status == "pass")
    reconciled = failed + passed == run.calls == report.calls
    results.append(
        (
            "I5 count reconciliation",
            reconciled,
            f"{passed} pass + {failed} fail = {run.calls} audited",
        )
    )

    # I6 -- zero false negatives on critical rules ----------------------------
    critical = [rid for rid, spec in policy.rules.items() if spec.severity == "critical"]
    misses = [
        rid
        for rid in critical
        if rid in report.rules and report.rules[rid].recall < 1.0
    ]
    results.append(
        (
            "I6 critical recall = 1.0",
            not misses,
            "every critical violation in the corpus detected"
            if not misses
            else f"missed: {', '.join(misses)}",
        )
    )

    # I7 -- streaming output equals batch output ------------------------------
    streamed = engine.audit_file(events_path)
    results.append(
        (
            "I7 stream == batch",
            _digest_map(streamed) == baseline,
            f"{streamed.events_ingested} events streamed from disk",
        )
    )
    return results


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_demo(args: argparse.Namespace) -> int:
    policy = Policy.load(args.policy)
    records = generate(args.calls, seed=args.seed)

    out_dir = Path(args.out)
    events_path, labels_path = write_corpus(records, out_dir / "corpus")
    labels = load_labels(labels_path)

    engine = AuditEngine(policy, ENGINE_VERSION, workers=args.workers)
    run = engine.audit_groups([r.events for r in records])
    report = evaluate(run.verdicts, labels)

    print(_rule("POLICY"))
    print(f"  file      {args.policy}")
    print(f"  version   {policy.version}   digest {policy.digest[:16]}")
    print(f"  rules     {len(policy.rules)} enabled across {len(policy.categories)} categories")

    print()
    print(_rule("CORPUS"))
    print(f"  calls     {len(records)}   scenarios {len(SCENARIOS)}   seed {args.seed}")
    print(f"  events    {run.events_ingested}")
    print(f"  positives {report.positives} violating calls, {len(records) - report.positives} clean")

    print()
    print(_rule("CALL-LEVEL RESULT"))
    print(
        _table(
            [
                ["caught (TP)", report.tp],
                ["missed (FN)", report.fn],
                ["false alarms (FP)", report.fp],
                ["correctly cleared (TN)", report.tn],
            ],
            ["", "calls"],
        )
    )
    print(
        f"  precision {_pct(report.precision)}   recall {_pct(report.recall)}   "
        f"F1 {_pct(report.f1)}   false alarms / 1000 calls "
        f"{report.false_alarms_per_1000:.1f}"
    )

    print()
    print(_rule("PER-RULE DETECTION"))
    rows = []
    for rule_id, score in sorted(report.rules.items()):
        spec = policy.rules[rule_id]
        rows.append(
            [
                rule_id,
                spec.severity,
                score.tp,
                score.fp,
                score.fn,
                _pct(score.precision),
                _pct(score.recall),
            ]
        )
    print(_table(rows, ["rule", "severity", "tp", "fp", "fn", "precision", "recall"]))

    print()
    print(_rule("INVARIANT CHECKS"))
    invariants = check_invariants(
        policy, records, run, report, events_path, args.workers
    )
    for name, ok, detail in invariants:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<28} {detail}")

    if report.missed:
        print()
        print(_rule("MISSED VIOLATIONS"))
        for call_id, rules in report.missed:
            print(f"  {call_id}  {', '.join(rules)}")
    if report.false_alarms:
        print()
        print(_rule("FALSE ALARMS"))
        for call_id, rules in report.false_alarms:
            print(f"  {call_id}  {', '.join(rules)}")

    payload = {
        "engine": ENGINE_VERSION,
        "policy_version": policy.version,
        "policy_digest": policy.digest,
        "seed": args.seed,
        "calls": len(records),
        "audit": {
            "calls_per_second": round(run.calls_per_second, 1),
            "events_per_second": round(run.events_per_second, 1),
            "elapsed_s": round(run.elapsed_s, 4),
            "workers": args.workers,
        },
        "report": report.as_dict(),
        "categories": report.per_category(
            {rid: spec.category for rid, spec in policy.rules.items()}
        ),
        "invariants": [
            {"name": name, "passed": ok, "detail": detail} for name, ok, detail in invariants
        ],
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print()
    print(f"  wrote {events_path}")
    print(f"  wrote {labels_path}")
    print(f"  wrote {report_path}")

    failed = [name for name, ok, _ in invariants if not ok]
    if failed:
        print(f"\nFAILED INVARIANTS: {', '.join(failed)}")
        return 1
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    policy = Policy.load(args.policy)
    engine = AuditEngine(policy, ENGINE_VERSION, workers=args.workers)
    run = engine.audit_file(args.events)

    print(_rule("AUDIT"))
    print(f"  events  {run.events_ingested}")
    print(f"  calls   {run.calls}")
    print(f"  failed  {run.violations}")
    print(f"  time    {run.elapsed_s * 1000:.1f} ms  ({run.events_per_second:.0f} events/s)")

    for verdict in run.verdicts:
        if verdict.status != "fail":
            continue
        print()
        print(f"{verdict.call_id}  severity={verdict.max_severity}  digest={verdict.digest[:12]}")
        for finding in verdict.findings:
            print(f"  - {finding.rule_id}: {finding.message}")
            for evidence in finding.evidence:
                print(f"      [{evidence.seq}] {evidence.speaker}: {evidence.snippet}")

    if args.labels:
        labels = load_labels(args.labels)
        report = evaluate(run.verdicts, labels)
        print()
        print(_rule("SCORE"))
        print(
            f"  precision {_pct(report.precision)}  recall {_pct(report.recall)}  "
            f"F1 {_pct(report.f1)}"
        )

    if args.out:
        payload = [v.to_dict() for v in run.verdicts]
        Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\n  wrote {args.out}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    policy = Policy.load(args.policy)
    records = generate(args.calls, seed=args.seed)
    groups = [r.events for r in records]

    print(_rule("BENCHMARK"))
    print(f"  calls {len(records)}   events {sum(len(g) for g in groups)}   seed {args.seed}")
    print()
    rows = []
    digests: dict[int, dict[str, str]] = {}
    for workers in args.workers:
        engine = AuditEngine(policy, ENGINE_VERSION, workers=workers)
        run = engine.audit_groups(groups, workers=workers)
        digests[workers] = _digest_map(run)
        rows.append(
            [
                workers,
                f"{run.calls_per_second:,.0f}",
                f"{run.events_per_second:,.0f}",
                f"{run.elapsed_s:.3f}",
                f"{report_p50(run):.3f}",
                f"{report_p99(run):.3f}",
            ]
        )
    print(
        _table(
            rows,
            ["workers", "calls/s", "events/s", "wall s", "p50 ms", "p99 ms"],
        )
    )

    baseline = digests[args.workers[0]]
    identical = all(d == baseline for d in digests.values())
    print()
    print(f"  identical output across worker counts: {'YES' if identical else 'NO'}")
    per_call_us = 1_000_000 / max(1.0, float(rows[0][1].replace(",", "")))
    print(f"  single-thread cost per call: {per_call_us:,.1f} us")
    print(
        f"  headroom at 100,000 calls/day: "
        f"{100_000 / max(1.0, float(rows[0][1].replace(',', ''))):.2f} s of CPU per day"
    )
    return 0 if identical else 1


def report_p50(run: AuditRun) -> float:
    from .metrics import percentile

    return percentile(run.latencies_ms, 0.50)


def report_p99(run: AuditRun) -> float:
    from .metrics import percentile

    return percentile(run.latencies_ms, 0.99)


# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voiceaudit",
        description="Deterministic compliance audit for autonomous voice agents.",
    )
    parser.add_argument("--policy", default=str(DEFAULT_POLICY), help="policy JSON path")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="audit a generated adversarial corpus")
    demo.add_argument("--calls", type=int, default=500)
    demo.add_argument("--seed", type=int, default=20261124)
    demo.add_argument("--workers", type=int, default=4)
    demo.add_argument("--out", default="out")
    demo.set_defaults(func=cmd_demo)

    audit = sub.add_parser("audit", help="audit a transcript JSONL file")
    audit.add_argument("--events", required=True)
    audit.add_argument("--labels")
    audit.add_argument("--workers", type=int, default=1)
    audit.add_argument("--out")
    audit.set_defaults(func=cmd_audit)

    bench = sub.add_parser("bench", help="throughput and latency")
    bench.add_argument("--calls", type=int, default=20000)
    bench.add_argument("--seed", type=int, default=20261124)
    bench.add_argument("--workers", default="1,2,4")
    bench.set_defaults(func=cmd_bench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "bench":
        args.workers = [int(w) for w in str(args.workers).split(",") if w.strip()]
        if not args.workers:
            parser.error("--workers must list at least one worker count")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
