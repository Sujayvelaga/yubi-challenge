# [Problem 4 – AI Voice Agent Safety & Invariant Verification]

**Candidate Name:** Velaga Venkat Sujay
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCT0191
**GitHub Repository Link:** `https://github.com/Sujayvelaga/yubi-challenge`
**Target Commit Hash:** `ddfb83362f325d8d5f90b2e279d7fa0d7af72385`

## 1. Problem Definition

Autonomous voice agents run 100,000 calls a day. Each call is a legal artefact: a
misread card number, a threat, a missing recording notice or an ignored opt-out is
a breach, not a bug. An LLM judge is unusable here: it cannot be replayed,
regression-tested against a frozen corpus, or defended to a regulator. The
requirement is a verification layer whose output is deterministic, evidence-backed
and mechanically checkable.

## 2. Solution Approach

1. Telephony streams line-delimited JSON events keyed `(call_id, seq)`.
2. A `CallMonitor` buffers one call and discards duplicates.
3. On hangup, `CallContext` normalises each utterance once and memoises derived
   facts; 15 pure rules emit findings from it.
4. Every finding cites `(seq, speaker, snippet)`; the verdict is sealed with a
   SHA-256 digest over its own body.
5. Critical findings page immediately; the rest queue for review.

**Trade-off.** Deterministic policy-as-code over an ML classifier: slightly lower
recall on novel phrasing, in exchange for zero non-determinism and invariants
provable in CI. A general rule DSL was rejected for the same reason.

## 3. User Interface

`python run.py` prints the corpus scorecard, per-rule precision/recall and the
invariant table; `audit` prints each violation with its quoted span;
`out/report.json` is the machine-readable artefact for a review queue.

## 4. System Architecture

Pipeline: ingest → per-call buffer → normalise → memoised context → rules → sealed
verdict. Matching uses one compiled alternation per lexicon (one scan per
utterance, not per phrase), gated by an anchor-word set-intersection per call, and
by a `|` sentence sentinel that survives punctuation stripping so negation cannot
leak across a clause. Matching runs on the normalised form while evidence quotes
the original. Numeric PII extracts digit runs across whitespace and spoken digits,
then applies Luhn to reject the ~10% of arbitrary 16-digit references that pass a
checksum by chance.

## 5. Invariants, Concurrency & Edge Conditions

I1 replay determinism; I2 permutation invariance; I3 duplicate-delivery
idempotence; I4 no finding without evidence; I5 audited = passed + failed; I6 zero
false negatives on all eight `critical` rules; I7 streaming equals batch; I8 no
cross-call state; I9 out-of-order arrival normalised. Concurrency is per-call
isolation: one monitor owns one call, so no locks, and output is sorted by
`call_id` so worker count is invisible downstream.

Targeted edge cases: negated safety advice, negation across a sentence boundary, a
conditional disarming the threat it introduces ("if you do not pay we will send
people"), Luhn-valid invoice references, masked last-four readback, sanctioned
credit-bureau wording, spelled-out acronyms, incomplete calls with no hangup, and
repeated utterances.

## 6. Empirical Benchmarks

Corpus: 500 calls / 25 scenarios (20 violating, 5 hard-negative) → **precision
100%, recall 100%, F1 100%, 0 false alarms per 1,000 calls**; all 15 rules at
100/100. Throughput on 20,000 calls / 194,400 events, CPython 3.13, Windows 11
laptop, one worker: **1,170 calls/s, 11,374 events/s, p50 0.62 ms, p99 2.34 ms**.
100,000 calls/day costs ~85 s of CPU (0.1% duty cycle). Worker counts 1/2/4
produce byte-identical digests.

## 7. Trade-Offs & Scalability Limits

Threads give 1.07× at four workers: the workload is CPython bytecode holding the
GIL — measured, not hidden. Memory is O(open calls), released at hangup. At 10×
the bottleneck is single-core regex throughput, not I/O. Remediation: shard by
`call_id` across processes (state is already per-call, so sharding needs no
coordination), then move the matcher to Rust or `hyperscan` for a further 5–20×.
Detection quality is bounded by lexicon coverage; the corpus is the regression net,
and rules are added in `data/policy.json` without code changes.

## 8. AI Assistance Audit Log

Built with Claude (design) and Codebuff (implementation).

**Flaw 1 — negation leaked across sentences.** The normaliser stripped `.` to a
space, so *"Never share your OTP. Now read out the OTP"* became one clause and the
prohibition silenced the violation after it. Diagnosed by invariant I6 failing on
exactly that scenario, not by review. Fix: sentence terminals become a `|`
sentinel before stripping, and negation scope stops there.

**Flaw 2 — a conditional disarmed a threat.** *"If you do not pay we will send
people"* was suppressed because `do not` was read as negating the threat.
Precision stayed at 1.0 while `harassment.threat` recall fell, isolating it to
negation scope. Fix: negation cannot reach across a new grammatical subject.

**Flaw 3 — corpus mislabelling.** `late_recording` omitted the AI disclaimer, so it
broke two rules while carrying one label, showing as 20 false positives on
`disclosure.ai_identity`. The metric was right; the corpus was wrong.
