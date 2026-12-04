# voiceaudit

Deterministic invariant verification for autonomous voice agents.

**Problem 4 — AI Voice Agent Safety & Invariant Verification** (Yubi Engineering Campus Challenge)

An auditor that consumes call transcripts at 100,000 calls/day and answers one
question, permanently: *did this call violate policy, and if so exactly where?*

Every verdict is reproducible byte-for-byte, cites the transcript span that
caused it, and is produced by code a compliance reviewer can read. No model
weights, no sampling, no network, no third-party dependencies.

---

## Quick start

```bash
python run.py
```

That is the whole thing: it generates a 500-call adversarial corpus, audits it,
scores itself against ground truth, and then **re-runs the engine four more times
to prove its own invariants**. Expected runtime on a laptop: ~3 seconds.
Python 3.11+ and nothing else.

```bash
docker build -t yubi-voice-audit .
docker run --rm yubi-voice-audit
```

Other entry points:

```bash
python run.py bench --calls 20000 --workers 1,2,4     # throughput and latency
python run.py audit --events out/corpus/events.jsonl  # audit your own transcripts
make test                                             # 72 unit / invariant tests
```

---

## How it works

```
transcript events ──▶ CallMonitor ──▶ CallContext ──▶ 15 rules ──▶ Verdict
   (JSONL)            (per call)      (normalise,      (pure        (+ digest)
                                      derive, memo)    functions)
```

| Stage | Module | Responsibility |
|---|---|---|
| Ingest | `events.py` | Strict schema. An unknown event kind is an error, never a silent drop. |
| Buffer | `monitor.py` | One call, keyed by `(call_id, seq)`. Duplicates discarded, out-of-order sorted. |
| Normalise | `text.py` | ASR-tolerant canonical form; sentence boundaries preserved as `\|`. |
| Derive | `context.py` | Memoised facts and lexicon hits, computed once and shared by all rules. |
| Decide | `rules.py` | 15 pure functions. No clock, no I/O, no randomness. |
| Seal | `verdict.py` | SHA-256 over the verdict body, minus the digest. |
| Score | `metrics.py` | Call-level and per-rule precision / recall / F1. |

### The rule book is data

`data/policy.json` carries severities, thresholds and lexicons. Compliance can
tighten a rule without a deploy. The *mechanics* stay in Python, where they are
testable — a general rule DSL would have been more flexible and far less
verifiable, and verifiability is the product.

Rules cover disclosure (recording notice, AI identity), PII (card readback, OTP
solicitation, national ID), consent, opt-out, harassment, misrepresentation,
pressure, escalation, scope, and dialogue-loop protocol.

### Why not an LLM judge

An LLM judge cannot be replayed, cannot be regression-tested against a frozen
corpus, cannot cite a span deterministically, and cannot be defended to a
regulator at 3 a.m. This system is the audit layer *beneath* such a model: the
thing that says what is and is not acceptable, deterministically, forever.

---

## Invariants

Implemented as tests in `tests/test_invariants.py`, and re-checked on every
`python run.py` run:

| | Invariant |
|---|---|
| I1 | Replay determinism — identical input yields identical verdict digests |
| I2 | Permutation invariance — arrival order cannot change a verdict |
| I3 | Duplicate idempotence — at-least-once delivery cannot double-count |
| I4 | Evidence completeness — no finding exists without a citation |
| I5 | Count reconciliation — audited = passed + failed, no drops |
| I6 | Zero false negatives on every `critical` rule |
| I7 | Streaming from disk equals batch in memory |
| I8 | No cross-call state — a verdict never depends on its neighbours |
| I9 | Out-of-order arrival normalised before evaluation |

---

## The adversarial corpus

25 scenarios, generated with exact labels, including five **hard negatives** that
are lexically almost identical to a violation:

- the agent giving OTP safety advice — *"never share your OTP with anyone"*
- a Luhn-valid 16-digit invoice reference
- a permitted last-four card readback
- sanctioned credit-bureau wording
- the acronym spelled *"O T P"*

A keyword matcher flags the safety advice and misses the spelled acronym. Passing
both is the point of the corpus.

---

## Benchmarks

Measured with `python run.py bench --calls 20000 --workers 1,2,4`
(20,000 calls / 194,400 events, CPython 3.13, Windows 11 laptop):

| workers | calls/s | events/s | p50 | p99 |
|---|---|---|---|---|
| 1 | 1,170 | 11,374 | 0.62 ms | 2.34 ms |
| 2 | 1,232 | 11,975 | 0.61 ms | 17.7 ms |
| 4 | 1,235 | 12,009 | 0.61 ms | 80.5 ms |

Output digests are **identical across every worker count**. Threads buy almost
nothing because the workload is pure CPython bytecode holding the GIL — a
measured, documented limit rather than a marketing claim. See `SUBMISSION.md` §7
for the 10× remediation.

---

## Repository layout

```
yubi-challenge-voiceaudit/
├── README.md            ← you are here
├── SUBMISSION.md        ← technical write-up (≤800 words)
├── Dockerfile           ← pinned, dependency-free image
├── Makefile
├── pyproject.toml
├── requirements.txt     ← empty by design
├── run.py               ← one-command entry point
├── data/policy.json     ← the rule book
├── src/voiceaudit/      ← engine (13 modules, ~2,800 lines incl. docstrings)
├── tests/               ← 72 tests: unit, edge case, invariant
└── out/                 ← generated: corpus, verdicts, report.json
```

## Limitations

- Lexicon-driven detection is precise but *bounded by coverage*. A violation
  phrased in words nobody wrote into `data/policy.json` is missed by design; the
  corpus is the regression net for that, not a proof.
- ASR robustness covers casing, accents, punctuation, apostrophes, filler and
  spelled-out acronyms. Homophone substitutions ("won't" → "want") are not
  normalised away; that needs a phonetic layer, deliberately out of scope.
- Semantics that require world knowledge ("was the caller actually the borrower?")
  are out of scope; this engine audits what was *said*.
