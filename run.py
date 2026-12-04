#!/usr/bin/env python3
"""One-command entry point.

    python run.py          # audit a 500-call adversarial corpus, prove invariants
    python run.py bench    # throughput and latency
    python run.py audit --events out/corpus/events.jsonl

Deliberately installs nothing and imports nothing third-party: the target
environment is a bare ``python:3.11-slim`` image with no network access.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from voiceaudit.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["demo"]))
