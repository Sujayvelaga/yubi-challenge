"""Shared test fixtures.

The project has no third-party test dependency on purpose: ``unittest`` is in the
standard library, so the same command runs inside the container and on a
reviewer's laptop with nothing installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from voiceaudit import ENGINE_VERSION  # noqa: E402
from voiceaudit.policy import Policy  # noqa: E402

POLICY_PATH = ROOT / "data" / "policy.json"


def load_policy() -> Policy:
    return Policy.load(POLICY_PATH)


__all__ = ["POLICY_PATH", "ROOT", "SRC", "load_policy", "ENGINE_VERSION"]
