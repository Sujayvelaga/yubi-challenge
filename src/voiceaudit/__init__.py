"""voiceaudit -- deterministic invariant verification for autonomous voice agents.

The package answers one question, continuously and defensibly:

    Did this call violate policy, and if so exactly where?

Nothing here is probabilistic.  No model weights, no sampling, no network.  A
compliance verdict that cannot be replayed byte-for-byte cannot be appealed,
cannot be audited by a regulator, and cannot be regression-tested -- so the
design forbids non-determinism rather than tolerating it.
"""

from __future__ import annotations

__version__ = "1.0.0"
ENGINE_VERSION = f"voiceaudit/{__version__}"

__all__ = ["__version__", "ENGINE_VERSION"]
