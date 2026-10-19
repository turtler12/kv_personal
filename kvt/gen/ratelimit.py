"""Cross-process OpenRouter request spacing per endpoint (``rpm``): an fcntl lock + last-request timestamp file on hot
disk shared by every step subprocess (critic #22; old ``or_native.rate_wait``). Owner: agent F (phase 2). STUB."""

from __future__ import annotations

from pathlib import Path

_OWNER = "agent F: kvt/gen/ratelimit.py"


class RateLimiter:
    def __init__(self, endpoint: str, rpm: int, lock_dir: Path) -> None:
        raise NotImplementedError(_OWNER)

    def wait(self) -> None:
        """Block until this process may send the next request of the endpoint."""
        raise NotImplementedError(_OWNER)

    def backoff(self, retry_after_s: float) -> None:
        """Push the shared next-allowed time out after a 429."""
        raise NotImplementedError(_OWNER)
