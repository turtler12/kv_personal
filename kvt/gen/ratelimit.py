"""Cross-process OpenRouter request spacing per endpoint (critic #22; old ``tools/or_native.rate_wait``).

Every step subprocess that calls an endpoint shares two hot-disk files (``kvt.paths.ratelimit_paths``):
``<endpoint>.lock`` (an ``fcntl.flock`` mutex) and ``<endpoint>.next`` (the earliest wall-clock time, as text, at which
the next request may START). ``wait`` takes the lock, reserves the slot ``start = max(now, next)``, writes
``start + 60 / rpm`` and sleeps until ``start`` outside the lock, so request starts are spaced ``60 / rpm`` seconds
apart across every thread and process of the pod. ``backoff`` pushes ``next`` out after an HTTP 429.

fcntl locks are only reliable on local disk, which is why the files live under ``<hot>/_hot/ratelimit`` and never on
the geesefs volume.
"""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from kvt import paths

__all__ = ["RateLimiter"]


class RateLimiter:
    """Request-start spacing of one endpoint (``rpm`` requests per minute) shared through ``lock_dir``."""

    def __init__(self, endpoint: str, rpm: int, lock_dir: Path | None = None, *,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> None:
        """``lock_dir`` None = ``kvt.paths.ratelimit_dir()`` (the shared hot-disk location)."""
        if rpm < 1:
            raise ValueError(f"rpm must be >= 1, got {rpm}")
        self.endpoint, self.rpm = endpoint, int(rpm)
        self.spacing = 60.0 / self.rpm
        if lock_dir is None:
            self.lock_path, self.next_path = paths.ratelimit_paths(endpoint)
        else:
            if not endpoint or endpoint in (".", "..") or any(c in endpoint for c in "/\\\0"):
                raise ValueError(f"bad endpoint name for a lock file: {endpoint!r}")
            self.lock_path, self.next_path = Path(lock_dir) / f"{endpoint}.lock", Path(lock_dir) / f"{endpoint}.next"
        self._clock, self._sleep = clock, sleep

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)   # releases the flock

    def _read_next(self) -> float:
        try:
            txt = self.next_path.read_text().strip()
        except FileNotFoundError:
            return 0.0
        try:
            return float(txt) if txt else 0.0
        except ValueError:   # a torn write of a killed process: the spacing restarts from now
            return 0.0

    def _write_next(self, t: float) -> None:
        self.next_path.write_text(f"{t:.6f}")

    def wait(self) -> None:
        """Block until this process may send the next request of the endpoint (reserves that start time)."""
        with self._locked():
            now = self._clock()
            start = max(now, self._read_next())
            self._write_next(start + self.spacing)
        if start > now:
            self._sleep(start - now)

    def backoff(self, retry_after_s: float) -> None:
        """Push the shared next-allowed start out to at least ``now + retry_after_s`` (after a 429)."""
        with self._locked():
            self._write_next(max(self._read_next(), self._clock() + max(0.0, float(retry_after_s))))
