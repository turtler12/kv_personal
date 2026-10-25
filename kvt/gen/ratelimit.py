"""Cross-process OpenRouter request spacing per endpoint: every process shares ``<endpoint>.lock`` (flock) and
``<endpoint>.next`` (earliest next start) on hot disk, so request starts are ``60 / rpm`` s apart pod-wide. The files
live on local disk because fcntl locks are unreliable on the geesefs volume."""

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
        """``lock_dir`` None = ``kvt.paths.ratelimit_dir()``."""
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
            os.close(fd)

    def _read_next(self) -> float:
        try:
            txt = self.next_path.read_text().strip()
        except FileNotFoundError:
            return 0.0
        try:
            return float(txt) if txt else 0.0
        except ValueError:  # a torn write of a killed process: restart from now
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
