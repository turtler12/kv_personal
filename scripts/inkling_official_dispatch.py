"""Durable official-suite dispatcher; CPU staging never claims another lane's GPUs.

The host owner grants a bounded lease tied to the frozen run config. The runner
waits for that grant, holds the shared GPU flock, and revalidates the grant before
every GPU phase. Failed/partial batches stay on disk and are never auto-deleted.
"""

from __future__ import annotations

import argparse
import fcntl
import time
from pathlib import Path

from scripts.inkling_confirmation_run import read, save, sha


class LeaseUnavailable(RuntimeError):
    pass


def check_gpu_lease(config, root, *, now=None):
    now = time.time() if now is None else now
    path = Path(config["official_gpu_lease"])
    if not path.exists():
        raise LeaseUnavailable("waiting for host owner GPU lease")
    lease = read(path)
    expected = {
        "scope": "inkling-official-batch8",
        "owner": "floor_timing",
        "config_sha256": sha(Path(root) / "config.json"),
    }
    if any(lease.get(k) != v for k, v in expected.items()):
        raise LeaseUnavailable("host lease belongs to another run/owner")
    if not lease.get("not_before", 0) <= now < lease.get("expires_at", 0):
        raise LeaseUnavailable("host lease has not begun or has expired")
    if not lease.get("services_stopped", False):
        raise LeaseUnavailable("host owner has not confirmed GPU services stopped")
    return lease


def run(root, *, poll_seconds=30):
    from scripts.inkling_fixed_tail_chart import preflight
    from scripts.inkling_fixed_tail_chart import run as run_chart

    root = Path(root)
    config = read(root / "config.json")
    if not config.get("official_gpu_lease") or not config.get("gpu_lock"):
        raise ValueError("official execution requires an explicit owner lease and shared host lock")
    if config.get("workflow") == "native_controls":
        from scripts.inkling_official_native import preflight
        from scripts.inkling_official_native import run as run_chart
    preflight(root, config)
    deadline = config["official_deadline_epoch"]
    status = root / "dispatcher-status.json"
    with (root / "dispatcher.lock").open("a") as runner:
        fcntl.flock(runner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while time.time() < deadline:
            try:
                grant = check_gpu_lease(config, root)
            except LeaseUnavailable as exc:
                save(status, dict(stage="waiting_for_owner", reason=str(exc), utc=time.time()))
                time.sleep(min(poll_seconds, max(0, deadline - time.time())))
                continue
            with Path(config["gpu_lock"]).open("a") as gpu:
                try:
                    fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    save(status, dict(stage="waiting_for_shared_gpu_lock", utc=time.time()))
                    time.sleep(poll_seconds)
                    continue
                check_gpu_lease(config, root)
                save(status, dict(stage="running", lease=grant, utc=time.time()))
                try:
                    run_chart(root, config)
                except BaseException as exc:
                    save(status, dict(stage="failed_preserved_for_audit", error=repr(exc), utc=time.time()))
                    raise
                save(status, dict(stage="complete", utc=time.time(), config_sha256=sha(root / "config.json")))
                return
        save(status, dict(stage="deadline_without_owner_window", utc=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args()
    if not 1 <= args.poll_seconds <= 60:
        raise ValueError("poll interval must be 1–60 seconds")
    run(args.root, poll_seconds=args.poll_seconds)


if __name__ == "__main__":
    main()
