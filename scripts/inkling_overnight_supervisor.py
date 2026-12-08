"""Wait for the authorized overnight window, then run fixed native plans once.

The prepared plan owns model settings and the six-request budget. This host-only
controller adds a durable single-writer lease, explicit daytime completion,
exclusive attempt intents, bounded startup, and cleanup of its own containers.
"""
# Both operational hosts run Python 3.10, before datetime.UTC was introduced.
# ruff: noqa: UP017
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import signal
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_plan(root, role):
    for name, expected in json.loads((root / "readiness-checksums.json").read_text()).items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, f"input changed: {name}")
    plan = json.loads((root / "manual-plan.json").read_text())
    selected = sorted((p for p in plan["plans"] if p["role"] == role), key=lambda p: p["prompt_tokens"])
    require([p["prompt_tokens"] for p in selected] == [524288, 1048575], "require exactly two frozen lengths")
    for index, spec in enumerate(selected):
        argv = spec["collector_argv"]
        prior = int(argv[argv.index("--prior-requests") + 1])
        require(prior == 94 + 3 * index and spec["maximum_requests"] == 3
                and prior + spec["maximum_requests"] <= 100 and spec["maximum_startup_attempts"] == 1,
                "native request/startup budget differs")
        require(spec["max_model_len"] == spec["prompt_tokens"] + 1 and spec["tp"] == 8,
                "fixed native capacity/layout differs")
        require(Path(spec["attempt_intent"]).parent == root / "results", "attempt path outside prepared root")
    return plan, selected


def ready(now, earliest, marker):
    return now >= earliest and marker.is_file()


class Overnight:
    def __init__(self, root, role, marker):
        self.root, self.role, self.marker = root, role, marker
        self.plan, self.specs = validate_plan(root, role)
        self.earliest = datetime.fromisoformat(self.plan["earliest_time"].replace("Z", "+00:00"))
        authorization = json.loads((root / "authorization.json").read_text())
        require(authorization.get("authorized") is True and authorization.get("role") == role,
                "explicit current overnight authorization missing")
        (root / "results").mkdir(exist_ok=True)

    def status(self, stage, **details):
        value = {"stage": stage, "role": self.role, "utc": datetime.now(timezone.utc).isoformat(), **details}
        write(self.root / "status.json", value)
        print(json.dumps(value), flush=True)

    def check_hold(self):
        require(not (self.root / "USER_HOLD.json").exists(), "user hold active")

    @staticmethod
    def idle():
        value = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
        require(not value.strip(), "host GPUs still owned; refusing to launch")

    def attempt(self, spec):
        intent = Path(spec["attempt_intent"])
        if intent.exists():
            self.status("prior_attempt_preserved", intent=str(intent))
            return
        self.check_hold()
        self.idle()
        with intent.open("x") as stream:
            json.dump({"utc": datetime.now(timezone.utc).isoformat(), "plan": spec}, stream)
        prefix = self.root / "results" / f"{self.role}-{spec['prompt_tokens']}"
        cid, collector, outcome = None, None, {"startup_ok": False, "collector_exit": None}
        try:
            cid = subprocess.check_output(spec["launch_argv"], text=True).strip()
            require(bool(cid) and all(c in "0123456789abcdef" for c in cid), "invalid launched container ID")
            write(prefix.with_suffix(".container.json"), {"container_id": cid})
            self.status("starting_native", length=spec["prompt_tokens"], container_id=cid)
            deadline = time.monotonic() + 2400
            while time.monotonic() < deadline:
                self.check_hold()
                state = json.loads(subprocess.check_output(["sudo", "-n", "docker", "inspect", cid,
                                                           "--format", "{{json .State}}"], text=True))
                if not state["Running"]:
                    outcome["startup_error"] = "container exited before healthy"
                    return
                try:
                    with urllib.request.urlopen(spec["health_url"], timeout=5) as response:
                        if response.status == 200:
                            outcome["startup_ok"] = True
                            break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(10)
            if not outcome["startup_ok"]:
                outcome["startup_error"] = "startup timeout; no inference sent"
                return
            self.check_hold()
            with prefix.with_suffix(".request-intent.json").open("x") as stream:
                json.dump({"maximum_requests": 3, "collector_argv": spec["collector_argv"]}, stream)
            self.status("collecting_native", length=spec["prompt_tokens"], maximum_requests=3)
            with prefix.with_suffix(".collector.log").open("w") as log:
                collector = subprocess.Popen(spec["collector_argv"], stdout=log, stderr=subprocess.STDOUT)
                outcome["collector_exit"] = collector.wait(timeout=7200)
        finally:
            if collector is not None and collector.poll() is None:
                collector.terminate()
                collector.wait(timeout=30)
            if cid:
                subprocess.run(["sudo", "-n", "docker", "stop", "--timeout", "30", cid],
                               stdout=subprocess.DEVNULL, check=False)
                with prefix.with_suffix(".server.log").open("w") as log:
                    subprocess.run(["sudo", "-n", "docker", "logs", "--timestamps", cid],
                                   stdout=log, stderr=subprocess.STDOUT, check=False)
                with prefix.with_suffix(".inspect.json").open("w") as stream:
                    subprocess.run(["sudo", "-n", "docker", "inspect", cid], stdout=stream, check=False)
                self.idle()
            write(prefix.with_suffix(".outcome.json"), outcome)

    def run(self):
        with (self.root / ".overnight.lock").open("a") as own:
            fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.status("waiting_for_time_and_daytime_completion", earliest=self.plan["earliest_time"], marker=str(self.marker))
            while not ready(datetime.now(timezone.utc), self.earliest, self.marker):
                self.check_hold()
                time.sleep(30)
            with Path(self.specs[0]["lease"]).open("a") as lease:
                self.status("waiting_for_postqa_gpu_lease")
                while True:
                    self.check_hold()
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(30)
                require(ready(datetime.now(timezone.utc), self.earliest, self.marker), "daytime completion changed")
                for spec in self.specs:
                    self.attempt(spec)
                self.status("native_attempts_complete", maximum_overnight_requests=6, maximum_native_requests=100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--role", choices=("mini", "small"), required=True)
    parser.add_argument("--daytime-complete", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit("terminated")))
    runner = Overnight(args.root, args.role, args.daytime_complete)
    try:
        runner.run()
    except BaseException as exc:
        runner.status("stopped", error=str(exc))
        raise


if __name__ == "__main__":
    main()
